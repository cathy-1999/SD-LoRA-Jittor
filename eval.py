import argparse
import json
from pathlib import Path

import numpy as np
import jittor as jt
import timm

from datasets.cl_dataset import ContinualDataManager
from engine.metrics import compute_accuracy_dict
from models.sdlora_model import SDLoRAViT
from tools.convert_weights import convert_timm_vit_state_dict


def main():
    parser = argparse.ArgumentParser(description="Evaluate saved SD-LoRA Jittor checkpoint")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--ckpt-dir", type=str, required=True)
    parser.add_argument("--task-id", type=int, required=True, help="0-indexed task checkpoint to evaluate")
    parser.add_argument("--data-root", type=str, default=None)
    args = parser.parse_args()

    jt.flags.use_cuda = 1
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    ckpt_dir = Path(args.ckpt_dir)

    dm = ContinualDataManager(
        dataset_name=cfg["dataset"],
        init_cls=int(cfg["init_cls"]),
        increment=int(cfg["increment"]),
        seed=int(cfg["seed"]),
        shuffle=bool(cfg.get("shuffle", True)),
        data_root=args.data_root,
    )
    ranges = dm.get_task_ranges(args.task_id)
    total_classes = ranges[-1][1]

    pt_vit = timm.create_model("vit_base_patch16_224", pretrained=True, num_classes=0)
    pretrained_sd = convert_timm_vit_state_dict(pt_vit.state_dict())
    del pt_vit

    model = SDLoRAViT(
        rank=int(cfg.get("rank", 10)),
        task_id=args.task_id + 1,
        save_dir=ckpt_dir,
        init_scale=float(cfg.get("init_scale", 0.8)),
        load_pretrained=False,
        pretrained_state_dict=pretrained_sd,
    )
    fc = np.load(ckpt_dir / f"fc_{args.task_id}.npz")
    model.update_fc(total_classes)
    model.fc.weight.assign(jt.array(fc["weight"]))
    model.fc.bias.assign(jt.array(fc["bias"]))
    loaded_scaling = model.load_scaling_factors(ckpt_dir, args.task_id)
    print(f"[INFO] task_id={args.task_id} | loaded_scaling={loaded_scaling}")
    model.eval()

    loader = dm.get_loader(
        0,
        total_classes,
        source="test",
        batch_size=int(cfg.get("eval_batch_size", 128)),
        shuffle=False,
        num_workers=int(cfg.get("num_workers", 4)),
    )
    all_preds, all_targets = [], []
    with jt.no_grad():
        for images, targets in loader:
            logits = model(jt.array(images.numpy().astype(np.float32)))["logits"].numpy()
            all_preds.append(np.argmax(logits, axis=1))
            all_targets.append(targets.numpy().astype(np.int64))
    res = compute_accuracy_dict(np.concatenate(all_preds), np.concatenate(all_targets), ranges)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
