import argparse
import gc
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import jittor as jt
import timm

from datasets.cl_dataset import ContinualDataManager
from engine.metrics import compute_accuracy_dict, compute_cl_metrics
from models.sdlora_model import SDLoRAViT
from tools.convert_weights import convert_timm_vit_state_dict


def _apply_multistep_lr(optimizer, base_lr: float, milestones: List[int], gamma: float, epoch: int) -> float:
    steps = sum(1 for m in milestones if epoch >= m)
    lr = base_lr * (gamma ** steps)
    optimizer.lr = lr
    return lr


def _evaluate(model: SDLoRAViT, loader, task_ranges) -> Dict[str, float]:
    model.eval()
    all_preds, all_targets = [], []
    with jt.no_grad():
        for images, targets in loader:
            x = jt.array(images.numpy().astype(np.float32))
            logits = model(x)["logits"].numpy()
            all_preds.append(np.argmax(logits, axis=1))
            all_targets.append(targets.numpy().astype(np.int64))
    preds = np.concatenate(all_preds, axis=0)
    targets = np.concatenate(all_targets, axis=0)
    return compute_accuracy_dict(preds, targets, task_ranges)


def train_continual(
    cfg: dict,
    output_dir: Path,
    data_root: str = None,
    max_tasks: int = None,
    use_tensorcore: bool = False,
    resume: bool = False,
    grad_accum: int = 1,
) -> dict:
    jt.flags.use_cuda = 1
    if use_tensorcore:
        jt.flags.use_tensorcore = 1
    seed = int(cfg["seed"])
    np.random.seed(seed)
    jt.set_global_seed(seed)

    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    data_manager = ContinualDataManager(
        dataset_name=cfg["dataset"],
        init_cls=int(cfg["init_cls"]),
        increment=int(cfg["increment"]),
        seed=seed,
        shuffle=bool(cfg.get("shuffle", True)),
        data_root=data_root,
    )

    print(f"[INFO] Loading pretrained ViT-B/16 once...")
    pt_vit = timm.create_model("vit_base_patch16_224", pretrained=True, num_classes=0)
    pretrained_sd = convert_timm_vit_state_dict(pt_vit.state_dict())
    del pt_vit

    nb_tasks = data_manager.nb_tasks if max_tasks is None else min(max_tasks, data_manager.nb_tasks)
    known_classes = 0
    total_classes = 0
    stage_curve: List[float] = []
    task_acc_history: List[List[float]] = []
    task_timings: List[float] = []

    for task_id in range(nb_tasks):
        inc = data_manager.increments[task_id]
        total_classes = known_classes + inc
        task_ranges = data_manager.get_task_ranges(task_id)

        test_loader = data_manager.get_loader(
            0,
            total_classes,
            source="test",
            batch_size=int(cfg.get("eval_batch_size", 128)),
            shuffle=False,
            num_workers=int(cfg.get("num_workers", 4)),
        )

        has_ckpt = (
            resume
            and (ckpt_dir / f"fc_{task_id}.npz").exists()
            and (ckpt_dir / f"lora_w_a_{task_id}.npz").exists()
            and (ckpt_dir / f"lora_w_b_{task_id}.npz").exists()
        )
        if has_ckpt:
            eval_model = SDLoRAViT(
                rank=int(cfg.get("rank", 10)),
                task_id=task_id + 1,
                save_dir=ckpt_dir,
                init_scale=float(cfg.get("init_scale", 0.8)),
                load_pretrained=False,
                pretrained_state_dict=pretrained_sd,
            )
            saved_fc = np.load(ckpt_dir / f"fc_{task_id}.npz")
            eval_model.update_fc(total_classes)
            eval_model.fc.weight.assign(jt.array(saved_fc["weight"]))
            eval_model.fc.bias.assign(jt.array(saved_fc["bias"]))
            loaded_scaling = eval_model.load_scaling_factors(ckpt_dir, task_id)
            grouped = _evaluate(eval_model, test_loader, task_ranges)
            per_task_row = [grouped[f"{s:02d}-{e - 1:02d}"] for s, e in task_ranges]
            task_acc_history.append(per_task_row)
            stage_curve.append(grouped["total"])
            task_timings.append(0.0)
            tag = "with scaling" if loaded_scaling else "default scaling=0.8"
            print(
                f"[Task {task_id}] RESUMED from checkpoint ({tag}) | total={grouped['total']:.2f}% | grouped={grouped}",
                flush=True,
            )
            del eval_model
            gc.collect()
            jt.gc()
            known_classes = total_classes
            continue

        model = SDLoRAViT(
            rank=int(cfg.get("rank", 10)),
            task_id=task_id,
            save_dir=ckpt_dir,
            init_scale=float(cfg.get("init_scale", 0.8)),
            load_pretrained=False,
            pretrained_state_dict=pretrained_sd,
        )
        # Restore previous fc if task_id > 0, then expand to total_classes
        if task_id > 0:
            prev_fc = np.load(ckpt_dir / f"fc_{task_id - 1}.npz")
            model.update_fc(known_classes)
            model.fc.weight.assign(jt.array(prev_fc["weight"]))
            model.fc.bias.assign(jt.array(prev_fc["bias"]))
        model.update_fc(total_classes)

        epochs = int(cfg["init_epochs"] if task_id == 0 else cfg["epochs"])
        base_lr = float(cfg["init_lr"] if task_id == 0 else cfg["lrate"])
        milestones = list(cfg["init_milestones"] if task_id == 0 else cfg["milestones"])
        gamma = float(cfg["init_lr_decay"] if task_id == 0 else cfg["lrate_decay"])

        train_loader = data_manager.get_loader(
            known_classes,
            total_classes,
            source="train",
            batch_size=int(cfg["batch_size"]),
            shuffle=True,
            num_workers=int(cfg.get("num_workers", 4)),
        )

        optimizer = jt.optim.SGD(
            model.trainable_parameters(),
            lr=base_lr,
            momentum=float(cfg.get("momentum", 0.9)),
            weight_decay=float(cfg.get("weight_decay", 0.0)),
        )

        jt.sync_all(True)
        t0 = time.perf_counter()
        model.train()
        n_train_samples = len(train_loader.dataset)
        num_batches = len(train_loader)
        micro_bs = int(cfg["batch_size"])
        accum = max(1, int(grad_accum))
        for epoch in range(epochs):
            lr_now = _apply_multistep_lr(optimizer, base_lr, milestones, gamma, epoch)
            loss_sum, count = 0.0, 0
            for bi, (images, targets) in enumerate(train_loader):
                x = jt.array(images.numpy().astype(np.float32))
                y = jt.array(targets.numpy().astype(np.int32))
                logits = model(x)["logits"]
                if task_id == 0:
                    loss = jt.nn.cross_entropy_loss(logits, y)
                else:
                    loss = jt.nn.cross_entropy_loss(logits[:, known_classes:], y - known_classes)
                if accum == 1:
                    optimizer.step(loss)
                else:
                    g_start = (bi // accum) * accum
                    g_end = min(g_start + accum, num_batches)
                    g_samples = min((g_start + accum) * micro_bs, n_train_samples) - g_start * micro_bs
                    optimizer.backward(loss * (len(targets) / float(g_samples)))
                    jt.sync([g for pg in optimizer.param_groups for g in pg.get("grads", [])])
                    if bi == g_end - 1:
                        optimizer.step()
                loss_sum += float(loss.item()) * len(targets)
                count += len(targets)
            if (epoch + 1) % 5 == 0 or epoch == 0 or epoch + 1 == epochs:
                print(
                    f"  [Task {task_id}/{nb_tasks - 1}] Epoch {epoch + 1:02d}/{epochs:02d} "
                    f"| lr={lr_now:.5f} | loss={loss_sum / max(count, 1):.4f}",
                    flush=True,
                )
        jt.sync_all(True)
        elapsed = time.perf_counter() - t0
        task_timings.append(round(elapsed, 2))

        model.save_task_adapters(ckpt_dir)
        grouped = _evaluate(model, test_loader, task_ranges)
        per_task_row = [grouped[f"{s:02d}-{e - 1:02d}"] for s, e in task_ranges]
        task_acc_history.append(per_task_row)
        stage_curve.append(grouped["total"])

        print(
            f"[Task {task_id}] time={elapsed:.1f}s | total={grouped['total']:.2f}% | grouped={grouped}",
            flush=True,
        )
        # Persist incremental summary after every task
        partial_metrics = compute_cl_metrics(task_acc_history)
        partial_metrics["official_avg_top1"] = round(float(np.mean(stage_curve)), 3)
        partial_metrics["official_last_top1"] = stage_curve[-1]
        (output_dir / "results.json").write_text(
            json.dumps(
                {
                    "exp_name": cfg["exp_name"],
                    "config": cfg,
                    "metrics": partial_metrics,
                    "stage_curve_top1": stage_curve,
                    "task_acc_history": task_acc_history,
                    "task_timings_sec": task_timings,
                    "total_time_sec": round(sum(task_timings), 2),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        del model, optimizer, train_loader, test_loader
        gc.collect()
        jt.gc()
        known_classes = total_classes

    cl_metrics = compute_cl_metrics(task_acc_history)
    # Use overall weighted stage totals for exact match to official Average Accuracy
    cl_metrics["official_avg_top1"] = round(float(np.mean(stage_curve)), 3)
    cl_metrics["official_last_top1"] = stage_curve[-1]

    summary = {
        "exp_name": cfg["exp_name"],
        "config": cfg,
        "metrics": cl_metrics,
        "stage_curve_top1": stage_curve,
        "task_acc_history": task_acc_history,
        "task_timings_sec": task_timings,
        "total_time_sec": round(sum(task_timings), 2),
    }
    res_path = output_dir / "results.json"
    res_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {res_path} | metrics={cl_metrics}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Train SD-LoRA in Jittor")
    parser.add_argument("--config", type=str, required=True, help="Path to experiment JSON config")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory (defaults to outputs/<exp_name>)")
    parser.add_argument("--data-root", type=str, default=None, help="Dataset root directory (defaults to ~/datasets)")
    parser.add_argument("--batch-size", type=int, default=None, help="Override train batch size")
    parser.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation steps (effective batch = batch_size * grad_accum)")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs for all tasks")
    parser.add_argument("--max-tasks", type=int, default=None, help="Run only first N tasks (for smoke checks)")
    parser.add_argument("--use-tensorcore", action="store_true", help="Enable Jittor TensorCore acceleration")
    parser.add_argument("--resume", action="store_true", help="Resume from saved per-task checkpoints")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.batch_size is not None:
        cfg["batch_size"] = args.batch_size
    if args.epochs is not None:
        cfg["init_epochs"] = args.epochs
        cfg["epochs"] = args.epochs

    out_dir = Path(args.output_dir) if args.output_dir else Path("outputs") / cfg["exp_name"]
    train_continual(
        cfg,
        output_dir=out_dir,
        data_root=args.data_root,
        max_tasks=args.max_tasks,
        use_tensorcore=args.use_tensorcore,
        resume=args.resume,
        grad_accum=args.grad_accum,
    )


if __name__ == "__main__":
    main()
