"""Same-machine PyTorch vs Jittor benchmark for SD-LoRA ViT-B/16.

Run strictly as the only GPU process:
    source scripts/env_wsl.sh
    python benchmarks/bench_pt_vs_jt.py --batch-size 32 --iters 20 --warmup 5
"""
import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
REF_ROOT = REPO_ROOT / "reference" / "SD-Lora-CL"
if str(REF_ROOT) not in sys.path:
    sys.path.append(str(REF_ROOT))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def bench_pytorch(batch_size: int, iters: int, warmup: int) -> dict:
    import timm
    import torch
    import torch.nn.functional as F
    from backbone.lora import LoRA_ViT_timm

    device = "cuda"
    torch.cuda.reset_peak_memory_stats()
    base = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=0)
    model = LoRA_ViT_timm(base, r=10, num_classes=0, increment=10, filepath="./", eval=False, index=True, cur_task_index=0).to(device)
    head = torch.nn.Linear(768, 10).to(device)
    params = [p for p in model.parameters() if p.requires_grad] + list(head.parameters())
    opt = torch.optim.SGD(params, lr=0.008, momentum=0.9)

    x = torch.randn(batch_size, 3, 224, 224, device=device)
    y = torch.randint(0, 10, (batch_size,), device=device)

    # Train step benchmark
    for _ in range(warmup):
        opt.zero_grad()
        loss = F.cross_entropy(head(model(x)), y)
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        opt.zero_grad()
        loss = F.cross_entropy(head(model(x)), y)
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    train_ms = (time.perf_counter() - t0) / iters * 1000.0
    train_peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

    # Inference benchmark
    model.eval()
    head.eval()
    with torch.no_grad():
        for _ in range(warmup):
            _ = head(model(x))
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = head(model(x))
        torch.cuda.synchronize()
    infer_ms = (time.perf_counter() - t0) / iters * 1000.0

    return {
        "framework": f"PyTorch {torch.__version__}",
        "mode": "FP32 (default)",
        "batch_size": batch_size,
        "train_step_ms": round(train_ms, 2),
        "train_img_per_s": round(batch_size / (train_ms / 1000.0), 2),
        "infer_ms": round(infer_ms, 2),
        "infer_img_per_s": round(batch_size / (infer_ms / 1000.0), 2),
        "peak_mem_mb": round(train_peak_mb, 1),
    }


def bench_jittor(batch_size: int, iters: int, warmup: int, use_tensorcore: bool) -> dict:
    import jittor as jt
    from models.sdlora_model import SDLoRAViT

    jt.flags.use_cuda = 1
    jt.flags.use_tensorcore = 1 if use_tensorcore else 0

    net = SDLoRAViT(rank=10, task_id=0, load_pretrained=False)
    net.update_fc(10)
    opt = jt.optim.SGD(net.trainable_parameters(), lr=0.008, momentum=0.9)

    x = jt.randn(batch_size, 3, 224, 224)
    y = jt.randint(0, 10, shape=(batch_size,), dtype=jt.int32)

    for _ in range(warmup):
        loss = jt.nn.cross_entropy_loss(net(x)["logits"], y)
        opt.step(loss)
    jt.sync_all(True)
    t0 = time.perf_counter()
    for _ in range(iters):
        loss = jt.nn.cross_entropy_loss(net(x)["logits"], y)
        opt.step(loss)
    jt.sync_all(True)
    train_ms = (time.perf_counter() - t0) / iters * 1000.0

    net.eval()
    with jt.no_grad():
        for _ in range(warmup):
            y = net(x)["logits"]
            y.sync()
        jt.sync_all(True)
        t0 = time.perf_counter()
        for _ in range(iters):
            y = net(x)["logits"]
            y.sync()
        jt.sync_all(True)
    infer_ms = (time.perf_counter() - t0) / iters * 1000.0

    # Query process peak GPU memory from nvidia-smi (approximate snapshot)
    peak_mb = 0.0
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        peak_mb = float(out.splitlines()[0])
    except Exception:
        pass

    return {
        "framework": f"Jittor {jt.__version__}",
        "mode": "TensorCore" if use_tensorcore else "FP32 (default)",
        "batch_size": batch_size,
        "train_step_ms": round(train_ms, 2),
        "train_img_per_s": round(batch_size / (train_ms / 1000.0), 2),
        "infer_ms": round(infer_ms, 2),
        "infer_img_per_s": round(batch_size / (infer_ms / 1000.0), 2),
        "peak_mem_mb": round(peak_mb, 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--mode", choices=["all", "pt", "jt-fp32", "jt-tc"], default="all")
    parser.add_argument("--out", type=str, default="benchmarks/results.csv")
    args = parser.parse_args()

    rows = []
    if args.mode == "all":
        # Run each framework in an isolated subprocess for clean VRAM measurements
        for m in ("pt", "jt-fp32", "jt-tc"):
            tmp = Path(args.out).with_suffix(f".{m}.csv")
            subprocess.check_call(
                [
                    sys.executable,
                    __file__,
                    "--batch-size",
                    str(args.batch_size),
                    "--iters",
                    str(args.iters),
                    "--warmup",
                    str(args.warmup),
                    "--mode",
                    m,
                    "--out",
                    str(tmp),
                ]
            )
            with tmp.open("r", encoding="utf-8") as f:
                rows.extend(list(csv.DictReader(f)))
            tmp.unlink(missing_ok=True)
    elif args.mode == "pt":
        rows.append(bench_pytorch(args.batch_size, args.iters, args.warmup))
    elif args.mode == "jt-fp32":
        rows.append(bench_jittor(args.batch_size, args.iters, args.warmup, use_tensorcore=False))
    elif args.mode == "jt-tc":
        rows.append(bench_jittor(args.batch_size, args.iters, args.warmup, use_tensorcore=True))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "framework",
        "mode",
        "batch_size",
        "train_step_ms",
        "train_img_per_s",
        "infer_ms",
        "infer_img_per_s",
        "peak_mem_mb",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"[SAVED] {out_path}")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
