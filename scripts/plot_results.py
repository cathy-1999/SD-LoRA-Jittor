"""Generate publication-ready figures directly from outputs/ and benchmarks/ logs."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_incremental_curve(res: dict, out_path: Path, ref_curve=None, ref_label: str = "Official PyTorch") -> None:
    curve = res["stage_curve_top1"]
    tasks = np.arange(1, len(curve) + 1)

    fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=180)
    if ref_curve is not None and len(ref_curve) == len(curve):
        ax.plot(
            tasks,
            ref_curve,
            marker="s",
            linestyle="--",
            linewidth=2.0,
            markersize=6,
            color="#64748B",
            label=f"{ref_label} (Avg {np.mean(ref_curve):.2f}%)",
        )
        for t, acc in zip(tasks, ref_curve):
            ref_y = -14 if acc < curve[t - 1] - 0.1 else 8
            ax.annotate(f"{acc:.1f}%", (t, acc), textcoords="offset points", xytext=(0, ref_y), ha="center", fontsize=7.5, color="#475569")

    jt_avg = float(np.mean(curve))
    ax.plot(
        tasks,
        curve,
        marker="o",
        linewidth=2.4,
        markersize=7,
        color="#2563EB",
        label=f"SD-LoRA Jittor (Avg {jt_avg:.2f}%)",
    )
    for t, acc in zip(tasks, curve):
        offset_y = 8 if (ref_curve is None or len(ref_curve) != len(curve) or acc > ref_curve[t - 1] + 0.1) else -14
        ax.annotate(f"{acc:.1f}%", (t, acc), textcoords="offset points", xytext=(0, offset_y), ha="center", fontsize=8, color="#1D4ED8", fontweight="bold")

    all_vals = list(curve) + (list(ref_curve) if ref_curve is not None else [])
    ep = res.get("config", {}).get("epochs")
    ep_suffix = f" ({ep} ep/task)" if ep else ""
    ax.set_title(f"{res['exp_name']} — Incremental Top-1 Accuracy Curve{ep_suffix}", fontsize=12, fontweight="bold")
    ax.set_xlabel("Task Stage (t)", fontsize=10)
    ax.set_ylabel("Cumulative Top-1 Accuracy (%)", fontsize=10)
    ax.set_xticks(tasks)
    ax.set_ylim(max(0, min(all_vals) - 5), min(100.5, max(all_vals) + 4))
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(frameon=True, loc="lower left")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_task_heatmap(res: dict, out_path: Path) -> None:
    history = res["task_acc_history"]
    n = len(history)
    mat = np.full((n, n), np.nan)
    for stage, row in enumerate(history):
        for task_idx, acc in enumerate(row):
            mat[task_idx, stage] = acc

    fig, ax = plt.subplots(figsize=(7.0, 5.8), dpi=180)
    im = ax.imshow(mat, cmap="YlGnBu", vmin=max(0, np.nanmin(mat) - 5), vmax=100)
    for i in range(n):
        for j in range(i, n):
            val = mat[i, j]
            color = "white" if val > 78 else "black"
            ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=7.5, color=color)

    ax.set_title(f"{res['exp_name']} — Per-Task Accuracy Matrix (%)", fontsize=12, fontweight="bold")
    ax.set_xlabel("After Learning Task", fontsize=10)
    ax.set_ylabel("Evaluated Task", fontsize=10)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels([f"T{i}" for i in range(n)])
    ax.set_yticklabels([f"T{i}" for i in range(n)])
    fig.colorbar(im, ax=ax, shrink=0.82, label="Top-1 Accuracy (%)")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_benchmark(csv_path: Path, out_path: Path) -> None:
    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return

    labels = [f"{r['framework']}\n({r['mode']})" for r in rows]
    train_ips = [float(r["train_img_per_s"]) for r in rows]
    infer_ips = [float(r["infer_img_per_s"]) for r in rows]

    x = np.arange(len(labels))
    width = 0.34
    fig, ax = plt.subplots(figsize=(7.4, 4.4), dpi=180)
    b1 = ax.bar(x - width / 2, train_ips, width, label="Train (img/s)", color="#2563EB")
    b2 = ax.bar(x + width / 2, infer_ips, width, label="Inference (img/s)", color="#10B981")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8)

    ax.set_title("Same-Machine Throughput: PyTorch vs Jittor (RTX 5060 8GB)", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("Throughput (images / second)", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.grid(True, axis="y", linestyle="--", alpha=0.45)
    ax.legend(frameon=True)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=str, required=True, help="Path to results.json")
    parser.add_argument("--bench", type=str, default=None, help="Optional path to benchmarks/results.csv")
    parser.add_argument("--ref-curve", type=str, default=None, help="Optional comma-separated reference stage Top-1 curve")
    parser.add_argument("--ref-label", type=str, default="Official PyTorch (logs/C100.log)", help="Label for reference curve")
    parser.add_argument("--out-dir", type=str, default="assets")
    args = parser.parse_args()

    res = json.loads(Path(args.results).read_text(encoding="utf-8"))
    ref_curve = [float(x.strip()) for x in args.ref_curve.split(",")] if args.ref_curve else None
    out_dir = Path(args.out_dir)
    plot_incremental_curve(res, out_dir / f"{res['exp_name']}_curve.png", ref_curve=ref_curve, ref_label=args.ref_label)
    plot_task_heatmap(res, out_dir / f"{res['exp_name']}_heatmap.png")
    print(f"[SAVED] {out_dir / (res['exp_name'] + '_curve.png')}")
    print(f"[SAVED] {out_dir / (res['exp_name'] + '_heatmap.png')}")

    if args.bench and Path(args.bench).exists():
        plot_benchmark(Path(args.bench), out_dir / "benchmark_pt_vs_jt.png")
        print(f"[SAVED] {out_dir / 'benchmark_pt_vs_jt.png'}")


if __name__ == "__main__":
    main()
