# SD-LoRA — Jittor Reproduction (ICLR 2025 Oral)

基于 **Jittor** 完整复现 **SD-LoRA**（*Scalable Decoupled Low-Rank Adaptation for Class Incremental Learning*, ICLR 2025 Oral，官方 PyTorch 参考仓库：[WuYichen-97/SD-Lora-CL](https://github.com/WuYichen-97/SD-Lora-CL)）。

本仓库以**工程严谨性与可复现性**为核心，提供：
- 严格对齐官方实际执行路径的 Jittor ViT-B/16 与解耦 LoRA 实现（含 `timm` 预训练权重 1:1 转换器）；
- 四级 **PyTorch ↔ Jittor 自动化数值对齐测试套件**（12/12 PASSED，覆盖前向/梯度/单步 SGD 更新/双任务端到端与 `scaling_factor` 持久化无损重载）；
- 同机 **RTX 5060 (8GB, Blackwell `sm_120`, CUDA 13.2)** 性能与显存对比 Benchmark；
- **CIFAR-100 T=10（100 类，完整 20 epochs/task）** 实测复现结果（Average Top-1 **`91.43%`** vs 官方 `92.05%`）、增量准确率曲线与任务准确率矩阵热力图；
- 详实的 [PyTorch → Jittor & CUDA 13.2 踩坑笔记](docs/PORTING_NOTES.md)、[官方源码调研报告](docs/research/sd-lora-survey.md) 与一键 [Colab Notebook](notebooks/colab_full_repro.ipynb)。

---

## 1. 复现结果总览

### 1.1 Split CIFAR-100 T=10 (`10/10`, seed=1994)

> 数据来源：
> - 完整 20 epochs/task：[`outputs/sdlora_c100_t10_full/results.json`](outputs/sdlora_c100_t10_full/results.json)（Google Colab，开启 `--use-tensorcore` 与 `scaling_*.npz` 无损断点续训；Task 0–3 `bs=128`，Task 4–9 `bs=64`）；
> - 本地 5 epochs/task 快速验证：[`outputs/sdlora_c100_t10_e5/results.json`](outputs/sdlora_c100_t10_e5/results.json)（RTX 5060 8GB）；
> - 官方基线：`reference/SD-Lora-CL/logs/C100.log`（详见 [docs/research/sd-lora-survey.md](docs/research/sd-lora-survey.md)）。

| 版本 | 设定 | Last Top-1 (%) | Average Top-1 (%) | Forgetting (%) |
| :--- | :--- | :---: | :---: | :---: |
| 官方 PyTorch 日志 | 20 epochs/task, bs=128 | 87.26 | 92.051 | 6.41 |
| **本仓库 Jittor（完整 20 ep）** | **20 epochs/task**, T0–3 bs=128 → T4–9 bs=64 *(无损 `scaling` 续训)* | **85.75** | **91.426** | **10.13** |
| 本仓库 Jittor（本地 5 ep） | 5 epochs/task, RTX 5060 8GB, bs=32→16 *(旧版未存 `scaling`)* | 84.07 | 89.113 | 10.11 |

- **阶段曲线高度贴合官方**：Task 0–5 连续 6 个阶段与官方 PyTorch 几乎重合（Task 0 `97.40%` vs `97.30%`，Task 4 `92.50%` vs `92.50%`，Task 5 `91.60%` vs `91.45%`），全 10 阶段 Average Top-1 达 **`91.426%`**（与官方 `92.051%` 仅差 `0.625%`）。
- **后段差异原因透明可解释**：Task 4–9 为适配 22GB 显存将 `batch_size` 从 `128` 降至 `64`（保持 `lr=0.008` 不变，每 epoch 的 SGD 步数翻倍），新任务单任务精度普遍高于官方 1.2%–5.0%（如 Task 5 `96.5%` vs `94.3%`，Task 8 `91.7%` vs `86.7%`，Task 9 `95.4%` vs `93.5%`），同时旧任务遗忘略升（`10.13%` vs `6.41%`）。

![CIFAR-100 T=10 Incremental Curve](assets/sdlora_c100_t10_curve.png)

![CIFAR-100 T=10 Accuracy Matrix Heatmap](assets/sdlora_c100_t10_heatmap.png)

---

### 1.2 同机 PyTorch vs Jittor 性能对比（RTX 5060 Laptop 8GB, `sm_120`）

> 数据来源：[`benchmarks/results.csv`](benchmarks/results.csv)（隔离进程，`batch_size=16`, `warmup=5`, `iters=15`, 每次推理均强制 `y.sync()` / `torch.cuda.synchronize()` 消除惰性求值偏差）。

| 框架 | 模式 | Batch Size | Train (ms/step) | Train (img/s) | Infer (ms/step) | Infer (img/s) | Peak Mem (MiB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| PyTorch 2.16.0+cu132 | FP32 (default) | 16 | 274.49 | 58.29 | 116.94 | 136.83 | 2186.6 |
| Jittor 1.3.11.0 | FP32 (default) | 16 | 317.08 | 50.46 | 141.36 | 113.19 | 2572.0 |
| **Jittor 1.3.11.0** | **TensorCore** | 16 | **210.79** | **75.91** (`1.30×`) | **83.25** | **192.19** (`1.40×`) | 2572.0 |

> 注：PyTorch `peak_mem_mb` 为 `torch.cuda.max_memory_allocated()`，Jittor 侧为进程级 `nvidia-smi` 快照。

![PyTorch vs Jittor Throughput Comparison](assets/benchmark_pt_vs_jt.png)

---

## 2. 数值对齐与测试结果（12/12 PASSED）

全部对齐测试以官方 `WuYichen-97/SD-Lora-CL` 源码与 `timm` 为独立基准（关闭 TF32）：

| 测试文件 | 验证内容 | 阈值 / 实测 | 状态 |
| :--- | :--- | :--- | :---: |
| [`tests/test_seam1_lora_qkv.py`](tests/test_seam1_lora_qkv.py) | 单层 `SDLoRAQKV`（`task_id=0,1,2`）前向与 4 个 LoRA 矩阵梯度；共享 `scaling_factor` 梯度 | 矩阵 `< 1e-5`；标量 `rtol=5e-5, atol=1e-5`（实测 rel `1.48e-5`） | **3/3 PASSED** |
| [`tests/test_seam2_vit_backbone.py`](tests/test_seam2_vit_backbone.py) | 12 层预训练 `vit_base_patch16_224.augreg2_in21k_ft_in1k` CLS 特征 `[2, 768]` | `max_abs_diff < 1e-4` | **1/1 PASSED** |
| [`tests/test_seam3_step_parity.py`](tests/test_seam3_step_parity.py) | `task_id=0` 全类 CE / `task_id=1` 新类切片 CE + `SGD(momentum=0.9)` 单步更新 + `update_fc` | `loss / weight / bias diff < 1e-5` | **3/3 PASSED** |
| [`tests/test_seam4_e2e_smoke.py`](tests/test_seam4_e2e_smoke.py) | 2-task 全生命周期、`scaling_{t}.npz` 持久化无损重载（logits `< 1e-6`）与指标排序修复 | 零报错，冻结旧 LoRA 零改动 | **3/3 PASSED** |
| [`tests/test_dataset_pipeline.py`](tests/test_dataset_pipeline.py) | 预处理像素保持 `[0, 1]`（无 ImageNet Normalize）与 `seed` 类别排列对齐 | 完全一致 | **2/2 PASSED** |

---

## 3. 目录结构

```text
.
├── AGENTS.md                   # 仓库开发与验收规范
├── docs/
│   ├── SPEC.md                 # 模型、训练协议与 4 个垂直对齐 Seam 契约
│   ├── PORTING_NOTES.md        # CUDA 13.2/cuDNN 9/sm_120 与 PyTorch→Jittor 踩坑记录
│   └── research/
│       └── sd-lora-survey.md   # 官方 WuYichen-97/SD-Lora-CL 逐行源码调研
├── models/
│   ├── vit.py                  # timm 兼容 Jittor ViT-B/16
│   ├── sdlora_modules.py       # SDLoRAQKV（显式拆分 + jt.concat）
│   └── sdlora_model.py         # SDLoRAViT + 递增 SimpleLinear 分类头
├── tools/convert_weights.py    # PyTorch timm → Jittor 权重转换器
├── datasets/cl_dataset.py      # CIFAR-100 / ImageNet-R / ImageNet-A 持续学习数据管线
├── engine/metrics.py           # Top-1 / Average Acc / Forgetting（已修复字典序 bug）
├── configs/                    # 实验配置 JSON（真实生效超参）
├── tests/                      # 四级数值对齐与数据管线 pytest
├── benchmarks/
│   ├── bench_pt_vs_jt.py       # 同机 PyTorch vs Jittor 隔离基准脚本
│   └── results.csv             # 实测性能原始数据
├── scripts/
│   ├── env_wsl.sh              # WSL2 双框架环境变量脚本
│   ├── patch_jittor_cu13.py    # CUDA 13.x + cuDNN 9 + Python 3.13 幂等兼容补丁
│   ├── run_full_repro.sh       # 全数据集一键复现脚本
│   └── plot_results.py         # 增量曲线 / 热力图 / 性能对比图绘制脚本
├── notebooks/
│   └── colab_full_repro.ipynb  # Google Colab 一键复现 Notebook
├── assets/                     # 已生成的实验图表 PNG
├── train.py                    # 支持 --resume 断点续训与 --use-tensorcore 的训练入口
└── eval.py                     # 已保存 checkpoint 独立评测入口
```

---

## 4. 快速复现（WSL2 Ubuntu）

### 4.1 激活环境
环境基于 `uv` 管理（Python 3.11.18，位于 `~/envs/jittor-cl`），CUDA 13.2 / `sm_120` 兼容细节见 [docs/PORTING_NOTES.md](docs/PORTING_NOTES.md)。

```bash
source scripts/env_wsl.sh
```

### 4.2 运行全部数值对齐与单测
```bash
pytest tests/ -v
```

### 4.3 训练与断点续训
```bash
# CIFAR-100 T=10（5 epochs/task 快速验证，支持 --resume 断点续训）
python -u train.py \
  --config configs/sdlora_c100.json \
  --batch-size 32 \
  --epochs 5 \
  --use-tensorcore \
  --resume \
  --output-dir outputs/sdlora_c100_t10_e5

# 在 16GB/24GB GPU 或 Colab 上跑官方 20 epochs/task 完整配置（推荐 bs=64 避免后段任务爆 22GB 显存）
python -u train.py \
  --config configs/sdlora_c100.json \
  --batch-size 64 \
  --use-tensorcore \
  --resume \
  --output-dir outputs/sdlora_c100_t10_full
```

> ImageNet-R（`configs/sdlora_inr_t{5,10,20}.json`）与 ImageNet-A（`configs/sdlora_ina.json`）只需将数据集放到 `~/datasets/imagenet-{r,a}/{train,test}/` 或设置 `DATA_ROOT` 环境变量即可直接运行（或直接执行 `bash scripts/run_full_repro.sh`）。

### 4.4 同机性能 Benchmark 与重新绘图
```bash
python -u benchmarks/bench_pt_vs_jt.py --batch-size 16 --iters 15 --warmup 5 --out benchmarks/results.csv
python scripts/plot_results.py \
  --results outputs/sdlora_c100_t10_full/results.json \
  --ref-curve "97.3,96.35,95.67,93.85,92.5,91.45,89.97,88.7,87.46,87.26" \
  --bench benchmarks/results.csv \
  --out-dir assets
```

---

## 5. 关键工程与算法发现

1. **官方配置与实际代码不一致**：`models/sdlora.py` 硬编码 `SGD(momentum=0.9, weight_decay=0)` + `MultiStepLR`，忽略了 JSON 中的 `adam`/`cosine`/`weight_decay`；预处理不做 ImageNet mean/std Normalize；`ortho_loss` 未加入总 loss。
2. **共享标量 `scaling_factor` 断点重载影响**：官方代码未调用 `save_wrap_param()`；我们在 CIFAR-100 断点续训中实测发现，重载时将标量重置为 `0.8` 会带来约 **1.5%–2.6%** 的准确率落差（详见 [docs/PORTING_NOTES.md](docs/PORTING_NOTES.md)）。
3. **官方日志问题**：`logs/InR-T10.log` 与 `logs/InR-T20.log` 文件名与内容对调；`trainer.py:114` 的字符串 `sorted(cnn_keys)` 在 ≥100 类时会打乱准确率矩阵行顺序，本仓库 [engine/metrics.py](engine/metrics.py) 已修复。

---

## 6. 致谢与引用

- 官方论文：*SD-LoRA: Scalable Decoupled Low-Rank Adaptation for Class Incremental Learning*（ICLR 2025 Oral）
- 官方参考仓库：[WuYichen-97/SD-Lora-CL](https://github.com/WuYichen-97/SD-Lora-CL)
- 深度学习框架：[Jittor](https://github.com/Jittor/jittor)
