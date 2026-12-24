# SD-LoRA Jittor 复现接口与对齐契约（SPEC）

> 依据：[docs/research/sd-lora-survey.md](docs/research/sd-lora-survey.md)（对应官方仓库 `WuYichen-97/SD-Lora-CL` 实际执行路径）。

## 1. 目标与非目标
- **目标**：在 Jittor 上精确复现 SD-LoRA（`vit_base_patch16_224.augreg2_in21k_ft_in1k`，rank `r=10`，Q/V 解耦 LoRA）的核心算法、训练/评测协议，并在 `CIFAR-100`、`ImageNet-R`（T=5/10/20）、`ImageNet-A` 上对齐官方日志基线，产出 PyTorch vs Jittor 精度/速度/显存对比报告。
- **非目标（本阶段不做）**：
  - 官方仓库中未实现的 `domainnet` 数据集；
  - 官方仓库中未调用/存在 bug 的 `_LoRA_qkv_timm_eval`、`get_optimizer`、`get_scheduler`、`save_wrap_param` 以及注释掉的 `ortho_loss` 累加项；
  - 与 SD-LoRA 无关的 baseline（L2P / DualPrompt / DER / FOSTER 等）。

## 2. 精确模型规格
- **Backbone**：标准 `ViT-B/16`（`img_size=224, patch_size=16, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4.0, qkv_bias=True, LayerNorm eps=1e-6, GELU`），无分类头时输出 `[B, 768]` CLS token 特征。
- **LoRA 注入**：全部 12 层 `blk.attn.qkv`，仅微调 **Q**（`[:768]`）和 **V**（`[-768:]`），rank `r=10`，无 bias：
  - `A`: `Linear(768, r, bias=False)`，初始化 `kaiming_uniform(a=sqrt(5))`
  - `B`: `Linear(r, 768, bias=False)`，初始化 `zeros`
- **解耦标量**：
  - 当前任务标量 `scaling_factor`（初值 `0.8`）与历史任务标量 `scaling_factor_prev[i]`（初值 `0.8`）**在所有 12 层、Q 和 V 之间共享**（每个任务 1 个标量）。
  - 历史任务（`i < task_id`）冻结 `A_i, B_i`，做 Frobenius 范数归一化：
    $$\Delta_{\text{prev}} = \sum_{i=0}^{t-1} \alpha_i^{\text{prev}} \cdot \frac{B_i(A_i(x))}{\|B_i\|_F \cdot \|A_i\|_F}$$
  - 当前任务（`i = task_id`）`A_t, B_t, α_t` 均可训，不做归一化：
    $$\Delta_{\text{cur}} = \alpha_t \cdot B_t(A_t(x))$$
- **分类头**：递增 `SimpleLinear(768, total_classes)`，新任务扩展时保留 `[:known_classes]` 权重与偏置。

## 3. 训练与评测协议
- **优化器**：`SGD(lr=..., momentum=0.9, weight_decay=0.0)` + `MultiStepLR(milestones=..., gamma=...)`。
- **Loss**：
  - `task_id == 0`：`cross_entropy(logits, targets)`
  - `task_id > 0`：`cross_entropy(logits[:, known_classes:], targets - known_classes)`
- **Transforms**（**无 ImageNet mean/std Normalize**，保持 `[0, 1]`）：
  - Train：`RandomResizedCrop(224, scale=(0.05, 1.0), ratio=(3/4, 4/3))` → `RandomHorizontalFlip(0.5)` → `ToTensor()`
  - Test：`Resize(256, interpolation=BICUBIC)` → `CenterCrop(224)` → `ToTensor()`
- **评测指标**：`Last Top-1`、`Average Top-1`（各阶段累计 Top-1 算术平均）、`Forgetting`。注意修复官方 `sorted(cnn_keys)` 字典序 bug（按数值区间排序），并在报告中注明。

## 4. 四个垂直对齐接缝（Seams）与验收阈值

| Seam | 公开边界 | 验证内容 | 通过阈值 | 会漏掉什么 |
| :--- | :--- | :--- | :--- | :--- |
| **Seam 1** | 单层 `SDLoRAQKV`（`task_id=0` 与 `task_id=1`） | 同一权重/输入下，前向输出 `[B, N, 2304]` 与对 `A_t, B_t, α_t, α_prev` 的反向梯度 | `max_abs_diff < 1e-5` | 多层堆叠累积误差与 patch_embed 差异 |
| **Seam 2** | 完整 `ViT-B/16` Backbone（加载 `augreg2_in21k_ft_in1k` 权重） | 同一输入 `[B, 3, 224, 224]` 的 CLS token 特征 `[B, 768]` | `max_abs_diff < 1e-4` | LoRA 训练更新与分类头 |
| **Seam 3** | 单步训练闭环（`SimpleLinear` + CE + `SGD(momentum=0.9)`） | `task_id=0` 与 `task_id=1`（新类切片 loss）的 loss、梯度与 1 step 后权重 | `loss diff < 1e-5`, 参数 diff `< 1e-5` | 多 epoch/多 task 状态保存与重载 |
| **Seam 4** | 2-task 端到端冒烟（合成/子集数据，每任务 1 epoch） | `task 0 train→eval→save → task 1 rebuild→load→update_fc→train→eval` 与指标计算 | 全链路零报错、指标数值一致 | 大数据集最终收敛精度与速度对比 |

## 5. 官方日志基线参考（来自 `reference/SD-Lora-CL/logs/`）

| 数据集与设定 | Seed | Final Top-1 (%) | Average Top-1 (%) | Forgetting (%) | 日志来源 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| CIFAR-100, T=10 (`10/10`) | 1994 | 87.26 | 92.051 | 6.41 | `logs/C100.log` |
| ImageNet-A, T=10 (`20/20`) | 1993 | 58.66 | 68.771 | 12.09 | `logs/InA.log` |
| ImageNet-R, T=5 (`40/40`) | 1995 | 79.32 | 82.996 | 5.33 | `logs/InR-T5.log` |
| ImageNet-R, T=10 (`20/20`) | 1995 | 78.17 | 82.587 | 6.11 | `logs/InR-T20.log` *(文件名对调)* |
| ImageNet-R, T=20 (`10/10`) | 1995 | 75.13 | 79.801 | 9.04 | `logs/InR-T10.log` *(文件名对调)* |
