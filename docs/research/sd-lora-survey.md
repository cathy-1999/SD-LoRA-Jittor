# SD-LoRA 官方 PyTorch 仓库（`reference/SD-Lora-CL`）调研报告

> 调研范围仅限 SD-LoRA 核心文件（已跳过无关 baseline）。以下每项结论均附精确 `file:line` 引用。

---

## 1. 核心模块清单与前向/反向数据流

### 1.1 文件与类职责
| 文件 | 核心类 / 函数 | 作用 |
|---|---|---|
| `main.py:5-25` | `main()`, `setup_parser()` | 解析 `--config` JSON 并更新 `args`，调用 `trainer.train(args)` |
| `trainer.py:12-151` | `train()`, `_train()` | 逐 seed、逐 task 循环：`incremental_train → eval_task → after_task`，计算 Average Accuracy 与 Forgetting |
| `utils/factory.py:1-36` | `get_model()` | `model_name=="sdlora"` 时导入 `models.sdlora.Learner`（`utils/factory.py:21-22`） |
| `models/base.py:13-175` | `BaseLearner` | 评测主循环 `eval_task()`、`_eval_cnn()`、`_evaluate()`、`_compute_accuracy()` |
| `models/sdlora.py:21-268` | `Learner` | SD-LoRA 增量训练、每任务重建带新 LoRA 的 backbone、保存 `lora_w_a/w_b` 与 `fc` |
| `utils/inc_net.py:10-20, 239-330` | `get_backbone()`, `BaseNet`, `IncrementalNet` | 创建 `vit_base_patch16_224` 并封装 `LoRA_ViT_timm`；维护递增的 `SimpleLinear` 分类头 |
| `backbone/lora.py:132-455` | `_LoRA_qkv_timm_train`, `_LoRA_qkv_timm_eval`, `ParameterWrapper`, `LoRA_ViT_timm` | SD-LoRA 核心实现：在 12 层 ViT 的 `blk.attn.qkv` 注入解耦 LoRA 与可学习标量 `scaling_factor` |
| `backbone/linears.py:10-32` | `SimpleLinear` | 线性分类头，返回 `{'logits': F.linear(input, self.weight, self.bias)}` |
| `backbone/base_vit.py:1-495` | `ViT` | 从 `PyTorch-Pretrained-ViT` 拷贝的备用 ViT（**SD-LoRA 实际路径未使用**，实际用的是 `timm`） |

### 1.2 ViT-B/16 结构与 SD-LoRA 注入位置
- **实际 backbone**：`timm.create_model("vit_base_patch16_224", pretrained=True, num_classes=0)`（`utils/inc_net.py:14`, `models/sdlora.py:70`），`out_dim = 768`（`utils/inc_net.py:17`, `models/sdlora.py:89`）。
- **冻结策略**：`base_vit` 和 `vit_model` 的所有原始参数全部 `requires_grad = False`（`backbone/lora.py:308-314`）。
- **注入位置**：`lora_layer=None` 时默认注入**全部 12 个 Transformer Block**（`backbone/lora.py:292-295, 325-327`），仅替换 `blk.attn.qkv`（`Linear(768, 2304)`），将原 `qkv` 包装为 `_LoRA_qkv_timm_train`（训练/常规推理）或 `_LoRA_qkv_timm_eval`（仅在 `eval=True` 时）。
- **仅微调 Q 和 V**（K 不动）：
  - `w_a_linear_q`: `Linear(768, r, bias=False)`，`w_b_linear_q`: `Linear(r, 768, bias=False)`（`backbone/lora.py:330-331`）
  - `w_a_linear_v`: `Linear(768, r, bias=False)`，`w_b_linear_v`: `Linear(r, 768, bias=False)`（`backbone/lora.py:332-333`）
  - **初始化**（`backbone/lora.py:364-370`）：`w_A` 用 `kaiming_uniform_(w_A.weight, a=math.sqrt(5))`，`w_B` 用 `zeros_(w_B.weight)`。
  - **输出回填**（`backbone/lora.py:194-196`）：
    ```python
    qkv = self.qkv(x)                    # [B, N, 2304]
    qkv[:, :, :self.dim] += new_q        # 前 768 维 -> Q
    qkv[:, :, -self.dim:] += new_v       # 后 768 维 -> V
    ```
  - **分类头**：`lora_vit.head = nn.Identity()`（`backbone/lora.py:348`），外部使用 `IncrementalNet.fc = SimpleLinear(768, total_classes)`（`utils/inc_net.py:276-285, 297-299`）。`SimpleLinear` 初始化为 `kaiming_uniform_(nonlinearity='linear')`、`bias=0`（`backbone/linears.py:26-28`）。

### 1.3 解耦方向矩阵与幅值标量公式（精确实现）
设当前任务为 `task_id`（0-indexed），层索引为 `t_layer_i`：
- **可学习标量参数**（`backbone/lora.py:320-322`）：
  - 当前任务幅值标量：`scaling_factor = nn.Parameter(torch.Tensor([0.8]))`，包装为 `self.wrapped_param = nn.ModuleList([ParameterWrapper(scaling_factor)])`
  - 历史任务幅值标量：`self.wrapped_param_prev = nn.ModuleList([ParameterWrapper(nn.Parameter(torch.Tensor([0.8]))) for _ in range(20)])`（**硬编码最多 20 个历史任务**）
  - `ParameterWrapper.forward(x)` 返回 `x * self.param`（`backbone/lora.py:265`）。
  - ⚠️ **重要实现细节**：`wrapped_param` 和 `wrapped_param_prev` 在**所有 12 层、Q 和 V 之间共享同一个标量**（每个任务 1 个标量），而非每层/每个矩阵独立！而且每个新任务调用 `LoRA_ViT_timm.__init__` 时**不会从磁盘加载旧的 `scaling_factor`**，全部重新初始化为 `0.8` 并在新任务中继续参与训练。
- **前向精确公式**（`_LoRA_qkv_timm_train.forward`, `backbone/lora.py:160-197`）：
  - **历史任务 `i ∈ {0, ..., task_id - 1}`**（冻结 `A_i, B_i`，仅 `α_i^{prev}` 可训，**做 Frobenius 范数归一化，无 eps**）：
    $$\Delta q_{\text{prev}} = \sum_{i=0}^{t-1} \alpha_i^{\text{prev}} \cdot \frac{B_{q,i}(A_{q,i}(x))}{\|B_{q,i}\|_F \cdot \|A_{q,i}\|_F}, \quad \Delta v_{\text{prev}} = \sum_{i=0}^{t-1} \alpha_i^{\text{prev}} \cdot \frac{B_{v,i}(A_{v,i}(x))}{\|B_{v,i}\|_F \cdot \|A_{v,i}\|_F}$$
  - **当前任务 `t`**（`A_t, B_t, α_t` 均可训，**不做范数归一化**）：
    $$\Delta q_{\text{cur}} = \alpha_t \cdot B_{q,t}(A_{q,t}(x)), \quad \Delta v_{\text{cur}} = \alpha_t \cdot B_{v,t}(A_{v,t}(x))$$
  - 总增量：`new_q = Δq_prev + Δq_cur`，`new_v = Δv_prev + Δv_cur`。
- **正交损失 `compute_ortho_loss()`**（`backbone/lora.py:429-442`）：
  - 计算的是历史任务的 `w_As` 自身 Gram 矩阵平方和：$\sum_{i=0}^{t-1}\sum_{j} \|A_{i,j} A_{i,j}^\top\|_F^2$。
  - ⚠️ **在 `models/sdlora.py:224-233` 中虽然计算了 `ortho_loss`，但实际未加进总 loss**（`loss = loss_clf`，第 232 行被注释）。

### 1.4 增量任务切换 / 合并 / 推理流程
1. **Task `t` 开始**（`models/sdlora.py:30-35`）：`self._network.update_fc(self._total_classes)` 扩展 `SimpleLinear`，旧权重/偏置拷贝到 `[:nb_output]`（`utils/inc_net.py:276-285`），**旧类 fc 权重未冻结**。
2. **Task `t > 0` 重建 backbone**（`models/sdlora.py:107-113`）：重新调用 `timm.create_model("vit_base_patch16_224", pretrained=True, num_classes=0)` 并构建新 `LoRA_ViT_timm`，从 `self.args['filepath']` 加载 `lora_w_a_{0..t-1}.pt`、`lora_w_b_{0..t-1}.pt`（`backbone/lora.py:316-320`）。
3. **训练 Loss**：
   - **Task 0**（`models/sdlora.py:180-182`）：`F.cross_entropy(logits, targets)`（所有初始类）。
   - **Task `t > 0`**（`models/sdlora.py:227-233`）：仅对新类切片计算 CE：`fake_targets = targets - self._known_classes; loss_clf = F.cross_entropy(logits[:, self._known_classes:], fake_targets)`。
4. **保存**：每任务结束后保存 `lora_w_a_{task}.pt`、`lora_w_b_{task}.pt`（`backbone/lora.py:388-393`）和 `CLs_weight{task}.pt`、`CLs_bias{task}.pt`（`utils/inc_net.py:249-252`）。注：`save_wrap_param()`（`backbone/lora.py:373-386`）在 `sdlora.py` 中未被调用。
5. **推理（`eval_task`）**：`BaseLearner._eval_cnn()`（`models/base.py:166`）直接调用 `self._network.forward(inputs)['logits']`（`eval=False`），因此实际推理走的仍是 `_LoRA_qkv_timm_train` 分支，**未走 `_LoRA_qkv_timm_eval`**（顺带一提，`_LoRA_qkv_timm_eval.forward` 在 `backbone/lora.py:250-251` 存在用 `=` 覆盖而非 `+=` 的 bug，且加载的 `scaling_param` 未被使用）。

---

## 2. 训练与优化超参数全表

> ⚠️ **关键发现**：`models/sdlora.py:94-121` 的 `_train()` **硬编码使用 `optim.SGD(..., momentum=0.9)` 与 `optim.lr_scheduler.MultiStepLR(...)`**，完全没有调用下方的 `get_optimizer()`（`133-156`）和 `get_scheduler()`（`158-165`），且 `weight_decay` 被注释掉（`models/sdlora.py:99`）。下表同时列出 JSON 配置值与代码实际生效值。

| 参数 | `sdlora_c100.json` | `sdlora_inr.json` | `sdlora_ina.json` | `sdlora_dom.json` | 代码实际生效行为 |
|---|---|---|---|---|---|
| `dataset` | `cifar224` | `imagenetr` | `imageneta` | `domainnet` ⚠️ | `domainnet` 在 `utils/data_manager.py:207-232` 中**未实现** |
| `backbone_type` | `vit_base_patch16_224` | `vit_base_patch16_224` | `vit_base_patch16_224` | `vit_base_patch16_224` | 硬编码 `vit_base_patch16_224`（`models/sdlora.py:70`） |
| `pretrained` 权重 | （隐式 `True`） | （隐式 `True`） | （隐式 `True`） | （隐式 `True`） | `timm/vit_base_patch16_224.augreg2_in21k_ft_in1k`（见各 log） |
| `rank` `r` | 未指定 | 未指定 | 未指定 | 未指定 | 硬编码 `rank = 10`（`models/sdlora.py:86`, `utils/inc_net.py:15`） |
| `optimizer` (JSON) | 未指定 | `adam` | `adam` | `adam` | **实际硬编码 `SGD(momentum=0.9)`**（`models/sdlora.py:95, 114`） |
| `scheduler` (JSON) | `cosine` | `constant` | `constant` | `steplr` | **实际硬编码 `MultiStepLR`**（`models/sdlora.py:101, 119`） |
| `init_lr` / `lrate` | `8e-3` / `8e-3` | `1e-2` / `1e-2` | `1e-2` / `5e-3` | `0.02` / `0.02` | 传入 `SGD(lr=...)` |
| `init_milestones` / `milestones` | `[60,120,170]` / `[40,70]` | `[10000]` / `[10000]` | `[10,15]` / `[10,15]` | `[4,6,8,10000]` / 同左 | 每 epoch 调 1 次 `scheduler.step()`（`models/sdlora.py:194, 246`） |
| `init_lr_decay` / `lrate_decay` | `0.1` / `0` | `0` / `0` | `0.05` / `0.05` | `0.005` / `0.005` | 传入 `MultiStepLR(gamma=...)` |
| `init_weight_decay` / `weight_decay` | `0.0005` / `2e-4` | `0.0005` / `2e-4` | `0.0005` / `5e-4` | `0.0` / `0.0` | **代码已注释，实际为 0**（`models/sdlora.py:99, 114-118`） |
| `min_lr` / `tuned_epoch` | `5e-3` / `20` | 未指定 | 未指定 | 未指定 | 仅在未被调用的 `get_scheduler()` 中使用 |
| `init_epoch` / `epochs` | `20` / `20` | `20` / `20` | `20` / `20` | `10` / `10` | 生效 |
| `batch_size` | `128` | `128` | `128` | `128` | 生效（`num_workers=8`, `models/sdlora.py:20`） |
| `seed` | `[1993]` | `[1995]` | `[1993]` | `[1993]` | `np.random.seed(seed)` 与 `torch.manual_seed(seed)` |
| `device` | `["0"]` | `["0"]` | `["0"]` | `["0", "1"]` | 生效 |
| `init_cls` / `increment` | `10` / `10` | `20` / `20` | `20` / `20` | `69` / `69` | 10 / 10 / 10 / 5 tasks |
| `memory_size` / `memory_per_class` | `0` / `0` | `0` / `0` | `0` / `0` | `0` / `0` | 无回放（Exemplar-free） |

---

## 3. 数据集划分与评测协议

### 3.1 Class Order 与划分方式
- `utils/data_manager.py:153-163`：若 `shuffle=true`，执行 `np.random.seed(seed); order = np.random.permutation(nb_classes).tolist()`，然后通过 `_map_new_class_index()` 重映射训练与测试标签。
- 增量划分（`utils/data_manager.py:15-20`）：`_increments = [init_cls, increment, ...]`。
  - **CIFAR-100**（`cifar224`, `utils/data.py:124-150`）：100 类，`init_cls=10, increment=10` → 10 tasks；`torchvision.datasets.cifar.CIFAR100("./data")`。
  - **ImageNet-R**（`imagenetr`, `utils/data.py:207-235`）：200 类，`ImageFolder("./data/imagenet-r/{train,test}/")`；支持 T=5 (`40/40`), T=10 (`20/20`), T=20 (`10/10`)。
  - **ImageNet-A**（`imageneta`, `utils/data.py:238-256`）：200 类，`init_cls=20, increment=20` → 10 tasks；`ImageFolder("./data/imagenet-a/{train,test}/")`。
  - **DomainNet**（`domainnet`）：**`utils/data_manager.py:207-232` 与 `utils/data.py` 均未实现**（JSON 中配置为 `init_cls=69, increment=69`，即 345 类 / 5 tasks）。

### 3.2 数据预处理 Transforms（`utils/data.py:98-122`）
SD-LoRA 在 `cifar224`、`imagenetr`、`imageneta` 上统一调用 `build_transform()`（`common_trsf = []`，**不做 ImageNet mean/std Normalize，像素保持 `[0, 1]`**！）：
- **Train**（`utils/data.py:101-109`）：
  - `RandomResizedCrop(224, scale=(0.05, 1.0), ratio=(3./4., 4./3.))`
  - `RandomHorizontalFlip(p=0.5)`
  - `ToTensor()`
- **Test**（`utils/data.py:111-120`）：
  - `Resize(int((256 / 224) * 224) = 256, interpolation=3)`（BICUBIC）
  - `CenterCrop(224)`
  - `ToTensor()`

### 3.3 评测指标精确定义
- **Last Accuracy**：最后一个任务结束时的 `cnn_accy["top1"]`，即所有已见类上 Top-1 准确率百分比，保留 2 位小数（`utils/toolkit.py:30-32`）。
- **Average Accuracy**：`sum(cnn_curve["top1"]) / len(cnn_curve["top1"])`（`trainer.py:124`），即各阶段累计测试集 Top-1 准确率的算术平均。
- **Forgetting**（`trainer.py:127-134`）：
  - 将每阶段的分组准确率 `grouped[key]`（`key` 含 `'-'`）按 `sorted(cnn_keys)` 排序后写入矩阵行，再转置为 `np_acctable[i, j]`（第 `i` 个任务在阶段 `j` 的准确率）。
  - 公式：`np.mean((np.max(np_acctable, axis=1) - np_acctable[:, last_task])[:last_task])`。
  - ⚠️ **注意字典序 Bug**：`trainer.py:114` 使用字符串 `sorted(cnn_keys)`，当类别数 ≥ 100 时 `"100-109"` 会排在 `"20-29"` 之前，导致 `Accuracy Matrix` 行顺序错位（`InR-T10.log` 与 `InR-T20.log` 的矩阵中可直接观察到）。

---

## 4. 官方日志复现基线结果表

> 注：所有官方日志中的 `config`/`model_name` 显示为 `finetune`（与 `sdlora.py` 同架构，均有 `All params: 171965973` / `Trainable params: 368661` / `self.wrapped_param`）；此外 **`InR-T10.log` 与 `InR-T20.log` 文件名与内容对调**（已按日志首行与任务数核实）。

| 日志文件 | 实际设定 | Seed | Final (Last) Top-1 (%) | Average Top-1 (%) | Final Top-5 (%) | Forgetting (%) |
|---|---|---|---|---|---|---|
| `logs/C100.log` | CIFAR-100, T=10 (`10/10`) | 1994 | **87.26** | **92.051** | 98.60 | 6.41 |
| `logs/InA.log` | ImageNet-A, T=10 (`20/20`) | 1993 | **58.66** | **68.771** | 82.16 | 12.09 |
| `logs/InR-T5.log` | ImageNet-R, T=5 (`40/40`) | 1995 | **79.32** | **82.996** | 92.12 | 5.33 |
| `logs/InR-T20.log` ⚠️ | ImageNet-R, **T=10** (`20/20`, 首行 `Task length =10`) | 1995 | **78.17** | **82.587** | 91.78 | 6.11 |
| `logs/InR-T10.log` ⚠️ | ImageNet-R, **T=20** (`10/10`, 首行 `Task length = 20`) | 1995 | **75.13** | **79.801** | 89.70 | 9.04 |

---

## 5. PyTorch → Jittor 迁移高风险差异清单

1. **`timm` 模型与预训练权重加载**：
   - 官方实际加载 `timm/vit_base_patch16_224.augreg2_in21k_ft_in1k`（`safetensors`）。Jittor 无官方 `timm`，需手动实现标准 ViT-B/16（`patch_embed`, `cls_token`, `pos_embed`, 12×Block with `LayerNorm(eps=1e-6)`, `qkv` 合并投影, `GELU` MLP, `norm`）并编写 PyTorch→Jittor 权重映射脚本（注意 `Conv2d` / `Linear` 权重无需转置，`LayerNorm` 的 `weight/bias` 同名，忽略 `head.*`）。
2. **`qkv` 原地切片累加（in-place slice add）**：
   - `backbone/lora.py:194-196` 使用 `qkv[:, :, :self.dim] += new_q` 和 `qkv[:, :, -self.dim:] += new_v`。在 Jittor 中对中间张量做原地切片赋值可能导致计算图断梯度或数值问题，建议改为 `jt.concat([q + new_q, k, v + new_v], dim=-1)` 或显式拆分。
3. **动态重建 `nn.Linear` 与 `Parameter` 包装**：
   - `_LoRA_qkv_timm_train.forward`（`backbone/lora.py:155-179`）在每次 forward 都新建 4 个 `nn.Linear` 并用 `Parameter(A_q.weight)` 覆盖。在 Jittor 中**绝对不要**在 `execute()` 中动态实例化 `nn.Linear` 或 `Var` 参数，应直接保存只读权重矩阵，用 `x @ A_i.weight.transpose()` 计算。
4. **`torch.norm` 与范数归一化**：
   - `backbone/lora.py:185-190` 对 2D 权重矩阵做 `torch.norm(w)`（Frobenius 范数），无 eps。Jittor 中需用 `jt.norm(w)` 或 `jt.sqrt((w * w).sum())`，并留意 `task_id > 0` 时除零保护。
5. **`nn.ModuleList` / `ParameterWrapper` 与参数收集**：
   - `backbone/lora.py:321-322` 使用 `nn.ModuleList([ParameterWrapper(nn.Parameter(...))])`。Jittor 中需确认 `jt.nn.ModuleList` 与 `Var` 属性的 `parameters()` 递归注册及 `requires_grad`（Jittor 用 `param.stop_grad()` / `start_grad()` 而非 `requires_grad=False`）。
6. **`optimizer` 与 `scheduler`**：
   - 官方实际使用 `SGD(lr=..., momentum=0.9, weight_decay=0)` + `MultiStepLR`。Jittor 的 `jt.optim.SGD` 行为一致，但 `optimizer.param_groups` / `lr` 调整建议直接显式管理 `optimizer.lr`，并对被冻结的 `base_vit` 参数和历史 LoRA 权重使用 `stop_grad()`，**不要传入 optimizer**。
7. **`SimpleLinear` 递增分类头**：
   - `utils/inc_net.py:276-285` 通过 `fc.weight.data[:nb_output] = weight` 拷贝旧参数。Jittor 中需用 `.assign()` 或构造新 `jt.array` 后初始化 `jt.nn.Linear` 的 `weight/bias`，并重新构造 optimizer。
8. **`torch.topk` / `F.cross_entropy` / `transforms`**：
   - `F.cross_entropy(logits[:, known:], targets - known)` 对应 `jt.nn.cross_entropy_loss`。
   - `transforms.Resize(256, interpolation=3)`（PIL BICUBIC）在 Jittor `jittor.transform` 中需核对插值模式与 `ToTensor` 的 `[0, 1]` 归一化（**切勿误加 ImageNet mean/std Normalize**）。
9. **无用/Bug 代码清理**：
   - 官方 `backbone/lora.py` 的 `_LoRA_qkv_timm_eval`、`save_wrap_param` 以及 `models/sdlora.py` 的 `get_optimizer`、`get_scheduler`、`ortho_loss` 累加项在实际运行中均未生效。复现对齐时必须严格以**实际执行路径**为准。

---

## 6. 最小垂直切片（Tracer Bullet）建议

建议按以下 4 个 seam（接缝）逐层做 PyTorch ↔ Jittor 数值对齐（均使用固定随机输入 `x ~ N(0,1)` 和导出的同一份 PyTorch 权重）：

1. **Seam 1：单层 `_LoRA_qkv_timm_train`（含 `task_id=0` 和 `task_id=1` 两种情况）**
   - 验证点：`qkv` 切片叠加 `α_t * B_t(A_t(x))` 与历史任务归一化分支 `α_prev * B_i(A_i(x)) / (||B_i||_F ||A_i||_F)` 的前向输出（`max_abs_diff < 1e-5`），以及对 `A_t, B_t, α_t, α_prev` 的反向梯度。
2. **Seam 2：完整 `ViT-B/16` backbone（`task_id=0`, 无 LoRA 时 `B=0`）**
   - 验证点：加载 `augreg2_in21k_ft_in1k` 权重，对比 PyTorch `timm` ViT 与 Jittor ViT 的 `[B, 768]` CLS token 特征输出（`max_abs_diff < 1e-4`）。
3. **Seam 3：单步训练闭环（`SimpleLinear` + `CrossEntropy` + `SGD(momentum=0.9)` 1 step）**
   - 验证点：在 `task_id=0` 与 `task_id=1`（只算新类切片 loss）下，对齐 `loss` 标量、所有可训参数（`A_t, B_t, α_t, α_prev, fc`）的梯度及更新 1 步后的权重。
4. **Seam 4：最小 2-task 端到端冒烟测试**
   - 用 CIFAR-100（或合成小数据集，2 个任务、每任务 2 个类、每任务 1 epoch、固定 seed/batch）跑通 `task 0 train → eval → save LoRA/fc → task 1 rebuild backbone + load task 0 LoRA + update_fc → train → eval`，确认精度曲线与遗忘率计算链路无误。
