# PyTorch → Jittor 移植与 RTX 5060 (Blackwell `sm_120`) 踩坑记录

本文档记录在复现 **SD-LoRA（ICLR 2025 Oral）** 过程中实际遇到的全部**官方源码差异**与 **Jittor 1.3.11.0 + CUDA 13.2 + cuDNN 9 + `sm_120`** 兼容问题及最小修复方案。

---

## 一、环境层：RTX 5060 (`sm_120`) + WSL2 + CUDA 13.2 无 `sudo` 适配

| 遇到的真实问题 | 根因 | 最小修复方案 |
| :--- | :--- | :--- |
| `jittor_utils.install_cuda` 不支持 `sm_120` | Jittor 内置脚本 Linux 最高仅提供 `cuda12.2_cudnn8_linux.tgz`，Ubuntu 24.04 默认 `apt` 也仅 `12.0` | 在同一 `uv` 虚拟环境中通过 PyPI 安装 `nvidia-cuda-nvcc==13.2.*`、`nvidia-cuda-crt==13.2.*`、`nvidia-nvvm==13.2.*`、`nvidia-curand==10.4.*`、`nvidia-npp==13.2.*`，与 PyTorch 2.16+cu132 共享同一套 CUDA 13.2 工具链 |
| `OSError: .../cu13/lib64/libcudart.so` | pip wheel 将动态库放在 `lib/` 且带主版本号后缀（如 `.so.13`），Jittor 查找 `lib64/libcudart.so` | 创建软链 `cu13/lib64 -> lib`，补齐无版本号 `.so` 软链，并将 `nvidia/cudnn/{include,lib}` 软链进 `cu13/{include,lib}` |
| `jittor/compiler.py`: `max_arch = 90` | Jittor 1.3.11.0 未识别 `nvcc >= 12.8` 对 `sm_120` 的原生支持 | 当 `nvcc_version >= [12, 8]` 时将 `max_arch` 设为 `120`，原生编译 `-arch=compute_120 -code=sm_120` |
| `helper_cuda.h` / `cuttGpuModel.cpp` / `cuttplan.cpp` 编译报错 | CUDA 13.0 移除了 `cudaDeviceProp.{computeMode, clockRate, memoryClockRate}` 字段 | 使用 `#if CUDART_VERSION < 13000` 守卫，CUDA 13+ 分支改用 `cudaDeviceGetAttribute(...)` |
| `cudnn_rnn_descriptor.{h,cc}` / `cudnn_rnn_op.cc` / `cudnn_rnn_backward_x_op.cc` 编译报错 | cuDNN 9 移除了 v6 RNN API（且将 `libcudnn_ops_infer.so` 等合并为 `libcudnn_ops.so` / `libcudnn_cnn.so`） | 添加 cuDNN 9 文件名兼容软链，并对 3 个 RNN 文件中的旧 v6 调用加 `#if CUDNN_MAJOR < 9` 守卫（ViT/SD-LoRA 不使用 RNN，全部 Conv/cuBLAS 正常走 cuDNN 9） |
| `CUB requires at least C++17` / `cub::Max` 不存在 | CUDA 13.2 CCCL 3.5 要求 C++17 且移除了 `cub::Max()` | 在 `compiler.py` 的 `convert_nvcc_flags` 中将 `-std=c++14` 替换为 `-std=c++17`；在 `jittor/other/code_softmax.py:59` 中将 `cub::Max()` 替换为 `cuda::maximum<>()` |
| `python3.11-config not found` | `uv` 托管 Python 的头文件在 `~/.local/share/uv/python/...` 下，软链到 venv 会导致 `--includes` 计算路径错误 | 直接通过 `export python_config_path=...` 指定真实路径（已固化到 [scripts/env_wsl.sh](../scripts/env_wsl.sh)） |
| Python `urllib` 下载 `dnnl` / `cutt` / `cutlass` TLS 重置或卡死 | WSL2 网络下 `urllib` 偶发握手重置 | 改用 `curl -fL --retry 3` 预下载到 `~/.cache/jittor/`，并通过 `CUTT_PATH` 跳过重复解压 |

---

## 二、框架 API 层：PyTorch → Jittor 编码差异

1. **前向方法与自动求导**：`nn.Module.execute()` 替代 `forward()`；冻结参数用 `.stop_grad()` 且不传入 optimizer。
2. **避免 `execute()` 内动态创建子模块**：官方 `_LoRA_qkv_timm_train.forward` 每次前向新建 4 个 `nn.Linear`；Jittor 版改为预存冻结权重矩阵，直接 `jt.matmul(x, A.transpose(1, 0))`。
3. **避免原地切片累加**：官方 `qkv[:, :, :dim] += new_q` 改为显式拆分 `q, k, v` 后 `jt.concat([q + new_q, k, v + new_v], dim=-1)`。
4. **常用 API 差异**：
   - Jittor 无 `jt.uniform(...)` → 使用 `jt.rand(shape) * (2 * bound) - bound`；
   - Jittor `Var` 无 `.T` 属性 → 使用 `.transpose(1, 0)`；
   - 计时前必须调用 `jt.sync_all(True)`（PyTorch 侧调用 `torch.cuda.synchronize()`）。
5. **数值对齐经验**：
   - PyTorch 默认可能开启 TF32，做 `< 1e-5` 对齐测试时显式关闭 `allow_tf32`；
   - 标量归约梯度（如共享 `scaling_factor`，对约 60.5 万个 FP32 元素求和）因归约顺序与 `--use_fast_math` 存在 `~1.5e-5` 相对误差，需同时检查 `atol` 与 `rtol`。

---

## 三、官方 `WuYichen-97/SD-Lora-CL` 源码与配置差异（详见调研报告）

- `models/sdlora.py` **硬编码 `SGD(momentum=0.9, weight_decay=0)` + `MultiStepLR`**，忽略了 JSON 中的 `adam`/`cosine`/`weight_decay`。
- `utils/data.py` 对 SD-LoRA 使用 `common_trsf=[]`，**不做 ImageNet mean/std Normalize**（像素保持 `[0, 1]`）。
- `ortho_loss` 虽被计算，但实际未加入总 loss；`_LoRA_qkv_timm_eval` 未被 `eval_task` 调用且存在覆写 bug。
- `logs/InR-T10.log` 与 `logs/InR-T20.log` 文件名与实际设定对调；`trainer.py:114` 使用字典序 `sorted(cnn_keys)` 导致 ≥100 类时准确率矩阵行顺序错位（本仓库 [engine/metrics.py](../engine/metrics.py) 已修复为按数值顺序排列）。
- **官方未调用 `save_wrap_param()` 的实测影响**：在 CIFAR-100 T=10（5 epochs/task）断点续训中，重载 Task 4–7 时若按官方逻辑不保存并重置共享 `scaling_factor = 0.8`，测得准确率较训练结束瞬间的已学标量低约 **1.5%–2.6%**（如 Task 4：`91.04%` → `89.58%`；Task 7：`86.40%` → `83.75%`）。后续若需严格断点续训无损复现，建议同时保存 `scaling_factor` 与 `scaling_factor_prev`。
