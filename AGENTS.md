# AGENTS.md — SD-LoRA Jittor 复现仓库规范

## 项目目标
用 **Jittor** 复现 **SD-LoRA**（ICLR 2025 Oral，`WuYichen-97/SD-Lora-CL`），交付可一键复现、带 PyTorch ↔ Jittor 自动化数值对齐与同机性能对比的高质量开源仓库。

## 关键事实与路径约定
- **代码仓库**：Windows `D:\jittor复现`（WSL2 `/mnt/d/jittor复现`）
- **官方只读参考仓库**：`reference/SD-Lora-CL/`（已加入 `.gitignore`）
- **调研报告（单一事实源）**：[docs/research/sd-lora-survey.md](docs/research/sd-lora-survey.md)
- **接口与对齐契约**：[docs/SPEC.md](docs/SPEC.md)
- **WSL2 运行环境**：`~/envs/jittor-cl`（Python 3.11.18，由 `uv` 管理；`D:\` 剩余空间有限，虚拟环境、缓存、数据集统一放在 WSL2 `~/`）
- **运行 Jittor 必备环境变量**：
  ```bash
  export python_config_path="$HOME/.local/share/uv/python/cpython-3.11.18-linux-x86_64-gnu/bin/python3.11-config"
  ```
- **硬件边界**：本机 `RTX 5060 Laptop (8GB, sm_120, Blackwell)`，内存 `7.6 GiB`。所有 GPU 对齐测试、训练与 Benchmark **串行调度**，一次只跑一个 GPU 进程。

## 开发与验收约定
1. **以官方实际执行路径为准**：SD-LoRA 官方代码中存在与 JSON 不一致的硬编码行为（例如实际使用 `SGD(momentum=0.9, weight_decay=0)` + `MultiStepLR`、预处理不做 ImageNet mean/std Normalize、`ortho_loss` 未加入总 loss）。修改或对齐前先对照 `docs/research/sd-lora-survey.md`。
2. **Jittor 惯用法**：
   - 模型前向方法使用 `execute()`，张量类型使用 `jt.Var`。
   - 冻结参数使用 `stop_grad()` 且不传入 optimizer。
   - 避免在 `execute()` 内动态创建 `nn.Linear`/`Var`；`qkv` 增量叠加优先用显式拆分 + `jt.concat` 而非原地切片累加。
   - 计时前调用 `jt.sync_all()`（PyTorch 侧调用 `torch.cuda.synchronize()`）。
3. **垂直切片与测试先行**：按 `docs/SPEC.md` 中的 Seam 顺序推进，先写失败测试（红），再写最小实现（绿）；测试以官方 PyTorch 实现为独立基准，不放宽阈值凑通过。
4. **数据真实性**：所有报告表数字、图和 README 指标必须直接从 `outputs/` 或 `benchmarks/` 的真实日志文件读取，并注明来源路径。
5. **排错纪律**：遇到数值偏差或精度掉点，先构造秒级、确定性、可稳定复现红灯的最小脚本，再按假设单变量排查，修复后补回归测试。
6. **目录边界**：
   - `models/`、`tools/`：Jittor ViT、SD-LoRA 模块、权重转换
   - `datasets/`、`engine/`、`configs/`、`train.py`、`eval.py`：数据切分、训练/评测引擎
   - `tests/`、`benchmarks/`：PyTorch ↔ Jittor 对齐单测与性能基准
   - `scripts/`、`assets/`、`docs/`、`README.md`：绘图脚本、图表与文档
