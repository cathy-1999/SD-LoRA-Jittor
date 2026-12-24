#!/usr/bin/env bash
# Activate WSL2 dual-framework (Jittor 1.3.11 + PyTorch 2.16 + CUDA 13.2 / sm_120) environment.
# Usage: source scripts/env_wsl.sh

export VENV_DIR="${VENV_DIR:-$HOME/envs/jittor-cl}"
export CU13_DIR="$VENV_DIR/lib/python3.11/site-packages/nvidia/cu13"
export CUDNN_DIR="$VENV_DIR/lib/python3.11/site-packages/nvidia/cudnn"

export python_config_path="$HOME/.local/share/uv/python/cpython-3.11.18-linux-x86_64-gnu/bin/python3.11-config"
export CUDA_HOME="$CU13_DIR"
export nvcc_path="$CU13_DIR/bin/nvcc"
export CUTT_PATH="$HOME/.cache/jittor/cutt/cutt-1.2"
export LD_LIBRARY_PATH="$CU13_DIR/lib:$CUDNN_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CPATH="$CU13_DIR/include:$CUDNN_DIR/include${CPATH:+:$CPATH}"
export LIBRARY_PATH="$CU13_DIR/lib:$CUDNN_DIR/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export PATH="$VENV_DIR/bin:$HOME/.local/bin:$CU13_DIR/bin:$PATH"
