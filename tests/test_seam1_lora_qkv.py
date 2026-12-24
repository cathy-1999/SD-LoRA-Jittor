import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
REF_ROOT = REPO_ROOT / "reference" / "SD-Lora-CL"
if str(REF_ROOT) not in sys.path:
    sys.path.append(str(REF_ROOT))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backbone.lora import ParameterWrapper, _LoRA_qkv_timm_train  # noqa: E402

import jittor as jt  # noqa: E402

jt.flags.use_cuda = 1

# Match strict FP32 between PyTorch and Jittor for parity checks
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def _make_pt_layer_weights(dim: int, rank: int, seed: int):
    rng = np.random.default_rng(seed)
    return {
        "qkv_w": rng.standard_normal((dim * 3, dim)).astype(np.float32) * 0.05,
        "qkv_b": rng.standard_normal((dim * 3,)).astype(np.float32) * 0.01,
        "a_q": rng.standard_normal((rank, dim)).astype(np.float32) * 0.05,
        "b_q": rng.standard_normal((dim, rank)).astype(np.float32) * 0.05,
        "a_v": rng.standard_normal((rank, dim)).astype(np.float32) * 0.05,
        "b_v": rng.standard_normal((dim, rank)).astype(np.float32) * 0.05,
    }


def _build_pt_module(dim: int, rank: int, task_id: int, cur_w: dict, prev_ws: list, alpha_cur: float, alpha_prev: list):
    qkv = nn.Linear(dim, dim * 3, bias=True).cuda()
    with torch.no_grad():
        qkv.weight.copy_(torch.tensor(cur_w["qkv_w"], device="cuda"))
        qkv.bias.copy_(torch.tensor(cur_w["qkv_b"], device="cuda"))
    qkv.weight.requires_grad_(False)
    qkv.bias.requires_grad_(False)

    def _lin(arr):
        m = nn.Linear(arr.shape[1], arr.shape[0], bias=False).cuda()
        with torch.no_grad():
            m.weight.copy_(torch.tensor(arr, device="cuda"))
        return m

    lin_a_q = _lin(cur_w["a_q"])
    lin_b_q = _lin(cur_w["b_q"])
    lin_a_v = _lin(cur_w["a_v"])
    lin_b_v = _lin(cur_w["b_v"])

    saved_A, saved_B = {}, {}
    for i, pw in enumerate(prev_ws):
        saved_A[f"saved_A_{i}"] = [_lin(pw["a_q"]), _lin(pw["a_v"])]
        saved_B[f"saved_B_{i}"] = [_lin(pw["b_q"]), _lin(pw["b_v"])]

    sf = nn.ModuleList([ParameterWrapper(nn.Parameter(torch.tensor([alpha_cur], device="cuda")))])
    sf_prev = nn.ModuleList([ParameterWrapper(nn.Parameter(torch.tensor([a], device="cuda"))) for a in alpha_prev])

    mod = _LoRA_qkv_timm_train(
        qkv=qkv,
        linear_a_q=lin_a_q,
        linear_b_q=lin_b_q,
        linear_a_v=lin_a_v,
        linear_b_v=lin_b_v,
        task_id=task_id,
        saved_A=saved_A,
        saved_B=saved_B,
        t_layer_i=0,
        rank=rank,
        scaling_factor=sf,
        scaling_factor_prev=sf_prev,
    )
    return mod


def _max_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b)))


@pytest.mark.parametrize("task_id", [0, 1, 2])
def test_seam1_sd_lora_qkv_forward_and_backward_parity(task_id: int):
    from models.sdlora_modules import SDLoRAQKV

    dim, rank, B, N = 768, 10, 2, 197
    rng = np.random.default_rng(100 + task_id)
    x_np = rng.standard_normal((B, N, dim)).astype(np.float32) * 0.2
    grad_out_np = rng.standard_normal((B, N, dim * 3)).astype(np.float32) * 0.1

    cur_w = _make_pt_layer_weights(dim, rank, seed=10)
    prev_ws = [_make_pt_layer_weights(dim, rank, seed=20 + i) for i in range(task_id)]
    alpha_cur = 0.8
    alpha_prev = [0.8 - 0.1 * i for i in range(max(task_id, 1))]

    # --- Official PyTorch reference ---
    pt_mod = _build_pt_module(dim, rank, task_id, cur_w, prev_ws, alpha_cur, alpha_prev)
    pt_x = torch.tensor(x_np, device="cuda")
    pt_out = pt_mod(pt_x)
    pt_loss = (pt_out * torch.tensor(grad_out_np, device="cuda")).sum()
    pt_loss.backward()
    torch.cuda.synchronize()

    # --- Jittor implementation ---
    jt_qkv = jt.nn.Linear(dim, dim * 3, bias=True)
    jt_qkv.weight.assign(jt.array(cur_w["qkv_w"])).stop_grad()
    jt_qkv.bias.assign(jt.array(cur_w["qkv_b"])).stop_grad()

    prev_adapters = [
        (
            jt.array(pw["a_q"]).stop_grad(),
            jt.array(pw["b_q"]).stop_grad(),
            jt.array(pw["a_v"]).stop_grad(),
            jt.array(pw["b_v"]).stop_grad(),
        )
        for pw in prev_ws
    ]
    jt_sf = jt.array([alpha_cur], dtype=jt.float32)
    jt_sf_prev = [jt.array([alpha_prev[i]], dtype=jt.float32) for i in range(task_id)]

    jt_mod = SDLoRAQKV(
        qkv=jt_qkv,
        dim=dim,
        rank=rank,
        scaling_factor=jt_sf,
        scaling_factor_prev=jt_sf_prev,
        prev_adapters=prev_adapters,
    )
    jt_mod.linear_a_q.weight.assign(jt.array(cur_w["a_q"]))
    jt_mod.linear_b_q.weight.assign(jt.array(cur_w["b_q"]))
    jt_mod.linear_a_v.weight.assign(jt.array(cur_w["a_v"]))
    jt_mod.linear_b_v.weight.assign(jt.array(cur_w["b_v"]))

    jt_x = jt.array(x_np)
    jt_out = jt_mod(jt_x)
    jt_loss = (jt_out * jt.array(grad_out_np)).sum()
    jt.sync_all()

    out_diff = _max_abs_diff(pt_out.detach().cpu().numpy(), jt_out.numpy())
    assert out_diff < 1e-5, f"task_id={task_id} forward max_abs_diff={out_diff:.3e}"

    checks = [
        ("a_q", pt_mod.linear_a_q.weight.grad, jt_mod.linear_a_q.weight),
        ("b_q", pt_mod.linear_b_q.weight.grad, jt_mod.linear_b_q.weight),
        ("a_v", pt_mod.linear_a_v.weight.grad, jt_mod.linear_a_v.weight),
        ("b_v", pt_mod.linear_b_v.weight.grad, jt_mod.linear_b_v.weight),
        ("scaling_factor", pt_mod.scaling_factor[0].param.grad, jt_sf),
    ]
    for i in range(task_id):
        checks.append((f"scaling_factor_prev_{i}", pt_mod.scaling_factor_prev[i].param.grad, jt_sf_prev[i]))

    for name, pt_grad, jt_param in checks:
        jg = jt.grad(jt_loss, jt_param)
        jt.sync_all()
        g_diff = _max_abs_diff(pt_grad.detach().cpu().numpy(), jg.numpy())
        if name.startswith("scaling_factor"):
            # Scalar gradient is a reduction over B * N * 2 * dim (~605k) FP32 elements;
            # check relative error in addition to tight absolute bound.
            assert np.allclose(pt_grad.detach().cpu().numpy(), jg.numpy(), rtol=5e-5, atol=1e-5), (
                f"task_id={task_id} grad({name}) max_abs_diff={g_diff:.3e}"
            )
        else:
            assert g_diff < 1e-5, f"task_id={task_id} grad({name}) max_abs_diff={g_diff:.3e}"
