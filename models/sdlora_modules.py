import math
from typing import List, Optional, Tuple

import jittor as jt
from jittor import nn


def _kaiming_uniform_linear(weight: jt.Var, a: float = math.sqrt(5)) -> None:
    """Match PyTorch nn.init.kaiming_uniform_(weight, a=sqrt(5))."""
    fan_in = weight.shape[1]
    gain = math.sqrt(2.0 / (1.0 + a * a))
    std = gain / math.sqrt(fan_in)
    bound = math.sqrt(3.0) * std
    weight.assign(jt.rand(weight.shape, dtype=weight.dtype) * (2.0 * bound) - bound)


class SDLoRAQKV(nn.Module):
    """Jittor equivalent of official `_LoRA_qkv_timm_train`.

    Applies decoupled LoRA deltas to Q (`[:dim]`) and V (`[-dim:]`) while
    leaving K untouched. Uses explicit split + concat instead of in-place
    slice addition, and stores frozen previous adapters as read-only Vars.
    """

    def __init__(
        self,
        qkv: nn.Linear,
        dim: int,
        rank: int,
        scaling_factor: jt.Var,
        scaling_factor_prev: Optional[List[jt.Var]] = None,
        prev_adapters: Optional[List[Tuple[jt.Var, jt.Var, jt.Var, jt.Var]]] = None,
    ):
        super().__init__()
        self.qkv = qkv
        self.dim = dim
        self.rank = rank

        # Shared task-level scaling scalars (referenced, not copied)
        self.scaling_factor = scaling_factor
        self.scaling_factor_prev = list(scaling_factor_prev) if scaling_factor_prev else []

        # Frozen previous task adapters: list of (A_q, B_q, A_v, B_v)
        self.prev_adapters: List[Tuple[jt.Var, jt.Var, jt.Var, jt.Var]] = []
        if prev_adapters:
            for a_q, b_q, a_v, b_v in prev_adapters:
                self.prev_adapters.append(
                    (a_q.stop_grad(), b_q.stop_grad(), a_v.stop_grad(), b_v.stop_grad())
                )

        # Current task trainable LoRA matrices (bias=False)
        self.linear_a_q = nn.Linear(dim, rank, bias=False)
        self.linear_b_q = nn.Linear(rank, dim, bias=False)
        self.linear_a_v = nn.Linear(dim, rank, bias=False)
        self.linear_b_v = nn.Linear(rank, dim, bias=False)

        _kaiming_uniform_linear(self.linear_a_q.weight, a=math.sqrt(5))
        _kaiming_uniform_linear(self.linear_a_v.weight, a=math.sqrt(5))
        self.linear_b_q.weight.assign(jt.zeros_like(self.linear_b_q.weight))
        self.linear_b_v.weight.assign(jt.zeros_like(self.linear_b_v.weight))

    @staticmethod
    def _frobenius_norm(w: jt.Var) -> jt.Var:
        return jt.sqrt((w * w).sum())

    def execute(self, x: jt.Var) -> jt.Var:
        new_q = None
        new_v = None

        for i, (a_q, b_q, a_v, b_v) in enumerate(self.prev_adapters):
            dq_i = jt.matmul(jt.matmul(x, a_q.transpose(1, 0)), b_q.transpose(1, 0))
            dv_i = jt.matmul(jt.matmul(x, a_v.transpose(1, 0)), b_v.transpose(1, 0))
            norm_q = self._frobenius_norm(b_q) * self._frobenius_norm(a_q)
            norm_v = self._frobenius_norm(b_v) * self._frobenius_norm(a_v)
            alpha_prev = self.scaling_factor_prev[i]
            scaled_dq = (dq_i / norm_q) * alpha_prev
            scaled_dv = (dv_i / norm_v) * alpha_prev
            new_q = scaled_dq if new_q is None else new_q + scaled_dq
            new_v = scaled_dv if new_v is None else new_v + scaled_dv

        cur_q = self.linear_b_q(self.linear_a_q(x)) * self.scaling_factor
        cur_v = self.linear_b_v(self.linear_a_v(x)) * self.scaling_factor
        new_q = cur_q if new_q is None else new_q + cur_q
        new_v = cur_v if new_v is None else new_v + cur_v

        qkv = self.qkv(x)
        q = qkv[:, :, : self.dim] + new_q
        k = qkv[:, :, self.dim : 2 * self.dim]
        v = qkv[:, :, 2 * self.dim :] + new_v
        return jt.concat([q, k, v], dim=-1)
