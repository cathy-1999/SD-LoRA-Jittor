from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import jittor as jt
from jittor import nn

from models.sdlora_modules import SDLoRAQKV, _kaiming_uniform_linear
from models.vit import VisionTransformer


class SimpleLinear(nn.Module):
    """Matches official `backbone/linears.py:SimpleLinear` initialization."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = jt.zeros((out_features, in_features), dtype=jt.float32)
        _kaiming_uniform_linear(self.weight, a=0.0)
        if bias:
            self.bias = jt.zeros((out_features,), dtype=jt.float32)
        else:
            self.bias = None

    def execute(self, x: jt.Var) -> jt.Var:
        out = jt.matmul(x, self.weight.transpose(1, 0))
        if self.bias is not None:
            out = out + self.bias
        return out


def _load_prev_adapters_from_dir(
    save_dir: Path, task_id: int, depth: int
) -> List[List[Tuple[jt.Var, jt.Var, jt.Var, jt.Var]]]:
    """Load saved LoRA weights for tasks [0, task_id - 1].

    Returns per_layer[layer_idx] = [(A_q, B_q, A_v, B_v), ...] ordered by task.
    """
    per_layer: List[List[Tuple[jt.Var, jt.Var, jt.Var, jt.Var]]] = [[] for _ in range(depth)]
    for t in range(task_id):
        data_a = np.load(save_dir / f"lora_w_a_{t}.npz")
        data_b = np.load(save_dir / f"lora_w_b_{t}.npz")
        for layer_idx in range(depth):
            a_q = jt.array(data_a[f"l{layer_idx}_q"]).stop_grad()
            b_q = jt.array(data_b[f"l{layer_idx}_q"]).stop_grad()
            a_v = jt.array(data_a[f"l{layer_idx}_v"]).stop_grad()
            b_v = jt.array(data_b[f"l{layer_idx}_v"]).stop_grad()
            per_layer[layer_idx].append((a_q, b_q, a_v, b_v))
    return per_layer


class SDLoRAViT(nn.Module):
    """Full SD-LoRA ViT-B/16 with shared task-level scaling scalars and incremental SimpleLinear head."""

    def __init__(
        self,
        rank: int = 10,
        task_id: int = 0,
        save_dir: Optional[Path] = None,
        init_scale: float = 0.8,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        load_pretrained: bool = True,
        pretrained_state_dict: Optional[dict] = None,
    ):
        super().__init__()
        self.rank = rank
        self.task_id = task_id
        self.embed_dim = embed_dim
        self.depth = depth
        self.save_dir = Path(save_dir) if save_dir is not None else None

        self.backbone = VisionTransformer(
            img_size=224,
            patch_size=16,
            in_chans=3,
            num_classes=0,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=4.0,
            qkv_bias=True,
        )

        if pretrained_state_dict is not None:
            self.backbone.load_state_dict(pretrained_state_dict)
        elif load_pretrained:
            import timm
            from tools.convert_weights import convert_timm_vit_state_dict

            pt_vit = timm.create_model("vit_base_patch16_224", pretrained=True, num_classes=0)
            self.backbone.load_state_dict(convert_timm_vit_state_dict(pt_vit.state_dict()))

        # Freeze entire ViT backbone
        for p in self.backbone.parameters():
            p.stop_grad()

        # Shared task-level scaling scalars (all layers & Q/V share 1 scalar per task)
        self.scaling_factor = jt.array([init_scale], dtype=jt.float32)
        self.scaling_factor_prev = nn.ParameterList(
            [jt.array([init_scale], dtype=jt.float32) for _ in range(task_id)]
        )

        prev_per_layer: List[List[Tuple[jt.Var, jt.Var, jt.Var, jt.Var]]] = [[] for _ in range(depth)]
        if task_id > 0 and self.save_dir is not None:
            prev_per_layer = _load_prev_adapters_from_dir(self.save_dir, task_id, depth)

        self.lora_qkv_layers: List[SDLoRAQKV] = []
        for layer_idx, blk in enumerate(self.backbone.blocks):
            wrapped = SDLoRAQKV(
                qkv=blk.attn.qkv,
                dim=embed_dim,
                rank=rank,
                scaling_factor=self.scaling_factor,
                scaling_factor_prev=list(self.scaling_factor_prev),
                prev_adapters=prev_per_layer[layer_idx],
            )
            blk.attn.qkv = wrapped
            self.lora_qkv_layers.append(wrapped)

        self.fc: Optional[SimpleLinear] = None

    def update_fc(self, nb_classes: int) -> None:
        new_fc = SimpleLinear(self.embed_dim, nb_classes)
        if self.fc is not None:
            nb_output = self.fc.out_features
            w_np = new_fc.weight.numpy().copy()
            b_np = new_fc.bias.numpy().copy()
            w_np[:nb_output] = self.fc.weight.numpy()
            b_np[:nb_output] = self.fc.bias.numpy()
            new_fc.weight.assign(jt.array(w_np))
            new_fc.bias.assign(jt.array(b_np))
        self.fc = new_fc

    def trainable_parameters(self) -> List[jt.Var]:
        params: List[jt.Var] = [self.scaling_factor]
        params.extend(list(self.scaling_factor_prev))
        for qkv_mod in self.lora_qkv_layers:
            params.extend(
                [
                    qkv_mod.linear_a_q.weight,
                    qkv_mod.linear_b_q.weight,
                    qkv_mod.linear_a_v.weight,
                    qkv_mod.linear_b_v.weight,
                ]
            )
        if self.fc is not None:
            params.extend([p for p in self.fc.parameters()])
        return params

    def save_task_adapters(self, save_dir: Path) -> None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        dict_a, dict_b = {}, {}
        for layer_idx, qkv_mod in enumerate(self.lora_qkv_layers):
            dict_a[f"l{layer_idx}_q"] = qkv_mod.linear_a_q.weight.numpy()
            dict_b[f"l{layer_idx}_q"] = qkv_mod.linear_b_q.weight.numpy()
            dict_a[f"l{layer_idx}_v"] = qkv_mod.linear_a_v.weight.numpy()
            dict_b[f"l{layer_idx}_v"] = qkv_mod.linear_b_v.weight.numpy()
        np.savez(save_dir / f"lora_w_a_{self.task_id}.npz", **dict_a)
        np.savez(save_dir / f"lora_w_b_{self.task_id}.npz", **dict_b)
        if self.fc is not None:
            np.savez(
                save_dir / f"fc_{self.task_id}.npz",
                weight=self.fc.weight.numpy(),
                bias=self.fc.bias.numpy(),
            )
        prev_vals = (
            np.stack([p.numpy().reshape(-1)[0] for p in self.scaling_factor_prev]).astype(np.float32)
            if len(self.scaling_factor_prev) > 0
            else np.zeros((0,), dtype=np.float32)
        )
        np.savez(
            save_dir / f"scaling_{self.task_id}.npz",
            scaling_factor=self.scaling_factor.numpy().astype(np.float32),
            scaling_factor_prev=prev_vals,
        )

    def load_scaling_factors(self, save_dir: Path, task_id: int) -> bool:
        """Restore saved scaling_factor and scaling_factor_prev for `task_id`.

        Returns True if a scaling checkpoint existed and was loaded, False otherwise.
        For an eval model built with `task_id + 1`, the saved current scalar maps to
        `scaling_factor_prev[task_id]` and earlier scalars map to `scaling_factor_prev[:task_id]`.
        """
        path = Path(save_dir) / f"scaling_{task_id}.npz"
        if not path.exists():
            return False
        data = np.load(path)
        sf_cur = data["scaling_factor"].astype(np.float32)
        sf_prev = data["scaling_factor_prev"].astype(np.float32)

        if self.task_id == task_id:
            self.scaling_factor.assign(jt.array(sf_cur))
            for i in range(min(len(self.scaling_factor_prev), len(sf_prev))):
                self.scaling_factor_prev[i].assign(jt.array([sf_prev[i]], dtype=jt.float32))
        elif self.task_id == task_id + 1:
            for i in range(min(task_id, len(sf_prev))):
                self.scaling_factor_prev[i].assign(jt.array([sf_prev[i]], dtype=jt.float32))
            self.scaling_factor_prev[task_id].assign(jt.array(sf_cur))
            # Zero out unused current-task scalar slot during eval of saved task_id
            self.scaling_factor.assign(jt.zeros_like(self.scaling_factor))
        else:
            return False
        return True

    def execute(self, x: jt.Var) -> dict:
        feat = self.backbone.forward_features(x)
        logits = self.fc(feat) if self.fc is not None else feat
        return {"features": feat, "logits": logits}
