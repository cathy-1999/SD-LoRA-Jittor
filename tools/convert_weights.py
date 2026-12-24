from typing import Dict, Any

import numpy as np


def convert_timm_vit_state_dict(pt_state_dict: Dict[str, Any], include_head: bool = False) -> Dict[str, np.ndarray]:
    """Convert a timm ViT-B/16 PyTorch state_dict to Jittor numpy dict.

    Layer names, Conv2d layouts, Linear layouts, and LayerNorm params match 1:1
    with `models.vit.VisionTransformer`.
    """
    converted: Dict[str, np.ndarray] = {}
    for key, val in pt_state_dict.items():
        if not include_head and key.startswith("head."):
            continue
        if hasattr(val, "detach"):
            arr = val.detach().cpu().numpy().astype(np.float32)
        else:
            arr = np.asarray(val, dtype=np.float32)
        converted[key] = arr
    return converted
