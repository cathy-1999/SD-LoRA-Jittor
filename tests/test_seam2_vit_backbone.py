import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import jittor as jt  # noqa: E402

jt.flags.use_cuda = 1

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def test_seam2_vit_b16_pretrained_forward_parity():
    import timm

    from models.vit import vit_base_patch16_224
    from tools.convert_weights import convert_timm_vit_state_dict

    rng = np.random.default_rng(7)
    x_np = rng.uniform(0.0, 1.0, size=(2, 3, 224, 224)).astype(np.float32)

    # Independent official PyTorch timm reference
    pt_model = timm.create_model("vit_base_patch16_224", pretrained=True, num_classes=0).cuda().eval()
    with torch.no_grad():
        pt_feat = pt_model(torch.tensor(x_np, device="cuda"))
        torch.cuda.synchronize()

    # Jittor ViT-B/16 with converted weights
    jt_model = vit_base_patch16_224(num_classes=0)
    jt_model.eval()
    jt_sd = convert_timm_vit_state_dict(pt_model.state_dict())
    jt_model.load_state_dict(jt_sd)

    with jt.no_grad():
        jt_feat = jt_model(jt.array(x_np))
        jt.sync_all()

    diff = float(np.max(np.abs(pt_feat.detach().cpu().numpy() - jt_feat.numpy())))
    assert pt_feat.shape == (2, 768)
    assert jt_feat.shape == [2, 768]
    assert diff < 1e-4, f"ViT-B/16 CLS feature max_abs_diff={diff:.3e} (threshold 1e-4)"
