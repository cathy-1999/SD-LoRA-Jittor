import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
REF_ROOT = REPO_ROOT / "reference" / "SD-Lora-CL"
if str(REF_ROOT) not in sys.path:
    sys.path.append(str(REF_ROOT))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import jittor as jt  # noqa: E402

jt.flags.use_cuda = 1

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


@pytest.mark.parametrize("task_id,known_classes,total_classes", [(0, 0, 10), (1, 10, 20)])
def test_seam3_one_step_training_parity(task_id: int, known_classes: int, total_classes: int):
    from models.sdlora_model import SDLoRAViT, SimpleLinear

    dim, rank, lr, momentum = 768, 10, 0.01, 0.9
    rng = np.random.default_rng(300 + task_id)
    feat_np = rng.standard_normal((4, dim)).astype(np.float32) * 0.2
    targets_np = rng.integers(known_classes, total_classes, size=(4,), dtype=np.int64)
    fc_w = rng.standard_normal((total_classes, dim)).astype(np.float32) * 0.02
    fc_b = np.zeros((total_classes,), dtype=np.float32)

    # --- PyTorch reference: SimpleLinear + official CE loss rule + SGD(momentum=0.9) ---
    pt_fc = nn.Linear(dim, total_classes, bias=True).cuda()
    with torch.no_grad():
        pt_fc.weight.copy_(torch.tensor(fc_w, device="cuda"))
        pt_fc.bias.copy_(torch.tensor(fc_b, device="cuda"))
    pt_opt = torch.optim.SGD(pt_fc.parameters(), lr=lr, momentum=momentum, weight_decay=0.0)
    pt_opt.zero_grad()
    pt_logits = pt_fc(torch.tensor(feat_np, device="cuda"))
    pt_targets = torch.tensor(targets_np, device="cuda")
    if task_id == 0:
        pt_loss = F.cross_entropy(pt_logits, pt_targets)
    else:
        pt_loss = F.cross_entropy(pt_logits[:, known_classes:], pt_targets - known_classes)
    pt_loss.backward()
    pt_opt.step()
    torch.cuda.synchronize()

    # --- Jittor: SimpleLinear + task-sliced CE + jt.optim.SGD(momentum=0.9) ---
    jt_fc = SimpleLinear(dim, total_classes)
    jt_fc.weight.assign(jt.array(fc_w))
    jt_fc.bias.assign(jt.array(fc_b))
    jt_opt = jt.optim.SGD(jt_fc.parameters(), lr=lr, momentum=momentum, weight_decay=0.0)
    jt_logits = jt_fc(jt.array(feat_np))
    jt_targets = jt.array(targets_np.astype(np.int32))
    if task_id == 0:
        jt_loss = jt.nn.cross_entropy_loss(jt_logits, jt_targets)
    else:
        jt_loss = jt.nn.cross_entropy_loss(jt_logits[:, known_classes:], jt_targets - known_classes)
    jt_opt.step(jt_loss)
    jt.sync_all()

    loss_diff = abs(float(pt_loss.item()) - float(jt_loss.item()))
    w_diff = float(np.max(np.abs(pt_fc.weight.detach().cpu().numpy() - jt_fc.weight.numpy())))
    b_diff = float(np.max(np.abs(pt_fc.bias.detach().cpu().numpy() - jt_fc.bias.numpy())))

    assert loss_diff < 1e-5, f"task_id={task_id} loss_diff={loss_diff:.3e}"
    assert w_diff < 1e-5, f"task_id={task_id} fc.weight diff={w_diff:.3e}"
    assert b_diff < 1e-5, f"task_id={task_id} fc.bias diff={b_diff:.3e}"


def test_seam3_update_fc_preserves_old_classes():
    from models.sdlora_model import SDLoRAViT, SimpleLinear

    fc = SimpleLinear(16, 4)
    old_w = fc.weight.numpy().copy()
    old_b = fc.bias.numpy().copy()

    net = SDLoRAViT(rank=4, task_id=0, embed_dim=16, depth=1, num_heads=4, load_pretrained=False)
    net.fc = fc
    net.update_fc(8)
    jt.sync_all()

    assert net.fc.weight.shape == [8, 16]
    assert net.fc.bias.shape == [8]
    assert np.allclose(net.fc.weight.numpy()[:4], old_w, atol=1e-7)
    assert np.allclose(net.fc.bias.numpy()[:4], old_b, atol=1e-7)
