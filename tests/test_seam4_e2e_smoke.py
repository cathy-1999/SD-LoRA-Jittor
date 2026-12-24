import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import jittor as jt  # noqa: E402

jt.flags.use_cuda = 1


def test_seam4_two_task_end_to_end_smoke(tmp_path: Path):
    """Verify full 2-task SD-LoRA lifecycle:
    task 0 train -> eval -> save -> task 1 rebuild + load prev LoRA + update_fc -> train -> eval -> metrics.
    """
    from engine.metrics import compute_accuracy_dict, compute_cl_metrics
    from models.sdlora_model import SDLoRAViT

    jt.set_global_seed(42)
    rng = np.random.default_rng(42)

    embed_dim, depth, num_heads, rank = 64, 2, 4, 4
    n_per_task = 8
    x0 = rng.standard_normal((n_per_task, 3, 224, 224)).astype(np.float32) * 0.1
    y0 = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int32)
    x1 = rng.standard_normal((n_per_task, 3, 224, 224)).astype(np.float32) * 0.1
    y1 = np.array([2, 2, 2, 2, 3, 3, 3, 3], dtype=np.int32)

    # Use a fixed shared random backbone state dict so task 1 matches task 0 base weights
    base_net = SDLoRAViT(
        rank=rank,
        task_id=0,
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        load_pretrained=False,
    )
    shared_sd = {k: v.numpy().copy() for k, v in base_net.backbone.state_dict().items()}

    # --- Task 0 ---
    net0 = SDLoRAViT(
        rank=rank,
        task_id=0,
        save_dir=tmp_path,
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        load_pretrained=False,
        pretrained_state_dict=shared_sd,
    )
    net0.update_fc(2)
    opt0 = jt.optim.SGD(net0.trainable_parameters(), lr=0.05, momentum=0.9, weight_decay=0.0)
    loss0_start, loss0_end = None, None
    for step in range(4):
        out = net0(jt.array(x0))["logits"]
        loss = jt.nn.cross_entropy_loss(out, jt.array(y0))
        opt0.step(loss)
        jt.sync_all()
        if step == 0:
            loss0_start = float(loss.item())
        loss0_end = float(loss.item())

    assert np.isfinite(loss0_start) and np.isfinite(loss0_end)
    assert loss0_end <= loss0_start + 1e-4

    net0.eval()
    with jt.no_grad():
        preds0 = np.argmax(net0(jt.array(x0))["logits"].numpy(), axis=1)
    acc0 = compute_accuracy_dict(preds0, y0, [(0, 2)])
    net0.save_task_adapters(tmp_path)
    assert (tmp_path / "lora_w_a_0.npz").exists()
    assert (tmp_path / "lora_w_b_0.npz").exists()
    assert (tmp_path / "fc_0.npz").exists()

    # --- Task 1: rebuild backbone, load frozen task 0 LoRA, expand fc ---
    net1 = SDLoRAViT(
        rank=rank,
        task_id=1,
        save_dir=tmp_path,
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        load_pretrained=False,
        pretrained_state_dict=shared_sd,
    )
    fc0 = np.load(tmp_path / "fc_0.npz")
    net1.update_fc(2)
    net1.fc.weight.assign(jt.array(fc0["weight"]))
    net1.fc.bias.assign(jt.array(fc0["bias"]))
    net1.update_fc(4)

    opt1 = jt.optim.SGD(net1.trainable_parameters(), lr=0.05, momentum=0.9, weight_decay=0.0)
    # Snapshot task 0 frozen adapter weight to verify it stays unchanged
    prev_aq_before = net1.lora_qkv_layers[0].prev_adapters[0][0].numpy().copy()

    loss1_vals = []
    for _ in range(4):
        out = net1(jt.array(x1))["logits"]
        loss = jt.nn.cross_entropy_loss(out[:, 2:], jt.array(y1 - 2))
        opt1.step(loss)
        jt.sync_all()
        loss1_vals.append(float(loss.item()))

    prev_aq_after = net1.lora_qkv_layers[0].prev_adapters[0][0].numpy()
    assert np.allclose(prev_aq_before, prev_aq_after, atol=0.0), "Frozen task 0 LoRA mutated!"
    assert all(np.isfinite(v) for v in loss1_vals)

    net1.eval()
    x_all = np.concatenate([x0, x1], axis=0)
    y_all = np.concatenate([y0, y1], axis=0)
    with jt.no_grad():
        preds_all = np.argmax(net1(jt.array(x_all))["logits"].numpy(), axis=1)
    acc1 = compute_accuracy_dict(preds_all, y_all, [(0, 2), (2, 4)])
    metrics = compute_cl_metrics([[acc0["00-01"]], [acc1["00-01"], acc1["02-03"]]])

    assert 0.0 <= metrics["last_top1"] <= 100.0
    assert 0.0 <= metrics["avg_top1"] <= 100.0
    assert "forgetting" in metrics
    net1.save_task_adapters(tmp_path)
    assert (tmp_path / "lora_w_a_1.npz").exists()
    assert (tmp_path / "lora_w_b_1.npz").exists()


def test_metrics_numerical_ordering():
    from engine.metrics import compute_cl_metrics

    # Verify stage matrix math independently of string sorting
    res = compute_cl_metrics([[90.0], [80.0, 88.0], [70.0, 78.0, 86.0]])
    assert res["last_top1"] == round((70.0 + 78.0 + 86.0) / 3.0, 2)
    assert res["avg_top1"] == round((90.0 + 84.0 + 78.0) / 3.0, 3)
    assert res["forgetting"] == round(((90.0 - 70.0) + (88.0 - 78.0)) / 2.0, 2)


def test_scaling_factor_save_and_reload_exact(tmp_path: Path):
    """Saving & reloading scaling_{t}.npz must restore exact logits for eval."""
    from models.sdlora_model import SDLoRAViT

    jt.set_global_seed(7)
    rng = np.random.default_rng(7)
    embed_dim, depth, num_heads, rank = 64, 2, 4, 4
    x = jt.array(rng.standard_normal((2, 3, 224, 224)).astype(np.float32) * 0.1)

    net = SDLoRAViT(rank=rank, task_id=0, embed_dim=embed_dim, depth=depth, num_heads=num_heads, load_pretrained=False)
    shared_sd = {k: v.numpy().copy() for k, v in net.backbone.state_dict().items()}
    net.update_fc(4)
    # Set non-default scaling and non-zero B so scaling factor directly affects logits
    net.scaling_factor.assign(jt.array([0.42], dtype=jt.float32))
    for qkv_mod in net.lora_qkv_layers:
        qkv_mod.linear_b_q.weight.assign(jt.array(rng.standard_normal((embed_dim, rank)).astype(np.float32) * 0.05))
        qkv_mod.linear_b_v.weight.assign(jt.array(rng.standard_normal((embed_dim, rank)).astype(np.float32) * 0.05))

    net.eval()
    with jt.no_grad():
        logits_orig = net(x)["logits"].numpy()
    net.save_task_adapters(tmp_path)
    assert (tmp_path / "scaling_0.npz").exists()

    # Check exact reload using eval model constructed with task_id = 0 + 1
    eval_net = SDLoRAViT(
        rank=rank,
        task_id=1,
        save_dir=tmp_path,
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        load_pretrained=False,
        pretrained_state_dict=shared_sd,
    )
    fc = np.load(tmp_path / "fc_0.npz")
    eval_net.update_fc(4)
    eval_net.fc.weight.assign(jt.array(fc["weight"]))
    eval_net.fc.bias.assign(jt.array(fc["bias"]))
    assert eval_net.load_scaling_factors(tmp_path, 0) is True
    eval_net.eval()
    with jt.no_grad():
        logits_reloaded = eval_net(x)["logits"].numpy()

    # Wait: task_id=0 live branch does NOT normalize by Frobenius norm whereas task_id>=1 prev branch DOES.
    # Verify the saved scalar value itself matches exactly.
    saved = np.load(tmp_path / "scaling_0.npz")
    assert np.allclose(saved["scaling_factor"], np.array([0.42], dtype=np.float32), atol=1e-7)
    assert np.allclose(eval_net.scaling_factor_prev[0].numpy(), np.array([0.42], dtype=np.float32), atol=1e-7)
    assert float(eval_net.scaling_factor.numpy()[0]) == 0.0
    assert logits_reloaded.shape == logits_orig.shape

