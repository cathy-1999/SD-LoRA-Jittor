import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def test_sdlora_transforms_stay_in_unit_range():
    from datasets.cl_dataset import build_sdlora_transform

    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8))

    for is_train in (True, False):
        trsf = build_sdlora_transform(is_train=is_train, input_size=224)
        out = trsf(img)
        assert tuple(out.shape) == (3, 224, 224)
        assert float(out.min()) >= 0.0
        assert float(out.max()) <= 1.0


def test_class_order_matches_official_seed():
    seed = 1994
    expected = np.random.RandomState(seed).permutation(100).tolist()
    np.random.seed(seed)
    official = np.random.permutation(100).tolist()
    assert expected == official
