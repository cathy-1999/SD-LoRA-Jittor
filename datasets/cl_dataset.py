import os
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets as tv_datasets
from torchvision import transforms


def build_sdlora_transform(is_train: bool, input_size: int = 224) -> transforms.Compose:
    """Match official `utils/data.py:build_transform` exactly.

    Pixels stay in [0, 1] with NO ImageNet mean/std normalization.
    """
    if is_train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(input_size, scale=(0.05, 1.0), ratio=(3.0 / 4.0, 4.0 / 3.0)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToTensor(),
            ]
        )
    size = int((256 / 224) * input_size)
    return transforms.Compose(
        [
            transforms.Resize(size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(input_size),
            transforms.ToTensor(),
        ]
    )


class _ArrayOrPathDataset(Dataset):
    def __init__(self, data, targets: np.ndarray, transform, use_path: bool = False):
        self.data = data
        self.targets = targets.astype(np.int64)
        self.transform = transform
        self.use_path = use_path

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int):
        if self.use_path:
            img = Image.open(self.data[idx]).convert("RGB")
        else:
            img = Image.fromarray(self.data[idx])
        return self.transform(img), int(self.targets[idx])


def _load_imagefolder_arrays(root: Path) -> Tuple[np.ndarray, np.ndarray]:
    ds = tv_datasets.ImageFolder(str(root))
    paths = np.array([s[0] for s in ds.samples], dtype=object)
    targets = np.array([s[1] for s in ds.samples], dtype=np.int64)
    return paths, targets


class ContinualDataManager:
    """Split continual learning data manager matching official `utils/data_manager.py`."""

    def __init__(
        self,
        dataset_name: str,
        init_cls: int,
        increment: int,
        seed: int,
        shuffle: bool = True,
        data_root: Optional[str] = None,
    ):
        self.dataset_name = dataset_name.lower()
        self.seed = seed
        self.data_root = Path(
            data_root or os.environ.get("DATA_ROOT", str(Path.home() / "datasets"))
        ).expanduser()
        self.data_root.mkdir(parents=True, exist_ok=True)

        self.use_path = self.dataset_name in ("imagenetr", "imageneta")
        self.train_trsf = build_sdlora_transform(is_train=True, input_size=224)
        self.test_trsf = build_sdlora_transform(is_train=False, input_size=224)

        self._load_raw_data()

        nb_classes = len(np.unique(self.train_targets))
        if shuffle:
            rng = np.random.RandomState(seed)
            self.class_order = rng.permutation(nb_classes).tolist()
        else:
            self.class_order = list(range(nb_classes))

        self.train_targets = self._map_new_class_index(self.train_targets, self.class_order)
        self.test_targets = self._map_new_class_index(self.test_targets, self.class_order)

        self.increments: List[int] = [init_cls]
        remaining = nb_classes - init_cls
        while remaining > 0:
            step = min(increment, remaining)
            self.increments.append(step)
            remaining -= step

        self.nb_tasks = len(self.increments)
        self.nb_classes = nb_classes

    def _load_raw_data(self) -> None:
        if self.dataset_name == "cifar224":
            train_ds = tv_datasets.CIFAR100(str(self.data_root), train=True, download=True)
            test_ds = tv_datasets.CIFAR100(str(self.data_root), train=False, download=True)
            self.train_data = train_ds.data
            self.train_targets = np.array(train_ds.targets, dtype=np.int64)
            self.test_data = test_ds.data
            self.test_targets = np.array(test_ds.targets, dtype=np.int64)
        elif self.dataset_name == "imagenetr":
            base = self.data_root / "imagenet-r"
            self.train_data, self.train_targets = _load_imagefolder_arrays(base / "train")
            self.test_data, self.test_targets = _load_imagefolder_arrays(base / "test")
        elif self.dataset_name == "imageneta":
            base = self.data_root / "imagenet-a"
            self.train_data, self.train_targets = _load_imagefolder_arrays(base / "train")
            self.test_data, self.test_targets = _load_imagefolder_arrays(base / "test")
        else:
            raise ValueError(f"Unsupported dataset: {self.dataset_name}")

    @staticmethod
    def _map_new_class_index(y: np.ndarray, order: List[int]) -> np.ndarray:
        return np.array([order.index(int(label)) for label in y], dtype=np.int64)

    def get_task_ranges(self, up_to_task: int) -> List[Tuple[int, int]]:
        ranges = []
        cursor = 0
        for inc in self.increments[: up_to_task + 1]:
            ranges.append((cursor, cursor + inc))
            cursor += inc
        return ranges

    def get_loader(
        self,
        start_cls: int,
        end_cls: int,
        source: str = "train",
        batch_size: int = 64,
        shuffle: bool = True,
        num_workers: int = 4,
    ) -> DataLoader:
        if source == "train":
            data, targets, trsf = self.train_data, self.train_targets, self.train_trsf
        elif source == "test":
            data, targets, trsf = self.test_data, self.test_targets, self.test_trsf
        else:
            raise ValueError(f"Unknown source: {source}")

        mask = (targets >= start_cls) & (targets < end_cls)
        ds = _ArrayOrPathDataset(data[mask], targets[mask], trsf, use_path=self.use_path)
        return DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=False,
            drop_last=False,
        )
