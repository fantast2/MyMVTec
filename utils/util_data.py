import os
import copy
import logging
from collections import defaultdict
from typing import Dict, List, Tuple, Any, Optional

import numpy as np
from PIL import Image
import torchvision.transforms as transforms
import torch
import torch.utils.data as data
from torchvision.datasets import CIFAR10, MNIST, FashionMNIST

from utils.datasets import CustomSVHN

from utils.util_sys import create_folder_if_not_exists

from utils.util_logger import logger


def load_data_cifar10(
    dir_data: str,
) -> Tuple[CIFAR10, CIFAR10]:

    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))]
    )

    cifar10_train_ds = CIFAR10(dir_data, train=True, download=True, transform=transform)
    cifar10_test_ds = CIFAR10(dir_data, train=False, download=True, transform=transform)

    return cifar10_train_ds, cifar10_test_ds


def load_data_mnist(
    dir_data: str,
) -> Tuple[MNIST, MNIST]:

    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))]
    )

    mnist_train_ds = MNIST(dir_data, train=True, download=True, transform=transform)
    mnist_test_ds = MNIST(dir_data, train=False, download=True, transform=transform)

    return mnist_train_ds, mnist_test_ds


def load_data_fmnist(
    dir_data: str,
) -> Tuple[FashionMNIST, FashionMNIST]:

    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))]
    )

    fmnist_train_ds = FashionMNIST(
        dir_data, train=True, download=True, transform=transform
    )
    fmnist_test_ds = FashionMNIST(
        dir_data, train=False, download=True, transform=transform
    )

    return fmnist_train_ds, fmnist_test_ds


def load_data_svhn(
    dir_data: str,
) -> Tuple[CustomSVHN, CustomSVHN]:

    transform = transforms.Compose(
        [
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )

    svhn_train_ds = CustomSVHN(
        dir_data, split="train", download=True, transform=transform
    )
    svhn_test_ds = CustomSVHN(
        dir_data, split="test", download=True, transform=transform
    )

    return svhn_train_ds, svhn_test_ds


def get_client_data(
    dataset: str,
    dir_data: str,
    num_clients: int,
    partition_type: str,
    partition_beta: float = 0.5,
) -> Dict[int, Tuple[data.Dataset, data.Dataset]]:

    if dataset == "mnist":
        train_dataset, test_dataset = load_data_mnist(dir_data)
    elif dataset == "fmnist":
        train_dataset, test_dataset = load_data_fmnist(dir_data)
    elif dataset == "cifar10":
        train_dataset, test_dataset = load_data_cifar10(dir_data)
    elif dataset == "svhn":
        train_dataset, test_dataset = load_data_svhn(dir_data)
    else:
        raise ValueError("Dataset not supported")

    y_train = train_dataset.targets
    if y_train is not None:
        num_samples = len(y_train)
        num_classes = len(np.unique(y_train))
    else:
        raise ValueError("Cannot acqurie the number of samples and classes")

    if partition_type == "iid":
        logger.info("partitioning the data into IID setting")
        num_items_per_client = num_samples // num_clients
        remain = num_samples % num_clients
        lengths = [num_items_per_client] * num_clients
        lengths[-1] += remain
        client_datasets = data.random_split(train_dataset, lengths)
        client_datasets = {
            i: (client_datasets[i], test_dataset) for i in range(num_clients)
        }

    elif partition_type == "noniid":
        logger.info("partitioning the data into non-IID setting")

        class_indices = {
            i: np.where(np.array(train_dataset.targets) == i)[0]
            for i in range(num_classes)
        }
        client_indices = {cid: [] for cid in range(num_clients)}

        for c in range(num_classes):
            proportions = np.random.dirichlet(np.repeat(partition_beta, num_clients))
            proportions = proportions / proportions.sum() * len(class_indices[c])
            proportions = np.cumsum(proportions).astype(int)
            splits = np.split(class_indices[c], proportions[:-1])
            for cid in range(num_clients):
                client_indices[cid].extend(splits[cid].tolist())

        client_datasets = {
            cid: (get_full_subset(train_dataset, indices), test_dataset)
            for cid, indices in client_indices.items()
        }
    else:
        raise ValueError("Partition type not supported")

    record_data_statistic(client_datasets)

    return client_datasets


def get_global_test_data_loader(
    dataset: str,
    dir_data: str,
    batch_size: int,
    image_size: int = 224,
    num_workers: int = 2,
) -> data.DataLoader:
    if dataset == "mvtec_ad":
        return get_mvtec_ad_global_test_data_loader(
            dir_data, batch_size, image_size, num_workers
        )

    if dataset == "mnist":
        _dir = os.path.join(dir_data, "mnist/")
        _, test_dataset = load_data_mnist(_dir)
    elif dataset == "fmnist":
        _dir = os.path.join(dir_data, "fmnist/")
        _, test_dataset = load_data_fmnist(_dir)
    elif dataset == "cifar10":
        _dir = os.path.join(dir_data, "cifar10/")
        _, test_dataset = load_data_cifar10(_dir)
    elif dataset == "svhn":
        _dir = os.path.join(dir_data, "svhn/")
        _, test_dataset = load_data_svhn(_dir)
    else:
        raise ValueError("Dataset not supported")

    test_dl = create_data_loader(test_dataset, batch_size, shuffle=False,
                                 num_workers=num_workers)
    return test_dl


def get_full_subset(dataset, indices):
    class SubDataset(data.Dataset):
        def __init__(self, dataset, indices):
            self.dataset = dataset
            self.indices = indices
            self.targets = [dataset.targets[i] for i in indices]
            self.classes = getattr(dataset, "classes", None)

        def __getitem__(self, idx):
            # data, _ = self.dataset[self.indices[idx]]
            # return data, self.targets[idx]
            return self.dataset[self.indices[idx]]

        def __len__(self):
            return len(self.indices)

    return SubDataset(dataset, indices)


def get_client_data_loader(
    dataset: str,
    dir_data: str,
    num_clients: int,
    partition_type: str,
    partition_beta: float,
    batch_size: int,
    image_size: int = 224,
    num_workers: int = 2,
    seed: int = None,
) -> Dict[int, Tuple[data.DataLoader, data.DataLoader]]:

    client_datasets = None

    if dataset == "mvtec_ad":
        return get_mvtec_ad_client_data_loader(
            dir_data, num_clients, partition_type, partition_beta,
            batch_size, image_size, num_workers, seed
        )

    if dataset == "mnist":
        _dir = os.path.join(dir_data, "mnist/")

    elif dataset == "fmnist":
        _dir = os.path.join(dir_data, "fmnist/")
    elif dataset == "cifar10":
        _dir = os.path.join(dir_data, "cifar10/")
    elif dataset == "svhn":
        _dir = os.path.join(dir_data, "svhn/")
    else:
        raise ValueError("Dataset not supported")

    create_folder_if_not_exists(_dir)
    client_datasets = get_client_data(
        dataset, _dir, num_clients, partition_type, partition_beta
    )
    if client_datasets is None:
        raise ValueError("Partition dataset is not available")

    client_data_loader = {}
    for _cid, _dataset in client_datasets.items():
        train_ds, test_ds = _dataset[0], _dataset[1]
        train_dl = create_data_loader(train_ds, batch_size, num_workers=num_workers)
        test_dl = create_data_loader(test_ds, batch_size, shuffle=False,
                                     num_workers=num_workers)

        client_data_loader[_cid] = (train_dl, test_dl)

    return client_data_loader


def create_data_loader(
    dataset: data.Dataset,
    batch_size: int,
    shuffle: bool = True,
    num_workers: int = 2,
):
    return data.DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        drop_last=False,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )


def record_data_statistic(client_datasets: dict) -> Dict[int, dict]:

    detailed_stats = {}
    for client_id, dataset in client_datasets.items():
        label_count = defaultdict(int)
        features = []
        for feature, label in dataset[0]:
            label_count[label] += 1
            features.append(feature)

        detailed_stats[client_id] = {
            "train_label_distribution": dict(label_count),
            "train_total_samples": len(dataset[0]),
        }
        logger.info(f"Client {client_id} - total training samples: {len(dataset[0])}")
        logger.info(f"Client {client_id} - training label distribution: {label_count}")

    return detailed_stats


# ===========================================================================
# MVTec AD dataset support
# ===========================================================================

_MVTEC_OBJECTS = [
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut",
    "leather", "metal_nut", "pill", "screw", "tile", "toothbrush",
    "transistor", "wood", "zipper",
]


class MVTecADDataset(data.Dataset):
    """PyTorch Dataset for MVTec AD image-level anomaly detection.

    Directory structure expected:
        data/mvtec_ad/<object>/
            train/good/*.png
            test/good/*.png
            test/<defect>/*.png
            ground_truth/<defect>/*_mask.png  (optional)

    For training, only normal (good) samples are loaded.
    For testing, both normal and anomalous samples are loaded with
    image-level labels (0=normal, 1=anomaly) and optional pixel-level masks.
    """

    def __init__(
        self,
        root_dir: str,
        object_names: List[str],
        split: str = "train",
        transform: Optional[Any] = None,
        mask_transform: Optional[Any] = None,
    ):
        super().__init__()
        self.root_dir = root_dir
        self.object_names = object_names
        self.split = split
        self.transform = transform
        self.mask_transform = mask_transform

        self.samples: List[str] = []
        self.targets: List[int] = []
        self.mask_paths: List[Optional[str]] = []
        self.obj_labels: List[str] = []  # which object each sample belongs to

        self._scan_directory()

    def _scan_directory(self):
        for obj_name in sorted(self.object_names):
            obj_dir = os.path.join(self.root_dir, obj_name)
            if not os.path.isdir(obj_dir):
                logger.warning(f"MVTec AD object directory not found: {obj_dir}")
                continue

            if self.split == "train":
                self._add_good_samples(obj_dir, obj_name, "train")
            else:
                self._add_good_samples(obj_dir, obj_name, "test")
                self._add_defect_samples(obj_dir, obj_name)

    def _add_good_samples(self, obj_dir: str, obj_name: str, subfolder: str):
        good_dir = os.path.join(obj_dir, subfolder, "good")
        if not os.path.isdir(good_dir):
            return
        for fname in sorted(os.listdir(good_dir)):
            if fname.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                self.samples.append(os.path.join(good_dir, fname))
                self.targets.append(0)
                self.mask_paths.append(None)
                self.obj_labels.append(obj_name)

    def _add_defect_samples(self, obj_dir: str, obj_name: str):
        test_dir = os.path.join(obj_dir, "test")
        gt_dir = os.path.join(obj_dir, "ground_truth")
        if not os.path.isdir(test_dir):
            return
        for defect_type in sorted(os.listdir(test_dir)):
            if defect_type == "good":
                continue
            defect_path = os.path.join(test_dir, defect_type)
            if not os.path.isdir(defect_path):
                continue
            for fname in sorted(os.listdir(defect_path)):
                if not fname.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                    continue
                self.samples.append(os.path.join(defect_path, fname))
                self.targets.append(1)
                self.obj_labels.append(obj_name)

                # Match ground-truth mask: e.g. 000.png -> 000_mask.png
                base, ext = os.path.splitext(fname)
                mask_fname = f"{base}_mask{ext}"
                mask_path = os.path.join(gt_dir, defect_type, mask_fname)
                if os.path.isfile(mask_path):
                    self.mask_paths.append(mask_path)
                else:
                    self.mask_paths.append(None)

    def __getitem__(self, idx: int):
        img_path = self.samples[idx]
        label = self.targets[idx]

        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)

        if self.mask_transform is not None and self.mask_paths[idx] is not None:
            mask = Image.open(self.mask_paths[idx]).convert("L")
            if self.mask_transform:
                mask = self.mask_transform(mask)
            return image, torch.tensor(label, dtype=torch.float32), mask
        else:
            return image, torch.tensor(label, dtype=torch.float32)

    def __len__(self):
        return len(self.samples)


def _get_mvtec_transform(image_size: int, is_train: bool = True):
    """Build transform pipeline for MVTec AD."""
    if is_train:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomCrop(image_size, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])


def _get_mvtec_mask_transform(image_size: int):
    """Build transform for ground-truth masks (no normalization)."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
    ])


def _resolve_mvtec_objects(mvtec_root: str) -> List[str]:
    """Discover MVTec AD object directories on disk."""
    # Primary pass: check standard object names for train/good subdirectory
    object_names = [
        name for name in _MVTEC_OBJECTS
        if os.path.isdir(os.path.join(mvtec_root, name, "train", "good"))
    ]
    # Fallback: auto-discover any directory with train/good structure
    if not object_names and os.path.isdir(mvtec_root):
        object_names = sorted([
            d for d in os.listdir(mvtec_root)
            if os.path.isdir(os.path.join(mvtec_root, d))
            and os.path.isdir(os.path.join(mvtec_root, d, "train", "good"))
        ])
    if not object_names:
        raise FileNotFoundError(
            f"No MVTec AD object directories found under {mvtec_root}. "
            f"Expected structure: {mvtec_root}/<object>/train/good/*.png"
        )
    return object_names


def load_mvtec_ad(
    dir_data: str,
    image_size: int = 224,
    include_masks: bool = False,
) -> Tuple[MVTecADDataset, MVTecADDataset, List[str]]:
    """Load MVTec AD train (normal only) and test (normal + anomaly) datasets.

    Returns:
        train_ds: training set (good samples only, across all found objects)
        test_ds: test set (good + defect samples, across all found objects)
        object_names: list of object names actually found on disk
    """
    mvtec_root = os.path.join(dir_data, "mvtec_ad")
    object_names = _resolve_mvtec_objects(mvtec_root)

    logger.info(f"Found {len(object_names)} MVTec AD objects: {object_names}")

    train_transform = _get_mvtec_transform(image_size, is_train=True)
    test_transform = _get_mvtec_transform(image_size, is_train=False)
    mask_transform = _get_mvtec_mask_transform(image_size) if include_masks else None

    train_ds = MVTecADDataset(
        mvtec_root, object_names, split="train", transform=train_transform
    )
    test_ds = MVTecADDataset(
        mvtec_root, object_names, split="test", transform=test_transform,
        mask_transform=mask_transform
    )

    logger.info(
        f"MVTec AD train: {len(train_ds)} normal samples, "
        f"test: {len(test_ds)} samples "
        f"(normal: {test_ds.targets.count(0)}, "
        f"anomaly: {test_ds.targets.count(1)})"
    )
    return train_ds, test_ds, object_names


def get_mvtec_ad_client_data_loader(
    dir_data: str,
    num_clients: int,
    partition_type: str,
    partition_beta: float,
    batch_size: int,
    image_size: int = 224,
    num_workers: int = 2,
    seed: int = None,
) -> Dict[int, Tuple[data.DataLoader, data.DataLoader]]:
    """Build per-client DataLoaders for MVTec AD.

    Partition strategies:
        - "category": each client owns a subset of object categories (recommended)
        - "noniid": Dirichlet distribution across training samples
        - "iid": evenly distribute training samples across clients
    """
    mvtec_root = os.path.join(dir_data, "mvtec_ad")
    create_folder_if_not_exists(mvtec_root)

    # Resolve available object names
    object_names = _resolve_mvtec_objects(mvtec_root)
    logger.info(f"MVTec AD objects: {object_names}")

    if partition_type == "category":
        logger.info("MVTec AD: partitioning by object category")
        client_datasets = _partition_by_category(
            mvtec_root, object_names, num_clients, image_size, seed
        )
        return _build_client_loaders(client_datasets, batch_size, num_workers)

    # For noniid / iid: load the full datasets first
    train_ds, test_ds, _ = load_mvtec_ad(dir_data, image_size)

    if partition_type == "noniid":
        logger.info(
            f"MVTec AD: Dirichlet non-IID partitioning (beta={partition_beta})"
        )
        client_datasets = _partition_dirichlet(
            train_ds, test_ds, num_clients, partition_beta
        )
        return _build_client_loaders(client_datasets, batch_size, num_workers)

    elif partition_type == "iid":
        logger.info("MVTec AD: IID partitioning")
        num_samples = len(train_ds)
        num_per_client = num_samples // num_clients
        lengths = [num_per_client] * num_clients
        lengths[-1] += num_samples % num_clients
        splits = data.random_split(train_ds, lengths)
        client_datasets = {
            i: (splits[i], test_ds) for i in range(num_clients)
        }
        return _build_client_loaders(client_datasets, batch_size, num_workers)

    else:
        raise ValueError(
            f"MVTec AD partition type '{partition_type}' not supported. "
            f"Use 'category', 'noniid', or 'iid'."
        )


def _partition_by_category(
    mvtec_root: str,
    object_names: List[str],
    num_clients: int,
    image_size: int,
    seed: int = None,
) -> Dict[int, Tuple[MVTecADDataset, MVTecADDataset]]:
    """Assign each client a subset of object categories.

    When num_clients > len(object_names), objects are cycled so every client
    gets at least one category (categories may be shared across clients).
    """
    num_objects = len(object_names)
    rng = np.random.RandomState(seed if seed is not None else 42)
    shuffled = list(object_names)
    rng.shuffle(shuffled)

    # If more clients than objects, cycle through objects (some sharing)
    if num_clients > num_objects:
        client_objects_list = []
        for cid in range(num_clients):
            # Each client gets at least one object; round-robin assignment
            obj = shuffled[cid % num_objects]
            client_objects_list.append([obj])
        logger.info(
            f"MVTec AD: {num_clients} clients sharing {num_objects} objects "
            f"({num_clients - num_objects} clients will share categories)"
        )
    else:
        objects_per_client = max(1, num_objects // num_clients)
        client_objects_list = []
        for cid in range(num_clients):
            start = cid * objects_per_client
            if cid == num_clients - 1:
                client_objects_list.append(shuffled[start:])
            else:
                client_objects_list.append(shuffled[start:start + objects_per_client])

    train_transform = _get_mvtec_transform(image_size, is_train=True)
    test_transform = _get_mvtec_transform(image_size, is_train=False)

    client_datasets = {}
    for cid, client_objects in enumerate(client_objects_list):
        logger.info(f"Client {cid}: objects = {client_objects}")

        client_train = MVTecADDataset(
            mvtec_root, client_objects, split="train",
            transform=train_transform
        )
        client_test = MVTecADDataset(
            mvtec_root, client_objects, split="test",
            transform=test_transform
        )
        logger.info(
            f"Client {cid}: train={len(client_train)} (normal), "
            f"test={len(client_test)} "
            f"(normal={client_test.targets.count(0)}, "
            f"anomaly={client_test.targets.count(1)})"
        )
        client_datasets[cid] = (client_train, client_test)

    return client_datasets


def _partition_dirichlet(
    train_ds: MVTecADDataset,
    test_ds: MVTecADDataset,
    num_clients: int,
    beta: float,
) -> Dict[int, Tuple[data.Dataset, MVTecADDataset]]:
    """Dirichlet-based partition of training samples."""
    num_samples = len(train_ds)
    proportions = np.random.dirichlet(np.repeat(beta, num_clients))
    proportions = (proportions * num_samples).astype(int)
    proportions[-1] += num_samples - proportions.sum()
    lengths = proportions.tolist()

    train_splits = data.random_split(train_ds, lengths)
    client_datasets = {
        i: (train_splits[i], test_ds) for i in range(num_clients)
    }
    return client_datasets


def _build_client_loaders(
    client_datasets: Dict[int, Tuple[data.Dataset, data.Dataset]],
    batch_size: int,
    num_workers: int = 2,
) -> Dict[int, Tuple[data.DataLoader, data.DataLoader]]:
    """Wrap client datasets into DataLoaders."""
    client_data_loader = {}
    for cid, (train_ds, test_ds) in client_datasets.items():
        train_dl = create_data_loader(train_ds, batch_size, shuffle=True,
                                      num_workers=num_workers)
        test_dl = create_data_loader(test_ds, batch_size, shuffle=False,
                                     num_workers=num_workers)
        client_data_loader[cid] = (train_dl, test_dl)
    return client_data_loader


def get_mvtec_ad_global_test_data_loader(
    dir_data: str,
    batch_size: int,
    image_size: int = 224,
    num_workers: int = 2,
) -> data.DataLoader:
    """Build a global test DataLoader covering all MVTec AD objects."""
    mvtec_root = os.path.join(dir_data, "mvtec_ad")
    object_names = _resolve_mvtec_objects(mvtec_root)

    test_transform = _get_mvtec_transform(image_size, is_train=False)
    test_ds = MVTecADDataset(
        mvtec_root, object_names, split="test", transform=test_transform
    )
    logger.info(
        f"Global MVTec AD test set: {len(test_ds)} samples "
        f"(normal={test_ds.targets.count(0)}, "
        f"anomaly={test_ds.targets.count(1)})"
    )
    return create_data_loader(test_ds, batch_size, shuffle=False,
                              num_workers=num_workers)
