from .cadm_dataset import *
from .data import (BalancedFakeData, TinyImageNetValidation, dataset_info,
                   load_dataset, make_synthetic_dataset)
from .paths import normalize_name, resolve_data_path

dataset_mapping = {
    "CIFAR10": CADMDatasetBuilder,
    "CIFAR100": CADMDatasetBuilder,
    "SVHN": CADMDatasetBuilder,
    "TinyImageNet": CADMDatasetBuilder,
    "MNIST": CADMDatasetBuilder,
}

__all__ = [
    "BalancedFakeData",
    "CADMDatasetBuilder",
    "TinyImageNetValidation",
    "dataset_info",
    "dataset_mapping",
    "load_dataset",
    "make_synthetic_dataset",
    "normalize_name",
    "resolve_data_path",
]
