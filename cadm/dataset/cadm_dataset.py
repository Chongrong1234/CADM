from base import BaseDataset
from registry import DATASET

from .data import dataset_info, load_dataset

@DATASET.register("cifar10")
@DATASET.register("cifar-10")
@DATASET.register("cifar100")
@DATASET.register("cifar-100")
@DATASET.register("svhn")
@DATASET.register("tinyimagenet")
@DATASET.register("tiny-imagenet-200")
@DATASET.register("mnist")
@DATASET.register("cadm_dataset")
class CADMDatasetBuilder(BaseDataset):
    def __init__(self, dataset_name: str = "CIFAR10", data_path: str = "./data",
                 synthetic: bool = False, **kwargs):
        super().__init__(dataset_name=dataset_name, data_path=data_path,
                         synthetic=synthetic, **kwargs)
        self.name = dataset_name
        self.data_path = data_path
        self.synthetic = synthetic
        self._built = None

    def _ensure(self):
        if self._built is None:
            self._built = load_dataset(self.name, self.data_path, synthetic=self.synthetic)
        return self._built

    def build(self, mode: str = "train", transform=None):
        channel, im_size, num_classes, class_names, mean, std, dst_train, dst_test = self._ensure()
        if mode == "train":
            return dst_train
        if mode == "test":
            return dst_test
        raise ValueError(f"mode must be 'train' or 'test', got {mode!r}")

    @property
    def num_class(self):
        return int(self._ensure()[2])

    @property
    def info(self):
        channel, im_size, num_classes, class_names, mean, std, dst_train, dst_test = self._ensure()
        return dataset_info(self.name, channel, im_size, num_classes, class_names)
