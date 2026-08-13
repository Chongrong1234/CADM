from abc import ABC, abstractmethod


class BaseDataset(ABC):
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    @abstractmethod
    def build(self, mode: str = "train", transform=None):
        pass

    @property
    @abstractmethod
    def num_class(self):
        pass

    @property
    @abstractmethod
    def info(self):
        pass
