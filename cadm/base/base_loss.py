from abc import ABC, abstractmethod

import torch


class BaseLoss(ABC, torch.nn.Module):
    def __init__(self):
        super().__init__()

    @abstractmethod
    def forward(self, *inputs):
        pass
