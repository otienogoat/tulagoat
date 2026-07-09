"""
utils.py
--------

Utility functions shared across the project.
"""

from pathlib import Path
import random

import numpy as np
import torch


def set_seed(seed=42):
    """
    Make experiments reproducible.
    """

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True

    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------

def get_device():

    """
    Return CUDA if available.
    """

    return torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )


# ---------------------------------------------------------

def count_parameters(model):
    """
    Count trainable parameters.
    """

    return sum(

        p.numel()

        for p in model.parameters()

        if p.requires_grad

    )


# ---------------------------------------------------------

def save_checkpoint(model, path):

    Path(path).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.save(
        model.state_dict(),
        path
    )


# ---------------------------------------------------------

def load_checkpoint(model, path, device):

    model.load_state_dict(

        torch.load(
            path,
            map_location=device
        )

    )

    return model


# ---------------------------------------------------------

class AverageMeter:
    """
    Computes running average.
    """

    def __init__(self):

        self.reset()

    def reset(self):

        self.sum = 0

        self.count = 0

        self.avg = 0

    def update(self, value, n=1):

        self.sum += value * n

        self.count += n

        self.avg = self.sum / self.count