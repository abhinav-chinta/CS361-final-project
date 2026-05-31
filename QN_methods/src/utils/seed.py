from __future__ import annotations

import os
import random

import torch


def set_seed(seed: int) -> None:
    """Best-effort reproducibility seeding for CPU experiments."""

    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # These flags can slow things down, but help determinism.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
