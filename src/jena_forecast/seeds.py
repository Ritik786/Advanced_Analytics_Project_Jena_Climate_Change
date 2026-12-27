"""Fixed seeds (spec: testing-and-quality, "Fixed seeds").

`set_seeds` seeds Python `random`, numpy's global generator and PyTorch (CPU and
all GPUs) from config.SEED. PyTorch is seeded only if it is already imported: it
is loaded with the Chronos-2 and RPT-1 models, which call `set_seeds` after
loading. LightGBM gets the seed through `random_state=config.SEED`.
"""

from __future__ import annotations

import random
import sys

import numpy as np

from jena_forecast import config


def set_seeds(seed: int = config.SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch = sys.modules.get("torch")
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
