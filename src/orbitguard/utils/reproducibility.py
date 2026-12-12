"""Reproducibility helpers for deterministic CPU execution."""

from __future__ import annotations

import logging
import os
import random

import numpy as np

logger = logging.getLogger(__name__)


def set_global_seed(seed: int = 42) -> None:
    """Set random seeds for Python, NumPy, and PYTHONHASHSEED.

    Args:
        seed: Integer random seed.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    logger.debug("Global random seed set to %d", seed)
