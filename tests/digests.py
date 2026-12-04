"""Reference digests that hold on every supported platform and Python version.

The last bits of ``sin``/``atan``/``sum`` differ between glibc, the Windows UCRT and CPython releases, so reference
values are compared after rounding.  Bit-exact comparisons belong between two results of the same process.
"""

from __future__ import annotations

from dataclasses import fields, is_dataclass
from enum import Enum
import hashlib

import numpy as np


def _rounded(value: object) -> object:
    if is_dataclass(value):
        return tuple((item.name, _rounded(getattr(value, item.name))) for item in fields(value))
    if isinstance(value, (tuple, list)):
        return tuple(_rounded(item) for item in value)
    if isinstance(value, dict):
        return tuple((_rounded(key), _rounded(item)) for key, item in value.items())
    if isinstance(value, np.ndarray):
        return (value.shape, _rounded(value.tolist()))
    if isinstance(value, Enum):
        return value.name
    if isinstance(value, (float, np.floating)):
        return round(float(value), 6) + 0.0  # + 0.0 turns -0.0 into 0.0
    if isinstance(value, np.generic):
        return value.item()
    return value


def rounded_sha256(value: object) -> str:
    return hashlib.sha256(repr(_rounded(value)).encode("utf-8")).hexdigest()
