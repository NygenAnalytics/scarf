from typing import Any

import numpy as np


def has_duplicates(values: Any) -> bool:
    """Return whether a one-dimensional array repeats a value.

    Sorting and comparing neighbors stays fast where ``np.unique`` is slow on
    many distinct integers; increasing values skip the sort.
    """
    array = np.asarray(values)
    if array.size < 2:
        return False
    ordered = array if np.all(array[1:] > array[:-1]) else np.sort(array)
    return bool(np.any(ordered[1:] == ordered[:-1]))
