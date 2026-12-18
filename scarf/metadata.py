"""Contains the MetaData class, which is used for storing metadata about cells
and features."""

import re
from typing import List, Iterable, Any, Dict, Tuple, Optional, Union

import numpy as np
import pandas as pd
import polars as pl
import zarr

from .feat_utils import fit_lowess
from .utils import column_name as checked_column_name
from .utils import group_members, logger, member_name
from .writers import create_zarr_obj_array

zarrGroup = zarr.Group

__all__ = ["MetaData"]


def _all_true(bools: np.ndarray) -> np.ndarray:
    """

    Args:
        bools:

    Returns:

    """
    a = bools.sum(axis=0)
    a[a < bools.shape[0]] = 0
    return a.astype(bool)


class MetaData:
    """MetaData class for cells and features.

    This class provides an interface to perform CRUD operations on metadata, saved in the Zarr hierarchy.
    All the changes at the metadata are synchronized on disk.

    Attributes:
        locations: The locations for where the metadata is stored.
        N: The size of the primary data.
        index: A numpy array with the indices of the cells/features.
    """

    def __init__(self, zgrp: zarrGroup):
        """
        Args:
            zgrp: Zarr hierarchy object wherein metadata arrays are saved.
        """
        self.locations: Dict[str, zarrGroup] = {"primary": zgrp}
        self.N = self._get_size(self.locations["primary"], strict_mode=True)
        self.index = np.array(range(self.N))

    def _get_size(self, zgrp: zarrGroup, strict_mode: bool = False) -> int:
        """

        Args:
            zgrp:
            strict_mode:

        Returns:

        """
        sizes, groups = [], []
        for name, node in group_members(zgrp):
            if isinstance(node, zarr.Array):
                sizes.append(node.shape[0])
            else:
                groups.append(name)
        if groups:
            logger.warning(
                f"{zgrp.path} holds groups beside its columns, which are left out: {', '.join(groups)}. A column name "
                f"with a slash makes one. Such a column can still be fetched by its whole name, and "
                f"`drop('{groups[0]}')` deletes the group."
            )
        if len(sizes) > 0:
            if len(set(sizes)) != 1:
                raise ValueError(
                    "ERROR: Metadata table is corrupted. Not all columns are of same length"
                )
            return sizes[0]
        else:
            if strict_mode:
                raise ValueError("Attempted to get size of empty zarr group")
            else:
                return self.N

    @staticmethod
    def _names(zgrp: zarrGroup) -> List[str]:
        """Returns the names of the columns in a location."""
        return [x for x, node in group_members(zgrp) if isinstance(node, zarr.Array)]

    @staticmethod
    def _col_renamer(loc: str, col: str) -> str:
        """

        Args:
            loc:
            col:

        Returns:

        """
        if loc != "primary":
            return f"{loc}_{col}"
        return col

    def _column_map(self) -> Dict[str, Union[str, Tuple[str, str]]]:
        """

        Returns:

        """
        reserved_cols = ["I", "ids", "names"]
        col_map: Dict[str, Union[str, Tuple[str, str]]] = {
            x: "primary" for x in reserved_cols
        }
        for loc, zgrp in self.locations.items():
            for i in self._names(zgrp):
                j = self._col_renamer(loc, i)
                if j in col_map and j not in reserved_cols:
                    logger.warning(
                        f" {i} is duplicate in metadata loc {loc}. This means something has failed "
                        f"upstream. This is quite unexpected. Please report this issue."
                    )
                col_map[j] = (loc, i)
        return col_map

    def _find(self, column: str) -> tuple[str, str] | None:
        """Returns the location of `column` and its name there, or None when it does not exist.

        A column of a location mounted later takes the place of a column of
        the same name before it, as in `_column_map`. Only the groups that can
        hold the column are looked into, which takes one read of metadata in
        each, where listing a group reads the metadata of each of its columns.

        Args:
            column: Name of the column, with the prefix of its location.
        """
        column = member_name(column, "column")
        for loc in reversed(self.locations):
            prefix = f"{loc}_"
            if loc == "primary":
                name = column
            elif column.startswith(prefix) and column.rstrip("/\\") != prefix:
                name = column[len(prefix) :]
            else:
                continue
            if name in self.locations[loc]:
                return loc, name
        return None

    def _get_loc(self, column: str) -> Tuple[str, str]:
        """

        Args:
            column:

        Returns:

        """
        found = self._find(column)
        if found is None:
            raise KeyError(f"{column} does not exist in the metadata columns.")
        return found

    def _get_array(self, column: str) -> zarr.Array:
        """

        Args:
            column:

        Returns:

        """
        loc, col = self._get_loc(column)
        return self.locations[loc][col]  # type: ignore

    def get_dtype(self, column: str) -> np.dtype:
        """Returns the dtype for the given column.

        Args:
            column: Column name of the table.
        """
        return self._get_array(column).dtype

    def _verify_bool(self, key: str) -> bool:
        """Validates if a give table column (parameter 'key') is bool type.

        Args:
            key: Name of the column to query

        Returns: None
        """

        if self.get_dtype(key) != bool:
            raise TypeError(
                "ERROR: `key` should be name of a boolean type column in Metadata table"
            )
        return True

    def mount_location(self, zgrp: zarrGroup, identifier: str) -> None:
        """

        Args:
            zgrp:
            identifier:

        Returns:

        """
        if identifier in self.locations:
            raise ValueError(
                f"ERROR: a location with identifier '{identifier}' already mounted"
            )
        size = self._get_size(zgrp)
        if size != self.N:
            raise ValueError(
                f"ERROR: The index size of the mount location ({size}) is not same as primary ({self.N})"
            )
        new_cols = [self._col_renamer(identifier, x) for x in self._names(zgrp)]
        cols = self.columns
        conflict_names = [x for x in new_cols if x in cols]
        if len(conflict_names) > 0:
            conflict_names = " ".join(conflict_names)
            raise ValueError(
                f"ERROR: These names in location conflict with existing names: {conflict_names}\n. "
                f"Please try with a different identifier value."
            )
        self.locations[identifier] = zgrp

    def unmount_location(self, identifier: str) -> None:
        """

        Args:
            identifier:

        Returns:

        """
        if identifier == "primary":
            raise ValueError("Cannot unmount the primary location")
        if identifier not in self.locations:
            logger.warning(f"{identifier} is not mounted. Nothing to unmount")
            return None
        self.locations.pop(identifier)

    @property
    def columns(self) -> List[str]:
        """

        Returns:

        """
        return list(self._column_map().keys())

    def fetch_all(self, column: str) -> np.ndarray:
        """

        Args:
            column:

        Returns:

        """
        return self._get_array(column)[:]

    def active_index(self, key: str) -> np.ndarray:
        """

        Args:
            key:

        Returns:

        """
        if self._verify_bool(key):
            return self.index[self.fetch_all(key)]
        else:
            raise ValueError(
                "ERROR: Unexpected error when verifying boolean key. Please report this issue"
            )

    def fetch(self, column: str, key: str = "I") -> np.ndarray:
        """Get column values for only valid rows.

        Args:
            column:
            key:

        Returns:
        """

        return self.fetch_all(column)[self.active_index(key)]

    def _save(
        self, column_name: str, values: np.ndarray, location: str = "primary"
    ) -> None:
        """

        Args:
            column_name:
            values:

        Returns:

        """
        if location not in self.locations:
            raise KeyError(
                f"ERROR: '{location}' has not been mounted. Save data request failed!"
            )
        if values.shape != (self.N,):
            raise ValueError(
                f"ERROR: Values are of shape: {values.shape}. Expected shape is: ({self.N},)"
            )
        create_zarr_obj_array(
            self.locations[location], column_name, values, values.dtype
        )
        return None

    def _fill_to_index(
        self, values: np.ndarray, fill_value, key: str, auto_fill_disable: bool = False
    ) -> np.ndarray:
        """Makes sure that the array being added to the table is of the same
        shape. If the array has same shape as the table then the input array is
        added straightaway. It is assumed that the input array is in same order
        as table rows.

        Args:
            values:
            fill_value:
            key:
            auto_fill_disable (bool = False): `fill_value` autocorrection based on dytype is disabled.

        Returns:
        """

        if isinstance(values, np.ndarray) is False:
            values = np.array(values)
        zero_chosen_here = False
        if auto_fill_disable is False:
            if values.dtype == bool:
                fill_value = False
            elif np.issubdtype(values.dtype, np.integer):
                try:
                    if np.isnan(fill_value):
                        if min(values) > -1:
                            fill_value = 0
                            zero_chosen_here = True
                        else:
                            raise ValueError("`fill_value should be an integer value. ")
                except TypeError:
                    raise ValueError("`fill_value should be an interger value. ")

        n = values.shape[0]
        if n == self.N:
            return values
        else:
            self._verify_bool(key)
            k = self.fetch_all(key)
            v_n = k.sum()
            if len(values) != v_n:
                raise ValueError(
                    f"ERROR: `values`  are of incorrect length ({n}). "
                    f" Chosen key ({key}) has {v_n} active rows"
                )
            else:
                dtype = values.dtype
                if zero_chosen_here and (values == 0).any():
                    # An unsigned type cannot hold -1
                    example = -1 if dtype.kind == "i" else np.iinfo(dtype).max
                    raise ValueError(
                        f"ERROR: `values` hold 0, which the rows that `{key}` leaves out would get too. "
                        f"Please provide a `fill_value` that marks them, such as {example}."
                    )
                if dtype.kind in "US":
                    # Wide enough for the fill value, which would be cut to the width of `values`
                    fill = np.array([str(fill_value)]).astype(dtype.kind)
                    dtype = np.promote_types(dtype, fill.dtype)
                a = np.empty(self.N, dtype=dtype)
                a[k] = values
                a[~k] = fill_value
                return a

    def get_index_by(
        self, value_targets: List[Any], column: str, key: Optional[str] = None
    ) -> np.ndarray:
        """

        Args:
            value_targets:
            column:
            key:
        Returns:

        """
        if isinstance(value_targets, Iterable) and not isinstance(value_targets, str):
            if key is None:
                values = self.fetch_all(column)
            else:
                values = self.fetch(column, key)
            value_map = {}
            for n, x in enumerate(values):
                x = x.upper()
                if x not in value_map:
                    value_map[x] = []
                value_map[x].append(n)
            ret_val = []
            missing_count = 0
            for i in value_targets:
                i = i.upper()
                if i in value_map:
                    ret_val.extend(value_map[i])
                else:
                    missing_count += 1
            if missing_count > 0:
                logger.warning(
                    f"{missing_count} values were not found in the table column {column}"
                )
            return np.array(ret_val)
        else:
            raise TypeError("ERROR: Please provide the `value_targets` as list")

    def index_to_bool(self, idx: np.ndarray, invert: bool = False) -> np.ndarray:
        """

        Args:
            idx:
            invert:

        Returns:

        """
        a = np.zeros(self.N, dtype=bool)
        if len(idx) > 0:
            a[idx] = True
        if invert:
            a = ~a
        return a

    def insert(
        self,
        column_name: str,
        values: Union[np.ndarray, List],
        fill_value: Any = np.nan,
        key: str = "I",
        overwrite: bool = False,
        location: str = "primary",
        force: bool = False,
    ) -> None:
        """Insert a column into the table.

        Args:
            column_name (str): Name of column to modify. It must not hold a slash.
            values (np.array): Values the column should contain.
            fill_value (Any = np.nan): Value to fill unassigned slots with. By default, these are NaN, 'nan' in a
                        column of text, False in a boolean one and 0 in one of integers, unless 0 is one of the values.
            key (str = 'I'):
            overwrite (bool = False): Should function overwrite column if it already exists?
            location (str = 'primary'):
            force (bool = False): Enforce change to column, even if column is a protected column name ('I' or 'ids').

        Returns:
            None
        """
        column_name = checked_column_name(column_name, "column_name")
        col = self._col_renamer(location, column_name)
        if col in ["I", "ids"] and force is False:
            raise ValueError(
                f"ERROR: {col} is a protected column name in MetaData class."
            )
        if overwrite is False and self._find(col) is not None:
            raise ValueError(
                f"ERROR: {col} already exists. Please set `overwrite` to True to overwrite."
            )
        if isinstance(values, list):
            logger.debug(
                "'values' parameter is of `list` type and not `np.ndarray` as expected. The correct dtype "
                "may not be assigned to the column"
            )
        v = self._fill_to_index(np.array(values), fill_value, key)
        self._save(column_name, v, location=location)
        return None

    def update_key(self, values: np.ndarray, key: str) -> None:
        """Modify a column in the metadata table, specified with `key`.

        Args:
            values: The values to update the column with.
            key: Which column in the metadata table to update.

        Returns:
            None
        """
        v = self._fill_to_index(values, False, key)
        v = _all_true(np.array([v, self.fetch_all(key)]))
        self._save(key, v)
        return None

    def reset_key(self, key: str) -> None:
        """

        Args:
            key:

        Returns:

        """
        values = np.array([True for _ in range(self.N)]).astype(bool)
        self._save(key, values)
        return None

    def drop(self, column: str) -> None:
        """

        Args:
            column:

        Returns:

        """
        if column in ["I", "ids", "names"]:
            raise ValueError(
                f"ERROR: {column} is a protected name in MetaData class. Cannot be deleted"
            )
        # noinspection PyUnusedLocal
        loc, col = self._get_loc(column)
        del self.locations[loc][col]
        return None

    def sift(
        self,
        column: str,
        min_v: float = -np.inf,
        max_v: float = np.inf,
        keep_bounds: bool = False,
    ) -> np.ndarray:
        """

        Args:
            column:
            min_v:
            max_v:
            keep_bounds:

        Returns:

        """
        values = self.fetch_all(column)
        if keep_bounds:
            return (values >= min_v) & (values <= max_v)
        else:
            return (values > min_v) & (values < max_v)

    def multi_sift(
        self,
        columns: List[str],
        lows: Iterable,
        highs: Iterable,
        keep_bounds: bool = False,
    ) -> np.ndarray:
        """

        Args:
            columns:
            lows:
            highs:
            keep_bounds:

        Returns:

        """
        ret_val = _all_true(
            np.array(
                [
                    self.sift(i, j, k, keep_bounds=keep_bounds)
                    for i, j, k in zip(columns, lows, highs)
                ]
            )
        )
        return ret_val

    def head(self, n: int = 5) -> pd.DataFrame:
        """

        Args:
            n:

        Returns:

        """
        df = pd.DataFrame({x: self.fetch_all(x)[:n] for x in self.columns})
        return df

    def to_pandas_dataframe(
        self, columns: List[str], key: Optional[str] = None
    ) -> pd.DataFrame:
        """Returns the requested columns as a Pandas dataframe, sorted on
        key."""
        valid_cols = self.columns
        df = pd.DataFrame({x: self.fetch_all(x) for x in columns if x in valid_cols})
        if key is not None:
            df = df.reindex(self.active_index(key))
        return df

    def to_polars_dataframe(
        self, columns: List[str], key: Optional[str] = None
    ) -> pl.DataFrame:  
        """Returns the requested columns as a Polars DataFrame, sorted on
        key."""
        valid_cols = self.columns
        df = pl.DataFrame({x: self.fetch_all(x) for x in columns if x in valid_cols})
        if key is not None:
            df = df[self.active_index(key)]
        return df

    def grep(self, pattern: str, only_valid=False) -> List[str]:
        """Finds the names that a regular expression matches.

        The pattern is matched from the start of each name and ignores case.
        The pattern is used as given, so escapes such as `\\d` keep their meaning.

        Args:
            pattern: A regular expression.
            only_valid: If True, only the names that are active under key `I` are searched.

        Returns:
            The matched names in upper case, sorted and without duplicates.
        """
        names = self.fetch_all("names")
        if only_valid:
            names = names[self.active_index("I")]
        regex = re.compile(pattern, re.IGNORECASE)
        return sorted({x.upper() for x in names if regex.match(x) is not None})

    def remove_trend(
        self,
        x: str,
        y: str,
        n_bins: int = 200,
        lowess_frac: float = 0.1,
        fill_value: float = 0,
    ) -> np.ndarray:
        """

        Args:
            x:
            y:
            n_bins:
            lowess_frac:
            fill_value:

        Returns:

        """
        a = self.fetch(x).astype(float)
        b = self.fetch(y).astype(float)
        idx = a > 0
        c = fit_lowess(
            a[idx],
            b[idx],
            n_bins,
            lowess_frac,
        )
        ret_val = np.repeat(fill_value, len(a)).astype(float)
        ret_val[idx] = c
        return ret_val

    def __repr__(self):
        return f"MetaData of {self.fetch_all('I').sum()}({self.N}) elements"
