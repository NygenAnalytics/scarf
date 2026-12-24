"""The T and B cell receptor chains of each cell, which `DataStore.add_receptors` stores beside the cell table.

CyteArc reads the contig files and ranks the chains of each cell: up to two of each arm fill its slots `VJ_1`,
`VJ_2`, `VDJ_1` and `VDJ_2`. The group `receptors` keeps CyteArc's table of the cells in the order of the cell table.
A text column is stored as codes into the list of its values, -1 where it is missing. The four slots of a field share
one array of four columns and one list of values. Flags are stored as they are, and counts as int32 with -1 where
missing.
"""

from typing import Any

import numpy as np
import pandas as pd
import zarr

from .stored_results import digest, find_result, new_result
from .utils import logger, member_names, set_attrs
from .writers import create_zarr_obj_array

GROUP = "receptors"
# The columns of the cell table that an import writes
LABELS = ("receptor_type", "receptor_subtype", "chain_pairing")
# The end of the name of the array that holds the values of a text column
VALUES = "_values"


def _slots() -> tuple[str, ...]:
    from cytearc.repertoire import SLOTS

    return tuple(SLOTS)


def _is_text(column: pd.Series) -> bool:
    return isinstance(column.dtype, pd.CategoricalDtype)


def _text_codes(columns: list[pd.Series]) -> tuple[np.ndarray, np.ndarray]:
    """Returns the codes of categorical columns, one column of codes for each, and their shared categories.

    Raises:
        ValueError: If the columns have different categories, as the slots of a field in CyteArc's table do not.
    """
    values = columns[0].cat.categories
    if any(not x.cat.categories.equals(values) for x in columns[1:]):
        raise ValueError(
            f"The columns {', '.join(str(x.name) for x in columns)} of the receptors have different values. "
            f"CyteArc gives the slots of a field one set of values."
        )
    codes = np.column_stack([x.cat.codes.to_numpy() for x in columns])
    return codes.astype(np.int32), np.asarray(values, dtype=str)


def _numbers(column: pd.Series) -> np.ndarray:
    """Returns flags as they are, and counts as int32 with -1 where missing.

    Raises:
        TypeError: If the column holds other values, which CyteArc's table of the cells does not.
    """
    if pd.api.types.is_bool_dtype(column.dtype) and not column.isna().any():
        return column.to_numpy(dtype=bool)
    if pd.api.types.is_integer_dtype(column.dtype):
        return column.to_numpy(dtype=np.int64, na_value=-1).astype(np.int32)
    raise TypeError(
        f"The column {column.name} of the receptors holds {column.dtype} values, and categorical text, flags or "
        f"counts are expected"
    )


def table_layout(table: pd.DataFrame) -> dict[str, Any]:
    """Returns the columns of a table of cells in their order, those of each cell, and the slots of each field."""
    slots = _slots()
    fields: dict[str, list[str]] = {}
    cells = []
    for column in table.columns:
        slot = next((x for x in slots if column.startswith(f"{x}_")), None)
        if slot is None:
            cells.append(column)
        else:
            fields.setdefault(column[len(slot) + 1 :], []).append(slot)
    return {"columns": list(table.columns), "cells": cells, "fields": fields}


def write_receptors(
    parent: zarr.Group,
    table: pd.DataFrame,
    made_from: dict[str, Any],
    attributes: dict[str, Any],
) -> None:
    """Stores the receptors of the cells, whose rows are in the order of the cell table.

    Args:
        parent: The group of the cell table's workspace.
        table: One row for each cell of the store, as CyteArc's `ImmuneReceptors.cells` holds it.
        made_from: The files and settings that the receptors were read from, and the digest of the cells' IDs.
        attributes: Other attributes of the group, such as the counts of the import.
    """
    layout = table_layout(table)
    slots = _slots()
    with new_result(parent, GROUP, made_from) as group:
        set_attrs(group, {**attributes, "layout": layout, "clonotype_columns": []})
        for name in layout["cells"]:
            column = table[name]
            if _is_text(column):
                codes, values = _text_codes([column])
                create_zarr_obj_array(group, name, codes[:, 0], np.int32)
                create_zarr_obj_array(group, f"{name}{VALUES}", values, values.dtype)
            else:
                values = _numbers(column)
                create_zarr_obj_array(group, name, values, values.dtype)
        for field, present in layout["fields"].items():
            columns = [table[f"{slot}_{field}"] for slot in present]
            if _is_text(columns[0]):
                found, values = _text_codes(columns)
                create_zarr_obj_array(group, f"{field}{VALUES}", values, values.dtype)
            else:
                found = np.column_stack([_numbers(x) for x in columns])
            # A slot without the field is empty
            stored = np.full((len(table), len(slots)), -1, dtype=found.dtype)
            stored[:, [slots.index(x) for x in present]] = found
            create_zarr_obj_array(group, field, stored, stored.dtype)


def stored_receptors(parent: zarr.Group, ids: np.ndarray) -> Any:
    """Returns the receptors that `add_receptors` stored for these cells.

    Raises:
        KeyError: If the store holds no receptors.
        RuntimeError: If an import stopped before it stored them all.
        ValueError: If they were stored for other cells than the store holds now.
    """
    group = find_result(parent, GROUP)
    if group is None:
        if GROUP in parent:
            raise RuntimeError(
                "The receptors are incomplete: an import stopped before it finished. Run `add_receptors` again."
            )
        raise KeyError(
            "ERROR: The store holds no receptors. Please run `add_receptors` first"
        )
    if group.attrs["made_from"].get("cells") != digest(ids):
        raise ValueError(
            "The receptors were stored for other cells than the store holds now, as when the cell table is "
            "replaced. Run `add_receptors` again with `overwrite=True`."
        )
    return group


def receptor_table(group: Any, rows: np.ndarray, ids: np.ndarray) -> pd.DataFrame:
    """Returns the table of the cells at the positions `rows`, as `write_receptors` was given it.

    Text columns are categorical over the values of their field, and counts are missing where a slot is empty.
    """
    layout = group.attrs["layout"]
    slots = _slots()
    # The type of each text column, made once: pandas checks the values of a type when it is made
    dtypes = {
        name: pd.CategoricalDtype(pd.Index(group[f"{name}{VALUES}"][:], dtype=object))
        for name in [*layout["cells"], *layout["fields"]]
        if f"{name}{VALUES}" in group
    }
    table: dict[str, Any] = {}
    for name in layout["cells"]:
        codes = group[name][:][rows]
        table[name] = (
            pd.Categorical.from_codes(codes, dtype=dtypes[name])
            if name in dtypes
            else codes
        )
    for field, present in layout["fields"].items():
        stored = group[field][:][rows]
        for slot in present:
            codes = stored[:, slots.index(slot)]
            # Counts of an empty slot are missing
            table[f"{slot}_{field}"] = (
                pd.Categorical.from_codes(codes, dtype=dtypes[field])
                if field in dtypes
                else pd.arrays.IntegerArray(codes.astype(np.int64), codes < 0)
            )
    return pd.DataFrame(table, index=pd.Index(ids[rows], name="ids"))[layout["columns"]]


def note_clonotype_columns(group: zarr.Group, names: list[str]) -> None:
    """Records cell columns that clonotypes wrote from these receptors, which a new import drops."""
    former: list[str] = list(group.attrs.get("clonotype_columns", []))  # type: ignore[arg-type]
    set_attrs(
        group, {"clonotype_columns": former + [x for x in names if x not in former]}
    )


def copy_receptors(
    source: zarr.Group, target: zarr.Group, rows: np.ndarray, ids: np.ndarray
) -> None:
    """Copies the receptors of the cells at the positions `rows` of `source` to the workspace group `target`.

    Args:
        source: The workspace group that holds the receptors, if it holds any.
        target: The workspace group of the new cell table.
        rows: The positions of the cells that the new cell table holds, in its order.
        ids: The IDs of the cells of the new cell table.
    """
    stored = find_result(source, GROUP)
    if stored is None:
        if GROUP in source:
            logger.warning(
                "The receptors are not copied, because their import stopped before it finished. Run "
                "`add_receptors` on the new store."
            )
        return
    layout = stored.attrs["layout"]
    per_cell = {*layout["cells"], *layout["fields"]}
    made_from = {**stored.attrs["made_from"], "cells": digest(ids)}
    attributes = {
        k: v for k, v in stored.attrs.items() if k not in ("made_from", "run")
    }
    with new_result(target, GROUP, made_from) as group:
        set_attrs(group, attributes)
        for name in member_names(stored):
            # The lists of values are copied whole, so that the codes keep their meaning
            values = stored[name][:][rows] if name in per_cell else stored[name][:]
            create_zarr_obj_array(group, name, values, values.dtype)
