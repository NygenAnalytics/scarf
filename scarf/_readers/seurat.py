import os
import re
import shutil
import sqlite3
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast, overload

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import issparse, vstack

from ._rds import (
    R_INT_NA,
    AltRepValue,
    LazyAtomicVector,
    LazyStringVector,
    PairValue,
    RdsClosedError,
    RdsDocument,
    RdsLimits,
    RNode,
    RType,
    get_attribute,
    get_slot,
    iter_attributes,
    open_rds,
    symbol_name,
)
from ._seurat import (
    CellBindMatrixSource,
    DEFAULT_LIMITS,
    FragmentSource,
    LayerPlacement,
    LayerStitchMatrixSource,
    MatrixBlock,
    MatrixSource,
    MatrixSourceError,
    MemoryEstimate,
    SourceLimits,
    UnsupportedMatrixOperation,
    fragment_source_from_slots,
    matrix_source_from_slots,
)
from ._seurat.sources import _index_runs
from ._seurat.sources import _value_bound as _value_bound


_VECTOR_BLOCK_SIZE = 65_536
_MATRIX_PARAMETER_SLOTS = frozenset(
    {"Rvalue", "active_transforms", "col_params", "row_params"}
)
# Slots whose values the matrix factory resolves as matrix sources.
_MATRIX_INPUT_SLOTS = frozenset(
    {"left", "mask", "mat", "matrix", "matrix_list", "right", "seed", "seeds"}
)
_SAFE_DELAYED_PRIMITIVES = frozenset(
    {
        "!",
        "!=",
        "%%",
        "%/%",
        "&",
        "*",
        "+",
        "-",
        "/",
        "<",
        "<=",
        "==",
        ">",
        ">=",
        "^",
        "abs",
        "acos",
        "acosh",
        "asin",
        "asinh",
        "atan",
        "atanh",
        "ceiling",
        "cos",
        "cosh",
        "exp",
        "expm1",
        "floor",
        "identity",
        "is.finite",
        "is.infinite",
        "is.na",
        "is.nan",
        "log",
        "log10",
        "log1p",
        "log2",
        "pmax",
        "pmin",
        "round",
        "sign",
        "sin",
        "sinh",
        "sqrt",
        "tan",
        "tanh",
        "trunc",
        "|",
    }
)
_ROOT_IMPORTED_SLOTS = frozenset(
    {"active.assay", "active.ident", "assays", "class", "meta.data", "reductions"}
)
_ROOT_IGNORED_SLOTS = frozenset(
    {
        "commands",
        "graphs",
        "images",
        "misc",
        "neighbors",
        "tools",
    }
)
# R stores NULL in an S4 slot as this symbol.
_PSEUDO_NULL = "\x01NULL\x01"
# bit64 stores integer64 values in R doubles; NA is the smallest int64.
_INTEGER64_NA = int(np.iinfo(np.int64).min)
# Classes of atomic metadata columns whose values import by their storage
# type without a notice.
_PLAIN_COLUMN_CLASSES = frozenset(
    {"AsIs", "character", "double", "integer", "logical", "numeric"}
)
# Classes that decide how metadata decoding reads a column's values.
_INTERPRETED_CLASSES = frozenset({"Date", "POSIXct", "factor", "integer64"})
# Dates and date-times that ISO 8601 text can hold: years 1 to 9999.
_DATE_DAYS = (-719_162, 2_932_896)
_DATETIME_SECONDS = (-62_135_596_800, 253_402_300_799)
_TSNE_KEY = re.compile(r"t[-._]?sne")
ReductionRole = Literal["umap", "tsne", "coordinates"]


class SeuratImportError(ValueError):
    def __init__(
        self,
        message: str,
        *,
        object_path: str,
        code: str,
        context: Mapping[str, Any] | None = None,
    ) -> None:
        self.message = message
        self.objectPath = object_path
        self.code = code
        self.context = dict(context or {})
        super().__init__(f"{message} at {object_path} [{code}]")

    def __reduce__(self) -> tuple[Any, tuple[Any, ...], dict[str, Any]]:
        return (
            _restore_seurat_import_error,
            (type(self), self.message, self.objectPath, self.code, self.context),
            self.__dict__,
        )


def _restore_seurat_import_error(
    error_type: type[SeuratImportError],
    message: str,
    object_path: str,
    code: str,
    context: Mapping[str, Any],
) -> SeuratImportError:
    return error_type(message, object_path=object_path, code=code, context=context)


@dataclass(frozen=True, slots=True)
class SeuratDiagnostic:
    code: str
    message: str
    objectPath: str
    context: dict[str, Any]

    @classmethod
    def from_error(cls, error: SeuratImportError) -> "SeuratDiagnostic":
        return cls(
            code=error.code,
            message=error.message,
            objectPath=error.objectPath,
            context=dict(error.context),
        )


@dataclass(frozen=True, slots=True)
class SeuratNotice:
    code: str
    message: str
    objectPath: str
    context: dict[str, Any]


@dataclass(frozen=True, slots=True)
class SeuratItemInspection:
    """What one assay, reduction, or metadata table of a Seurat object holds.

    ``assayUsed`` and ``role`` describe an importable reduction: the assay it
    was computed on and whether it imports as a display embedding
    (``displayEmbedding``) or as graph coordinates (``graphCoordinates``).
    They are None for other items.
    """

    name: str
    importable: bool
    sourceClass: str | None
    dimensions: tuple[int, ...] | None
    objectPath: str
    dtype: str | None = None
    backend: str | None = None
    memoryEstimate: MemoryEstimate | None = None
    blockingDiagnostic: SeuratDiagnostic | None = None
    notices: tuple[SeuratNotice, ...] = ()
    assayUsed: str | None = None
    role: str | None = None


@dataclass(frozen=True, slots=True)
class SeuratInspectResult:
    source: str
    sourceDigest: str
    payloadDigest: str
    compression: str
    activeAssay: str
    nCells: int
    assays: tuple[SeuratItemInspection, ...]
    reductions: tuple[SeuratItemInspection, ...]
    cellMetadata: SeuratItemInspection
    activeIdentity: SeuratItemInspection
    notices: tuple[SeuratNotice, ...] = ()

    def assay(self, name: str) -> SeuratItemInspection:
        for item in self.assays:
            if item.name == name:
                return item
        raise KeyError(name)

    def reduction(self, name: str) -> SeuratItemInspection:
        for item in self.reductions:
            if item.name == name:
                return item
        raise KeyError(name)


@dataclass(frozen=True, slots=True)
class SeuratColumnBlock:
    values: NDArray[Any] | tuple[str | bytes | None, ...]
    missing: NDArray[np.bool_]


@dataclass(frozen=True, slots=True)
class _CachedLayerSpec:
    assay: str
    layer: str
    path: str
    sourceClass: str
    package: str
    loader: str
    objectPath: str


def _parse_cache_loader_list(value: str, *, object_path: str) -> tuple[str, ...]:
    result: list[str] = []
    index = 0
    while index < len(value):
        while index < len(value) and value[index].isspace():
            index += 1
        if index >= len(value) or value[index] not in {"'", '"'}:
            raise _error(
                "SaveSeuratRds composite loader contains an invalid string list",
                object_path=object_path,
                code="unsupported_sidecar_cache_recipe",
            )
        quote = value[index]
        index += 1
        characters: list[str] = []
        while index < len(value) and value[index] != quote:
            character = value[index]
            if character == "\\":
                index += 1
                if index >= len(value) or value[index] not in {quote, "\\"}:
                    raise _error(
                        "SaveSeuratRds composite loader uses an unsupported escape",
                        object_path=object_path,
                        code="unsupported_sidecar_cache_recipe",
                    )
                character = value[index]
            characters.append(character)
            index += 1
        if index >= len(value):
            raise _error(
                "SaveSeuratRds composite loader has an unterminated string",
                object_path=object_path,
                code="unsupported_sidecar_cache_recipe",
            )
        index += 1
        result.append("".join(characters))
        while index < len(value) and value[index].isspace():
            index += 1
        if index == len(value):
            break
        if value[index] != ",":
            raise _error(
                "SaveSeuratRds composite loader string list is malformed",
                object_path=object_path,
                code="unsupported_sidecar_cache_recipe",
            )
        index += 1
    if not result:
        raise _error(
            "SaveSeuratRds composite loader has no leaf recipes",
            object_path=object_path,
            code="unsupported_sidecar_cache_recipe",
        )
    return tuple(result)


class SeuratStringVector(Sequence[str]):
    """Validated identifiers read from an RDS character vector in bounded blocks.

    The vector may be serialized as ALTREP, such as a wrapped or deferred
    string vector.
    """

    def __init__(
        self,
        values: "_StringValues",
        document: RdsDocument,
        *,
        object_path: str,
    ) -> None:
        self._values = values
        self._document = document
        self.objectPath = object_path

    def __len__(self) -> int:
        return len(self._values)

    def read_block(self, start: int, stop: int) -> tuple[str, ...]:
        if self._document.closed:
            raise RdsClosedError("RDS document is closed", path=self.objectPath)
        if start < 0 or stop < start or stop > len(self):
            raise IndexError(
                f"identifier window [{start}, {stop}) is outside [0, {len(self)})"
            )
        return _identifier_texts(
            self._values.read_block(start, stop),
            object_path=self.objectPath,
            start=start,
        )

    def __iter__(self) -> Iterator[str]:
        for start in range(0, len(self), _VECTOR_BLOCK_SIZE):
            yield from self.read_block(
                start, min(len(self), start + _VECTOR_BLOCK_SIZE)
            )

    @overload
    def __getitem__(self, key: int) -> str: ...

    @overload
    def __getitem__(self, key: slice) -> tuple[str, ...]: ...

    def __getitem__(self, key: int | slice) -> str | tuple[str, ...]:
        if isinstance(key, slice):
            start, stop, step = key.indices(len(self))
            if step == 1:
                return self.read_block(start, max(start, stop))
            return tuple(self[index] for index in range(start, stop, step))
        index = key + len(self) if key < 0 else key
        if index < 0 or index >= len(self):
            raise IndexError("identifier index out of range")
        return self.read_block(index, index + 1)[0]

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, Sequence)
            and not isinstance(other, str | bytes)
            and _identifiers_equal(self, other)
        )


class SeuratMembership:
    def __init__(
        self,
        length: int,
        positions: NDArray[np.int64] | None = None,
    ) -> None:
        self._length = int(length)
        if self._length < 0:
            raise ValueError("membership length cannot be negative")
        if positions is None:
            self._positions = None
            return
        normalized = np.asarray(positions, dtype=np.int64)
        if normalized.ndim != 1:
            raise ValueError("membership positions must be one-dimensional")
        if normalized.size and (
            int(normalized.min()) < 0 or int(normalized.max()) >= self._length
        ):
            raise ValueError("membership position is out of range")
        if normalized.size > 1 and np.any(normalized[1:] <= normalized[:-1]):
            normalized = np.sort(normalized)
            if np.any(normalized[1:] == normalized[:-1]):
                raise ValueError("membership positions contain duplicates")
        if normalized.size == self._length:
            self._positions = None
        else:
            self._positions = normalized

    @property
    def allIncluded(self) -> bool:
        return self._positions is None

    def __len__(self) -> int:
        return self._length

    def read_block(self, start: int, stop: int) -> NDArray[np.bool_]:
        if start < 0 or stop < start or stop > len(self):
            raise IndexError(
                f"membership window [{start}, {stop}) is outside [0, {len(self)})"
            )
        if self._positions is None:
            return np.ones(stop - start, dtype=np.bool_)
        result = np.zeros(stop - start, dtype=np.bool_)
        left = int(np.searchsorted(self._positions, start, side="left"))
        right = int(np.searchsorted(self._positions, stop, side="left"))
        result[self._positions[left:right] - start] = True
        return result


class _CompactSequence:
    """Block-readable R compact integer or real sequence (ALTREP)."""

    def __init__(
        self,
        length: int,
        first: float,
        step: float,
        dtype: np.dtype[Any],
    ) -> None:
        self._length = length
        self._first = first
        self._step = step
        self.dtype = dtype

    def __len__(self) -> int:
        return self._length

    @property
    def nbytes(self) -> int:
        return self._length * self.dtype.itemsize

    def read_block(self, start: int, stop: int) -> NDArray[Any]:
        if start < 0 or stop < start or stop > self._length:
            raise IndexError(
                f"sequence window [{start}, {stop}) is outside [0, {self._length})"
            )
        offsets = np.arange(start, stop, dtype=np.float64)
        return np.asarray(self._first + self._step * offsets).astype(self.dtype)

    def __getitem__(self, index: int) -> Any:
        return self.read_block(index, index + 1)[0]


class _DeferredIntegerStrings:
    """Block-readable ``as.character`` view of an integer vector (ALTREP)."""

    def __init__(self, values: "LazyAtomicVector | _CompactSequence") -> None:
        self._values = values

    def __len__(self) -> int:
        return len(self._values)

    def read_block(self, start: int, stop: int) -> tuple[str | None, ...]:
        return tuple(
            None if value == R_INT_NA else str(value)
            for value in self._values.read_block(start, stop).tolist()
        )

    def __getitem__(self, index: int) -> str | None:
        return self.read_block(index, index + 1)[0]


def _r_double_text(value: float, scipen: int) -> str:
    """Format a double as R's ``as.character`` does.

    R writes the fewest significant digits, at most 15, that give the value to
    15 significant digits, in fixed notation unless scientific notation is
    narrower by more than ``scipen`` characters, R's ``scipen`` option.
    """
    if np.isnan(value):
        return "NaN"
    if np.isinf(value):
        return "Inf" if value > 0 else "-Inf"
    if value == 0:
        return "0"
    mantissa, exponent = f"{abs(value):.14e}".split("e")
    significant = len(mantissa.replace(".", "").rstrip("0"))
    power = int(exponent)
    negative = int(value < 0)
    decimals = max(0, significant - power - 1)
    fixed_width = negative + max(power, 0) + 1 + (decimals + 1 if decimals else 0)
    scientific_width = (
        negative + significant + int(significant > 1) + (4 if abs(power) < 100 else 5)
    )
    if fixed_width <= scientific_width + scipen:
        return f"{value:.{decimals}f}"
    return f"{value:.{significant - 1}e}"


def _r_na_reals(values: NDArray[np.float64]) -> NDArray[np.bool_]:
    """Return which doubles are R's ``NA_real_``, the NaN with low word 1954."""
    words = np.ascontiguousarray(values, dtype=np.float64).view(np.uint64)
    return np.asarray(
        np.isnan(values) & ((words & np.uint64(0xFFFFFFFF)) == np.uint64(1954)),
        dtype=np.bool_,
    )


class _DeferredRealStrings:
    """Block-readable ``as.character`` view of a double vector (ALTREP).

    R stores the ``scipen`` option with the vector and formats each element
    when it is read; ``NA`` reads as missing and ``NaN`` as the text ``"NaN"``.
    """

    def __init__(
        self,
        values: "LazyAtomicVector | _CompactSequence",
        *,
        scipen: int,
    ) -> None:
        self._values = values
        self._scipen = scipen

    def __len__(self) -> int:
        return len(self._values)

    def read_block(self, start: int, stop: int) -> tuple[str | None, ...]:
        values = np.asarray(self._values.read_block(start, stop), dtype=np.float64)
        return tuple(
            None if missing else _r_double_text(value, self._scipen)
            for value, missing in zip(
                values.tolist(), _r_na_reals(values).tolist(), strict=True
            )
        )

    def __getitem__(self, index: int) -> str | None:
        return self.read_block(index, index + 1)[0]


class _Integer64Values:
    """Block-readable bit64 ``integer64`` values, which R stores in doubles."""

    def __init__(self, values: LazyAtomicVector) -> None:
        self._values = values
        self.dtype = np.dtype(np.int64)

    def __len__(self) -> int:
        return len(self._values)

    def read_block(self, start: int, stop: int) -> NDArray[np.int64]:
        return self._values.read_block(start, stop).view(np.int64)


def _temporal_block(
    values: "LazyAtomicVector | _CompactSequence",
    start: int,
    stop: int,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Return a window of R day or second counts and which of them are missing."""
    raw = values.read_block(start, stop)
    if raw.dtype.kind == "f":
        missing = ~np.isfinite(raw)
    else:
        missing = raw == R_INT_NA
    return np.where(missing, 0.0, raw.astype(np.float64)), missing


class _DateStrings:
    """Block-readable ISO 8601 text of R ``Date`` values, days since 1970."""

    def __init__(self, values: "LazyAtomicVector | _CompactSequence") -> None:
        self._values = values

    def __len__(self) -> int:
        return len(self._values)

    def read_block(self, start: int, stop: int) -> tuple[str | None, ...]:
        days, missing = _temporal_block(self._values, start, stop)
        # R shows a fractional day as the day that it falls in.
        text = np.datetime_as_string(
            np.floor(days).astype(np.int64).astype("datetime64[D]")
        )
        return tuple(
            None if absent else value
            for value, absent in zip(text.tolist(), missing.tolist(), strict=True)
        )

    def __getitem__(self, index: int) -> str | None:
        return self.read_block(index, index + 1)[0]


class _DateTimeStrings:
    """Block-readable ISO 8601 UTC text of R ``POSIXct`` values.

    A value is a count of seconds since 1970 in UTC. Fractional seconds are
    kept to the microsecond.
    """

    def __init__(self, values: "LazyAtomicVector | _CompactSequence") -> None:
        self._values = values

    def __len__(self) -> int:
        return len(self._values)

    def read_block(self, start: int, stop: int) -> tuple[str | None, ...]:
        seconds, missing = _temporal_block(self._values, start, stop)
        whole = np.floor(seconds)
        micro = np.round((seconds - whole) * 1e6).astype(np.int64)
        whole = whole.astype(np.int64) + micro // 1_000_000
        micro %= 1_000_000
        stamps = np.datetime_as_string(whole.astype("datetime64[s]"), unit="s")
        return tuple(
            None
            if absent
            else (f"{stamp}.{fraction:06d}Z" if fraction else f"{stamp}Z")
            for stamp, fraction, absent in zip(
                stamps.tolist(), micro.tolist(), missing.tolist(), strict=True
            )
        )

    def __getitem__(self, index: int) -> str | None:
        return self.read_block(index, index + 1)[0]


_AtomicValues = LazyAtomicVector | _CompactSequence
_StringValues = (
    LazyStringVector
    | _DeferredIntegerStrings
    | _DeferredRealStrings
    | _DateStrings
    | _DateTimeStrings
)
_STRING_VALUE_TYPES = (
    LazyStringVector,
    _DeferredIntegerStrings,
    _DeferredRealStrings,
    _DateStrings,
    _DateTimeStrings,
)

_WRAPPER_ALTREP_CLASSES = frozenset(
    {
        "wrap_complex",
        "wrap_integer",
        "wrap_logical",
        "wrap_raw",
        "wrap_real",
        "wrap_string",
    }
)


def _vector_values(node: RNode, *, object_path: str) -> tuple[RType, Any]:
    """Resolve a vector node, expanding the ALTREP forms R serializes."""
    if node.type is not RType.ALTREP or not isinstance(node.value, AltRepValue):
        return node.type, node.value
    altrep = node.value
    state = altrep.state
    name = altrep.class_name
    if (
        altrep.known
        and name in _WRAPPER_ALTREP_CLASSES
        and state.type is RType.PAIRLIST
        and isinstance(state.value, PairValue)
    ):
        return _vector_values(state.value.car, object_path=object_path)
    if (
        altrep.known
        and name in {"compact_intseq", "compact_realseq"}
        and state.type is RType.REAL
        and isinstance(state.value, LazyAtomicVector)
        and len(state.value) == 3
    ):
        length, first, step = (float(value) for value in state.value.read_block(0, 3))
        integer = name == "compact_intseq"
        if (
            not all(np.isfinite((length, first, step)))
            or length < 0
            or length != np.floor(length)
            or (integer and (step not in {1.0, -1.0} or first != np.floor(first)))
        ):
            raise _error(
                f"ALTREP {name} state is invalid",
                object_path=object_path,
                code="unsupported_altrep",
                className=name,
            )
        return (
            RType.INTEGER if integer else RType.REAL,
            _CompactSequence(
                int(length),
                first,
                step,
                np.dtype(np.int32 if integer else np.float64),
            ),
        )
    if (
        altrep.known
        and name == "deferred_string"
        and state.type is RType.PAIRLIST
        and isinstance(state.value, PairValue)
    ):
        argument_type, argument = _vector_values(
            state.value.car, object_path=f"{object_path}/state"
        )
        if argument_type is RType.INTEGER and isinstance(
            argument, LazyAtomicVector | _CompactSequence
        ):
            return RType.STRING, _DeferredIntegerStrings(argument)
        if argument_type is RType.REAL and isinstance(
            argument, LazyAtomicVector | _CompactSequence
        ):
            # R keeps the scipen option in an integer vector after the
            # argument; without one, R's default of 0 applies.
            info = state.value.cdr
            scipen = (
                int(info.value[0])
                if info.type is RType.INTEGER
                and isinstance(info.value, LazyAtomicVector)
                and len(info.value) == 1
                else 0
            )
            return RType.STRING, _DeferredRealStrings(argument, scipen=scipen)
    raise _error(
        f"ALTREP class {name!r} is not supported",
        object_path=object_path,
        code="unsupported_altrep",
        className=name,
        packageName=altrep.package_name,
    )


class SeuratMetadataColumn:
    def __init__(
        self,
        *,
        name: str,
        kind: str,
        values: _AtomicValues | _Integer64Values | _StringValues,
        length: int,
        document: RdsDocument,
        source_indices: NDArray[np.int64] | None = None,
        levels: tuple[str, ...] = (),
        level_codes: NDArray[np.int64] | None = None,
        ordered: bool = False,
        object_path: str,
        missing_code: int = R_INT_NA,
    ) -> None:
        self.name = name
        self.kind = kind
        self.length = length
        self.levels = levels
        self.ordered = ordered
        self.objectPath = object_path
        self._values = values
        self._document = document
        self._sourceIndices = source_indices
        self._levelCodes = level_codes
        # The value that marks a missing integer: R's NA, or bit64's for
        # integer64 columns.
        self._missingCode = missing_code

    def _ensure_open(self) -> None:
        if self._document.closed:
            raise RdsClosedError("RDS document is closed", path=self.objectPath)

    def _window(self, start: int, stop: int) -> tuple[int, int]:
        if isinstance(start, bool) or isinstance(stop, bool):
            raise TypeError("metadata bounds must be integers")
        start = int(start)
        stop = int(stop)
        if start < 0 or stop < start or stop > self.length:
            raise IndexError(
                f"metadata window [{start}, {stop}) is outside [0, {self.length})"
            )
        return start, stop

    def _read_atomic(self, start: int, stop: int) -> NDArray[Any]:
        values = self._values
        if not isinstance(
            values, LazyAtomicVector | _CompactSequence | _Integer64Values
        ):
            raise TypeError(f"{self.objectPath} is not an atomic column")
        if self._sourceIndices is None:
            return values.read_block(start, stop)
        indexes = self._sourceIndices[start:stop]
        output = np.empty(indexes.size, dtype=values.dtype)
        for offset, run_start, run_stop in _index_runs(indexes):
            output[offset : offset + run_stop - run_start] = values.read_block(
                run_start, run_stop
            )
        return output

    def _read_strings(self, start: int, stop: int) -> tuple[str | bytes | None, ...]:
        values = self._values
        if not isinstance(values, _STRING_VALUE_TYPES):
            raise TypeError(f"{self.objectPath} is not a character column")
        if self._sourceIndices is None:
            return tuple(values.read_block(start, stop))
        return tuple(values[int(index)] for index in self._sourceIndices[start:stop])

    def read_block(self, start: int, stop: int) -> SeuratColumnBlock:
        self._ensure_open()
        start, stop = self._window(start, stop)
        if self.kind == "character":
            string_values = self._read_strings(start, stop)
            string_missing = np.fromiter(
                (value is None for value in string_values),
                dtype=np.bool_,
                count=len(string_values),
            )
            return SeuratColumnBlock(string_values, string_missing)

        atomic_values = self._read_atomic(start, stop)
        if self.kind in {"integer", "factor"}:
            atomic_missing = atomic_values == self._missingCode
            if self._levelCodes is not None:
                atomic_values = self._levelCodes[
                    np.where(atomic_missing, 0, atomic_values)
                ]
                atomic_missing = atomic_values == 0
        elif self.kind == "logical":
            atomic_missing = atomic_values == R_INT_NA
            atomic_values = atomic_values == 1
        elif self.kind == "real":
            atomic_missing = np.isnan(atomic_values)
        else:
            raise AssertionError(f"unknown metadata kind {self.kind!r}")
        return SeuratColumnBlock(
            atomic_values,
            np.asarray(atomic_missing, dtype=np.bool_),
        )


@dataclass(frozen=True, slots=True)
class SeuratMetadata:
    """The columns of a cell or feature metadata table, aligned to its rows.

    Attributes:
        rowIds: Cell or feature IDs, in the order of the object's cells or of
            the assay's features.
        columns: Imported columns, in the table's order.
        objectPath: Path of the table in the Seurat object.
        notices: Columns left out because they cannot be decoded, and columns
            whose values were converted, such as dates.
        skippedColumns: Error of each column left out because it cannot be
            decoded, by name; ``column`` raises it.
    """

    rowIds: Sequence[str]
    columns: tuple[SeuratMetadataColumn, ...]
    objectPath: str
    notices: tuple[SeuratNotice, ...] = ()
    skippedColumns: Mapping[str, SeuratImportError] = field(default_factory=dict)

    @property
    def columnNames(self) -> tuple[str, ...]:
        return tuple(column.name for column in self.columns)

    def column(self, name: str) -> SeuratMetadataColumn:
        for column in self.columns:
            if column.name == name:
                return column
        error = self.skippedColumns.get(name)
        if error is not None:
            raise error
        raise KeyError(name)


class SeuratNumericVector:
    def __init__(
        self,
        values: "_AtomicValues",
        document: RdsDocument,
        *,
        object_path: str,
    ) -> None:
        self._values = values
        self._document = document
        self.objectPath = object_path

    @property
    def length(self) -> int:
        return len(self._values)

    @property
    def dtype(self) -> np.dtype[Any]:
        return self._values.dtype

    def __len__(self) -> int:
        return self.length

    def read_block(self, start: int, stop: int) -> NDArray[Any]:
        if self._document.closed:
            raise RdsClosedError("RDS document is closed", path=self.objectPath)
        return self._values.read_block(start, stop)


class SeuratRMatrix:
    def __init__(
        self,
        values: "_AtomicValues",
        shape: tuple[int, int],
        *,
        row_ids: Sequence[str],
        column_ids: Sequence[str],
        document: RdsDocument,
        object_path: str,
    ) -> None:
        if len(values) != shape[0] * shape[1]:
            raise SeuratImportError(
                f"matrix has {len(values)} values but shape {shape} needs "
                f"{shape[0] * shape[1]}",
                object_path=object_path,
                code="matrix_length_mismatch",
            )
        self._values = values
        self.shape = shape
        self.rowIds = row_ids
        self.columnIds = column_ids
        self._document = document
        self.objectPath = object_path

    @property
    def dtype(self) -> np.dtype[Any]:
        return self._values.dtype

    def read_rows(self, start: int, stop: int) -> NDArray[Any]:
        if self._document.closed:
            raise RdsClosedError("RDS document is closed", path=self.objectPath)
        if isinstance(start, bool) or isinstance(stop, bool):
            raise TypeError("matrix bounds must be integers")
        start = int(start)
        stop = int(stop)
        if start < 0 or stop < start or stop > self.shape[0]:
            raise IndexError(
                f"matrix window [{start}, {stop}) is outside [0, {self.shape[0]})"
            )
        output = np.empty((stop - start, self.shape[1]), dtype=self.dtype)
        for column in range(self.shape[1]):
            offset = column * self.shape[0]
            output[:, column] = self._values.read_block(offset + start, offset + stop)
        return output


class _OwnedMatrixSource:
    """Assay counts tied to an open RDS document.

    Reads split into windows that fit ``max_block_bytes`` and reject R missing
    values, which are not counts.
    """

    def __init__(
        self,
        source: MatrixSource,
        document: RdsDocument,
        *,
        object_path: str,
        max_block_bytes: int,
    ) -> None:
        self._source = source
        self._document = document
        self.objectPath = object_path
        self._maxBlockBytes = max_block_bytes

    def _ensure_open(self) -> None:
        if self._document.closed:
            raise RdsClosedError("RDS document is closed", path=self.objectPath)

    @property
    def shape(self) -> tuple[int, int]:
        self._ensure_open()
        return self._source.shape

    @property
    def dtype(self) -> np.dtype[Any]:
        self._ensure_open()
        return self._source.dtype

    @property
    def row_names(self) -> tuple[str, ...] | None:
        self._ensure_open()
        return self._source.row_names

    @property
    def column_names(self) -> tuple[str, ...] | None:
        self._ensure_open()
        return self._source.column_names

    @property
    def is_sparse(self) -> bool:
        self._ensure_open()
        return self._source.is_sparse

    @property
    def zero_preserving(self) -> bool:
        self._ensure_open()
        return self._source.zero_preserving

    @property
    def resident_bytes(self) -> int:
        self._ensure_open()
        return self._source.resident_bytes

    def _admissible_windows(self, start: int, stop: int) -> list[tuple[int, int]]:
        if stop - start <= 1:
            return [(start, stop)]
        estimate = self._source.estimate_read_memory(start, stop)
        if estimate.blockBytes <= self._maxBlockBytes:
            return [(start, stop)]
        middle = (start + stop) // 2
        return self._admissible_windows(start, middle) + self._admissible_windows(
            middle, stop
        )

    def _checked(self, block: MatrixBlock) -> MatrixBlock:
        values = np.asarray(cast(Any, block).data if issparse(block) else block)
        if values.dtype.kind == "f":
            missing = bool(np.any(np.isnan(values)))
        elif values.dtype == np.dtype(np.int32):
            missing = bool(np.any(values == R_INT_NA))
        else:
            missing = False
        if missing:
            raise _error(
                "assay counts contain missing values",
                object_path=self.objectPath,
                code="missing_count_value",
            )
        return block

    def read_cells(self, start: int, stop: int) -> MatrixBlock:
        self._ensure_open()
        if 0 <= start < stop <= self._source.shape[1]:
            from ._seurat.sources import prepare_matrix_sources

            prepare_matrix_sources(self._source)
            windows = self._admissible_windows(start, stop)
        else:
            windows = [(start, stop)]
        blocks = [
            self._checked(self._source.read_cells(window_start, window_stop))
            for window_start, window_stop in windows
        ]
        if len(blocks) == 1:
            return blocks[0]
        if self._source.is_sparse:
            return cast(MatrixBlock, vstack(blocks, format="csr"))
        return np.vstack([np.asarray(block) for block in blocks])

    def estimate_read_memory(self, start: int, stop: int) -> MemoryEstimate:
        self._ensure_open()
        return self._source.estimate_read_memory(start, stop)


@dataclass(frozen=True, slots=True)
class SeuratAssay:
    """An importable assay of a Seurat object.

    ``umiAssay`` is set for an ``SCTAssay`` whose SCTransform models all
    record the assay of raw counts that they were fitted to (``umi.assay``).
    The SCT assay's own counts are corrected counts.
    """

    name: str
    sourceClass: str
    counts: MatrixSource
    featureIds: Sequence[str]
    cellIds: Sequence[str]
    cellMembership: SeuratMembership
    featureMetadata: SeuratMetadata
    notices: tuple[SeuratNotice, ...]
    objectPath: str
    umiAssay: str | None = None

    @property
    def dimensions(self) -> tuple[int, int]:
        return self.counts.shape


@dataclass(frozen=True, slots=True)
class SeuratReduction:
    """An importable reduction of a Seurat object.

    Attributes:
        role: ``displayEmbedding`` for a UMAP or t-SNE layout, otherwise
            ``graphCoordinates``.
        embeddingRole: ``umap`` or ``tsne`` for a display embedding, else None.
        featureLoadings: Loadings over the features of ``assayUsed``; None
            when the reduction has none, or when that assay is not selected
            or cannot be imported.
        key: The DimReduc key, such as ``PC_`` or ``UMAP_``, if it is text.
        cellPositions: For each embedding row, the position of its cell in
            the object's cells; None when the rows are exactly those cells in
            order.
    """

    name: str
    sourceClass: str
    role: str
    cellEmbeddings: SeuratRMatrix
    featureLoadings: SeuratRMatrix | None
    stdev: SeuratNumericVector | None
    assayUsed: str
    notices: tuple[SeuratNotice, ...]
    objectPath: str
    embeddingRole: str | None = None
    key: str | None = None
    cellPositions: NDArray[np.int64] | None = None

    @property
    def dimensions(self) -> tuple[int, int]:
        return self.cellEmbeddings.shape


@dataclass(frozen=True, slots=True)
class _LogMap:
    rowIds: Sequence[str]
    layerNames: Sequence[str]
    values: "_AtomicValues"
    objectPath: str
    maximumIndexBytes: int

    def membership(self, layer_name: str) -> NDArray[np.int64]:
        try:
            column = self.layerNames.index(layer_name)
        except ValueError as error:
            raise SeuratImportError(
                f"LogMap has no column for layer {layer_name!r}",
                object_path=self.objectPath,
                code="logmap_layer_missing",
                context={"layer": layer_name},
            ) from error
        required_bytes = len(self.rowIds) * (
            np.dtype(np.int32).itemsize + np.dtype(np.int64).itemsize
        )
        if required_bytes > self.maximumIndexBytes:
            raise SeuratImportError(
                "LogMap membership exceeds its memory budget",
                object_path=f"{self.objectPath}/{layer_name}",
                code="metadata_index_limit",
                context={
                    "requiredBytes": required_bytes,
                    "maximumBytes": self.maximumIndexBytes,
                },
            )
        start = column * len(self.rowIds)
        values = self.values.read_block(start, start + len(self.rowIds))
        invalid = (values != 0) & (values != 1)
        if np.any(invalid):
            offset = int(np.flatnonzero(invalid)[0])
            raise SeuratImportError(
                "LogMap membership must contain only TRUE or FALSE",
                object_path=f"{self.objectPath}/{layer_name}",
                code="invalid_logmap_membership",
                context={"row": offset, "value": int(values[offset])},
            )
        return np.flatnonzero(values == 1).astype(np.int64, copy=False)


def _error(
    message: str,
    *,
    object_path: str,
    code: str,
    **context: Any,
) -> SeuratImportError:
    return SeuratImportError(
        message,
        object_path=object_path,
        code=code,
        context=context,
    )


def _as_text(
    value: str | bytes | None,
    *,
    object_path: str,
    allow_empty: bool = False,
) -> str:
    if value is None:
        raise _error(
            "identifier is missing",
            object_path=object_path,
            code="missing_id",
        )
    if isinstance(value, bytes):
        try:
            value = value.decode("utf-8")
        except UnicodeDecodeError as error:
            raise _error(
                "identifier is not valid UTF-8",
                object_path=object_path,
                code="invalid_id_encoding",
            ) from error
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as error:
        raise _error(
            "identifier is not valid Unicode",
            object_path=object_path,
            code="invalid_id_encoding",
        ) from error
    if not value and not allow_empty:
        raise _error(
            "identifier is empty",
            object_path=object_path,
            code="missing_id",
        )
    if "\x00" in value:
        raise _error(
            "identifier contains a NUL character",
            object_path=object_path,
            code="invalid_id",
        )
    return value


def _plain_texts(block: tuple[Any, ...]) -> bool:
    """Return whether ``_as_text`` returns every value of ``block`` unchanged.

    The checks run over the whole block at once; ``_as_text`` then reports
    the first value that fails one, with its path.
    """
    if set(map(type, block)) != {str} or not all(block):
        return False
    joined = "".join(block)
    if "\x00" in joined:
        return False
    if joined.isascii():
        return True
    try:
        joined.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _identifier_texts(
    values: Sequence[str | bytes | None],
    *,
    object_path: str,
    start: int,
) -> tuple[str, ...]:
    """Validate a block of identifiers whose first value has index ``start``."""
    block = tuple(values)
    if _plain_texts(block):
        return cast(tuple[str, ...], block)
    return tuple(
        _as_text(value, object_path=f"{object_path}/{start + offset}")
        for offset, value in enumerate(block)
    )


def _string_values(node: RNode, *, object_path: str) -> _StringValues:
    """Return a character vector's values, also when R serialized it as ALTREP."""
    value_type, values = (
        _vector_values(node, object_path=object_path)
        if node.type is RType.ALTREP
        else (node.type, node.value)
    )
    if value_type is not RType.STRING or not isinstance(values, _STRING_VALUE_TYPES):
        raise _error(
            "expected a character vector",
            object_path=object_path,
            code="invalid_character_vector",
            rType=value_type.name,
        )
    return values


def _read_text_vector(
    node: RNode,
    *,
    object_path: str,
    maximum_bytes: int = DEFAULT_LIMITS.maxMetadataBytes,
) -> tuple[str, ...]:
    values = _string_values(node, object_path=object_path)
    result: list[str] = []
    used_bytes = 0
    for start in range(0, len(values), _VECTOR_BLOCK_SIZE):
        texts = _identifier_texts(
            values.read_block(start, min(len(values), start + _VECTOR_BLOCK_SIZE)),
            object_path=object_path,
            start=start,
        )
        block_bytes = len("".join(texts).encode("utf-8")) + 8 * len(texts)
        if used_bytes + block_bytes > maximum_bytes:
            # Report the size at the first value that exceeds the budget. The
            # sum is 64-bit: NumPy 1.26 on Windows adds integers as 32-bit
            # ones by default, which a block of more than 2 GiB overflows.
            sizes = used_bytes + np.cumsum(
                [len(text.encode("utf-8")) + 8 for text in texts], dtype=np.int64
            )
            raise _error(
                "text vector exceeds its metadata memory budget",
                object_path=object_path,
                code="metadata_index_limit",
                requiredBytes=int(sizes[int(np.argmax(sizes > maximum_bytes))]),
                maximumBytes=maximum_bytes,
            )
        used_bytes += block_bytes
        result.extend(texts)
    return tuple(result)


def _identifier_block(
    values: Sequence[str],
    start: int,
    stop: int,
    *,
    object_path: str,
) -> tuple[str, ...]:
    read_block = getattr(values, "read_block", None)
    raw = read_block(start, stop) if callable(read_block) else values[start:stop]
    if len(raw) != stop - start:
        raise _error(
            "identifier source returned an invalid block length",
            object_path=object_path,
            code="invalid_id_source",
            expected=stop - start,
            actual=len(raw),
        )
    return _identifier_texts(raw, object_path=object_path, start=start)


def _identifiers_equal(left: Sequence[str], right: Sequence[str]) -> bool:
    if len(left) != len(right):
        return False
    for start in range(0, len(left), _VECTOR_BLOCK_SIZE):
        stop = min(len(left), start + _VECTOR_BLOCK_SIZE)
        if _identifier_block(
            left,
            start,
            stop,
            object_path="$left_ids",
        ) != _identifier_block(
            right,
            start,
            stop,
            object_path="$right_ids",
        ):
            return False
    return True


def _identifier_database(
    *,
    scratch_dir: str | os.PathLike[str] | None,
    maximum_bytes: int,
    object_path: str,
) -> tuple[sqlite3.Connection, str]:
    if maximum_bytes < 8_192:
        raise _error(
            "identifier index budget is too small",
            object_path=object_path,
            code="metadata_index_limit",
            maximumBytes=maximum_bytes,
        )
    file = tempfile.NamedTemporaryFile(
        prefix="scarf-seurat-ids-",
        suffix=".sqlite3",
        dir=scratch_dir,
        delete=False,
    )
    path = file.name
    file.close()
    connection: sqlite3.Connection | None = None
    try:
        free_bytes = shutil.disk_usage(os.path.dirname(path)).free
        allowed_bytes = min(maximum_bytes, free_bytes)
        if allowed_bytes < 8_192:
            raise _error(
                "identifier index has insufficient scratch space",
                object_path=object_path,
                code="metadata_index_limit",
                maximumBytes=maximum_bytes,
                freeBytes=free_bytes,
            )
        connection = sqlite3.connect(path)
        connection.execute("PRAGMA journal_mode=OFF")
        connection.execute("PRAGMA synchronous=OFF")
        connection.execute("PRAGMA temp_store=FILE")
        page_size = int(connection.execute("PRAGMA page_size").fetchone()[0])
        connection.execute(
            f"PRAGMA max_page_count={max(2, allowed_bytes // page_size)}"
        )
        connection.execute(
            "CREATE TABLE ids "
            "(value TEXT PRIMARY KEY, position INTEGER NOT NULL, matched INTEGER NOT NULL) "
            "WITHOUT ROWID"
        )
        return connection, path
    except Exception:
        if connection is not None:
            connection.close()
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        raise


def _close_identifier_database(connection: sqlite3.Connection, path: str) -> None:
    connection.close()
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass


def _populate_identifier_database(
    connection: sqlite3.Connection,
    values: Sequence[str],
    *,
    object_path: str,
) -> None:
    try:
        for start in range(0, len(values), _VECTOR_BLOCK_SIZE):
            stop = min(len(values), start + _VECTOR_BLOCK_SIZE)
            block = _identifier_block(
                values,
                start,
                stop,
                object_path=object_path,
            )
            connection.executemany(
                "INSERT INTO ids(value, position, matched) VALUES (?, ?, 0)",
                ((value, start + offset) for offset, value in enumerate(block)),
            )
            connection.commit()
    except sqlite3.IntegrityError as error:
        raise _error(
            "identifiers are duplicated",
            object_path=object_path,
            code="duplicate_id",
        ) from error
    except sqlite3.OperationalError as error:
        raise _error(
            "identifier index exceeds its disk budget",
            object_path=object_path,
            code="metadata_index_limit",
        ) from error


def _validate_unique_ids(
    values: Sequence[str],
    *,
    object_path: str,
    scratch_dir: str | os.PathLike[str] | None,
    maximum_bytes: int,
) -> None:
    if not values:
        return
    connection, path = _identifier_database(
        scratch_dir=scratch_dir,
        maximum_bytes=maximum_bytes,
        object_path=object_path,
    )
    try:
        _populate_identifier_database(
            connection,
            values,
            object_path=object_path,
        )
    finally:
        _close_identifier_database(connection, path)


def _validate_unique(values: tuple[str, ...], *, object_path: str) -> None:
    seen: set[str] = set()
    for index, value in enumerate(values):
        if value in seen:
            raise _error(
                f"identifier {value!r} is duplicated",
                object_path=f"{object_path}/{index}",
                code="duplicate_id",
                id=value,
            )
        seen.add(value)


def _class_names(node: RNode, *, object_path: str) -> tuple[str, ...]:
    class_node = get_attribute(node, "class")
    if class_node is None:
        return ()
    names = _read_text_vector(class_node, object_path=f"{object_path}/class")
    if not names:
        raise _error(
            "class vector is empty",
            object_path=f"{object_path}/class",
            code="empty_class",
        )
    return names


def _require_slot(node: RNode, name: str, *, object_path: str) -> RNode:
    value = get_slot(node, name)
    if value is None:
        raise _error(
            f"required slot {name!r} is missing",
            object_path=f"{object_path}/{name}",
            code="missing_slot",
            slot=name,
        )
    return value


def _assay_storage_kind(
    node: RNode,
    classes: tuple[str, ...],
    *,
    object_path: str,
) -> str:
    if "Assay5T" in classes:
        raise _error(
            "transposed Assay5 storage is not supported",
            object_path=object_path,
            code="unsupported_assay_class",
            classNames=classes,
        )
    has_assay5_slots = all(
        get_slot(node, name) is not None for name in ("layers", "cells", "features")
    )
    if "Assay5" in classes or has_assay5_slots:
        return "assay5"

    has_layers = get_slot(node, "layers") is not None
    has_legacy_slots = all(
        get_slot(node, name) is not None for name in ("counts", "meta.features")
    )
    if "Assay" in classes or (has_legacy_slots and not has_layers):
        return "legacy"

    raise _error(
        "assay does not expose legacy Assay or Assay5 capabilities",
        object_path=object_path,
        code="unsupported_assay_class",
        classNames=classes,
    )


def _named_entries(
    node: RNode,
    *,
    object_path: str,
) -> tuple[list[str | bytes | None], tuple[RNode, ...]]:
    """Return the raw names and the values of a generic vector.

    The names may be serialized as ALTREP. An empty vector needs no names.
    """
    if node.type not in {RType.VECTOR, RType.EXPRESSION} or not isinstance(
        node.value, tuple
    ):
        raise _error(
            "expected a named list",
            object_path=object_path,
            code="invalid_named_list",
            cause=f"{node.type.name} is not a generic named vector",
        )
    values = node.value
    names_node = get_attribute(node, "names")
    names: _StringValues | None = None
    if names_node is not None:
        try:
            names = _string_values(names_node, object_path=f"{object_path}/names")
        except SeuratImportError as error:
            raise _error(
                "expected a named list",
                object_path=object_path,
                code="invalid_named_list",
                cause=f"named vector at {node.path} has no character names",
            ) from error
    if names is None:
        if not values:
            return [], values
        raise _error(
            "expected a named list",
            object_path=object_path,
            code="invalid_named_list",
            cause=f"named vector at {node.path} has no character names",
        )
    if len(names) != len(values):
        raise _error(
            "expected a named list",
            object_path=object_path,
            code="invalid_named_list",
            cause=(
                f"name count {len(names)} does not match value count "
                f"{len(values)} at {node.path}"
            ),
        )
    return list(names.read_block(0, len(names))), values


def _named_nodes(node: RNode, *, object_path: str) -> tuple[tuple[str, RNode], ...]:
    names, values = _named_entries(node, object_path=object_path)
    result = tuple(
        (_as_text(name, object_path=f"{object_path}/names/{index}"), value)
        for index, (name, value) in enumerate(zip(names, values, strict=True))
    )
    _validate_unique(
        tuple(name for name, _ in result), object_path=f"{object_path}/names"
    )
    return result


def _read_integer_vector(
    node: RNode,
    *,
    object_path: str,
    expected_length: int,
) -> NDArray[np.int64]:
    if node.type not in {RType.INTEGER, RType.LOGICAL} or not isinstance(
        node.value, LazyAtomicVector
    ):
        raise _error(
            "expected an integer vector",
            object_path=object_path,
            code="invalid_integer_vector",
            rType=node.type.name,
        )
    if len(node.value) != expected_length:
        raise _error(
            f"integer vector has length {len(node.value)}; expected {expected_length}",
            object_path=object_path,
            code="length_mismatch",
            actual=len(node.value),
            expected=expected_length,
        )
    return node.value.read_block(0, len(node.value)).astype(np.int64, copy=False)


def _read_text_scalar(node: RNode, *, object_path: str) -> str:
    values = _string_values(node, object_path=object_path)
    if len(values) != 1:
        raise _error(
            f"expected one string, found {len(values)}",
            object_path=object_path,
            code="invalid_scalar",
            actualLength=len(values),
        )
    return _as_text(values[0], object_path=object_path)


def _node_has_content(node: RNode) -> bool:
    """Return whether a slot holds data.

    NULL, R's NULL placeholder in an S4 slot, empty vectors, and S4 objects
    whose slots are all empty, such as an unused JackStrawData, hold none.
    """
    pending = [node]
    while pending:
        current = pending.pop()
        if current.is_null or symbol_name(current) == _PSEUDO_NULL:
            continue
        if current.type is RType.S4:
            pending.extend(
                value for name, value in iter_attributes(current) if name != "class"
            )
            continue
        if (
            not isinstance(current.value, LazyAtomicVector | LazyStringVector | tuple)
            or len(current.value) > 0
        ):
            return True
    return False


def _sct_umi_assay(node: RNode) -> str | None:
    """Return the assay of raw counts that an SCTAssay's models were fitted to.

    Each SCTModel records it in its ``umi.assay`` slot. The result is None
    unless every model records the same one.
    """
    models = get_slot(node, "SCTModel.list")
    if models is None or not isinstance(models.value, tuple):
        return None
    names = {_optional_text(get_slot(model, "umi.assay")) for model in models.value}
    if len(names) != 1:
        return None
    return names.pop()


def _matrix_dimensions(node: RNode, *, object_path: str) -> tuple[int, int]:
    dim = get_attribute(node, "Dim") or get_attribute(node, "dim")
    if dim is None:
        raise _error(
            "matrix dimensions are missing",
            object_path=f"{object_path}/dim",
            code="missing_matrix_dimensions",
        )
    values = _read_integer_vector(
        dim,
        object_path=f"{object_path}/dim",
        expected_length=2,
    )
    shape = (int(values[0]), int(values[1]))
    if shape[0] < 0 or shape[1] < 0:
        raise _error(
            f"matrix dimensions cannot be negative: {shape}",
            object_path=f"{object_path}/dim",
            code="invalid_matrix_dimensions",
            dimensions=shape,
        )
    return shape


def _matrix_dimnames(
    node: RNode,
    *,
    document: RdsDocument,
    object_path: str,
) -> tuple[Sequence[str], Sequence[str]]:
    dimnames = get_attribute(node, "Dimnames") or get_attribute(node, "dimnames")
    if dimnames is None:
        raise _error(
            "matrix Dimnames are missing",
            object_path=f"{object_path}/Dimnames",
            code="missing_dimnames",
        )
    if dimnames.type is not RType.VECTOR or not isinstance(dimnames.value, tuple):
        raise _error(
            "matrix Dimnames must contain two axes",
            object_path=f"{object_path}/Dimnames",
            code="invalid_dimnames",
        )
    if len(dimnames.value) != 2:
        raise _error(
            f"matrix Dimnames has {len(dimnames.value)} axes; expected 2",
            object_path=f"{object_path}/Dimnames",
            code="invalid_dimnames",
            actualLength=len(dimnames.value),
        )
    axes: list[Sequence[str]] = []
    for index, axis in enumerate(dimnames.value):
        axis_path = f"{object_path}/Dimnames/{index}"
        if axis.is_null:
            raise _error(
                "matrix axis identifiers are missing",
                object_path=axis_path,
                code="missing_dimnames",
            )
        axes.append(
            SeuratStringVector(
                _string_values(axis, object_path=axis_path),
                document,
                object_path=axis_path,
            )
        )
    return axes[0], axes[1]


def _unwrap_atomic(node: RNode, *, object_path: str) -> _AtomicValues:
    value_type, values = _vector_values(node, object_path=object_path)
    if value_type in {
        RType.LOGICAL,
        RType.INTEGER,
        RType.REAL,
        RType.COMPLEX,
        RType.RAW,
    } and isinstance(values, LazyAtomicVector | _CompactSequence):
        return values
    raise _error(
        "expected an atomic vector",
        object_path=object_path,
        code="invalid_atomic_vector",
        rType=value_type.name,
    )


def _matrix_slot_value(
    node: RNode,
    *,
    name: str,
    object_path: str,
    reader: "SeuratReader",
) -> Any:
    if node.is_null:
        return None
    if node.type in {
        RType.LOGICAL,
        RType.INTEGER,
        RType.REAL,
        RType.COMPLEX,
        RType.RAW,
        RType.ALTREP,
    }:
        value_type, values = _vector_values(node, object_path=object_path)
        if value_type is RType.STRING:
            return values
        atomic_values = _unwrap_atomic(node, object_path=object_path)
        dimensions = get_attribute(node, "dim")
        if name in _MATRIX_INPUT_SLOTS and dimensions is not None:
            # An ordinary R matrix nested as an operation's input, such as the
            # seed of DelayedArray(matrix(...)), is read like a top-level one.
            return reader._matrix_source_from_node(node, object_path=object_path)
        if name in _MATRIX_PARAMETER_SLOTS and dimensions is not None:
            raw_shape = _unwrap_atomic(
                dimensions,
                object_path=f"{object_path}/dim",
            )
            if len(raw_shape) != 2:
                raise _error(
                    "matrix parameter has invalid dimensions",
                    object_path=f"{object_path}/dim",
                    code="invalid_matrix_parameter",
                )
            shape_values = raw_shape.read_block(0, 2)
            if np.any(shape_values < 0):
                raise _error(
                    "matrix parameter has invalid dimensions",
                    object_path=f"{object_path}/dim",
                    code="invalid_matrix_parameter",
                )
            shape = (int(shape_values[0]), int(shape_values[1]))
            if shape[0] * shape[1] != len(atomic_values):
                raise _error(
                    "matrix parameter dimensions do not match its values",
                    object_path=object_path,
                    code="invalid_matrix_parameter",
                )
            if atomic_values.nbytes > reader._maximumIndexBytes:
                raise _error(
                    "matrix parameter exceeds its metadata memory budget",
                    object_path=object_path,
                    code="metadata_index_limit",
                    requiredBytes=atomic_values.nbytes,
                    maximumBytes=reader._maximumIndexBytes,
                )
            return atomic_values.read_block(0, len(atomic_values)).reshape(
                shape,
                order="F",
            )
        return atomic_values
    if node.type is RType.STRING:
        return _string_values(node, object_path=object_path)
    if node.type is RType.CHAR:
        if isinstance(node.value, str | bytes):
            return _as_text(node.value, object_path=object_path)
        return None
    if node.type in {RType.BUILTIN, RType.SPECIAL}:
        function_name = node.value
        if isinstance(function_name, str) and function_name in _SAFE_DELAYED_PRIMITIVES:
            return function_name
        raise _error(
            "matrix operation contains an unsupported R primitive",
            object_path=object_path,
            code="unsupported_matrix_function",
            functionName=function_name,
        )
    if node.type in {
        RType.CLOSURE,
        RType.PROMISE,
        RType.BYTECODE,
        RType.BYTECODE_DEFINITION,
        RType.BYTECODE_REFERENCE,
    }:
        raise _error(
            "matrix operation contains executable R semantics",
            object_path=object_path,
            code="unsupported_matrix_function",
            nodeType=node.type.name,
        )
    if node.type is RType.VECTOR and isinstance(node.value, tuple):
        if name in {"Dimnames", "dimnames"}:
            axes: list[Any] = []
            for index, axis in enumerate(node.value):
                axis_path = f"{object_path}/{index}"
                if axis.is_null:
                    axes.append(None)
                elif axis.type is RType.STRING:
                    axes.append(_string_values(axis, object_path=axis_path))
                else:
                    axes.append(_unwrap_atomic(axis, object_path=axis_path))
            return tuple(axes)
        if name == "fragments_list":
            return tuple(
                reader._fragment_source_from_node(
                    child,
                    object_path=f"{object_path}/{index}",
                )
                for index, child in enumerate(node.value)
            )
        names_node = get_attribute(node, "names")
        if names_node is not None:
            return {
                child_name: _matrix_slot_value(
                    child,
                    name=child_name,
                    object_path=f"{object_path}/{child_name}",
                    reader=reader,
                )
                for child_name, child in _named_nodes(node, object_path=object_path)
            }
        return tuple(
            _matrix_slot_value(
                child,
                name=name,
                object_path=f"{object_path}/{index}",
                reader=reader,
            )
            for index, child in enumerate(node.value)
        )
    if node.type is RType.S4:
        if name == "fragments":
            return reader._fragment_source_from_node(
                node,
                object_path=object_path,
            )
        return reader._matrix_source_from_node(node, object_path=object_path)
    raise _error(
        f"matrix slot uses unsupported R type {node.type.name}",
        object_path=object_path,
        code="unsupported_matrix_slot",
        rType=node.type.name,
    )


def _frame_row_ids(
    node: RNode,
    *,
    document: RdsDocument,
    object_path: str,
    expected_length: int | None,
    compact_ids: Sequence[str] | None,
) -> Sequence[str]:
    """Return a data frame's row identifiers.

    Explicit character row names are required unless ``compact_ids`` supplies the
    identifiers for R's compact ``c(NA, -n)`` form.
    """
    row_names = get_attribute(node, "row.names")
    if row_names is None:
        raise _error(
            "data frame row.names are missing",
            object_path=f"{object_path}/row.names",
            code="missing_row_names",
        )
    value_type, values = _vector_values(
        row_names, object_path=f"{object_path}/row.names"
    )
    if value_type is RType.STRING and isinstance(values, _STRING_VALUE_TYPES):
        result = SeuratStringVector(
            values,
            document,
            object_path=f"{object_path}/row.names",
        )
        if expected_length is not None and len(result) != expected_length:
            raise _error(
                f"data frame has {len(result)} row names; expected {expected_length}",
                object_path=f"{object_path}/row.names",
                code="length_mismatch",
                actual=len(result),
                expected=expected_length,
            )
        return result
    if (
        value_type is RType.INTEGER
        and compact_ids is not None
        and isinstance(values, LazyAtomicVector | _CompactSequence)
        and len(values) == 2
    ):
        compact = values.read_block(0, 2)
        if int(compact[0]) == R_INT_NA and abs(int(compact[1])) == len(compact_ids):
            return compact_ids
    raise _error(
        "data frame row.names do not carry explicit identifiers",
        object_path=f"{object_path}/row.names",
        code="invalid_row_names",
    )


def _identifier_positions(
    source_ids: Sequence[str],
    target_ids: Sequence[str],
    *,
    object_path: str,
    scratch_dir: str | os.PathLike[str] | None,
    maximum_bytes: int,
    bijective: bool,
    missing_message: str = "metadata row identifiers conflict with the target axis",
    missing_code: str = "metadata_id_conflict",
) -> NDArray[np.int64] | None:
    """Map each source identifier to its position in the target identifiers.

    Returns None when the two axes are identical. A bijective mapping also rejects
    target identifiers that the source does not contain.
    """
    required_bytes = len(source_ids) * np.dtype(np.int64).itemsize
    if required_bytes > maximum_bytes:
        raise _error(
            "identifier mapping exceeds its memory budget",
            object_path=object_path,
            code="metadata_index_limit",
            requiredBytes=required_bytes,
            maximumBytes=maximum_bytes,
        )
    if _identifiers_equal(source_ids, target_ids):
        return None
    connection, path = _identifier_database(
        scratch_dir=scratch_dir,
        maximum_bytes=maximum_bytes,
        object_path=object_path,
    )
    try:
        _populate_identifier_database(
            connection,
            target_ids,
            object_path=object_path,
        )
        connection.execute(
            "CREATE TABLE requested "
            "(position INTEGER PRIMARY KEY, value TEXT NOT NULL UNIQUE)"
        )
        for start in range(0, len(source_ids), _VECTOR_BLOCK_SIZE):
            stop = min(len(source_ids), start + _VECTOR_BLOCK_SIZE)
            block = _identifier_block(
                source_ids,
                start,
                stop,
                object_path=object_path,
            )
            connection.executemany(
                "INSERT INTO requested(position, value) VALUES (?, ?)",
                ((start + offset, value) for offset, value in enumerate(block)),
            )
            connection.commit()
        missing = tuple(
            str(row[0])
            for row in connection.execute(
                "SELECT requested.value FROM requested "
                "LEFT JOIN ids ON ids.value = requested.value "
                "WHERE ids.value IS NULL LIMIT 5"
            )
        )
        if missing or (bijective and len(source_ids) != len(target_ids)):
            raise _error(
                missing_message,
                object_path=object_path,
                code=missing_code,
                missing=missing,
            )
        result = np.empty(len(source_ids), dtype=np.int64)
        cursor = connection.execute(
            "SELECT ids.position FROM requested "
            "JOIN ids ON ids.value = requested.value "
            "ORDER BY requested.position"
        )
        start = 0
        while rows := cursor.fetchmany(_VECTOR_BLOCK_SIZE):
            stop = start + len(rows)
            result[start:stop] = np.fromiter(
                (int(row[0]) for row in rows),
                dtype=np.int64,
                count=len(rows),
            )
            start = stop
        return result
    except sqlite3.IntegrityError as error:
        raise _error(
            "identifiers are duplicated",
            object_path=object_path,
            code="duplicate_id",
        ) from error
    except sqlite3.OperationalError as error:
        raise _error(
            "identifier mapping exceeds its disk budget",
            object_path=object_path,
            code="metadata_index_limit",
        ) from error
    finally:
        _close_identifier_database(connection, path)


def _alignment(
    source_ids: Sequence[str],
    target_ids: Sequence[str],
    *,
    object_path: str,
    scratch_dir: str | os.PathLike[str] | None,
    maximum_bytes: int,
) -> NDArray[np.int64] | None:
    """Return, for each target row, the matching source row; None if identical."""
    return _identifier_positions(
        target_ids,
        source_ids,
        object_path=object_path,
        scratch_dir=scratch_dir,
        maximum_bytes=maximum_bytes,
        bijective=True,
    )


def _positions_in_target(
    source_ids: Sequence[str],
    target_ids: Sequence[str],
    *,
    object_path: str,
    scratch_dir: str | os.PathLike[str] | None,
    maximum_bytes: int,
    missing_message: str = "Assay5 LogMap contains cells absent from global metadata",
    missing_code: str = "assay_cell_id_conflict",
) -> NDArray[np.int64]:
    positions = _identifier_positions(
        source_ids,
        target_ids,
        object_path=object_path,
        scratch_dir=scratch_dir,
        maximum_bytes=maximum_bytes,
        bijective=False,
        missing_message=missing_message,
        missing_code=missing_code,
    )
    if positions is None:
        return np.arange(len(source_ids), dtype=np.int64)
    return positions


def _validate_column_values(
    values: _AtomicValues,
    *,
    kind: str,
    level_count: int,
    object_path: str,
) -> None:
    if kind not in {"logical", "factor"}:
        return
    for start in range(0, len(values), _VECTOR_BLOCK_SIZE):
        block = values.read_block(start, min(len(values), start + _VECTOR_BLOCK_SIZE))
        if kind == "logical":
            invalid = (block != 0) & (block != 1) & (block != R_INT_NA)
        else:
            invalid = (block != R_INT_NA) & ((block < 1) | (block > level_count))
        if np.any(invalid):
            index = int(np.flatnonzero(invalid)[0])
            raise _error(
                f"{kind} column contains an invalid encoded value",
                object_path=f"{object_path}/{start + index}",
                code=f"invalid_{kind}_value",
                value=int(block[index]),
            )


def _read_factor_levels(
    node: RNode,
    *,
    object_path: str,
    maximum_bytes: int,
) -> tuple[str | None, ...]:
    """Read factor levels; empty levels are kept and NA levels read as None."""
    values = _string_values(node, object_path=object_path)
    result: list[str | None] = []
    used_bytes = 0
    for start in range(0, len(values), _VECTOR_BLOCK_SIZE):
        block = values.read_block(start, min(len(values), start + _VECTOR_BLOCK_SIZE))
        for offset, value in enumerate(block):
            level = (
                None
                if value is None
                else _as_text(
                    value,
                    object_path=f"{object_path}/{start + offset}",
                    allow_empty=True,
                )
            )
            used_bytes += (0 if level is None else len(level.encode("utf-8"))) + 8
            if used_bytes > maximum_bytes:
                raise _error(
                    "factor levels exceed their metadata memory budget",
                    object_path=object_path,
                    code="metadata_index_limit",
                    requiredBytes=used_bytes,
                    maximumBytes=maximum_bytes,
                )
            result.append(level)
    return tuple(result)


def _optional_text(node: RNode | None) -> str | None:
    """Return the text of a vector that holds one string, otherwise None."""
    if node is None:
        return None
    try:
        return _read_text_scalar(node, object_path="$")
    except SeuratImportError:
        return None


def _validate_temporal_values(
    values: "LazyAtomicVector | _CompactSequence",
    *,
    bounds: tuple[int, int],
    class_name: str,
    object_path: str,
) -> None:
    """Reject dates or date-times outside the years 1 to 9999 of ISO 8601 text."""
    lower, upper = bounds
    for start in range(0, len(values), _VECTOR_BLOCK_SIZE):
        block, missing = _temporal_block(
            values, start, min(len(values), start + _VECTOR_BLOCK_SIZE)
        )
        invalid = ~missing & ((block < lower) | (block >= upper + 1))
        if np.any(invalid):
            index = int(np.flatnonzero(invalid)[0])
            raise _error(
                f"{class_name} column holds a value outside the years 1 to 9999",
                object_path=f"{object_path}/{start + index}",
                code="unsupported_metadata_value",
                value=float(block[index]),
            )


def _metadata_column(
    node: RNode,
    *,
    name: str,
    length: int,
    alignment: NDArray[np.int64] | None,
    document: RdsDocument,
    object_path: str,
    maximum_metadata_bytes: int,
) -> tuple[SeuratMetadataColumn, tuple[SeuratNotice, ...]]:
    """Decode one metadata column and the notices about how it was decoded.

    The class attribute, not only the R storage type, decides the kind: bit64
    ``integer64`` doubles are 64-bit integers, and ``Date`` and ``POSIXct``
    values become ISO 8601 text. Other classes keep their storage type with a
    notice.
    """
    classes = _class_names(node, object_path=object_path)
    value_type, raw_values = _vector_values(node, object_path=object_path)
    levels: tuple[str, ...] = ()
    level_codes: NDArray[np.int64] | None = None
    level_count = 0
    ordered = "ordered" in classes
    missing_code = R_INT_NA
    notices: list[SeuratNotice] = []
    values: _AtomicValues | _Integer64Values | _StringValues
    if "factor" in classes:
        if value_type is not RType.INTEGER or not isinstance(
            raw_values, LazyAtomicVector | _CompactSequence
        ):
            raise _error(
                "factor column must use integer codes",
                object_path=object_path,
                code="invalid_factor",
                rType=value_type.name,
            )
        levels_node = get_attribute(node, "levels")
        if levels_node is None:
            raise _error(
                "factor levels are missing",
                object_path=f"{object_path}/levels",
                code="missing_factor_levels",
            )
        raw_levels = _read_factor_levels(
            levels_node,
            object_path=f"{object_path}/levels",
            maximum_bytes=maximum_metadata_bytes,
        )
        level_count = len(raw_levels)
        levels = tuple(level for level in raw_levels if level is not None)
        _validate_unique(levels, object_path=f"{object_path}/levels")
        if len(levels) != level_count:
            # R codes pointing at an NA level are missing values; the remaining
            # levels are renumbered so codes stay one-based.
            level_codes = np.zeros(level_count + 1, dtype=np.int64)
            present = np.asarray([level is not None for level in raw_levels])
            level_codes[1:][present] = np.arange(1, len(levels) + 1)
        kind = "factor"
        values = raw_values
    elif "integer64" in classes:
        if value_type is not RType.REAL or not isinstance(raw_values, LazyAtomicVector):
            raise _error(
                "integer64 column must store its values in doubles",
                object_path=object_path,
                code="invalid_integer64",
                rType=value_type.name,
            )
        kind = "integer"
        values = _Integer64Values(raw_values)
        missing_code = _INTEGER64_NA
    elif "Date" in classes or "POSIXct" in classes:
        class_name = "Date" if "Date" in classes else "POSIXct"
        if value_type not in {RType.INTEGER, RType.REAL} or not isinstance(
            raw_values, LazyAtomicVector | _CompactSequence
        ):
            raise _error(
                f"{class_name} column must store numbers",
                object_path=object_path,
                code="unsupported_metadata_type",
                rType=value_type.name,
                classNames=classes,
            )
        _validate_temporal_values(
            raw_values,
            bounds=_DATE_DAYS if class_name == "Date" else _DATETIME_SECONDS,
            class_name=class_name,
            object_path=object_path,
        )
        kind = "character"
        values = (
            _DateStrings(raw_values)
            if class_name == "Date"
            else _DateTimeStrings(raw_values)
        )
        notices.append(
            SeuratNotice(
                code="converted_temporal_metadata",
                message=(
                    f"{class_name} metadata column {name!r} is imported as ISO "
                    "8601 text" + ("" if class_name == "Date" else " in UTC")
                ),
                objectPath=object_path,
                context={"className": class_name},
            )
        )
    elif value_type is RType.LOGICAL and isinstance(raw_values, LazyAtomicVector):
        kind = "logical"
        values = raw_values
    elif value_type is RType.INTEGER and isinstance(
        raw_values, LazyAtomicVector | _CompactSequence
    ):
        kind = "integer"
        values = raw_values
    elif value_type is RType.REAL and isinstance(
        raw_values, LazyAtomicVector | _CompactSequence
    ):
        kind = "real"
        values = raw_values
    elif value_type is RType.STRING and isinstance(raw_values, _STRING_VALUE_TYPES):
        kind = "character"
        values = raw_values
        if isinstance(raw_values, _DeferredRealStrings):
            notices.append(
                SeuratNotice(
                    code="formatted_deferred_strings",
                    message=(
                        f"metadata column {name!r} holds as.character() of "
                        "doubles, which R stores as the numbers; they are "
                        "formatted with 15 significant digits, as R does"
                    ),
                    objectPath=object_path,
                    context={},
                )
            )
    else:
        raise _error(
            f"metadata column uses unsupported R type {value_type.name}",
            object_path=object_path,
            code="unsupported_metadata_type",
            rType=value_type.name,
            classNames=classes,
        )
    if len(values) != length:
        raise _error(
            f"metadata column has length {len(values)}; expected {length}",
            object_path=object_path,
            code="length_mismatch",
            actual=len(values),
            expected=length,
        )
    if isinstance(values, LazyAtomicVector | _CompactSequence):
        _validate_column_values(
            values,
            kind=kind,
            level_count=level_count,
            object_path=object_path,
        )
    # Factors, integer64, and dates are decoded by their class; any other
    # class is reported when its values import as their storage type.
    unrecognized = (
        ()
        if _INTERPRETED_CLASSES.intersection(classes)
        else tuple(
            class_name
            for class_name in classes
            if class_name not in _PLAIN_COLUMN_CLASSES
        )
    )
    if unrecognized:
        context: dict[str, Any] = {"classNames": classes}
        units = _optional_text(get_attribute(node, "units"))
        if units is not None:
            context["units"] = units
        notices.append(
            SeuratNotice(
                code="classed_metadata_column",
                message=(
                    f"metadata column {name!r} of class {', '.join(unrecognized)} "
                    f"is imported as its R storage type ({kind})"
                ),
                objectPath=object_path,
                context=context,
            )
        )
    column = SeuratMetadataColumn(
        name=name,
        kind=kind,
        values=values,
        length=length,
        document=document,
        source_indices=alignment,
        levels=levels,
        level_codes=level_codes,
        ordered=ordered,
        object_path=object_path,
        missing_code=missing_code,
    )
    return column, tuple(notices)


@dataclass(frozen=True, slots=True)
class _ColumnSelection:
    """Metadata columns that a caller included, or excluded."""

    include: tuple[str, ...] | None = None
    exclude: tuple[str, ...] = ()

    def selects(self, name: str) -> bool:
        if self.include is not None:
            return name in self.include
        return name not in self.exclude


def _column_selection(value: Any, *, argument: str) -> _ColumnSelection | None:
    """Validate a column selection: names to include, or a mapping of one key."""
    if value is None:
        return None
    if isinstance(value, Mapping):
        if len(value) != 1 or not set(value) <= {"include", "exclude"}:
            raise ValueError(
                f"{argument} mapping must have exactly one key, 'include' or 'exclude'"
            )
        ((key, names),) = value.items()
        selected = _selection_names(names, kind=argument)
        if key == "include":
            return _ColumnSelection(include=selected)
        return _ColumnSelection(exclude=selected)
    return _ColumnSelection(include=_selection_names(value, kind=argument))


def _selection_names(requested: Any, *, kind: str) -> tuple[str, ...]:
    """Return a sequence of distinct names; a lone string is not a sequence."""
    if isinstance(requested, str | bytes):
        raise TypeError(f"{kind} selection must be a sequence of names")
    result = tuple(str(value) for value in requested)
    if len(set(result)) != len(result):
        raise ValueError(f"{kind} selection contains duplicate names")
    return result


def _skipped_column_notice(
    label: str,
    name: str | None,
    error: SeuratImportError,
) -> SeuratNotice:
    return SeuratNotice(
        code="skipped_metadata_column",
        message=f"{label} metadata column {name!r} is not imported: {error.message}",
        objectPath=error.objectPath,
        context={"column": name, "reason": error.code, "details": dict(error.context)},
    )


def _data_frame(
    node: RNode,
    *,
    target_ids: Sequence[str],
    document: RdsDocument,
    object_path: str,
    allow_compact: bool,
    scratch_dir: str | os.PathLike[str] | None,
    maximum_index_bytes: int,
    label: str = "feature",
    selection: _ColumnSelection | None = None,
) -> SeuratMetadata:
    """Decode a metadata data.frame, each column on its own.

    A column that cannot be decoded is left out with a notice, unless
    ``selection`` includes it by name, which raises its error.
    """
    classes = _class_names(node, object_path=object_path)
    if "data.frame" not in classes:
        raise _error(
            "metadata slot is not a data.frame",
            object_path=object_path,
            code="invalid_data_frame",
            classNames=classes,
        )
    if node.type is not RType.VECTOR or not isinstance(node.value, tuple):
        raise _error(
            "data.frame columns are not stored as a generic vector",
            object_path=object_path,
            code="invalid_data_frame",
            rType=node.type.name,
        )
    row_names = get_attribute(node, "row.names")
    if (
        not node.value
        and row_names is not None
        and isinstance(row_names.value, LazyAtomicVector | LazyStringVector)
        and len(row_names.value) == 0
    ):
        # data.frame(), the prototype that an assay holds without feature
        # metadata, has neither columns nor rows.
        return SeuratMetadata(rowIds=target_ids, columns=(), objectPath=object_path)
    source_ids = _frame_row_ids(
        node,
        document=document,
        object_path=object_path,
        expected_length=len(target_ids),
        compact_ids=target_ids if allow_compact else None,
    )
    index = _alignment(
        source_ids,
        target_ids,
        object_path=f"{object_path}/row.names",
        scratch_dir=scratch_dir,
        maximum_bytes=maximum_index_bytes,
    )
    raw_names, column_nodes = _named_entries(node, object_path=object_path)
    if selection is not None:
        requested = (
            selection.include if selection.include is not None else selection.exclude
        )
        unknown = tuple(name for name in requested if name not in raw_names)
        if unknown:
            raise ValueError(
                f"{label} metadata selection names columns that {object_path} "
                f"does not hold: {', '.join(map(repr, unknown))}"
            )
    columns: list[SeuratMetadataColumn] = []
    notices: list[SeuratNotice] = []
    skipped: dict[str, SeuratImportError] = {}
    seen: set[str] = set()
    for position, (raw_name, column_node) in enumerate(
        zip(raw_names, column_nodes, strict=True)
    ):
        name_path = f"{object_path}/names/{position}"
        try:
            name = _as_text(raw_name, object_path=name_path)
        except SeuratImportError as error:
            if selection is None or selection.include is None:
                notices.append(_skipped_column_notice(label, None, error))
            continue
        if selection is not None and not selection.selects(name):
            continue
        if name in seen:
            # R reads the first of the columns that share a name.
            notices.append(
                _skipped_column_notice(
                    label,
                    name,
                    _error(
                        f"identifier {name!r} is duplicated",
                        object_path=name_path,
                        code="duplicate_id",
                        id=name,
                    ),
                )
            )
            continue
        seen.add(name)
        try:
            column, column_notices = _metadata_column(
                column_node,
                name=name,
                length=len(target_ids),
                alignment=index,
                document=document,
                object_path=f"{object_path}/{name}",
                maximum_metadata_bytes=maximum_index_bytes,
            )
        except SeuratImportError as error:
            if selection is not None and selection.include is not None:
                raise
            skipped[name] = error
            notices.append(_skipped_column_notice(label, name, error))
            continue
        columns.append(column)
        notices.extend(column_notices)
    return SeuratMetadata(
        rowIds=target_ids,
        columns=tuple(columns),
        objectPath=object_path,
        notices=tuple(notices),
        skippedColumns=skipped,
    )


class SeuratReader:
    """Open a Seurat object that R saved to an RDS file, without R.

    The reader opens Seurat v3, v4 and v5 objects written by ``saveRDS``,
    uncompressed or compressed with gzip, bzip2, xz or zstd. It reads the
    raw counts of ``Assay``, ``Assay5`` (with layers), ``SCTAssay`` and
    ``ChromatinAssay`` assays, the cell and feature metadata, the
    reductions and the active identity, each in blocks. Normalized and
    scaled data are not read. An RDS file that holds another object, such
    as a SingleCellExperiment, is refused with the ``not_seurat`` error.

    ``scarf.SeuratToZarr`` writes what the reader selected to a Zarr store,
    and ``inspection`` reports what the object holds and what of it can be
    imported.

    Args:
        source: Path, bytes, or seekable binary stream of an ``.rds`` file.
        limits: Parser and scratch-space limits, an ``RdsLimits`` of
            ``scarf._readers._rds``. None uses its defaults.
        temp_dir: Directory for scratch files. None uses the system
            temporary directory.
        assays: Assays to read. None selects every assay, and
            ``SeuratToZarr`` then skips, with a warning, those that cannot
            be imported; named assays must all be importable.
        assay_layers: Raw count layers to read, by assay.
        reductions: Reductions to read. None selects every reduction, and
            ``SeuratToZarr`` then skips, with a warning, those that cannot
            be imported; named reductions must all be importable.
        sidecar_root: Directory that sidecar files resolve inside.
        sidecar_path_remaps: Prefixes that replace absolute sidecar paths.
        matrix_limits: Memory limits of matrix sources and of metadata
            indexes (``maxMetadataBytes``), a ``SourceLimits`` of
            ``scarf._readers._seurat``.
        cell_metadata: Cell metadata columns to read. None reads every
            column that can be decoded and leaves out the others with a
            ``skipped_metadata_column`` notice. A sequence of names reads
            exactly those columns, in the table's order, and raises the
            error of one that cannot be decoded; ``{"exclude": names}``
            reads every decodable column but those, and ``{"include":
            names}`` equals the sequence. Unknown names raise
            ``ValueError``.
        reduction_roles: Import role of a reduction, by name: ``"umap"`` or
            ``"tsne"`` makes it a display embedding and ``"coordinates"``
            graph coordinates. A reduction that is not mapped is a display
            embedding when it has two or three columns and its DimReduc
            key names UMAP or t-SNE (such as ``UMAP_``, ``wnnUMAP_``,
            ``rnaUMAP_``, or ``tSNE_``) or its name is ``umap``, ``tsne``,
            or ``t-sne``; other reductions are graph coordinates. The role
            is reported by ``inspection`` and ``get_reduction``. It does not
            change what ``SeuratToZarr`` stores, which is the cell
            coordinates of every selected reduction.

    A reduction needs the assay that it was computed on (``assay.used``)
    only for its feature loadings. When that assay is not selected or
    cannot be imported, the reduction keeps its cell coordinates and drops
    its loadings, with a notice. Cell metadata columns decode one at a
    time, so one that cannot be decoded, such as a list column, leaves the
    others readable.

    Sidecar files such as BPCells directories and HDF5 seeds resolve inside
    ``sidecar_root``, which defaults to the directory of a path ``source``.
    A reader opened from a stream refuses sidecar-backed layers unless
    ``sidecar_root`` is given.
    """

    def __init__(
        self,
        source: Any,
        *,
        limits: RdsLimits | None = None,
        temp_dir: str | os.PathLike[str] | None = None,
        assays: Sequence[str] | None = None,
        assay_layers: Mapping[str, Sequence[str]] | None = None,
        reductions: Sequence[str] | None = None,
        sidecar_root: str | os.PathLike[str] | None = None,
        sidecar_path_remaps: Mapping[str | os.PathLike[str], str | os.PathLike[str]]
        | None = None,
        matrix_limits: SourceLimits = DEFAULT_LIMITS,
        cell_metadata: Sequence[str] | Mapping[str, Sequence[str]] | None = None,
        reduction_roles: Mapping[str, ReductionRole] | None = None,
    ) -> None:
        self._cellMetadataSelection = _column_selection(
            cell_metadata, argument="cell_metadata"
        )
        self._reductionRoles = self._role_overrides(reduction_roles)
        self._sidecarPathRemaps = sidecar_path_remaps
        self._matrixLimits = matrix_limits
        self._scratchDir = temp_dir
        self._maximumIndexBytes = matrix_limits.maxMetadataBytes
        self._requestedAssayLayers = assay_layers
        if sidecar_root is not None:
            self._sidecarRoot: Path | None = Path(os.fspath(sidecar_root))
        elif isinstance(source, str | os.PathLike):
            self._sidecarRoot = (
                Path(os.fspath(source)).expanduser().resolve(strict=False).parent
            )
        else:
            self._sidecarRoot = None
        self._document = open_rds(source, limits=limits, temp_dir=temp_dir)
        self._assayModels: dict[str, SeuratAssay] = {}
        self._assayErrors: dict[str, SeuratImportError] = {}
        self._reductionModels: dict[str, SeuratReduction] = {}
        self._reductionErrors: dict[str, SeuratImportError] = {}
        try:
            self._initialize(assays=assays, reductions=reductions)
        except BaseException:
            self._document.close()
            raise

    @property
    def document(self) -> RdsDocument:
        self._ensure_open()
        return self._document

    @property
    def inspection(self) -> SeuratInspectResult:
        self._ensure_open()
        return self._inspection

    @property
    def cellMetadata(self) -> SeuratMetadata:
        self._ensure_open()
        return self._cellMetadata

    @property
    def activeIdentity(self) -> SeuratMetadataColumn:
        self._ensure_open()
        if self._activeIdentityError is not None:
            raise self._activeIdentityError
        return self._activeIdentity

    @property
    def assayNames(self) -> tuple[str, ...]:
        return self._selectedAssays

    def _ensure_open(self) -> None:
        if self._document.closed:
            raise RdsClosedError("RDS document is closed", path="$")

    def close(self) -> None:
        from ._seurat.sources import release_temporary_storage

        try:
            for assay in self._assayModels.values():
                release_temporary_storage(assay.counts)
        finally:
            self._document.close()

    def _prepare_assay(self, name: str, max_bytes: int) -> None:
        from ._seurat.sources import prepare_matrix_sources

        prepare_matrix_sources(
            self.get_assay(name).counts, max_bytes=max_bytes, subject=f"assay {name!r}"
        )

    def _release_cached_rows(self, name: str) -> None:
        """Drop the bucket of converted cells that an assay's counts keep between reads."""
        from ._seurat.sources import release_cached_rows

        release_cached_rows(self.get_assay(name).counts)

    def __enter__(self) -> "SeuratReader":
        self._ensure_open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: object | None,
    ) -> None:
        self.close()

    def get_assay(self, name: str | None = None) -> SeuratAssay:
        self._ensure_open()
        selected = self.activeAssay if name is None else name
        if selected not in self._selectedAssays:
            raise _error(
                f"assay {selected!r} was not selected for inspection",
                object_path=f"assays/{selected}",
                code="assay_not_selected",
                assay=selected,
            )
        error = self._assayErrors.get(selected)
        if error is not None:
            raise error
        return self._assayModels[selected]

    def get_reduction(self, name: str) -> SeuratReduction:
        self._ensure_open()
        if name not in self._selectedReductions:
            raise _error(
                f"reduction {name!r} was not selected for inspection",
                object_path=f"reductions/{name}",
                code="reduction_not_selected",
                reduction=name,
            )
        error = self._reductionErrors.get(name)
        if error is not None:
            raise error
        return self._reductionModels[name]

    def _load_save_seurat_cache(self, root: RNode) -> None:
        self._cachedLayers: dict[str, tuple[_CachedLayerSpec, ...]] = {}
        self._saveCachePresent = False
        self._saveCacheError: SeuratImportError | None = None
        tools = get_slot(root, "tools")
        if tools is None or not _node_has_content(tools):
            return
        try:
            tool_nodes = _named_nodes(tools, object_path="tools")
        except SeuratImportError:
            return
        cache_node = next(
            (node for name, node in tool_nodes if name == "SaveSeuratRds"),
            None,
        )
        if cache_node is None:
            return
        self._saveCachePresent = True
        try:
            classes = _class_names(
                cache_node,
                object_path="tools/SaveSeuratRds",
            )
            if "data.frame" not in classes:
                raise _error(
                    "SaveSeuratRds layer cache is not a data.frame",
                    object_path="tools/SaveSeuratRds",
                    code="invalid_sidecar_cache",
                    classNames=classes,
                )
            columns = dict(
                _named_nodes(
                    cache_node,
                    object_path="tools/SaveSeuratRds",
                )
            )
            required = ("layer", "path", "class", "pkg", "fxn", "assay")
            missing = tuple(name for name in required if name not in columns)
            if missing:
                raise _error(
                    "SaveSeuratRds layer cache is missing required columns",
                    object_path="tools/SaveSeuratRds",
                    code="invalid_sidecar_cache",
                    missingColumns=missing,
                )
            decoded: dict[str, tuple[str, ...]] = {}
            remaining_bytes = self._maximumIndexBytes
            for name in required:
                values = _read_text_vector(
                    columns[name],
                    object_path=f"tools/SaveSeuratRds/{name}",
                    maximum_bytes=remaining_bytes,
                )
                decoded[name] = values
                remaining_bytes -= sum(
                    len(value.encode("utf-8")) + 8 for value in values
                )
            lengths = {len(values) for values in decoded.values()}
            if len(lengths) != 1:
                raise _error(
                    "SaveSeuratRds layer cache columns have different lengths",
                    object_path="tools/SaveSeuratRds",
                    code="invalid_sidecar_cache",
                    columnLengths={
                        name: len(values) for name, values in decoded.items()
                    },
                )
            cached: dict[str, list[_CachedLayerSpec]] = {}
            seen: set[tuple[str, str]] = set()
            for index in range(lengths.pop()):
                assay = decoded["assay"][index]
                layer = decoded["layer"][index]
                key = (assay, layer)
                if key in seen:
                    raise _error(
                        "SaveSeuratRds layer cache contains a duplicate layer",
                        object_path=f"tools/SaveSeuratRds/{index}",
                        code="invalid_sidecar_cache",
                        assay=assay,
                        layer=layer,
                    )
                seen.add(key)
                if assay not in self._assayNodes:
                    continue
                cached.setdefault(assay, []).append(
                    _CachedLayerSpec(
                        assay=assay,
                        layer=layer,
                        path=decoded["path"][index],
                        sourceClass=decoded["class"][index],
                        package=decoded["pkg"][index],
                        loader=decoded["fxn"][index],
                        objectPath=f"tools/SaveSeuratRds/{index}",
                    )
                )
            self._cachedLayers = {
                assay: tuple(values) for assay, values in cached.items()
            }
        except SeuratImportError as error:
            self._saveCacheError = error

    def _cached_layer_source(self, cached: _CachedLayerSpec) -> MatrixSource:
        loader = " ".join(cached.loader.split())
        composite = re.fullmatch(
            r"function\(x\) \{ paths <- unlist\(x = strsplit"
            r"\(x = x, split = ','\)\); fxns <- list\(\s*(?P<loaders>.*)\s*\); "
            r"mats <- vector\(mode = 'list', length = length\(x = paths\)\); "
            r"for \(i in seq_along\(paths\)\) \{ fn <- "
            r"eval\(str2lang\(fxns\[\[i\]\]\)\); mats\[\[i\]\] <- "
            r"fn\(paths\[i\]\); \}; return\(Reduce\(cbind, mats\)\); \}",
            loader,
        )
        if composite is not None:
            if cached.package != "BPCells":
                raise _error(
                    "SaveSeuratRds composite loader has an unexpected package",
                    object_path=f"{cached.objectPath}/pkg",
                    code="unsupported_sidecar_cache_recipe",
                    package=cached.package,
                )
            loaders = _parse_cache_loader_list(
                composite.group("loaders"),
                object_path=f"{cached.objectPath}/fxn",
            )
            paths = tuple(path.strip() for path in cached.path.split(","))
            if len(paths) != len(loaders) or any(not path for path in paths):
                raise _error(
                    "SaveSeuratRds composite loader paths do not match its recipes",
                    object_path=f"{cached.objectPath}/path",
                    code="invalid_sidecar_cache",
                    pathCount=len(paths),
                    loaderCount=len(loaders),
                )
            sources = tuple(
                self._cached_layer_source(
                    _CachedLayerSpec(
                        assay=cached.assay,
                        layer=cached.layer,
                        path=path,
                        sourceClass=cached.sourceClass,
                        package=cached.package,
                        loader=nested_loader,
                        objectPath=f"{cached.objectPath}/fxn/{index}",
                    )
                )
                for index, (path, nested_loader) in enumerate(zip(paths, loaders))
            )
            try:
                return CellBindMatrixSource(sources, limits=self._matrixLimits)
            except Exception as cause:
                raise self._wrapped_item_error(
                    cause,
                    object_path=f"assays/{cached.assay}/layers/{cached.layer}",
                    code="invalid_matrix",
                ) from cause
        specification: dict[str, Any]
        if cached.package == "BPCells" and re.fullmatch(
            r"function\(x\) BPCells::open_matrix_dir\(dir = x\)",
            loader,
        ):
            specification = {"class": "MatrixDir", "dir": cached.path}
        elif cached.package == "BPCells" and (
            match := re.fullmatch(
                r"function\(x\) BPCells::open_matrix_hdf5"
                r"\(path = x, group = (?P<quote>['\"])(?P<group>[^'\"]+)"
                r"(?P=quote)\)",
                loader,
            )
        ):
            specification = {
                "class": "MatrixH5",
                "path": cached.path,
                "group": match.group("group"),
            }
        elif cached.package == "BPCells" and (
            match := re.fullmatch(
                r"function\(x\) BPCells::open_matrix_anndata_hdf5"
                r"\(path = x, group = (?P<quote>['\"])(?P<group>[^'\"]+)"
                r"(?P=quote)\)",
                loader,
            )
        ):
            specification = {
                "class": "AnnDataMatrixH5",
                "path": cached.path,
                "group": match.group("group"),
            }
        elif cached.package == "HDF5Array" and (
            match := re.fullmatch(
                r"function\(x\) HDF5Array::HDF5Array"
                r"\(filepath = x, name = (?P<quote>['\"])(?P<name>[^'\"]+)"
                r"(?P=quote), as\.sparse = (?P<sparse>TRUE|FALSE)\)",
                loader,
            )
        ):
            specification = {
                "class": "HDF5ArraySeed",
                "filepath": cached.path,
                "name": match.group("name"),
                "as_sparse": match.group("sparse") == "TRUE",
            }
        elif cached.package == "HDF5Array" and (
            match := re.fullmatch(
                r"function\(x\) HDF5Array::H5ADMatrix"
                r"\(filepath = x(?:, layer = (?P<quote>['\"])"
                r"(?P<layer>[^'\"]+)(?P=quote))?\s*\)",
                loader,
            )
        ):
            specification = {
                "class": "H5ADMatrixSeed",
                "filepath": cached.path,
            }
            if match.group("layer") is not None:
                specification["layer"] = match.group("layer")
        else:
            raise _error(
                "SaveSeuratRds loader recipe is not in the safe built-in profile",
                object_path=f"{cached.objectPath}/fxn",
                code="unsupported_sidecar_cache_recipe",
                assay=cached.assay,
                layer=cached.layer,
                sourceClass=cached.sourceClass,
                package=cached.package,
            )
        try:
            return matrix_source_from_slots(
                specification,
                object_path=f"assays/{cached.assay}/layers/{cached.layer}",
                sidecar_root=self._sidecarRoot,
                absolute_prefix_remaps=self._sidecarPathRemaps,
                limits=self._matrixLimits,
            )
        except Exception as cause:
            raise self._wrapped_item_error(
                cause,
                object_path=f"assays/{cached.assay}/layers/{cached.layer}",
                code=(
                    "unsupported_matrix"
                    if isinstance(cause, UnsupportedMatrixOperation)
                    else "invalid_matrix"
                ),
            ) from cause

    def _initialize(
        self,
        *,
        assays: Sequence[str] | None,
        reductions: Sequence[str] | None,
    ) -> None:
        root = self._document.root
        root_classes = _class_names(root, object_path="$")
        if "Seurat" not in root_classes:
            raise _error(
                "RDS root is not a Seurat object",
                object_path="$",
                code="not_seurat",
                classNames=root_classes,
            )
        assay_list = _require_slot(root, "assays", object_path="")
        reduction_list = _require_slot(root, "reductions", object_path="")
        self._assayNodes = dict(_named_nodes(assay_list, object_path="assays"))
        self._reductionNodes = dict(
            _named_nodes(reduction_list, object_path="reductions")
        )
        unknown_roles = tuple(
            name for name in self._reductionRoles if name not in self._reductionNodes
        )
        if unknown_roles:
            raise ValueError(
                "reduction_roles names reductions that the object does not hold: "
                + ", ".join(map(repr, unknown_roles))
            )
        self._load_save_seurat_cache(root)
        active_node = _require_slot(root, "active.assay", object_path="")
        self.activeAssay = _read_text_scalar(
            active_node,
            object_path="active.assay",
        )
        if self.activeAssay not in self._assayNodes:
            raise _error(
                f"active assay {self.activeAssay!r} does not exist",
                object_path="active.assay",
                code="active_assay_missing",
                activeAssay=self.activeAssay,
                availableAssays=tuple(self._assayNodes),
            )

        metadata_node = _require_slot(root, "meta.data", object_path="")
        if metadata_node.type is not RType.VECTOR or not isinstance(
            metadata_node.value, tuple
        ):
            raise _error(
                "cell meta.data is not a data.frame vector",
                object_path="meta.data",
                code="invalid_data_frame",
            )
        self.cellIds = _frame_row_ids(
            metadata_node,
            document=self._document,
            object_path="meta.data",
            expected_length=None,
            compact_ids=None,
        )
        _validate_unique_ids(
            self.cellIds,
            object_path="meta.data/row.names",
            scratch_dir=self._scratchDir,
            maximum_bytes=self._maximumIndexBytes,
        )
        self._cellMetadata = _data_frame(
            metadata_node,
            target_ids=self.cellIds,
            document=self._document,
            object_path="meta.data",
            allow_compact=False,
            scratch_dir=self._scratchDir,
            maximum_index_bytes=self._maximumIndexBytes,
            label="cell",
            selection=self._cellMetadataSelection,
        )

        self._activeIdentity: SeuratMetadataColumn
        self._activeIdentityError: SeuratImportError | None = None
        try:
            self._activeIdentity = self._build_active_identity(root)
        except SeuratImportError as error:
            self._activeIdentityError = error

        self._selectedAssays = self._selected_names(
            assays,
            available=tuple(self._assayNodes),
            kind="assay",
        )
        self._assayLayers = self._layer_overrides(
            self._requestedAssayLayers,
            available=tuple(self._assayNodes),
        )
        self._selectedReductions = self._selected_names(
            reductions,
            available=tuple(self._reductionNodes),
            kind="reduction",
        )
        # None records that the caller selected every assay or reduction.
        self.requestedAssays: tuple[str, ...] | None = (
            None if assays is None else self._selectedAssays
        )
        self.requestedReductions: tuple[str, ...] | None = (
            None if reductions is None else self._selectedReductions
        )
        assay_inspections = tuple(
            self._inspect_assay(name) for name in self._selectedAssays
        )
        reduction_inspections = tuple(
            self._inspect_reduction(name) for name in self._selectedReductions
        )
        root_notices = self._root_notices(root)
        metadata_inspection = SeuratItemInspection(
            name="meta.data",
            importable=True,
            sourceClass="data.frame",
            dimensions=(len(self.cellIds), len(self._cellMetadata.columns)),
            objectPath="meta.data",
            dtype="mixed",
            backend=type(self._cellMetadata).__name__,
            notices=self._cellMetadata.notices,
        )
        active_inspection = (
            SeuratItemInspection(
                name="active.ident",
                importable=False,
                sourceClass=None,
                dimensions=None,
                objectPath="active.ident",
                blockingDiagnostic=SeuratDiagnostic.from_error(
                    self._activeIdentityError
                ),
            )
            if self._activeIdentityError is not None
            else SeuratItemInspection(
                name="active.ident",
                importable=True,
                sourceClass="factor",
                dimensions=(len(self.cellIds),),
                objectPath="active.ident",
                dtype="factor",
                backend=type(self._activeIdentity).__name__,
            )
        )
        self._inspection = SeuratInspectResult(
            source=self._document.source.name,
            sourceDigest=self._document.source.source_sha256,
            payloadDigest=self._document.source.payload_sha256,
            compression=self._document.source.compression.value,
            activeAssay=self.activeAssay,
            nCells=len(self.cellIds),
            assays=assay_inspections,
            reductions=reduction_inspections,
            cellMetadata=metadata_inspection,
            activeIdentity=active_inspection,
            notices=root_notices,
        )

    @staticmethod
    def _selected_names(
        requested: Sequence[str] | None,
        *,
        available: tuple[str, ...],
        kind: str,
    ) -> tuple[str, ...]:
        if requested is None:
            return available
        return _selection_names(requested, kind=kind)

    @staticmethod
    def _role_overrides(
        requested: Mapping[str, ReductionRole] | None,
    ) -> dict[str, ReductionRole]:
        if requested is None:
            return {}
        if not isinstance(requested, Mapping):
            raise TypeError(
                "reduction_roles must map reduction names to 'umap', 'tsne', or "
                "'coordinates'"
            )
        result: dict[str, ReductionRole] = {}
        for name, role in requested.items():
            if role not in {"umap", "tsne", "coordinates"}:
                raise ValueError(
                    f"reduction role for {name!r} must be 'umap', 'tsne', or "
                    f"'coordinates', not {role!r}"
                )
            result[str(name)] = role
        return result

    @staticmethod
    def _layer_overrides(
        requested: Mapping[str, Sequence[str]] | None,
        *,
        available: tuple[str, ...],
    ) -> dict[str, tuple[str, ...]]:
        if requested is None:
            return {}
        if not isinstance(requested, Mapping):
            raise TypeError("assay_layers must map assay names to layer-name sequences")
        result: dict[str, tuple[str, ...]] = {}
        for raw_assay, raw_layers in requested.items():
            assay = str(raw_assay)
            if assay not in available:
                raise ValueError(
                    f"assay layer override references unknown assay {assay!r}"
                )
            if isinstance(raw_layers, str | bytes):
                raise TypeError(
                    f"layer override for assay {assay!r} must be a sequence"
                )
            layers = tuple(str(value) for value in raw_layers)
            if not layers:
                raise ValueError(
                    f"layer override for assay {assay!r} must not be empty"
                )
            if len(set(layers)) != len(layers):
                raise ValueError(
                    f"layer override for assay {assay!r} contains duplicates"
                )
            result[assay] = layers
        return result

    def _build_active_identity(self, root: RNode) -> SeuratMetadataColumn:
        if "active.ident" in self._cellMetadata.columnNames:
            raise _error(
                "active.ident conflicts with a cell metadata column of the same name",
                object_path="active.ident",
                code="active_identity_conflict",
                column="active.ident",
            )
        node = _require_slot(root, "active.ident", object_path="")
        classes = _class_names(node, object_path="active.ident")
        if "factor" not in classes:
            raise _error(
                "active.ident must be a factor",
                object_path="active.ident",
                code="invalid_active_identity",
                classNames=classes,
            )
        names_node = get_attribute(node, "names")
        if names_node is None:
            raise _error(
                "active.ident names are missing",
                object_path="active.ident/names",
                code="missing_active_identity_names",
            )
        source_ids = SeuratStringVector(
            _string_values(
                names_node,
                object_path="active.ident/names",
            ),
            self._document,
            object_path="active.ident/names",
        )
        index = _alignment(
            source_ids,
            self.cellIds,
            object_path="active.ident/names",
            scratch_dir=self._scratchDir,
            maximum_bytes=self._maximumIndexBytes,
        )
        column, _notices = _metadata_column(
            node,
            name="active.ident",
            length=len(self.cellIds),
            alignment=index,
            document=self._document,
            object_path="active.ident",
            maximum_metadata_bytes=self._maximumIndexBytes,
        )
        return column

    def _root_notices(self, root: RNode) -> tuple[SeuratNotice, ...]:
        notices: list[SeuratNotice] = []
        for name, node in iter_attributes(root):
            if name in _ROOT_IMPORTED_SLOTS or not _node_has_content(node):
                continue
            if name == "tools" and self._saveCachePresent:
                notices.append(
                    SeuratNotice(
                        code="used_save_seurat_rds_cache",
                        message="recognized SaveSeuratRds sidecar cache was inspected",
                        objectPath="tools/SaveSeuratRds",
                        context={
                            "cachedAssays": tuple(self._cachedLayers),
                            "valid": self._saveCacheError is None,
                        },
                    )
                )
                continue
            if name in _ROOT_IGNORED_SLOTS or name not in {
                "project.name",
                "version",
            }:
                notices.append(
                    SeuratNotice(
                        code="ignored_seurat_slot",
                        message=f"Seurat slot {name!r} is not imported",
                        objectPath=name,
                        context={"rType": node.type.name},
                    )
                )
        return tuple(notices)

    def _inspect_assay(self, name: str) -> SeuratItemInspection:
        object_path = f"assays/{name}"
        node = self._assayNodes.get(name)
        if node is None:
            error = _error(
                f"assay {name!r} does not exist",
                object_path=object_path,
                code="assay_not_found",
                availableAssays=tuple(self._assayNodes),
            )
            self._assayErrors[name] = error
            return SeuratItemInspection(
                name=name,
                importable=False,
                sourceClass=None,
                dimensions=None,
                objectPath=object_path,
                blockingDiagnostic=SeuratDiagnostic.from_error(error),
            )
        classes: tuple[str, ...] = ()
        blocked_error: SeuratImportError
        try:
            classes = _class_names(node, object_path=object_path)
            storage_kind = _assay_storage_kind(
                node,
                classes,
                object_path=object_path,
            )
            if storage_kind == "assay5":
                assay = self._build_assay5(name, node)
            else:
                assay = self._build_legacy_assay(name, node)
            self._assayModels[name] = assay
            from ._seurat.sources import BaseMatrixSource, _matrix_sources

            for matrix in _matrix_sources(assay.counts):
                if isinstance(matrix, BaseMatrixSource):
                    matrix._tempDir = (
                        None if self._scratchDir is None else Path(self._scratchDir)
                    )
            source = getattr(assay.counts, "_source", assay.counts)
            estimate = assay.counts.estimate_read_memory(
                0,
                min(1, assay.dimensions[1]),
            )
            return SeuratItemInspection(
                name=name,
                importable=True,
                sourceClass=assay.sourceClass,
                dimensions=assay.dimensions,
                objectPath=object_path,
                dtype=assay.counts.dtype.str,
                backend=type(source).__name__,
                memoryEstimate=estimate,
                notices=assay.notices,
            )
        except SeuratImportError as error:
            blocked_error = error
            self._assayErrors[name] = blocked_error
        except Exception as cause:
            blocked_error = self._wrapped_item_error(
                cause,
                object_path=object_path,
                code=(
                    "unsupported_matrix"
                    if isinstance(cause, UnsupportedMatrixOperation)
                    else "invalid_assay"
                ),
            )
            self._assayErrors[name] = blocked_error
        return SeuratItemInspection(
            name=name,
            importable=False,
            sourceClass=classes[0] if classes else None,
            dimensions=None,
            objectPath=object_path,
            blockingDiagnostic=SeuratDiagnostic.from_error(blocked_error),
        )

    def _inspect_reduction(self, name: str) -> SeuratItemInspection:
        object_path = f"reductions/{name}"
        node = self._reductionNodes.get(name)
        if node is None:
            error = _error(
                f"reduction {name!r} does not exist",
                object_path=object_path,
                code="reduction_not_found",
                availableReductions=tuple(self._reductionNodes),
            )
            self._reductionErrors[name] = error
            return SeuratItemInspection(
                name=name,
                importable=False,
                sourceClass=None,
                dimensions=None,
                objectPath=object_path,
                blockingDiagnostic=SeuratDiagnostic.from_error(error),
            )
        classes: tuple[str, ...] = ()
        blocked_error: SeuratImportError
        try:
            classes = _class_names(node, object_path=object_path)
            if "DimReduc" not in classes:
                raise _error(
                    "reduction does not expose DimReduc capabilities",
                    object_path=object_path,
                    code="unsupported_reduction_class",
                    classNames=classes,
                )
            reduction = self._build_reduction(name, node)
            self._reductionModels[name] = reduction
            output_bytes = (
                min(1, reduction.dimensions[0])
                * reduction.dimensions[1]
                * reduction.cellEmbeddings.dtype.itemsize
            )
            return SeuratItemInspection(
                name=name,
                importable=True,
                sourceClass=reduction.sourceClass,
                dimensions=reduction.dimensions,
                objectPath=object_path,
                dtype=reduction.cellEmbeddings.dtype.str,
                backend=type(reduction.cellEmbeddings).__name__,
                memoryEstimate=MemoryEstimate(
                    workingBytes=output_bytes,
                    outputBytes=output_bytes,
                ),
                notices=reduction.notices,
                assayUsed=reduction.assayUsed,
                role=reduction.role,
            )
        except SeuratImportError as error:
            blocked_error = error
            self._reductionErrors[name] = blocked_error
        except Exception as cause:
            blocked_error = self._wrapped_item_error(
                cause,
                object_path=object_path,
                code="invalid_reduction",
            )
            self._reductionErrors[name] = blocked_error
        return SeuratItemInspection(
            name=name,
            importable=False,
            sourceClass=classes[0] if classes else None,
            dimensions=None,
            objectPath=object_path,
            blockingDiagnostic=SeuratDiagnostic.from_error(blocked_error),
        )

    @staticmethod
    def _wrapped_item_error(
        cause: Exception,
        *,
        object_path: str,
        code: str,
    ) -> SeuratImportError:
        source_path = getattr(cause, "objectPath", object_path)
        return _error(
            str(cause),
            object_path=str(source_path),
            code=code,
            causeType=type(cause).__name__,
        )

    def _fragment_source_from_node(
        self,
        node: RNode,
        *,
        object_path: str,
    ) -> FragmentSource:
        classes = _class_names(node, object_path=object_path)
        if node.type is not RType.S4:
            raise _error(
                f"fragment source uses unsupported R type {node.type.name}",
                object_path=object_path,
                code="unsupported_fragment_structure",
                rType=node.type.name,
                classNames=classes,
            )
        slots: dict[str, Any] = {}
        for name, value in iter_attributes(node):
            if name == "class":
                continue
            slots[name] = _matrix_slot_value(
                value,
                name=name,
                object_path=f"{object_path}/{name}",
                reader=self,
            )
        try:
            return fragment_source_from_slots(
                {"class": classes, "slots": slots},
                object_path=object_path,
                sidecar_root=self._sidecarRoot,
                absolute_prefix_remaps=self._sidecarPathRemaps,
                limits=self._matrixLimits,
            )
        except Exception as cause:
            raise self._wrapped_item_error(
                cause,
                object_path=object_path,
                code=(
                    "unsupported_matrix"
                    if isinstance(cause, UnsupportedMatrixOperation)
                    else "invalid_matrix"
                ),
            ) from cause

    def _matrix_source_from_node(
        self,
        node: RNode,
        *,
        object_path: str,
    ) -> MatrixSource:
        classes = _class_names(node, object_path=object_path)
        if node.type in {
            RType.LOGICAL,
            RType.INTEGER,
            RType.REAL,
            RType.COMPLEX,
            RType.RAW,
            RType.ALTREP,
        }:
            values = _unwrap_atomic(node, object_path=object_path)
            shape = _matrix_dimensions(node, object_path=object_path)
            specification: dict[str, Any] = {
                "class": classes or ("matrix", "array"),
                ".Data": values,
                "dim": shape,
                "Dimnames": (None, None),
            }
        elif node.type is RType.S4:
            renamed = bool(classes) and classes[0] in {
                "DelayedSetDimnames",
                "RenameDims",
            }
            slots: dict[str, Any] = {}
            for name, value in iter_attributes(node):
                if name == "class" or (
                    name in {"Dimnames", "dimnames"} and not renamed
                ):
                    continue
                slots[name] = _matrix_slot_value(
                    value,
                    name=name,
                    object_path=f"{object_path}/{name}",
                    reader=self,
                )
            specification = {"class": classes, "slots": slots}
        else:
            raise _error(
                f"matrix uses unsupported R type {node.type.name}",
                object_path=object_path,
                code="unsupported_matrix_structure",
                rType=node.type.name,
                classNames=classes,
            )
        try:
            return matrix_source_from_slots(
                specification,
                object_path=object_path,
                sidecar_root=self._sidecarRoot,
                absolute_prefix_remaps=self._sidecarPathRemaps,
                limits=self._matrixLimits,
            )
        except SeuratImportError:
            raise
        except Exception as cause:
            raise self._wrapped_item_error(
                cause,
                object_path=object_path,
                code=(
                    "unsupported_matrix"
                    if isinstance(cause, UnsupportedMatrixOperation)
                    else "invalid_matrix"
                ),
            ) from cause

    def _build_legacy_assay(self, name: str, node: RNode) -> SeuratAssay:
        object_path = f"assays/{name}"
        override = self._assayLayers.get(name)
        if override is not None and override != ("counts",):
            raise _error(
                "legacy Assay layer override must select only 'counts'",
                object_path=f"{object_path}/counts",
                code="invalid_layer_override",
                selectedLayers=override,
            )
        counts_node = _require_slot(node, "counts", object_path=object_path)
        source = self._matrix_source_from_node(
            counts_node,
            object_path=f"{object_path}/counts",
        )
        if source.shape[1] == 0 and len(self.cellIds) > 0:
            # IntegrateData and data-only assays leave counts as an empty
            # matrix and keep their values in the normalized data slot.
            data_node = get_slot(node, "data")
            raise _error(
                "legacy assay holds no raw counts: its counts slot is empty",
                object_path=f"{object_path}/counts",
                code="counts_layer_missing",
                dimensions=source.shape,
                dataSlot=data_node is not None and _node_has_content(data_node),
            )
        feature_ids, cell_ids = _matrix_dimnames(
            counts_node,
            document=self._document,
            object_path=f"{object_path}/counts",
        )
        if (len(feature_ids), len(cell_ids)) != source.shape:
            raise _error(
                "counts Dimnames conflict with the matrix dimensions",
                object_path=f"{object_path}/counts/Dimnames",
                code="dimnames_length_mismatch",
                dimensions=source.shape,
                rowIds=len(feature_ids),
                columnIds=len(cell_ids),
            )
        _validate_unique_ids(
            feature_ids,
            object_path=f"{object_path}/counts/Dimnames/0",
            scratch_dir=self._scratchDir,
            maximum_bytes=self._maximumIndexBytes,
        )
        if not _identifiers_equal(cell_ids, self.cellIds):
            raise _error(
                "legacy assay cell identifiers conflict with global cell order",
                object_path=f"{object_path}/counts/Dimnames/1",
                code="assay_cell_id_conflict",
            )
        metadata_node = _require_slot(
            node,
            "meta.features",
            object_path=object_path,
        )
        feature_metadata = _data_frame(
            metadata_node,
            target_ids=feature_ids,
            document=self._document,
            object_path=f"{object_path}/meta.features",
            allow_compact=True,
            scratch_dir=self._scratchDir,
            maximum_index_bytes=self._maximumIndexBytes,
        )
        classes = _class_names(node, object_path=object_path)
        notices: list[SeuratNotice] = list(feature_metadata.notices)
        umi_assay: str | None = None
        if "SCTAssay" in classes:
            umi_assay = _sct_umi_assay(node)
            notices.append(
                SeuratNotice(
                    code="sct_corrected_counts",
                    message=(
                        f"counts of SCTAssay {name!r} are SCTransform-corrected "
                        "counts, not the raw counts"
                        + ("" if umi_assay is None else f" of assay {umi_assay!r}")
                    ),
                    objectPath=f"{object_path}/counts",
                    context={"umiAssay": umi_assay},
                )
            )
        for slot_name, slot in iter_attributes(node):
            if slot_name in {"data", "scale.data"} and _node_has_content(slot):
                notices.append(
                    SeuratNotice(
                        code="ignored_normalized_layer",
                        message=f"normalized slot {slot_name!r} is not imported",
                        objectPath=f"{object_path}/{slot_name}",
                        context={},
                    )
                )
            elif slot_name not in {
                "class",
                "counts",
                "key",
                "meta.features",
            } and _node_has_content(slot):
                notices.append(
                    SeuratNotice(
                        code="ignored_assay_slot",
                        message=f"assay slot {slot_name!r} is not imported",
                        objectPath=f"{object_path}/{slot_name}",
                        context={"rType": slot.type.name},
                    )
                )
        owned = _OwnedMatrixSource(
            source,
            self._document,
            object_path=f"{object_path}/counts",
            max_block_bytes=self._matrixLimits.maxBlockBytes,
        )
        return SeuratAssay(
            name=name,
            sourceClass=classes[0],
            counts=owned,
            featureIds=feature_ids,
            cellIds=self.cellIds,
            cellMembership=SeuratMembership(len(self.cellIds)),
            featureMetadata=feature_metadata,
            notices=tuple(notices),
            objectPath=object_path,
            umiAssay=umi_assay,
        )

    def _build_logmap(self, node: RNode, *, object_path: str) -> _LogMap:
        classes = _class_names(node, object_path=object_path)
        if "LogMap" not in classes:
            raise _error(
                "membership slot is not a LogMap",
                object_path=object_path,
                code="invalid_logmap",
                classNames=classes,
            )
        if node.type is not RType.LOGICAL:
            raise _error(
                "LogMap values must be logical",
                object_path=object_path,
                code="invalid_logmap",
                rType=node.type.name,
            )
        values = _unwrap_atomic(node, object_path=object_path)
        shape = _matrix_dimensions(node, object_path=object_path)
        row_ids, layer_names = _matrix_dimnames(
            node,
            document=self._document,
            object_path=object_path,
        )
        _validate_unique_ids(
            row_ids,
            object_path=f"{object_path}/Dimnames/0",
            scratch_dir=self._scratchDir,
            maximum_bytes=self._maximumIndexBytes,
        )
        _validate_unique_ids(
            layer_names,
            object_path=f"{object_path}/Dimnames/1",
            scratch_dir=self._scratchDir,
            maximum_bytes=self._maximumIndexBytes,
        )
        if shape != (len(row_ids), len(layer_names)):
            raise _error(
                "LogMap dimensions conflict with Dimnames",
                object_path=f"{object_path}/dim",
                code="logmap_dimension_mismatch",
                dimensions=shape,
                rowIds=len(row_ids),
                layerNames=len(layer_names),
            )
        if len(values) != shape[0] * shape[1]:
            raise _error(
                "LogMap value count conflicts with dimensions",
                object_path=object_path,
                code="logmap_dimension_mismatch",
                values=len(values),
                dimensions=shape,
            )
        result = _LogMap(
            rowIds=row_ids,
            layerNames=layer_names,
            values=values,
            objectPath=object_path,
            maximumIndexBytes=self._maximumIndexBytes,
        )
        return result

    def _cached_axis_positions(
        self,
        source_ids: Sequence[str] | None,
        target_ids: Sequence[str],
        source_size: int,
        *,
        object_path: str,
    ) -> NDArray[np.int64]:
        if source_ids is None:
            if source_size != len(target_ids):
                raise _error(
                    "SaveSeuratRds removed the layer membership map and the "
                    "sidecar has no identifiers to reconstruct it",
                    object_path=object_path,
                    code="irrecoverable_sidecar_cache",
                    sourceSize=source_size,
                    targetSize=len(target_ids),
                )
            return np.arange(source_size, dtype=np.int64)
        if len(source_ids) != source_size:
            raise _error(
                "sidecar identifier length conflicts with its matrix dimension",
                object_path=object_path,
                code="sidecar_dimension_mismatch",
                sourceSize=source_size,
                identifierCount=len(source_ids),
            )
        return _positions_in_target(
            source_ids,
            target_ids,
            object_path=object_path,
            scratch_dir=self._scratchDir,
            maximum_bytes=self._maximumIndexBytes,
        )

    def _build_assay5(self, name: str, node: RNode) -> SeuratAssay:
        object_path = f"assays/{name}"
        layers_node = _require_slot(node, "layers", object_path=object_path)
        layer_nodes = _named_nodes(
            layers_node,
            object_path=f"{object_path}/layers",
        )
        cached_layers = self._cachedLayers.get(name, ())
        in_object_names = {layer_name for layer_name, _ in layer_nodes}
        duplicates = tuple(
            cached.layer for cached in cached_layers if cached.layer in in_object_names
        )
        if duplicates:
            raise _error(
                "SaveSeuratRds cache duplicates an in-object layer",
                object_path="tools/SaveSeuratRds",
                code="invalid_sidecar_cache",
                assay=name,
                duplicateLayers=duplicates,
            )
        layer_entries: tuple[
            tuple[str, RNode | _CachedLayerSpec],
            ...,
        ] = (
            *layer_nodes,
            *((cached.layer, cached) for cached in cached_layers),
        )
        cells = self._build_logmap(
            _require_slot(node, "cells", object_path=object_path),
            object_path=f"{object_path}/cells",
        )
        features = self._build_logmap(
            _require_slot(node, "features", object_path=object_path),
            object_path=f"{object_path}/features",
        )
        # The assay's cells may follow any order; stitching places each layer's
        # cells by their global positions.
        global_positions = _positions_in_target(
            cells.rowIds,
            self.cellIds,
            object_path=f"{object_path}/cells/Dimnames/0",
            scratch_dir=self._scratchDir,
            maximum_bytes=self._maximumIndexBytes,
        )
        resident_index_bytes = int(global_positions.nbytes) + len(self.cellIds)
        available_count_layers = tuple(
            (layer_name, layer_value)
            for layer_name, layer_value in layer_entries
            if layer_name == "counts"
            or (layer_name.startswith("counts.") and len(layer_name) > len("counts."))
        )
        if not available_count_layers and self._saveCacheError is not None:
            raise self._saveCacheError
        override = self._assayLayers.get(name)
        if override is None:
            count_layers = available_count_layers
        else:
            raw_count_names = {layer_name for layer_name, _ in available_count_layers}
            invalid = tuple(
                layer_name
                for layer_name in override
                if layer_name not in raw_count_names
            )
            if invalid:
                raise _error(
                    "Assay5 layer override contains a non-count or missing layer",
                    object_path=f"{object_path}/layers",
                    code="invalid_layer_override",
                    invalidLayers=invalid,
                    availableCountLayers=tuple(
                        layer_name for layer_name, _ in available_count_layers
                    ),
                )
            selected = set(override)
            count_layers = tuple(
                (layer_name, layer_node)
                for layer_name, layer_node in available_count_layers
                if layer_name in selected
            )
        if not count_layers:
            raise _error(
                "Assay5 has no raw count-bearing layer",
                object_path=f"{object_path}/layers",
                code="counts_layer_missing",
            )
        for layer_name, layer_value in count_layers:
            if (
                not isinstance(layer_value, _CachedLayerSpec)
                and layer_name not in cells.layerNames
            ):
                raise _error(
                    f"cell LogMap has no column for layer {layer_name!r}",
                    object_path=f"{object_path}/cells",
                    code="logmap_layer_missing",
                    layer=layer_name,
                )
            if (
                not isinstance(layer_value, _CachedLayerSpec)
                and layer_name not in features.layerNames
            ):
                raise _error(
                    f"feature LogMap has no column for layer {layer_name!r}",
                    object_path=f"{object_path}/features",
                    code="logmap_layer_missing",
                    layer=layer_name,
                )
        placements: list[LayerPlacement] = []
        selected_positions: list[NDArray[np.int64]] = []
        for layer_name, layer_value in count_layers:
            layer_path = f"{object_path}/layers/{layer_name}"
            if isinstance(layer_value, _CachedLayerSpec):
                source = self._cached_layer_source(layer_value)
                feature_indices = self._cached_axis_positions(
                    source.row_names,
                    features.rowIds,
                    source.shape[0],
                    object_path=f"{layer_path}/Dimnames/0",
                )
                assay_cell_indices = self._cached_axis_positions(
                    source.column_names,
                    cells.rowIds,
                    source.shape[1],
                    object_path=f"{layer_path}/Dimnames/1",
                )
            else:
                source = self._matrix_source_from_node(
                    layer_value,
                    object_path=layer_path,
                )
                feature_indices = features.membership(layer_name)
                assay_cell_indices = cells.membership(layer_name)
            resident_index_bytes += int(
                feature_indices.nbytes + assay_cell_indices.nbytes
            )
            if resident_index_bytes * 4 > self._maximumIndexBytes:
                raise _error(
                    "Assay5 stitching indexes exceed their memory budget",
                    object_path=f"{object_path}/layers",
                    code="metadata_index_limit",
                    requiredBytes=resident_index_bytes * 4,
                    maximumBytes=self._maximumIndexBytes,
                )
            if source.shape != (feature_indices.size, assay_cell_indices.size):
                raise _error(
                    f"layer shape {source.shape} does not match LogMap membership "
                    f"({feature_indices.size}, {assay_cell_indices.size})",
                    object_path=layer_path,
                    code="layer_membership_dimension_mismatch",
                    sourceDimensions=source.shape,
                    featureMembership=int(feature_indices.size),
                    cellMembership=int(assay_cell_indices.size),
                )
            layer_global_positions = global_positions[assay_cell_indices]
            resident_index_bytes += int(layer_global_positions.nbytes)
            if resident_index_bytes * 4 > self._maximumIndexBytes:
                raise _error(
                    "Assay5 stitching indexes exceed their memory budget",
                    object_path=f"{object_path}/layers",
                    code="metadata_index_limit",
                    requiredBytes=resident_index_bytes * 4,
                    maximumBytes=self._maximumIndexBytes,
                )
            placements.append(
                LayerPlacement(
                    source,
                    featureIndices=feature_indices,
                    cellIndices=layer_global_positions,
                    name=layer_name,
                )
            )
            selected_positions.append(layer_global_positions)
        # The assay measures exactly the cells of its selected count layers; a
        # cell that only an unselected layer holds is not a member.
        resident_index_bytes += len(self.cellIds) + np.dtype(np.int64).itemsize * min(
            len(self.cellIds),
            sum(int(positions.size) for positions in selected_positions),
        )
        if resident_index_bytes * 4 > self._maximumIndexBytes:
            raise _error(
                "Assay5 stitching indexes exceed their memory budget",
                object_path=f"{object_path}/layers",
                code="metadata_index_limit",
                requiredBytes=resident_index_bytes * 4,
                maximumBytes=self._maximumIndexBytes,
            )
        measured = np.zeros(len(self.cellIds), dtype=np.bool_)
        for positions in selected_positions:
            measured[positions] = True
        member_positions = np.flatnonzero(measured).astype(np.int64, copy=False)
        del measured, selected_positions
        try:
            stitched = LayerStitchMatrixSource(
                placements,
                row_names=features.rowIds,
                column_names=self.cellIds,
                limits=self._matrixLimits,
            )
        except MatrixSourceError as cause:
            raise _error(
                str(cause),
                object_path=f"{object_path}/layers",
                code="layer_stitch_conflict",
                causeType=type(cause).__name__,
            ) from cause

        metadata_node = _require_slot(
            node,
            "meta.data",
            object_path=object_path,
        )
        feature_metadata = _data_frame(
            metadata_node,
            target_ids=features.rowIds,
            document=self._document,
            object_path=f"{object_path}/meta.data",
            allow_compact=True,
            scratch_dir=self._scratchDir,
            maximum_index_bytes=self._maximumIndexBytes,
        )
        notices: list[SeuratNotice] = list(feature_metadata.notices)
        selected_count_names = {layer_name for layer_name, _ in count_layers}
        available_count_names = {layer_name for layer_name, _ in available_count_layers}
        for layer_name, layer_value in count_layers:
            if isinstance(layer_value, _CachedLayerSpec):
                notices.append(
                    SeuratNotice(
                        code="restored_sidecar_cache_layer",
                        message=(
                            f"raw count layer {layer_name!r} was reconstructed "
                            "from a safe SaveSeuratRds cache recipe"
                        ),
                        objectPath=layer_value.objectPath,
                        context={
                            "package": layer_value.package,
                            "sourceClass": layer_value.sourceClass,
                        },
                    )
                )
        for layer_name, _ in layer_entries:
            if layer_name in selected_count_names:
                continue
            normalized = (
                layer_name == "data"
                or layer_name.startswith("data.")
                or layer_name == "scale.data"
                or layer_name.startswith("scale.data.")
            )
            unselected_count = layer_name in available_count_names
            notices.append(
                SeuratNotice(
                    code=(
                        "ignored_unselected_count_layer"
                        if unselected_count
                        else (
                            "ignored_normalized_layer"
                            if normalized
                            else "ignored_non_count_layer"
                        )
                    ),
                    message=(
                        f"raw count layer {layer_name!r} was not selected"
                        if unselected_count
                        else f"layer {layer_name!r} is not a raw count-bearing layer"
                    ),
                    objectPath=f"{object_path}/layers/{layer_name}",
                    context={},
                )
            )
        for slot_name, slot in iter_attributes(node):
            # ``key`` and ``default`` (how many layers Seurat reads by
            # default) describe the assay rather than hold its data.
            if slot_name not in {
                "cells",
                "class",
                "default",
                "features",
                "key",
                "layers",
                "meta.data",
            } and _node_has_content(slot):
                notices.append(
                    SeuratNotice(
                        code="ignored_assay_slot",
                        message=f"assay slot {slot_name!r} is not imported",
                        objectPath=f"{object_path}/{slot_name}",
                        context={"rType": slot.type.name},
                    )
                )
        owned = _OwnedMatrixSource(
            stitched,
            self._document,
            object_path=f"{object_path}/layers",
            max_block_bytes=self._matrixLimits.maxBlockBytes,
        )
        return SeuratAssay(
            name=name,
            sourceClass=_class_names(node, object_path=object_path)[0],
            counts=owned,
            featureIds=features.rowIds,
            cellIds=self.cellIds,
            cellMembership=SeuratMembership(
                len(self.cellIds),
                member_positions,
            ),
            featureMetadata=feature_metadata,
            notices=tuple(notices),
            objectPath=object_path,
        )

    def _r_matrix(
        self,
        node: RNode,
        *,
        object_path: str,
        unique_rows: Sequence[str] | None = None,
    ) -> tuple[SeuratRMatrix, bool]:
        """Read a dense R matrix whose Dimnames hold unique identifiers.

        Row identifiers equal to ``unique_rows``, which are already known to
        be unique, skip their own uniqueness check.

        Returns:
            The matrix, and whether its rows equal ``unique_rows``.
        """
        values = _unwrap_atomic(node, object_path=object_path)
        shape = _matrix_dimensions(node, object_path=object_path)
        rows, columns = _matrix_dimnames(
            node,
            document=self._document,
            object_path=object_path,
        )
        if len(rows) != shape[0] or len(columns) != shape[1]:
            raise _error(
                "matrix dimensions conflict with Dimnames",
                object_path=f"{object_path}/Dimnames",
                code="dimnames_length_mismatch",
                dimensions=shape,
                rowIds=len(rows),
                columnIds=len(columns),
            )
        rows_match = unique_rows is not None and _identifiers_equal(rows, unique_rows)
        if not rows_match:
            _validate_unique_ids(
                rows,
                object_path=f"{object_path}/Dimnames/0",
                scratch_dir=self._scratchDir,
                maximum_bytes=self._maximumIndexBytes,
            )
        _validate_unique_ids(
            columns,
            object_path=f"{object_path}/Dimnames/1",
            scratch_dir=self._scratchDir,
            maximum_bytes=self._maximumIndexBytes,
        )
        matrix = SeuratRMatrix(
            values,
            shape,
            row_ids=rows,
            column_ids=columns,
            document=self._document,
            object_path=object_path,
        )
        return matrix, rows_match

    def _embedding_role(
        self,
        name: str,
        key: str | None,
        columns: int,
    ) -> str | None:
        """Return ``umap`` or ``tsne`` for a display embedding, else None."""
        override = self._reductionRoles.get(name)
        if override is not None:
            return None if override == "coordinates" else override
        if columns not in {2, 3}:
            return None
        # The key, such as UMAP_, wnnUMAP_, or tSNE_, names the method that
        # computed the reduction; the plain names decide when it names
        # neither.
        folded_key = "" if key is None else key.casefold()
        if "umap" in folded_key:
            return "umap"
        if _TSNE_KEY.search(folded_key) is not None:
            return "tsne"
        folded_name = name.casefold()
        if folded_name == "umap":
            return "umap"
        if folded_name in {"tsne", "t-sne"}:
            return "tsne"
        return None

    def _build_reduction(self, name: str, node: RNode) -> SeuratReduction:
        object_path = f"reductions/{name}"
        embeddings, in_cell_order = self._r_matrix(
            _require_slot(node, "cell.embeddings", object_path=object_path),
            object_path=f"{object_path}/cell.embeddings",
            unique_rows=self.cellIds,
        )
        notices: list[SeuratNotice] = []
        cell_positions: NDArray[np.int64] | None = None
        if not in_cell_order:
            # A reduction of some of the cells, such as one computed on the
            # sketch of a Seurat v5 sketch workflow, or of the cells in another
            # order, is aligned to the object's cells by name.
            cell_positions = _positions_in_target(
                embeddings.rowIds,
                self.cellIds,
                object_path=f"{object_path}/cell.embeddings/Dimnames/0",
                scratch_dir=self._scratchDir,
                maximum_bytes=self._maximumIndexBytes,
                missing_message="reduction cells are absent from the object's cells",
                missing_code="reduction_cell_id_conflict",
            )
            notices.append(
                SeuratNotice(
                    code="aligned_reduction_cells",
                    message=(
                        f"reduction rows hold {cell_positions.size} of the object's "
                        f"{len(self.cellIds)} cells, not all in the object's order; "
                        "they are aligned to the cells by name"
                    ),
                    objectPath=f"{object_path}/cell.embeddings/Dimnames/0",
                    context={
                        "cells": int(cell_positions.size),
                        "objectCells": len(self.cellIds),
                    },
                )
            )
        assay_used = _read_text_scalar(
            _require_slot(node, "assay.used", object_path=object_path),
            object_path=f"{object_path}/assay.used",
        )
        # The coordinates need no assay; only feature loadings need the
        # features of the assay that the reduction was computed on.
        assay = self._assayModels.get(assay_used)
        if assay is None:
            if assay_used not in self._assayNodes:
                reason = "missing"
            elif assay_used not in self._selectedAssays:
                reason = "not_selected"
            else:
                reason = self._assayErrors[assay_used].code
            notices.append(
                SeuratNotice(
                    code="reduction_assay_unavailable",
                    message=(
                        f"assay {assay_used!r} of reduction {name!r} is not "
                        f"imported ({reason}); the reduction imports its cell "
                        "coordinates without it"
                    ),
                    objectPath=f"{object_path}/assay.used",
                    context={"assayUsed": assay_used, "reason": reason},
                )
            )

        loadings_node = get_slot(node, "feature.loadings")
        feature_loadings: SeuratRMatrix | None = None
        if loadings_node is not None:
            loading_values = _unwrap_atomic(
                loadings_node,
                object_path=f"{object_path}/feature.loadings",
            )
            loading_dim = get_attribute(loadings_node, "Dim") or get_attribute(
                loadings_node, "dim"
            )
            loading_shape = (
                (0, 0)
                if loading_dim is None and len(loading_values) == 0
                else _matrix_dimensions(
                    loadings_node,
                    object_path=f"{object_path}/feature.loadings",
                )
            )
            has_loadings = loading_shape[0] > 0 and loading_shape[1] > 0
            if has_loadings and assay is None:
                notices.append(
                    SeuratNotice(
                        code="dropped_reduction_loadings",
                        message=(
                            f"feature loadings of reduction {name!r} are not "
                            f"imported, because assay {assay_used!r} is not"
                        ),
                        objectPath=f"{object_path}/feature.loadings",
                        context={"assayUsed": assay_used},
                    )
                )
            elif has_loadings and assay is not None:
                feature_loadings, _ = self._r_matrix(
                    loadings_node,
                    object_path=f"{object_path}/feature.loadings",
                )
                if not _identifiers_equal(
                    feature_loadings.columnIds,
                    embeddings.columnIds,
                ):
                    raise _error(
                        "loading component identifiers conflict with embeddings",
                        object_path=(f"{object_path}/feature.loadings/Dimnames/1"),
                        code="loading_component_id_conflict",
                    )
                _positions_in_target(
                    feature_loadings.rowIds,
                    assay.featureIds,
                    object_path=f"{object_path}/feature.loadings/Dimnames/0",
                    scratch_dir=self._scratchDir,
                    maximum_bytes=self._maximumIndexBytes,
                    missing_message=(
                        "loading features are absent from the referenced assay"
                    ),
                    missing_code="loading_feature_id_conflict",
                )

        stdev_node = get_slot(node, "stdev")
        stdev: SeuratNumericVector | None = None
        if stdev_node is not None:
            stdev_values = _unwrap_atomic(
                stdev_node,
                object_path=f"{object_path}/stdev",
            )
            if len(stdev_values) not in {0, embeddings.shape[1]}:
                raise _error(
                    f"stdev has length {len(stdev_values)}; expected "
                    f"{embeddings.shape[1]}",
                    object_path=f"{object_path}/stdev",
                    code="stdev_length_mismatch",
                    actual=len(stdev_values),
                    expected=embeddings.shape[1],
                )
            if len(stdev_values):
                stdev = SeuratNumericVector(
                    stdev_values,
                    self._document,
                    object_path=f"{object_path}/stdev",
                )

        for slot_name, slot in iter_attributes(node):
            if slot_name == "feature.loadings.projected" and _node_has_content(slot):
                notices.append(
                    SeuratNotice(
                        code="ignored_projected_loadings",
                        message="projected feature loadings are not imported",
                        objectPath=f"{object_path}/{slot_name}",
                        context={},
                    )
                )
            elif slot_name not in {
                "assay.used",
                "cell.embeddings",
                "class",
                "feature.loadings",
                "global",
                "key",
                "stdev",
            } and _node_has_content(slot):
                notices.append(
                    SeuratNotice(
                        code="ignored_reduction_slot",
                        message=f"reduction slot {slot_name!r} is not imported",
                        objectPath=f"{object_path}/{slot_name}",
                        context={"rType": slot.type.name},
                    )
                )
        key = _optional_text(get_slot(node, "key"))
        embedding_role = self._embedding_role(name, key, embeddings.shape[1])
        return SeuratReduction(
            name=name,
            sourceClass=_class_names(node, object_path=object_path)[0],
            role="graphCoordinates" if embedding_role is None else "displayEmbedding",
            cellEmbeddings=embeddings,
            featureLoadings=feature_loadings,
            stdev=stdev,
            assayUsed=assay_used,
            notices=tuple(notices),
            objectPath=object_path,
            embeddingRole=embedding_role,
            key=key,
            cellPositions=cell_positions,
        )

    # Scarf's reader interface, which ``scarf.SeuratToZarr`` reads. The
    # members above are CyteArc's reader.

    _LONE_SURROGATES = re.compile("[\ud800-\udfff]")
    # The dtype that stores the counts of each assay, by assay name.
    _countDtypes: dict[str, np.dtype[Any]] | None = None

    @property
    def nCells(self) -> int:
        """Number of cells of the object."""
        return len(self.cellIds)

    @staticmethod
    def _text_array(values: Sequence[str]) -> NDArray[np.str_]:
        """Return identifiers as a text array, read in blocks."""
        blocks = [
            np.asarray(values[start : start + _VECTOR_BLOCK_SIZE], dtype=np.str_)
            for start in range(0, len(values), _VECTOR_BLOCK_SIZE)
        ]
        return np.concatenate(blocks) if blocks else np.empty(0, dtype="U1")

    @staticmethod
    def _batch_rows(batch_size: int) -> int:
        if isinstance(batch_size, bool) or not isinstance(
            batch_size, int | np.integer
        ):
            raise TypeError(
                f"batch_size must be a positive integer, not {batch_size!r}"
            )
        if batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, not {batch_size}")
        return int(batch_size)

    def cell_ids(self) -> NDArray[np.str_]:
        """Return the ids of the object's cells, in the object's order."""
        self._ensure_open()
        return self._text_array(self.cellIds)

    def assay_names(self) -> list[str]:
        """Return the selected assays that can be imported, in the object's order.

        Raises:
            SeuratImportError: If an assay that ``assays`` names cannot be
                imported.
        """
        self._ensure_open()
        if self.requestedAssays is not None:
            for name in self.requestedAssays:
                self.get_assay(name)
        return [name for name in self._assayNodes if name in self._assayModels]

    def n_features(self, assay: str | None = None) -> int:
        """Return the number of features of an assay; None is the active assay."""
        return int(self.get_assay(assay).counts.shape[0])

    def feat_ids(self, assay: str | None = None) -> NDArray[np.str_]:
        """Return the feature ids of an assay; None is the active assay."""
        return self._text_array(self.get_assay(assay).featureIds)

    def feat_names(self, assay: str | None = None) -> NDArray[np.str_]:
        """Return the feature names of an assay, which are its feature ids.

        A Seurat assay names each feature once, by the row names of its
        counts.
        """
        return self.feat_ids(assay)

    def cell_membership(self, assay: str | None = None) -> NDArray[np.bool_]:
        """Return which of the object's cells an assay holds; None is the active assay.

        ``consume`` yields an empty row for each cell that the assay does not
        hold.
        """
        return self.get_assay(assay).cellMembership.read_block(0, self.nCells)

    def _count_blocks(
        self, name: str, batch_size: int, dtype: np.dtype[Any] | None = None
    ) -> Iterator[Any]:
        """Yield the counts of an assay as canonical COO blocks of cells.

        Counts at repeated coordinates are summed in 64-bit integers or in
        the floating dtype of the source, and explicit zeros are dropped. The
        sums are then cast to ``dtype``, unless it is None.
        """
        from scipy.sparse import coo_matrix

        from ._support.arrays import canonicalize_sparse, checked_sparse_cast

        counts = self.get_assay(name).counts
        n_cells = int(counts.shape[1])
        try:
            for start in range(0, n_cells, batch_size):
                block = canonicalize_sparse(
                    coo_matrix(
                        counts.read_cells(start, min(start + batch_size, n_cells))
                    )
                )
                block.eliminate_zeros()
                if dtype is not None:
                    block.data = checked_sparse_cast(block.data, dtype)
                yield block
        finally:
            if not self._document.closed:
                self._release_cached_rows(name)

    def count_dtype(
        self, assay: str | None = None, batch_size: int = 1000
    ) -> np.dtype[Any]:
        """Return the dtype that stores every count of an assay exactly.

        The dtype is ``uint32`` when every count is a whole number from 0 to
        2**32 - 1, otherwise ``float32`` when float32 holds every count
        exactly, otherwise ``float64``. Counts at repeated coordinates are
        summed first. The first call for an assay reads its counts once, in
        blocks of ``batch_size`` cells, and later calls return the same
        dtype without reading.

        Args:
            assay: Name of the assay. None is the active assay.
            batch_size: Number of cells read at a time.

        Raises:
            ValueError: If the counts hold integers that neither ``uint32``
                nor ``float64`` holds exactly.
        """
        name = self.activeAssay if assay is None else assay
        rows = self._batch_rows(batch_size)
        if self._countDtypes is None:
            self._countDtypes = {}
        if name in self._countDtypes:
            return self._countDtypes[name]
        whole = single = double = True
        blocks = self._count_blocks(name, rows)
        try:
            for block in blocks:
                values = block.data
                if not values.size:
                    continue
                lowest, highest = values.min(), values.max()
                in_range = bool(lowest >= 0 and highest <= 2**32 - 1)
                if values.dtype.kind == "f":
                    integral = bool(np.all(values == np.trunc(values)))
                else:
                    integral = True
                    # float64 holds every integer up to 2**53 exactly.
                    largest = max(abs(int(lowest)), abs(int(highest)))
                    double = double and largest <= 2**53
                    single = single and double
                    values = values.astype(np.float64)
                whole = whole and in_range and integral
                with np.errstate(over="ignore"):
                    exact = np.all(values.astype(np.float32) == values)
                single = single and bool(exact)
                if double and not whole and not single:
                    # float64 it is, whatever the other cells hold.
                    break
        finally:
            # Closing the generator drops the rows that the assay keeps.
            blocks.close()  # type: ignore[attr-defined]
        if whole:
            dtype = np.dtype(np.uint32)
        elif single:
            dtype = np.dtype(np.float32)
        elif double:
            dtype = np.dtype(np.float64)
        else:
            raise ValueError(
                f"The counts of assay {name!r} hold integers beyond 2**53 that are "
                "negative or larger than 2**32 - 1. Neither uint32 nor float64 "
                "holds all of them exactly."
            )
        self._countDtypes[name] = dtype
        return dtype

    def consume(
        self,
        assay: str | None = None,
        batch_size: int = 1000,
        dtype: Any = None,
    ) -> Iterator[Any]:
        """Return a generator of the counts of an assay, as blocks of cells.

        Each block is a cells x features ``scipy.sparse.coo_matrix`` of up to
        ``batch_size`` cells. The blocks cover every cell of the object in
        order, with an empty row for each cell that the assay does not hold.
        Counts at repeated coordinates are summed before they are cast to
        ``dtype``, and explicit zeros are dropped.

        Args:
            assay: Name of the assay. None is the active assay.
            batch_size: Number of cells in a block.
            dtype: dtype of the yielded counts. None uses ``count_dtype`` of
                the assay, which reads the counts once more unless it was
                called before.

        Raises:
            OverflowError: From the generator, if ``dtype`` is an integer
                dtype that cannot hold a count.
        """
        name = self.activeAssay if assay is None else assay
        rows = self._batch_rows(batch_size)
        target = np.dtype(self.count_dtype(name, rows) if dtype is None else dtype)
        return self._count_blocks(name, rows, target)

    def _plain_column(self, column: SeuratMetadataColumn, table: str) -> NDArray[Any]:
        """Return a metadata column in a plain dtype that every Scarf release reads.

        Text and factors are text with ``nan`` for a missing value. Numbers
        and logical values keep their dtype when no value is missing and are
        float64 with NaN otherwise.
        """
        from ..utils import logger
        from ._h5ad_columns import present_column

        values_read: list[Any] = []
        missing_read: list[NDArray[np.bool_]] = []
        replaced = 0
        for start in range(0, column.length, _VECTOR_BLOCK_SIZE) or (0,):
            block = column.read_block(
                start, min(column.length, start + _VECTOR_BLOCK_SIZE)
            )
            block_values = block.values
            if column.kind == "character":
                texts: list[str] = []
                for value in block_values:
                    if value is None:
                        texts.append("")
                        continue
                    if isinstance(value, bytes):
                        value = value.decode("utf-8", errors="surrogateescape")
                    if not value.isascii():
                        # A byte that could not be decoded is a lone surrogate.
                        valid = self._LONE_SURROGATES.sub("\ufffd", value)
                        replaced += valid != value
                        value = valid
                    texts.append(value)
                block_values = np.asarray(texts, dtype=np.str_)
            values_read.append(block_values)
            missing_read.append(block.missing)
        values = np.concatenate(values_read)
        missing = np.concatenate(missing_read)
        if replaced:
            logger.warning(
                f"The {table} metadata column {column.name!r} holds text that is "
                f"not valid UTF-8 in {replaced} of its {column.length} values. Each "
                "byte that cannot be decoded is stored as U+FFFD, the replacement "
                "character."
            )
        if column.kind == "factor":
            levels = np.asarray(column.levels or ("",), dtype=np.str_)
            values = levels[np.where(missing, 0, values.astype(np.int64) - 1)]
        elif (
            values.dtype == np.dtype(np.int64)
            and missing.any()
            and int(np.abs(values[~missing]).max(initial=0)) > 2**53
        ):
            logger.warning(
                f"The {table} metadata column {column.name!r} holds 64-bit "
                "integers beyond 2**53 beside missing values. The column is "
                "stored as float64, which rounds those integers."
            )
        return present_column(values, missing)

    def _plain_columns(
        self, metadata: SeuratMetadata, table: str
    ) -> Iterator[tuple[str, NDArray[Any]]]:
        from ..utils import logger

        for notice in metadata.notices:
            if notice.code == "skipped_metadata_column":
                logger.warning(notice.message[:1].upper() + notice.message[1:])
        for column in metadata.columns:
            yield column.name, self._plain_column(column, table)

    def get_cell_columns(self) -> Iterator[tuple[str, NDArray[Any]]]:
        """Yield the name and values of each cell column that an import stores.

        The cell metadata columns come first, in the object's order: text
        and factors as text with ``nan`` for a missing value, and numbers
        and logical values in their dtype, or as float64 with NaN when a
        value is missing. The active identity (``Idents``) follows as the
        text column ``active.ident``. Each selected reduction then gives one
        float64 column for each of its dimensions, named ``<reduction><n>``
        with n from 1, with NaN for a cell that the reduction does not hold.

        A metadata column, an active identity or a reduction that cannot be
        imported is left out with a warning.

        Raises:
            SeuratImportError: If a reduction that ``reductions`` names
                cannot be imported.
        """
        from ..utils import logger

        self._ensure_open()
        yield from self._plain_columns(self._cellMetadata, "cell")
        if self._activeIdentityError is None:
            yield "active.ident", self._plain_column(self._activeIdentity, "cell")
        else:
            logger.warning(
                "The active identity of the cells (Idents) is not imported: "
                f"{self._activeIdentityError.message}."
            )
        n_cells = self.nCells
        for name in self._selectedReductions:
            error = self._reductionErrors.get(name)
            if error is not None and self.requestedReductions is None:
                logger.warning(f"Reduction {name!r} is not imported: {error.message}.")
                continue
            reduction = self.get_reduction(name)
            embeddings = reduction.cellEmbeddings
            n_rows, n_dimensions = embeddings.shape
            for dimension in range(n_dimensions):
                coordinates = np.empty(n_rows, dtype=np.float64)
                first = dimension * n_rows
                for start in range(0, n_rows, _VECTOR_BLOCK_SIZE):
                    stop = min(n_rows, start + _VECTOR_BLOCK_SIZE)
                    block_values = embeddings._values.read_block(
                        first + start, first + stop
                    )
                    coordinates[start:stop] = block_values
                    if block_values.dtype.kind == "i":
                        coordinates[start:stop][block_values == R_INT_NA] = np.nan
                if reduction.cellPositions is not None:
                    aligned = np.full(n_cells, np.nan, dtype=np.float64)
                    aligned[reduction.cellPositions] = coordinates
                    coordinates = aligned
                yield f"{name}{dimension + 1}", coordinates

    def get_feat_columns(
        self, assay: str | None = None
    ) -> Iterator[tuple[str, NDArray[Any]]]:
        """Yield the name and values of each feature metadata column of an assay.

        The values use the plain dtypes of ``get_cell_columns``. None is the
        active assay.
        """
        return self._plain_columns(self.get_assay(assay).featureMetadata, "feature")


def inspect_seurat(
    source: Any,
    *,
    limits: RdsLimits | None = None,
    temp_dir: str | os.PathLike[str] | None = None,
    assays: Sequence[str] | None = None,
    assay_layers: Mapping[str, Sequence[str]] | None = None,
    reductions: Sequence[str] | None = None,
    sidecar_root: str | os.PathLike[str] | None = None,
    sidecar_path_remaps: Mapping[str | os.PathLike[str], str | os.PathLike[str]]
    | None = None,
    matrix_limits: SourceLimits = DEFAULT_LIMITS,
    cell_metadata: Sequence[str] | Mapping[str, Sequence[str]] | None = None,
    reduction_roles: Mapping[str, ReductionRole] | None = None,
) -> SeuratInspectResult:
    """Report what a Seurat object holds and what of it can be imported.

    The arguments are those of :class:`~scarf.readers.SeuratReader`, which says what
    is supported: Seurat v3 to v5 objects in RDS files, uncompressed or
    compressed with gzip, bzip2, xz or zstd, and no SingleCellExperiment
    objects. Each assay and reduction reports whether it is importable, with
    the diagnostic that blocks it and notices about what it leaves out;
    ``cellMetadata.notices`` lists the cell metadata columns that cannot be
    decoded.

    Returns:
        A ``SeuratInspectResult`` with the active assay, the number of cells,
        and one ``SeuratItemInspection`` for each assay and reduction, for
        the cell metadata and for the active identity.
    """
    with SeuratReader(
        source,
        limits=limits,
        temp_dir=temp_dir,
        assays=assays,
        assay_layers=assay_layers,
        reductions=reductions,
        sidecar_root=sidecar_root,
        sidecar_path_remaps=sidecar_path_remaps,
        matrix_limits=matrix_limits,
        cell_metadata=cell_metadata,
        reduction_roles=reduction_roles,
    ) as reader:
        return reader.inspection


__all__ = [
    "SeuratAssay",
    "SeuratColumnBlock",
    "SeuratDiagnostic",
    "SeuratImportError",
    "SeuratInspectResult",
    "SeuratItemInspection",
    "SeuratMembership",
    "SeuratMetadata",
    "SeuratMetadataColumn",
    "SeuratNotice",
    "SeuratNumericVector",
    "SeuratRMatrix",
    "SeuratReader",
    "SeuratReduction",
    "inspect_seurat",
]
