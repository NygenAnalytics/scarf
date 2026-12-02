import array
import bz2
import gc
import gzip
import hashlib
import io
import lzma
import pickle
import struct
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import zstandard

import scarf._readers._rds._storage as _storage_module
from scarf._readers._rds import (
    AltRepValue,
    BytecodeValue,
    ClosureValue,
    EnvironmentValue,
    ExternalPointerValue,
    LazyAtomicVector,
    LazyStringVector,
    LazyVector,
    PairValue,
    PersistentValue,
    PromiseValue,
    R_INT_NA,
    RdsClosedError,
    RdsCompression,
    RdsEncoding,
    RdsError,
    RdsFormatError,
    RdsLimitError,
    RdsLimits,
    RNode,
    RType,
    WeakReferenceValue,
    get_attribute,
    get_slot,
    iter_attributes,
    iter_named,
    iter_pairlist,
    open_rds,
    symbol_name,
)
from scarf._readers._rds._lazy import STRING_SOURCE_DECODED, pack_string_descriptor
from scarf._readers._rds._storage import (
    BufferedTempWriter,
    RandomAccessStorage,
    TempManager,
)


class Wire:
    def __init__(self, encoding: str = "xdr", version: int = 3) -> None:
        self.encoding = encoding
        self.version = version

    def integer(self, value: int) -> bytes:
        if self.encoding == "ascii":
            return f"{value}\n".encode()
        order = ">" if self.encoding == "xdr" else "<"
        return struct.pack(f"{order}i", value)

    def real(self, value: float) -> bytes:
        if self.encoding == "ascii":
            return f"{value:.16g}\n".encode()
        order = ">" if self.encoding == "xdr" else "<"
        return struct.pack(f"{order}d", value)

    def string(self, value: bytes) -> bytes:
        if self.encoding != "ascii":
            return value
        escaped = bytearray()
        replacements = {
            ord("\n"): b"\\n",
            ord("\t"): b"\\t",
            ord("\\"): b"\\\\",
            ord("?"): b"\\?",
            ord("'"): b"\\'",
            ord('"'): b'\\"',
        }
        for byte in value:
            replacement = replacements.get(byte)
            if replacement is not None:
                escaped.extend(replacement)
            elif byte <= 32 or byte > 126:
                escaped.extend(f"\\{byte:03o}".encode())
            else:
                escaped.append(byte)
        escaped.append(ord("\n"))
        return bytes(escaped)

    def header(self) -> bytes:
        marker = {"xdr": b"X\n", "native": b"B\n", "ascii": b"A\n"}[self.encoding]
        result = (
            marker
            + self.integer(self.version)
            + self.integer(4 * 65536 + 4 * 256)
            + self.integer(3 * 65536 + 5 * 256)
        )
        if self.version == 3:
            result += self.integer(5) + self.string(b"UTF-8")
        return result

    @staticmethod
    def flags(
        r_type: RType | int,
        *,
        attributes: bool = False,
        tag: bool = False,
        object_: bool = False,
        gp: int = 0,
    ) -> int:
        return (
            int(r_type)
            | (int(object_) << 8)
            | (int(attributes) << 9)
            | (int(tag) << 10)
            | (gp << 12)
        )

    def nil(self) -> bytes:
        return self.integer(RType.NIL_VALUE)

    def char(self, value: bytes | None, *, gp: int = 1 << 6) -> bytes:
        result = self.integer(self.flags(RType.CHAR, gp=gp))
        if value is None:
            return result + self.integer(-1)
        return result + self.integer(len(value)) + self.string(value)

    def symbol(self, name: str) -> bytes:
        return self.integer(RType.SYMBOL) + self.char(name.encode())

    def integer_vector(
        self,
        values: list[int],
        *,
        attributes: bytes | None = None,
        long_length: bool = False,
    ) -> bytes:
        result = self.integer(
            self.flags(RType.INTEGER, attributes=attributes is not None)
        )
        if long_length:
            result += self.integer(-1) + self.integer(0) + self.integer(len(values))
        else:
            result += self.integer(len(values))
        result += b"".join(self.integer(value) for value in values)
        return result + (attributes or b"")

    def real_vector(self, values: list[float]) -> bytes:
        return (
            self.integer(RType.REAL)
            + self.integer(len(values))
            + b"".join(self.real(value) for value in values)
        )

    def raw_vector(self, values: bytes) -> bytes:
        data = (
            b"".join(f"{value:02x}\n".encode() for value in values)
            if self.encoding == "ascii"
            else values
        )
        return self.integer(RType.RAW) + self.integer(len(values)) + data

    def string_vector(self, values: list[bytes | None]) -> bytes:
        return (
            self.integer(RType.STRING)
            + self.integer(len(values))
            + b"".join(self.char(value) for value in values)
        )

    def pair(
        self,
        car: bytes,
        cdr: bytes,
        *,
        tag: bytes | None = None,
        attributes: bytes | None = None,
        r_type: RType = RType.PAIRLIST,
    ) -> bytes:
        return (
            self.integer(
                self.flags(
                    r_type,
                    attributes=attributes is not None,
                    tag=tag is not None,
                )
            )
            + (attributes or b"")
            + (tag or b"")
            + car
            + cdr
        )

    def vector(self, values: list[bytes], *, attributes: bytes | None = None) -> bytes:
        return (
            self.integer(self.flags(RType.VECTOR, attributes=attributes is not None))
            + self.integer(len(values))
            + b"".join(values)
            + (attributes or b"")
        )

    def document(self, root: bytes) -> bytes:
        return self.header() + root


def test_xdr_numeric_vector_is_lazy_and_reads_the_serialized_values(
    tmp_path: Path,
) -> None:
    wire = Wire()
    serialized = [1, -2, 3, 4]
    payload = wire.document(wire.integer_vector(serialized))
    path = tmp_path / "numbers.rds"
    path.write_bytes(payload)

    with open_rds(path) as document:
        vector = document.root.value
        assert isinstance(vector, LazyAtomicVector)
        np.testing.assert_array_equal(vector.read_block(1, 3), [-2, 3])
        assert document.metadata.format_version == 3
        assert document.metadata.native_encoding == "UTF-8"
        assert document.source.compression is RdsCompression.NONE
        assert document.source.spooled is False
        assert document.source.source_sha256 == hashlib.sha256(payload).hexdigest()
        assert document.source.payload_sha256 == hashlib.sha256(payload).hexdigest()
        assert document.temp_paths == ()

        whole = vector.read_block(0, len(vector))
        # R integers are 32-bit, and a block comes back in native byte order.
        assert whole.dtype == vector.dtype == np.dtype("=i4")
        assert vector.nbytes == 16
        assert whole.tolist() == serialized


@pytest.mark.parametrize("encoding", ["xdr", "ascii"])
def test_lazy_strings_batch_descriptor_and_payload_reads(encoding, monkeypatch):
    wire = Wire(encoding)
    expected = [f"cell-{index}" for index in range(4097)]
    payload = wire.document(wire.string_vector([value.encode() for value in expected]))
    with open_rds(io.BytesIO(payload)) as document:
        reads = []
        original = RandomAccessStorage.read_at

        def read_at(storage, offset, size, **kwargs):
            reads.append(size)
            return original(storage, offset, size, **kwargs)

        monkeypatch.setattr(RandomAccessStorage, "read_at", read_at)
        assert document.root.value.read_block(0, len(expected)) == expected
        assert len(reads) <= 10
        assert max(reads) <= 1024 * 1024


@pytest.mark.parametrize("encoding", ["xdr", "native", "ascii"])
@pytest.mark.parametrize("version", [2, 3])
def test_wire_encodings_and_versions(encoding: str, version: int) -> None:
    wire = Wire(encoding, version)
    payload = wire.document(wire.real_vector([1.25, -2.5]))
    with open_rds(io.BytesIO(payload)) as document:
        assert document.metadata.format_version == version
        assert document.metadata.encoding.value == encoding
        np.testing.assert_array_equal(document.root.value[:], [1.25, -2.5])


def test_ascii_raw_and_long_vector_lengths() -> None:
    ascii_wire = Wire("ascii")
    with open_rds(
        io.BytesIO(ascii_wire.document(ascii_wire.raw_vector(b"\x00\x7f\xff")))
    ) as document:
        np.testing.assert_array_equal(document.root.value[:], [0, 127, 255])

    xdr_wire = Wire()
    payload = xdr_wire.document(xdr_wire.integer_vector([7, 8, 9], long_length=True))
    with open_rds(io.BytesIO(payload)) as document:
        assert document.root.value.length == 3
        np.testing.assert_array_equal(document.root.value[:], [7, 8, 9])


@pytest.mark.parametrize(
    ("compress", "expected"),
    [
        (gzip.compress, RdsCompression.GZIP),
        (bz2.compress, RdsCompression.BZIP2),
        (lzma.compress, RdsCompression.XZ),
        (zstandard.ZstdCompressor().compress, RdsCompression.ZSTD),
    ],
)
def test_streaming_compression_and_cleanup(
    compress: Callable[[bytes], bytes],
    expected: RdsCompression,
    tmp_path: Path,
) -> None:
    wire = Wire()
    payload = wire.document(wire.string_vector([b"alpha", None, b"beta"]))
    document = open_rds(
        io.BytesIO(compressed := compress(payload)),
        temp_dir=tmp_path,
    )
    strings = document.root.value
    assert isinstance(strings, LazyStringVector)
    assert strings[:] == ["alpha", None, "beta"]
    assert document.source.compression is expected
    assert document.source.spooled is True
    assert document.source.source_sha256 == hashlib.sha256(compressed).hexdigest()
    assert document.source.payload_sha256 == hashlib.sha256(payload).hexdigest()
    temp_paths = tuple(Path(path) for path in document.temp_paths)
    assert temp_paths
    assert all(path.exists() for path in temp_paths)

    document.close()
    document.close()
    assert all(not path.exists() for path in temp_paths)
    with pytest.raises(RdsClosedError, match="RDS document is closed"):
        strings[0]


def test_s4_slots_and_named_list_helpers() -> None:
    wire = Wire()
    slots = wire.pair(
        wire.integer_vector([42]),
        wire.nil(),
        tag=wire.symbol("answer"),
    )
    s4 = wire.integer(wire.flags(RType.S4, attributes=True, object_=True)) + slots
    with open_rds(io.BytesIO(wire.document(s4))) as document:
        assert document.root.type is RType.S4
        answer = get_slot(document.root, "answer")
        assert answer is not None
        assert answer.value[0] == 42

    names = wire.pair(
        wire.string_vector([b"left", b"right"]),
        wire.nil(),
        tag=wire.symbol("names"),
    )
    named = wire.vector(
        [wire.integer_vector([1]), wire.integer_vector([2])],
        attributes=names,
    )
    with open_rds(io.BytesIO(wire.document(named))) as document:
        items = dict(iter_named(document.root))
        assert list(items) == ["left", "right"]
        assert items["right"].value[0] == 2


def test_lazy_indexes_share_a_bounded_number_of_temp_files(tmp_path: Path) -> None:
    wire = Wire()
    payload = wire.document(
        wire.vector(
            [
                wire.string_vector([b"one", b"two"]),
                wire.string_vector([b"three"]),
            ]
        )
    )

    with open_rds(io.BytesIO(payload), temp_dir=tmp_path) as document:
        left, right = document.root.value
        assert left.value[:] == ["one", "two"]
        assert right.value[:] == ["three"]
        assert len(document.temp_paths) == 1
        assert "string-index" in Path(document.temp_paths[0]).name


def test_references_preserve_identity_and_environment_cycles() -> None:
    wire = Wire()
    repeated_symbol = wire.vector(
        [
            wire.symbol("shared"),
            wire.integer((1 << 8) | RType.REFERENCE),
        ]
    )
    with open_rds(io.BytesIO(wire.document(repeated_symbol))) as document:
        first, second = document.root.value
        assert first is second

    frame = wire.pair(
        wire.integer((1 << 8) | RType.REFERENCE),
        wire.nil(),
        tag=wire.symbol("self"),
    )
    environment = (
        wire.integer(RType.ENVIRONMENT)
        + wire.integer(0)
        + wire.integer(RType.BASE_ENVIRONMENT)
        + frame
        + wire.nil()
        + wire.nil()
    )
    with open_rds(io.BytesIO(wire.document(environment))) as document:
        value = document.root.value
        assert isinstance(value, EnvironmentValue)
        assert isinstance(value.frame.value, PairValue)
        assert value.frame.value.car is document.root


def test_structural_executable_and_opaque_nodes_are_not_executed() -> None:
    wire = Wire()
    closure = (
        wire.integer(wire.flags(RType.CLOSURE, tag=True))
        + wire.integer(RType.BASE_ENVIRONMENT)
        + wire.nil()
        + wire.symbol("body")
    )
    with open_rds(io.BytesIO(wire.document(closure))) as document:
        assert isinstance(document.root.value, ClosureValue)
        assert document.root.value.body.type is RType.SYMBOL

    promise = wire.pair(
        wire.integer_vector([3]),
        wire.symbol("expression"),
        tag=wire.integer(RType.BASE_ENVIRONMENT),
        r_type=RType.PROMISE,
    )
    with open_rds(io.BytesIO(wire.document(promise))) as document:
        assert isinstance(document.root.value, PromiseValue)
        assert document.root.value.expression.type is RType.SYMBOL

    external_pointer = (
        wire.integer(RType.EXTERNAL_POINTER)
        + wire.integer((1 << 8) | RType.REFERENCE)
        + wire.nil()
    )
    with open_rds(io.BytesIO(wire.document(external_pointer))) as document:
        assert isinstance(document.root.value, ExternalPointerValue)
        assert document.root.value.protected is document.root

    weak_reference = wire.vector(
        [
            wire.integer(RType.WEAK_REFERENCE),
            wire.integer((1 << 8) | RType.REFERENCE),
        ]
    )
    with open_rds(io.BytesIO(wire.document(weak_reference))) as document:
        first, second = document.root.value
        assert isinstance(first.value, WeakReferenceValue)
        assert first is second

    package = (
        wire.integer(RType.PACKAGE)
        + wire.integer(0)
        + wire.integer(1)
        + wire.char(b"package:base")
    )
    with open_rds(io.BytesIO(wire.document(package))) as document:
        assert isinstance(document.root.value, PersistentValue)
        assert document.root.value.names[0] == "package:base"


def test_bytecode_and_altrep_are_inert_structures() -> None:
    wire = Wire()
    bytecode = (
        wire.integer(RType.BYTECODE)
        + wire.integer(0)
        + wire.integer_vector([12])
        + wire.integer(1)
        + wire.integer(RType.INTEGER)
        + wire.integer_vector([99])
    )
    with open_rds(io.BytesIO(wire.document(bytecode))) as document:
        value = document.root.value
        assert isinstance(value, BytecodeValue)
        assert value.constants[0].value[0] == 99

    info = wire.pair(
        wire.symbol("compact_intseq"),
        wire.pair(wire.symbol("base"), wire.nil()),
    )
    altrep = (
        wire.integer(RType.ALTREP)
        + info
        + wire.real_vector([3.0, 1.0, 1.0])
        + wire.nil()
    )
    with open_rds(io.BytesIO(wire.document(altrep))) as document:
        value = document.root.value
        assert isinstance(value, AltRepValue)
        assert value.class_name == "compact_intseq"
        assert value.package_name == "base"
        assert value.known is True


def test_caps_report_deterministic_object_paths(tmp_path: Path) -> None:
    wire = Wire()
    vector_payload = wire.document(wire.integer_vector([1, 2, 3]))
    with pytest.raises(
        RdsLimitError,
        match=r"max_objects exceeded: 1 > 0 at \$",
    ):
        open_rds(
            io.BytesIO(vector_payload),
            limits=RdsLimits(max_objects=0),
        )

    with pytest.raises(
        RdsLimitError,
        match=r"max_vector_length exceeded: 3 > 2 at \$\.length",
    ):
        open_rds(
            io.BytesIO(vector_payload),
            limits=RdsLimits(max_vector_length=2),
        )

    nested = wire.vector([wire.vector([wire.integer_vector([1])])])
    with pytest.raises(
        RdsLimitError,
        match=r"max_depth exceeded: 2 > 1 at \$\[0\]\[0\]",
    ):
        open_rds(
            io.BytesIO(wire.document(nested)),
            limits=RdsLimits(max_depth=1),
        )

    version_two_wire = Wire(version=2)
    strings = version_two_wire.document(version_two_wire.string_vector([b"too long"]))
    with pytest.raises(
        RdsLimitError,
        match=r"max_string_bytes exceeded: 8 > 3 at \$\[0\]",
    ):
        open_rds(
            io.BytesIO(strings),
            limits=RdsLimits(max_string_bytes=3),
        )

    compressed = gzip.compress(vector_payload)
    with pytest.raises(
        RdsLimitError,
        match=r"max_temp_bytes exceeded: .* at \$source",
    ):
        open_rds(
            io.BytesIO(compressed),
            limits=RdsLimits(max_temp_bytes=10),
            temp_dir=tmp_path,
        )
    assert list(tmp_path.iterdir()) == []


def test_scratch_free_space_is_checked_before_writing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wire = Wire()
    payload = gzip.compress(wire.document(wire.integer_vector([1, 2, 3])))
    monkeypatch.setattr(
        "scarf._readers._rds._storage.shutil.disk_usage",
        lambda _path: SimpleNamespace(free=0),
    )

    with pytest.raises(RdsLimitError, match=r"scratch_free_bytes exceeded.*\$source"):
        open_rds(io.BytesIO(payload), temp_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_rejects_rdata_headers_and_bad_references() -> None:
    wire = Wire()
    with pytest.raises(RdsFormatError, match="RData workspace header"):
        open_rds(io.BytesIO(b"RDX3\n" + wire.document(wire.nil())))

    bad_reference = wire.document(wire.integer((3 << 8) | RType.REFERENCE))
    with pytest.raises(
        RdsFormatError,
        match=r"reference index 3 is out of range at \$",
    ):
        open_rds(io.BytesIO(bad_reference))


def test_ascii_octal_and_string_escapes_are_decoded() -> None:
    wire = Wire("ascii", version=2)
    octal_value = b"AB\x07C!G"
    octal_char = (
        wire.integer(wire.flags(RType.CHAR, gp=1 << 6))
        + wire.integer(len(octal_value))
        + b"\\101B\\7C\\41G\n"
    )
    escaped_value = b"\n\t\v\b\r\f\a\\?'\"q"
    escaped_char = (
        wire.integer(wire.flags(RType.CHAR, gp=1 << 6))
        + wire.integer(len(escaped_value))
        + b"\\n\\t\\v\\b\\r\\f\\a\\\\\\?\\'\\\"\\q\n"
    )
    root = wire.integer(RType.STRING) + wire.integer(2) + octal_char + escaped_char

    with open_rds(io.BytesIO(wire.document(root))) as document:
        strings = document.root.value
        assert isinstance(strings, LazyStringVector)
        assert strings[:] == [
            octal_value.decode("ascii"),
            escaped_value.decode("ascii"),
        ]


def test_ascii_numeric_special_tokens_are_parsed() -> None:
    wire = Wire("ascii", version=2)
    integer = wire.integer(RType.INTEGER) + wire.integer(2) + b"NA\n7\n"
    with open_rds(io.BytesIO(wire.document(integer))) as document:
        np.testing.assert_array_equal(document.root.value[:], [R_INT_NA, 7])

    real = (
        wire.integer(RType.REAL) + wire.integer(5) + b"NA\nNaN\nInf\n-Inf\n0x1.8p+1\n"
    )
    with open_rds(io.BytesIO(wire.document(real))) as document:
        values = document.root.value[:]
        assert np.isnan(values[0])
        assert np.isnan(values[1])
        assert np.isposinf(values[2])
        assert np.isneginf(values[3])
        assert values[4] == 3.0

    complex_vector = (
        wire.integer(RType.COMPLEX) + wire.integer(2) + b"1.5\n-2.25\nNA\nInf\n"
    )
    with open_rds(io.BytesIO(wire.document(complex_vector))) as document:
        values = document.root.value[:]
        assert values[0] == complex(1.5, -2.25)
        assert np.isnan(values[1].real)
        assert np.isposinf(values[1].imag)


@pytest.mark.parametrize("case", ["header", "root", "vector"])
def test_truncated_binary_payloads_report_object_paths(case: str) -> None:
    wire = Wire()
    cases = {
        "header": (b"X\n\x00\x00", "$header.formatVersion"),
        "root": (wire.header(), "$"),
        "vector": (
            wire.document(wire.integer_vector([1, 2]))[:-1],
            "$",
        ),
    }
    payload, expected_path = cases[case]

    with pytest.raises(
        RdsFormatError,
        match="unexpected end of stream",
    ) as caught:
        open_rds(io.BytesIO(payload))
    assert caught.value.path == expected_path


@pytest.mark.parametrize("case", ["token", "escape"])
def test_ascii_eof_inside_token_or_escape_is_rejected(case: str) -> None:
    wire = Wire("ascii", version=2)
    roots = {
        "token": wire.integer(RType.NIL_VALUE).rstrip(b"\n"),
        "escape": (
            wire.integer(wire.flags(RType.CHAR, gp=1 << 6)) + wire.integer(1) + b"\\"
        ),
    }

    with pytest.raises(
        RdsFormatError,
        match="unexpected end of stream",
    ) as caught:
        open_rds(io.BytesIO(wire.header() + roots[case]))
    assert caught.value.path == "$"


def test_ascii_tokens_enforce_the_127_byte_boundary() -> None:
    wire = Wire("ascii", version=2)
    accepted = b"0." + b"0" * 124 + b"1"
    assert len(accepted) == 127
    root = wire.integer(RType.REAL) + wire.integer(1) + accepted + b"\n"
    with open_rds(io.BytesIO(wire.document(root))) as document:
        assert document.root.value[0] == float(accepted)

    rejected = accepted + b"0"
    assert len(rejected) == 128
    root = wire.integer(RType.REAL) + wire.integer(1) + rejected + b"\n"
    with pytest.raises(
        RdsFormatError,
        match="ASCII token exceeds 127 bytes",
    ) as caught:
        open_rds(io.BytesIO(wire.document(root)))
    assert caught.value.path == "$[0]"


@pytest.mark.parametrize("index", [0, -1, 2])
def test_extended_reference_indices_are_validated(index: int) -> None:
    wire = Wire()
    reference = wire.integer(RType.REFERENCE) + wire.integer(index)

    with pytest.raises(
        RdsFormatError,
        match=rf"reference index {index} is out of range",
    ) as caught:
        open_rds(io.BytesIO(wire.document(reference)))
    assert caught.value.path == "$"


def test_character_vectors_accept_only_inline_char_elements() -> None:
    wire = Wire()
    referenced_symbol = wire.integer((1 << 8) | RType.REFERENCE)
    strings = wire.integer(RType.STRING) + wire.integer(1) + referenced_symbol
    root = wire.vector([wire.symbol("not-a-char"), strings])

    with pytest.raises(
        RdsFormatError,
        match="character vector element has type REFERENCE",
    ) as caught:
        open_rds(io.BytesIO(wire.document(root)))
    assert caught.value.path == "$[1][0]"

    attributed_char = (
        wire.integer(wire.flags(RType.CHAR, attributes=True, gp=1 << 6))
        + wire.integer(1)
        + wire.string(b"x")
        + wire.nil()
    )
    strings = wire.integer(RType.STRING) + wire.integer(1) + attributed_char
    with pytest.raises(RdsFormatError, match="CHAR node cannot have attributes"):
        open_rds(io.BytesIO(wire.document(strings)))


def test_non_pair_nodes_reject_tags_and_the_any_type() -> None:
    wire = Wire()
    tagged = (
        wire.integer(wire.flags(RType.INTEGER, tag=True))
        + wire.integer(0)
        + wire.symbol("tag")
    )
    with pytest.raises(RdsFormatError, match="INTEGER node cannot have a tag"):
        open_rds(io.BytesIO(wire.document(tagged)))
    with pytest.raises(RdsFormatError, match="unsupported R node type ANY"):
        open_rds(io.BytesIO(wire.document(wire.integer(RType.ANY))))


def test_long_pairlists_parse_without_deep_recursion() -> None:
    wire = Wire()
    length = 5_000
    cells = b"".join(
        wire.integer(wire.flags(RType.PAIRLIST)) + wire.integer_vector([index])
        for index in range(length)
    )

    with open_rds(io.BytesIO(wire.document(cells + wire.nil()))) as document:
        values = [cell.value.car.value[0] for cell in iter_pairlist(document.root)]
    assert values == list(range(length))


@pytest.mark.parametrize("container", ["pairlist", "list"])
def test_deep_nesting_raises_the_depth_limit(container: str) -> None:
    wire = Wire()
    depth = 5_000
    if container == "pairlist":
        # Each cell's CAR is the next cell, so nesting grows with every cell.
        payload = (
            wire.integer(wire.flags(RType.PAIRLIST)) * depth
            + wire.nil()
            + wire.nil() * depth
        )
    else:
        payload = (wire.integer(RType.VECTOR) + wire.integer(1)) * depth + wire.nil()

    with pytest.raises(RdsLimitError, match="max_depth exceeded"):
        open_rds(io.BytesIO(wire.document(payload)))


def test_a_bytecode_repetition_count_past_the_stream_is_refused() -> None:
    wire = Wire()
    payload = wire.document(wire.integer(RType.BYTECODE) + wire.integer(90_000_000))
    with pytest.raises(RdsFormatError, match="unexpected end of stream"):
        open_rds(io.BytesIO(payload))


def test_xz_decoder_memory_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = Wire()
    # The default preset records an 8 MiB dictionary in the stream header.
    payload = lzma.compress(wire.document(wire.integer_vector([1, 2, 3])))
    monkeypatch.setattr("scarf._readers._rds._storage._XZ_MEMORY_LIMIT", 1024**2)

    with pytest.raises(RdsFormatError, match="invalid xz compressed stream"):
        open_rds(io.BytesIO(payload))


def test_undefined_bytecode_reference_is_rejected() -> None:
    wire = Wire()
    bytecode = (
        wire.integer(RType.BYTECODE)
        + wire.integer(1)
        + wire.integer_vector([12])
        + wire.integer(1)
        + wire.integer(RType.BYTECODE_REFERENCE)
        + wire.integer(0)
    )

    with pytest.raises(
        RdsFormatError,
        match="bytecode reference 0 is out of range",
    ) as caught:
        open_rds(io.BytesIO(wire.document(bytecode)))
    assert caught.value.path == "$.constants[0]"


@pytest.mark.parametrize("case", ["marker", "version", "native-order"])
def test_malformed_headers_are_rejected(case: str) -> None:
    version_one = Wire(version=1)
    cases = {
        "marker": (
            b"Q\n",
            "unknown R serialization format marker",
            "$header",
        ),
        "version": (
            version_one.document(version_one.nil()),
            "unsupported R serialization version 1",
            "$header.formatVersion",
        ),
        "native-order": (
            b"B\n\x00\x00\x00\x00",
            "cannot determine native binary byte order",
            "$header",
        ),
    }
    payload, message, expected_path = cases[case]

    with pytest.raises(RdsFormatError, match=message) as caught:
        open_rds(io.BytesIO(payload))
    assert caught.value.path == expected_path


def test_non_ascii_native_encoding_header_is_rejected() -> None:
    wire = Wire()
    payload = wire.header()[:-5] + b"\xffTF-8" + wire.nil()

    with pytest.raises(
        RdsFormatError,
        match="native encoding name is not ASCII",
    ) as caught:
        open_rds(io.BytesIO(payload))
    assert caught.value.path == "$header.nativeEncoding"


def test_character_vector_rejects_tagged_char_nodes() -> None:
    wire = Wire()
    tagged_char = (
        wire.integer(wire.flags(RType.CHAR, tag=True, gp=1 << 6))
        + wire.integer(1)
        + wire.string(b"x")
        + wire.nil()
    )
    root = wire.integer(RType.STRING) + wire.integer(1) + tagged_char

    with pytest.raises(
        RdsFormatError,
        match="CHAR node cannot have a tag",
    ) as caught:
        open_rds(io.BytesIO(wire.document(root)))
    assert caught.value.path == "$[0]"


@pytest.mark.parametrize(
    ("type_code", "message"),
    [
        (127, "unknown R node type 127"),
        (
            RType.CLASS_REFERENCE,
            "class_reference is not a readable R serialization node",
        ),
        (
            RType.GENERIC_REFERENCE,
            "generic_reference is not a readable R serialization node",
        ),
    ],
)
def test_invalid_node_type_tags_are_rejected(
    type_code: int,
    message: str,
) -> None:
    wire = Wire()

    with pytest.raises(RdsFormatError, match=message) as caught:
        open_rds(io.BytesIO(wire.document(wire.integer(type_code))))
    assert caught.value.path == "$"


def test_scalar_and_empty_container_nodes_are_preserved() -> None:
    wire = Wire()
    special = wire.integer(RType.SPECIAL) + wire.integer(3) + wire.string(b"sum")
    builtin = wire.integer(RType.BUILTIN) + wire.integer(1) + wire.string(b"+")
    expression = wire.integer(RType.EXPRESSION) + wire.integer(0)
    root = wire.vector(
        [
            wire.char(None),
            wire.char(b""),
            special,
            builtin,
            wire.integer_vector([]),
            wire.string_vector([]),
            wire.vector([]),
            expression,
        ]
    )

    with open_rds(io.BytesIO(wire.document(root))) as document:
        (
            missing_char,
            empty_char,
            special_node,
            builtin_node,
            empty_integer,
            empty_string,
            empty_vector,
            empty_expression,
        ) = document.root.value
        assert missing_char.value is None
        assert empty_char.value == ""
        assert special_node.value == "sum"
        assert builtin_node.value == "+"
        assert empty_integer.value[:].size == 0
        assert empty_string.value[:] == []
        assert empty_vector.value == ()
        assert empty_expression.value == ()


@pytest.mark.parametrize(
    "case",
    ["negative-vector", "long-upper", "char-length", "string-child"],
)
def test_invalid_container_shapes_are_rejected(case: str) -> None:
    wire = Wire()
    cases = {
        "negative-vector": (
            wire.integer(RType.VECTOR) + wire.integer(-2),
            "negative vector length -2",
            "$.length",
        ),
        "long-upper": (
            wire.integer(RType.INTEGER)
            + wire.integer(-1)
            + wire.integer(65_537)
            + wire.integer(0),
            "long-vector upper length 65537 exceeds R's wire limit",
            "$.length",
        ),
        "char-length": (
            wire.integer(RType.CHAR) + wire.integer(-2),
            "invalid string length -2",
            "$",
        ),
        "string-child": (
            wire.integer(RType.STRING) + wire.integer(1) + wire.integer(RType.INTEGER),
            "character vector element has type INTEGER",
            "$[0]",
        ),
    }
    root, message, expected_path = cases[case]

    with pytest.raises(RdsFormatError, match=message) as caught:
        open_rds(io.BytesIO(wire.document(root)))
    assert caught.value.path == expected_path


def test_trailing_data_rules_follow_the_wire_encoding() -> None:
    wire = Wire()
    with pytest.raises(
        RdsFormatError,
        match="1 trailing bytes after root object",
    ) as caught:
        open_rds(io.BytesIO(wire.document(wire.nil()) + b"\x00"))
    assert caught.value.path == "$"

    ascii_wire = Wire("ascii", version=2)
    whitespace = ascii_wire.document(ascii_wire.nil()) + b" \t\r\n"
    with open_rds(io.BytesIO(whitespace)) as document:
        assert document.root.is_null

    non_whitespace = ascii_wire.document(ascii_wire.nil()) + b" !"
    with pytest.raises(
        RdsFormatError,
        match="non-whitespace data follows the root object",
    ) as caught:
        open_rds(io.BytesIO(non_whitespace))
    assert caught.value.path == "$"


def test_seekable_stream_range_and_position_are_preserved() -> None:
    wire = Wire()
    payload = wire.document(wire.integer_vector([4, 5]))
    prefix = b"ignored-prefix"
    stream = io.BytesIO(prefix + payload)
    start = stream.seek(len(prefix))

    with open_rds(stream) as document:
        assert document.source.source_bytes == len(payload)
        assert document.source.source_sha256 == hashlib.sha256(payload).hexdigest()
        np.testing.assert_array_equal(document.root.value[:], [4, 5])

    assert stream.tell() == start
    assert stream.closed is False


def test_failed_stream_parse_restores_the_input_position() -> None:
    prefix = b"ignored-prefix"
    stream = io.BytesIO(prefix + b"Q\n")
    start = stream.seek(len(prefix))

    with pytest.raises(
        RdsFormatError,
        match="unknown R serialization format marker",
    ):
        open_rds(stream)

    assert stream.tell() == start
    assert stream.closed is False


def test_extended_references_and_singletons_preserve_identity() -> None:
    wire = Wire()
    extended_reference = wire.integer(RType.REFERENCE) + wire.integer(1)
    root = wire.vector(
        [
            wire.symbol("shared"),
            extended_reference,
            wire.nil(),
            wire.nil(),
            wire.integer(RType.BASE_ENVIRONMENT),
            wire.integer(RType.BASE_ENVIRONMENT),
        ]
    )

    with open_rds(io.BytesIO(wire.document(root))) as document:
        symbol, reference, first_nil, second_nil, first_base, second_base = (
            document.root.value
        )
        assert symbol is reference
        assert first_nil is second_nil
        assert first_base is second_base


def test_xz_reader_joins_concatenated_streams_and_stops_at_padding() -> None:
    from scarf._readers._rds._storage import _XzReader

    padding = b"\x00" * 4
    payload = lzma.compress(b"abc") + padding + lzma.compress(b"def") + padding * 2
    assert io.BufferedReader(_XzReader(io.BytesIO(payload))).read() == b"abcdef"
    # Padding longer than one source read still ends the input cleanly.
    payload = lzma.compress(b"abc") + padding * 20_000
    assert io.BufferedReader(_XzReader(io.BytesIO(payload))).read() == b"abc"
    # Other trailing bytes are not a stream and end the input.
    payload = lzma.compress(b"abc") + b"trailing bytes"
    assert io.BufferedReader(_XzReader(io.BytesIO(payload))).read() == b"abc"

    truncated = lzma.compress(bytes(range(256)) * 64)[:-12]
    with pytest.raises(EOFError, match="before its end marker"):
        io.BufferedReader(_XzReader(io.BytesIO(truncated))).read()


def test_xz_reader_returns_buffered_output_across_small_reads() -> None:
    from scarf._readers._rds._storage import _XzReader

    expected = b"x" * 10_000
    reader = _XzReader(io.BytesIO(lzma.compress(expected)))
    buffer = bytearray(16)
    chunks = []
    while count := reader.readinto(buffer):
        chunks.append(bytes(buffer[:count]))
    assert b"".join(chunks) == expected
    assert max(len(chunk) for chunk in chunks) == 16


def test_xz_reader_decodes_a_source_that_returns_one_byte_a_read() -> None:
    from scarf._readers._rds._storage import _XzReader

    class OneByteReads(io.RawIOBase):
        """A stream, such as a pipe, that returns fewer bytes than a read asks for."""

        def __init__(self, data: bytes) -> None:
            self.data = memoryview(data)

        def readable(self) -> bool:
            return True

        def readinto(self, buffer: memoryview) -> int:
            if not self.data:
                return 0
            buffer[:1] = self.data[:1]
            self.data = self.data[1:]
            return 1

    # The decoder takes in each stream's headers a byte at a time before it
    # returns any output.
    expected = bytes(range(256)) * 8
    payload = lzma.compress(expected) + b"\x00" * 4 + lzma.compress(b"def")
    reader = io.BufferedReader(_XzReader(OneByteReads(payload)))
    assert reader.read() == expected + b"def"


@pytest.mark.parametrize(
    ("raw", "gp", "encoding", "expected"),
    [
        (b"\xe9", 1 << 1, None, b"\xe9"),
        (b"\xe9", 1 << 2, None, "é"),
        (b"caf\xc3\xa9", 1 << 3, "latin1", "café"),
        (b"a\xff", 1 << 6, None, "a\udcff"),
        (b"\xe9", 0, "latin1", "é"),
        (b"caf\xc3\xa9", 0, "not-a-codec", "café"),
        (b"caf\xc3\xa9", 0, None, "café"),
    ],
)
def test_r_strings_decode_by_their_encoding_flags(raw, gp, encoding, expected):
    from scarf._readers._rds._lazy import decode_r_string

    assert decode_r_string(raw, gp, encoding) == expected


def test_limits_reject_negative_values_and_accept_zero() -> None:
    names = (
        "max_objects",
        "max_depth",
        "max_string_bytes",
        "max_vector_length",
        "max_temp_bytes",
    )
    for name in names:
        with pytest.raises(ValueError, match=f"^{name} must be nonnegative$"):
            RdsLimits(**{name: -1})
        # Zero is a valid limit: it rejects every object of that kind.
        RdsLimits(**{name: 0})


def test_attribute_names_decode_byte_symbols_and_skip_unnamed_cells() -> None:
    wire = Wire()
    # A symbol whose CHARSXP carries the BYTES flag deserializes to bytes.
    byte_symbol = wire.integer(RType.SYMBOL) + wire.char(b"caf\xc3\xa9", gp=1 << 1)
    # A symbol whose name is not a CHARSXP names nothing.
    unnamed_symbol = wire.integer(RType.SYMBOL) + wire.integer_vector([0])
    slots = wire.pair(
        wire.integer_vector([1]),
        wire.pair(
            wire.integer_vector([2]),
            wire.pair(wire.integer_vector([3]), wire.nil(), tag=byte_symbol),
            tag=unnamed_symbol,
        ),
    )
    s4 = wire.integer(wire.flags(RType.S4, attributes=True, object_=True)) + slots
    with open_rds(io.BytesIO(wire.document(s4))) as document:
        attributes = list(iter_attributes(document.root))
        assert [name for name, _ in attributes] == ["café"]
        assert attributes[0][1].value[0] == 3
        assert get_attribute(document.root, "café") is attributes[0][1]

    assert symbol_name(None) is None
    assert symbol_name(RNode(RType.NIL_VALUE)) is None
    assert symbol_name(RNode(RType.CHAR, value="not-a-symbol")) is None
    missing_name = RNode(RType.SYMBOL, value=RNode(RType.CHAR, value=None))
    assert symbol_name(missing_name) is None


def test_pairlist_and_named_vector_helpers_reject_malformed_graphs() -> None:
    wire = Wire()
    integer_attributes = (
        wire.integer(wire.flags(RType.INTEGER, attributes=True))
        + wire.integer(1)
        + wire.integer(5)
        + wire.integer_vector([1])
    )
    # The parser rejects attributes that are not a pairlist, so the helpers
    # below never see them in a parsed document.
    with pytest.raises(
        RdsFormatError,
        match=r"^attributes must be a pairlist, found INTEGER at \$\.attributes "
        r"\(byte 35\)$",
    ):
        open_rds(io.BytesIO(wire.document(integer_attributes)))
    malformed = RNode(
        RType.INTEGER,
        attributes=RNode(RType.INTEGER, path="$.attributes"),
        path="$",
    )
    with pytest.raises(
        TypeError, match=r"^expected a pairlist at \$\.attributes, found INTEGER$"
    ):
        get_attribute(malformed, "names")
    with pytest.raises(TypeError, match="^INTEGER is not a generic named vector$"):
        list(iter_named(malformed))

    names = wire.pair(
        wire.string_vector([b"only"]), wire.nil(), tag=wire.symbol("names")
    )
    short_names = wire.vector(
        [wire.integer_vector([1]), wire.integer_vector([2])], attributes=names
    )
    with open_rds(io.BytesIO(wire.document(short_names))) as document:
        with pytest.raises(
            ValueError, match=r"^name count 1 does not match value count 2 at \$$"
        ):
            list(iter_named(document.root))
    integer_names = wire.pair(
        wire.integer_vector([1]), wire.nil(), tag=wire.symbol("names")
    )
    for unnamed in (
        wire.vector([wire.integer_vector([1])]),
        wire.vector([wire.integer_vector([1])], attributes=integer_names),
    ):
        with open_rds(io.BytesIO(wire.document(unnamed))) as document:
            with pytest.raises(
                ValueError, match=r"^named vector at \$ has no character names$"
            ):
                list(iter_named(document.root))

    # The parser never builds these graphs; the helpers still reject them.
    first = RNode(RType.PAIRLIST, path="$first")
    second = RNode(RType.PAIRLIST, path="$second")
    first.value = PairValue(RNode(RType.NIL_VALUE), second)
    second.value = PairValue(RNode(RType.NIL_VALUE), first)
    with pytest.raises(ValueError, match=r"^cycle in pairlist at \$first$"):
        list(iter_pairlist(first))
    with pytest.raises(TypeError, match=r"^pairlist node at \$p has no pair value$"):
        list(iter_pairlist(RNode(RType.PAIRLIST, path="$p")))
    with pytest.raises(TypeError, match=r"^vector node at \$v has no node sequence$"):
        list(iter_named(RNode(RType.VECTOR, path="$v")))
    eager_names = RNode(
        RType.VECTOR,
        value=(RNode(RType.NIL_VALUE),),
        attributes=RNode(
            RType.PAIRLIST,
            value=PairValue(
                RNode(RType.STRING, value=["eager"], path="$n"),
                RNode(RType.NIL_VALUE),
            ),
            tag=RNode(RType.SYMBOL, value=RNode(RType.CHAR, value="names")),
        ),
    )
    with pytest.raises(TypeError, match=r"^names at \$n are not lazily indexed$"):
        list(iter_named(eager_names))


def test_closed_document_cannot_be_reentered() -> None:
    wire = Wire()
    document = open_rds(io.BytesIO(wire.document(wire.nil())))
    with document:
        assert not document.closed
    assert document.closed
    with pytest.raises(RdsClosedError, match=r"^RDS document is closed at \$$"):
        with document:
            pass


def test_lazy_vectors_validate_windows_steps_and_indexes() -> None:
    wire = Wire()
    root = wire.vector(
        [
            wire.integer_vector([10, 20, 30]),
            wire.string_vector([b"a", None, b"c"]),
        ]
    )
    with open_rds(io.BytesIO(wire.document(root))) as document:
        integers, strings = (node.value for node in document.root.value)
        assert (integers[-1], integers[-3]) == (30, 10)
        for index in (3, -4):
            with pytest.raises(IndexError, match="^vector index out of range$"):
                integers[index]
        with pytest.raises(
            IndexError, match=r"^invalid block \[2:1\] for vector of length 3$"
        ):
            integers.read_block(2, 1)
        with pytest.raises(ValueError, match="^lazy vector slices require a step"):
            integers[::2]

        assert (strings[-1], strings[1], strings[-3]) == ("c", None, "a")
        assert list(strings) == ["a", None, "c"]
        for index in (3, -4):
            with pytest.raises(IndexError, match="^string vector index out of range$"):
                strings[index]
        with pytest.raises(
            IndexError, match=r"^invalid block \[0:4\] for vector of length 3$"
        ):
            strings.read_block(0, 4)
        with pytest.raises(ValueError, match="^lazy string slices require a step"):
            strings[::-1]

    with pytest.raises(NotImplementedError):
        len(LazyVector())
    with pytest.raises(ValueError, match="^STRING is not an atomic vector type$"):
        LazyAtomicVector(
            RandomAccessStorage(io.BytesIO(b""), name="empty", close_file=True),
            offset=0,
            length=0,
            r_type=RType.STRING,
            byte_order=">",
            path="$",
        )


def test_decoded_strings_without_their_storage_fail_clearly() -> None:
    index = RandomAccessStorage(
        io.BytesIO(pack_string_descriptor(STRING_SOURCE_DECODED, 0, 1, 0)),
        name="index",
        close_file=True,
    )
    strings = LazyStringVector(
        index,
        descriptor_offset=0,
        length=1,
        payload_storage=index,
        decoded_storage=None,
        default_encoding=None,
        path="$strings",
    )
    with pytest.raises(RuntimeError, match="^decoded string storage is unavailable$"):
        strings[0]
    with pytest.raises(RuntimeError, match="^decoded string storage is unavailable$"):
        strings.read_block(0, 1)


def test_lazy_reads_detect_a_backing_file_truncated_after_open(
    tmp_path: Path,
) -> None:
    wire = Wire()
    payload = wire.document(wire.integer_vector([1, 2, 3, 4]))
    path = tmp_path / "numbers.rds"
    path.write_bytes(payload)

    with open_rds(path) as document:
        vector = document.root.value
        with path.open("r+b") as handle:
            handle.truncate(len(payload) - 4)
        np.testing.assert_array_equal(vector.read_block(0, 3), [1, 2, 3])
        with pytest.raises(
            RdsFormatError,
            match=r"^unexpected end of stream while reading 4 bytes at \$",
        ) as caught:
            vector.read_block(3, 4)
    assert caught.value.offset == len(payload) - 4


def test_random_access_storage_guards_offsets_and_closes_once() -> None:
    closes: list[bool] = []

    class _CountedStream(io.BytesIO):
        def close(self) -> None:
            closes.append(True)
            super().close()

    storage = RandomAccessStorage(_CountedStream(b"abc"), name="s", close_file=True)
    assert storage.read_at(1, 2) == b"bc"
    for offset, size in ((-1, 1), (0, -1)):
        with pytest.raises(ValueError, match="^offset and size must be nonnegative$"):
            storage.read_at(offset, size)
    storage.close()
    storage.close()
    assert storage.closed
    assert closes == [True]
    with pytest.raises(RdsClosedError, match=r"^RDS document is closed at \$x$"):
        storage.read_at(0, 1, path="$x")


def test_document_close_tolerates_a_stream_its_caller_already_closed() -> None:
    wire = Wire()
    stream = io.BytesIO(b"prefix" + wire.document(wire.integer_vector([1])))
    stream.seek(len(b"prefix"))
    document = open_rds(stream)
    stream.close()
    # Restoring the caller's position fails on a closed stream; closing the
    # document still succeeds.
    document.close()
    assert document.closed


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="Windows refuses to remove a file that is still open",
)
def test_document_close_tolerates_removed_scratch_files(tmp_path: Path) -> None:
    wire = Wire()
    payload = gzip.compress(wire.document(wire.string_vector([b"a", b"b"])))
    document = open_rds(io.BytesIO(payload), temp_dir=tmp_path)
    temp_paths = [Path(path) for path in document.temp_paths]
    assert len(temp_paths) == 2
    # A scratch cleaner may remove the files before the document closes.
    for path in temp_paths:
        path.unlink()
    document.close()
    assert list(tmp_path.iterdir()) == []


def test_temp_manager_close_is_idempotent(tmp_path: Path) -> None:
    manager = TempManager(RdsLimits(), temp_dir=tmp_path)
    storage = manager.create("payload")
    assert manager.append(storage, b"abc", path="$") == 0
    manager.close()
    manager.close()
    assert storage.closed
    assert list(tmp_path.iterdir()) == []
    with pytest.raises(RdsClosedError, match=r"^RDS document is closed at \$temp$"):
        manager.create("again")


def test_files_of_a_temp_manager_that_is_never_closed_are_removed(
    tmp_path: Path,
) -> None:
    manager = TempManager(RdsLimits(), temp_dir=tmp_path)
    for label in ("payload", "string-index"):
        manager.append(manager.create(label), b"abc", path="$")
    assert sorted(path.name[:15] for path in tmp_path.iterdir()) == [
        "scarf-rds-paylo",
        "scarf-rds-strin",
    ]
    del manager
    gc.collect()
    assert list(tmp_path.iterdir()) == []


def test_closing_a_temp_manager_leaves_no_removal_for_later(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    removals: list[int] = []
    monkeypatch.setattr(
        _storage_module,
        "_remove_temp_files",
        lambda storages, paths: removals.append(len(paths)),
    )
    manager = TempManager(RdsLimits(), temp_dir=tmp_path)
    manager.create("payload")
    manager.close()
    del manager
    gc.collect()
    assert removals == []
    assert list(tmp_path.iterdir()) == []


def test_files_that_cannot_be_removed_while_open_are_closed_and_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = TempManager(RdsLimits(), temp_dir=tmp_path)
    storages = [manager.create("payload"), manager.create("string-index")]
    unlink = Path.unlink

    # Windows refuses to remove a file that is still open.
    def unlink_closed(path: Path, missing_ok: bool = False) -> None:
        if not all(storage.closed for storage in storages):
            raise PermissionError(f"{path} is open")
        unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", unlink_closed)
    del manager
    gc.collect()
    assert all(storage.closed for storage in storages)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "decoded",
    [b"Z\nnot an RDS stream", b"X\n\x00\x00\x00\x03"],
    ids=["unknown format", "truncated header"],
)
def test_a_compressed_stream_that_fails_to_parse_removes_its_spooled_payload(
    tmp_path: Path, decoded: bytes
) -> None:
    with pytest.raises(RdsFormatError, match=r"at \$header"):
        open_rds(io.BytesIO(gzip.compress(decoded)), temp_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_flushes_write_open_storages_and_skip_the_others(tmp_path: Path) -> None:
    class _Unflushable:
        """A caller's stream that can be read but has no flush."""

        def __init__(self, data: bytes) -> None:
            self._stream = io.BytesIO(data)

        def read(self, size: int = -1) -> bytes:
            return self._stream.read(size)

        def seek(self, offset: int, whence: int = 0) -> int:
            return self._stream.seek(offset, whence)

        def tell(self) -> int:
            return self._stream.tell()

        def close(self) -> None:
            self._stream.close()

    storage = RandomAccessStorage(_Unflushable(b"abc"), name="caller", close_file=True)
    storage.flush()
    assert storage.read_at(0, 3) == b"abc"

    manager = TempManager(RdsLimits(), temp_dir=tmp_path)
    closed = manager.create("closed")
    kept = manager.create("kept")
    assert manager.append(kept, b"xyz", path="$") == 0
    closed.close()
    # The bytes wait in the file's buffer until the manager flushes it.
    manager.flush()
    assert Path(kept.name).read_bytes() == b"xyz"
    manager.close()
    assert list(tmp_path.iterdir()) == []


def test_temporary_writes_detect_short_and_interleaved_appends(
    tmp_path: Path,
) -> None:
    manager = TempManager(RdsLimits(), temp_dir=tmp_path)
    shared = manager.create("shared")
    first = BufferedTempWriter(manager, shared)
    second = BufferedTempWriter(manager, shared)
    assert first.write(b"aa", path="$first") == 0
    assert second.write(b"bbb", path="$second") == 0
    second.flush(path="$second")
    with pytest.raises(RuntimeError, match="^temporary writer was interleaved$"):
        first.flush(path="$first")

    class _ShortWrites(io.BytesIO):
        def write(self, data: bytes) -> int:  # type: ignore[override]
            return super().write(bytes(data)[:-1])

    short = RandomAccessStorage(
        _ShortWrites(), name=str(tmp_path / "short.tmp"), close_file=True
    )
    with pytest.raises(OSError, match="^short temporary-file write$"):
        manager.append(short, b"abc", path="$")
    manager.close()


def test_scratch_space_inspection_failure_is_reported_while_parsing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unavailable(_path: object) -> object:
        raise OSError("statvfs failed")

    wire = Wire()
    payload = wire.document(wire.string_vector([b"a"]))
    monkeypatch.setattr("scarf._readers._rds._storage.shutil.disk_usage", unavailable)
    with pytest.raises(
        OSError, match="^Cannot inspect free scratch space for "
    ) as caught:
        open_rds(io.BytesIO(payload), temp_dir=tmp_path)
    assert str(caught.value.__cause__) == "statvfs failed"
    assert list(tmp_path.iterdir()) == []


def test_scratch_space_failure_while_spooling_is_not_reported_as_corrupt_input(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unavailable(_path: object) -> object:
        raise OSError("statvfs failed")

    wire = Wire()
    payload = gzip.compress(wire.document(wire.integer_vector([1])))
    monkeypatch.setattr("scarf._readers._rds._storage.shutil.disk_usage", unavailable)
    with pytest.raises(
        OSError, match="^Cannot inspect free scratch space for "
    ) as caught:
        open_rds(io.BytesIO(payload), temp_dir=tmp_path)
    assert str(caught.value.__cause__) == "statvfs failed"
    assert list(tmp_path.iterdir()) == []


def test_a_full_scratch_disk_while_spooling_is_not_reported_as_corrupt_input(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def disk_full(_storage: object, _data: bytes) -> int:
        raise OSError(28, "No space left on device")

    wire = Wire()
    payload = gzip.compress(wire.document(wire.integer_vector([1])))
    monkeypatch.setattr(RandomAccessStorage, "_append_unchecked", disk_full)
    with pytest.raises(OSError, match="No space left on device") as caught:
        open_rds(io.BytesIO(payload), temp_dir=tmp_path)
    assert not isinstance(caught.value, RdsFormatError)
    assert caught.value.errno == 28
    assert list(tmp_path.iterdir()) == []


def test_bytes_like_inputs_are_parsed_without_a_stream() -> None:
    wire = Wire()
    payload = wire.document(wire.integer_vector([5, 6]))
    for source in (payload, bytearray(payload), memoryview(payload)):
        with open_rds(source) as document:
            assert document.source.name == "<bytes>"
            assert document.source.source_bytes == len(payload)
            assert document.source.source_sha256 == hashlib.sha256(payload).hexdigest()
            np.testing.assert_array_equal(document.root.value[:], [5, 6])


def test_unseekable_streams_are_rejected() -> None:
    class _Pipe:
        def read(self, size: int = -1) -> bytes:
            return b""

        def tell(self) -> int:
            raise io.UnsupportedOperation("pipes cannot tell")

        def seek(self, offset: int, whence: int = 0) -> int:
            raise io.UnsupportedOperation("pipes cannot seek")

        def close(self) -> None:
            pass

    with pytest.raises(
        TypeError, match="^RDS input stream must be seekable$"
    ) as caught:
        open_rds(_Pipe())
    assert isinstance(caught.value.__cause__, io.UnsupportedOperation)
    with pytest.raises(TypeError, match="^RDS input stream must be seekable$"):
        open_rds(object())  # type: ignore[arg-type]


def test_stream_shorter_than_its_reported_size_is_rejected() -> None:
    class _Overstated(io.BytesIO):
        def seek(self, offset: int, whence: int = 0) -> int:
            position = super().seek(offset, whence)
            return position + 10 if whence == io.SEEK_END else position

    wire = Wire()
    stream = _Overstated(b"prefix" + wire.document(wire.nil()))
    start = stream.seek(len(b"prefix"))
    with pytest.raises(
        OSError, match="^Input stream ended while computing its digest$"
    ):
        open_rds(stream)
    assert stream.tell() == start
    assert not stream.closed


def test_failed_decompression_closes_owned_inputs_and_scratch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scarf._readers._rds._storage as storage_module

    opened: list[object] = []
    original = storage_module._open_input

    def recording(source: object) -> object:
        result = original(source)  # type: ignore[arg-type]
        opened.append(result.file)
        return result

    monkeypatch.setattr(storage_module, "_open_input", recording)
    path = tmp_path / "broken.rds"
    path.write_bytes(b"\x1f\x8b" + b"not a gzip member")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    for source in (path, path.read_bytes()):
        with pytest.raises(
            RdsFormatError, match=r"^invalid gzip compressed stream at \$source$"
        ):
            open_rds(source, temp_dir=scratch)
    assert len(opened) == 2
    assert all(file.closed for file in opened)  # type: ignore[attr-defined]
    assert list(scratch.iterdir()) == []


def test_a_failed_cleanup_seek_does_not_mask_the_read_error() -> None:
    class _Disconnected(io.BytesIO):
        def read(self, size: int | None = -1) -> bytes:
            self.close()
            raise OSError("device disconnected")

    with pytest.raises(OSError, match="^device disconnected$"):
        open_rds(_Disconnected(b"X\n"))


def test_wire_reader_rejects_negative_sizes_and_unknown_native_order() -> None:
    from scarf._readers._rds._parser import _WireReader

    storage = RandomAccessStorage(io.BytesIO(b"\x00" * 8), name="w", close_file=True)
    reader = _WireReader(storage, position=0, encoding=RdsEncoding.XDR, byte_order=">")
    with pytest.raises(ValueError, match="^size must be nonnegative$"):
        reader.read_exact(-1, path="$")
    with pytest.raises(ValueError, match="^size must be nonnegative$"):
        reader.skip(-1, path="$")
    native = _WireReader(
        storage, position=0, encoding=RdsEncoding.NATIVE, byte_order=None
    )
    with pytest.raises(
        RdsFormatError, match=r"^native binary byte order is unknown at \$ \(byte 0\)$"
    ):
        native.read_int(path="$")
    with pytest.raises(
        RdsFormatError, match=r"^native binary byte order is unknown at \$ \(byte 0\)$"
    ):
        native.read_real(path="$")


@pytest.mark.parametrize(
    ("encoding", "byte_order"),
    [(RdsEncoding.XDR, ">"), (RdsEncoding.NATIVE, "<"), (RdsEncoding.NATIVE, ">")],
)
def test_binary_wire_reals_preserve_values_and_offsets(encoding, byte_order) -> None:
    from scarf._readers._rds._parser import _WireReader

    values = [-3.25, 0.0, np.inf, np.nan]
    storage = RandomAccessStorage(
        io.BytesIO(struct.pack(f"{byte_order}4d", *values)),
        name="real-vector",
        close_file=True,
    )
    reader = _WireReader(storage, position=0, encoding=encoding, byte_order=byte_order)
    try:
        actual = [reader.read_real(path=f"$[{index}]") for index in range(4)]
        np.testing.assert_array_equal(actual, values)
        assert reader.position == 32
        with pytest.raises(RdsFormatError, match="unexpected end of stream"):
            reader.read_real(path="$[4]")
    finally:
        storage.close()


def test_payload_allocation_failure_restores_a_borrowed_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scarf._readers._rds._storage as storage_module

    wire = Wire()
    payload = wire.document(wire.integer_vector([1, 2]))
    stream = io.BytesIO(b"prefix" + payload)
    stream.seek(6)

    def fail_metadata(**kwargs):
        raise MemoryError("metadata allocation failed")

    monkeypatch.setattr(storage_module, "RdsSourceMetadata", fail_metadata)
    with pytest.raises(MemoryError, match="^metadata allocation failed$"):
        storage_module.prepare_payload(stream, RdsLimits(), temp_dir=tmp_path)

    assert not stream.closed
    assert stream.tell() == 6
    assert stream.read() == payload
    assert list(tmp_path.iterdir()) == []


def test_input_stream_must_report_its_size_after_seeking() -> None:
    class _UnknownSize(io.BytesIO):
        def seek(self, offset, whence=0):
            position = super().seek(offset, whence)
            return None if whence == io.SEEK_END else position

    stream = _UnknownSize(b"prefixX\n")
    stream.seek(6)
    with pytest.raises(AssertionError, match="^seekable input size was not recorded$"):
        open_rds(stream)
    assert not stream.closed
    assert stream.tell() == 6


@pytest.mark.parametrize(
    ("root", "message"),
    [
        (b"13\n1\nx1\n", "invalid ASCII integer b'x1'"),
        (b"14\n1\n1.2.3\n", r"invalid ASCII real b'1\.2\.3'"),
        (b"14\n1\n\xff\n", r"invalid ASCII real b'\\xff'"),
        (b"24\n1\nzz\n", "invalid ASCII raw byte b'zz'"),
        (b"24\n1\n1ff\n", "ASCII raw byte 511 is out of range"),
        (b"24\n1\n-1\n", "ASCII raw byte -1 is out of range"),
    ],
)
def test_ascii_payloads_reject_malformed_numeric_tokens(
    root: bytes,
    message: str,
) -> None:
    wire = Wire("ascii", version=2)
    with pytest.raises(RdsFormatError, match=rf"^{message} at \$\[0\]") as caught:
        open_rds(io.BytesIO(wire.header() + root))
    assert caught.value.path == "$[0]"


def test_crlf_ascii_payloads_and_empty_strings_are_read() -> None:
    wire = Wire("ascii", version=3)
    payload = wire.document(wire.string_vector([b"", b"x y", b""]))
    windows = payload.replace(b"\n", b"\r\n")
    assert windows.startswith(b"A\r\n")
    with open_rds(io.BytesIO(windows)) as document:
        assert document.metadata.encoding is RdsEncoding.ASCII
        assert document.metadata.native_encoding == "UTF-8"
        assert document.root.value[:] == ["", "x y", ""]


def test_big_endian_native_payloads_are_read() -> None:
    wire = Wire()
    # Native big-endian payloads use XDR byte order behind a binary marker.
    payload = b"B\n" + wire.document(wire.real_vector([1.5, -2.0]))[2:]
    with open_rds(io.BytesIO(payload)) as document:
        assert document.metadata.encoding is RdsEncoding.NATIVE
        assert document.metadata.byte_order == ">"
        np.testing.assert_array_equal(document.root.value[:], [1.5, -2.0])


def test_environment_lock_flags_must_be_logical() -> None:
    wire = Wire()
    environment = (
        wire.integer(RType.ENVIRONMENT)
        + wire.integer(2)
        + wire.integer(RType.BASE_ENVIRONMENT)
        + wire.nil()
        + wire.nil()
        + wire.nil()
    )
    with pytest.raises(
        RdsFormatError, match="^environment lock flag must be 0 or 1, found 2"
    ) as caught:
        open_rds(io.BytesIO(wire.document(environment)))
    assert caught.value.path == "$.locked"


def test_altrep_descriptions_tolerate_partial_class_information() -> None:
    wire = Wire()
    state = wire.real_vector([3.0, 1.0, 1.0])
    bare_symbol = wire.integer(RType.ALTREP) + wire.symbol("compact_intseq") + state
    class_only = (
        wire.integer(RType.ALTREP)
        + wire.pair(wire.symbol("compact_intseq"), wire.nil())
        + state
    )
    for altrep, expected in (
        (bare_symbol, (None, None, False)),
        (class_only, ("compact_intseq", None, True)),
    ):
        with open_rds(io.BytesIO(wire.document(altrep + wire.nil()))) as document:
            value = document.root.value
            assert isinstance(value, AltRepValue)
            assert (value.class_name, value.package_name, value.known) == expected
            np.testing.assert_array_equal(value.state.value[:], [3.0, 1.0, 1.0])


def test_persistent_names_require_a_zero_placeholder() -> None:
    wire = Wire()
    persistent = (
        wire.integer(RType.PERSISTENT)
        + wire.integer(1)
        + wire.integer(1)
        + wire.char(b"hook")
    )
    with pytest.raises(
        RdsFormatError, match="^persistent string placeholder must be 0, found 1"
    ) as caught:
        open_rds(io.BytesIO(wire.document(persistent)))
    assert caught.value.path == "$.names.placeholder"


def test_bytecode_nested_bodies_and_attributed_language_cells_are_inert() -> None:
    wire = Wire()
    srcref = wire.pair(wire.integer_vector([3]), wire.nil(), tag=wire.symbol("srcref"))
    bytecode = (
        wire.integer(RType.BYTECODE)
        + wire.integer(0)
        + wire.integer_vector([12])
        + wire.integer(2)
        # A nested body: code, one constant.
        + wire.integer(RType.BYTECODE)
        + wire.integer_vector([7])
        + wire.integer(1)
        + wire.integer(RType.INTEGER)
        + wire.integer_vector([5])
        # A language cell with attributes, no tag, CAR f, and a NULL tail.
        + wire.integer(RType.BYTECODE_ATTR_LANGUAGE)
        + srcref
        + wire.nil()
        + wire.integer(0)
        + wire.symbol("f")
        + wire.integer(0)
        + wire.nil()
    )
    with open_rds(io.BytesIO(wire.document(bytecode))) as document:
        value = document.root.value
        assert isinstance(value, BytecodeValue)
        assert value.code.value[0] == 12
        nested, call = value.constants
        assert nested.type is RType.BYTECODE
        assert nested.value.code.value[0] == 7
        assert nested.value.constants[0].value[0] == 5
        assert call.type is RType.LANGUAGE
        assert get_attribute(call, "srcref").value[0] == 3
        assert call.tag is None
        assert symbol_name(call.value.car) == "f"
        assert call.value.cdr.is_null


@pytest.mark.parametrize(
    "case",
    ["definition-position", "definition-type", "repeated-count", "constant-count"],
)
def test_bytecode_rejects_invalid_definitions_and_counts(case: str) -> None:
    wire = Wire()

    def bytecode(repeated: int, constant_count: int, *constants: int) -> bytes:
        return (
            wire.integer(RType.BYTECODE)
            + wire.integer(repeated)
            + wire.integer_vector([12])
            + wire.integer(constant_count)
            + b"".join(wire.integer(value) for value in constants)
        )

    definition = RType.BYTECODE_DEFINITION
    cases = {
        "definition-position": (
            bytecode(1, 1, definition, 1),
            "bytecode definition 1 is out of range",
            "$.constants[0]",
        ),
        "definition-type": (
            bytecode(1, 1, definition, 0, RType.INTEGER),
            "invalid bytecode pair definition type 13",
            "$.constants[0]",
        ),
        "repeated-count": (
            wire.integer(RType.BYTECODE) + wire.integer(-1),
            "negative count -1",
            "$.repeatedCount",
        ),
        "constant-count": (
            bytecode(0, -1),
            "negative count -1",
            "$.constantCount",
        ),
    }
    payload, message, path = cases[case]
    with pytest.raises(RdsFormatError, match=f"^{message}") as caught:
        open_rds(io.BytesIO(wire.document(payload)))
    assert caught.value.path == path


def test_vector_children_are_counted_against_max_objects() -> None:
    wire = Wire()
    payload = wire.document(wire.vector([wire.nil()] * 5))
    with pytest.raises(
        RdsLimitError, match=r"^max_objects exceeded: 6 > 4 at \$"
    ) as caught:
        open_rds(io.BytesIO(payload), limits=RdsLimits(max_objects=4))
    assert caught.value.path == "$"
    with open_rds(io.BytesIO(payload), limits=RdsLimits(max_objects=6)) as document:
        assert len(document.root.value) == 5


def _describe(node: RNode) -> object:
    """Return a node tree as plain values, for comparing two parses."""
    value = node.value
    if isinstance(value, LazyAtomicVector):
        content: object = value.read_block(0, len(value)).tolist()
    elif isinstance(value, LazyStringVector):
        content = value.read_block(0, len(value))
    elif isinstance(value, tuple):
        content = [_describe(child) for child in value]
    elif isinstance(value, PairValue):
        content = (_describe(value.car), _describe(value.cdr))
    elif isinstance(value, RNode):
        content = _describe(value)
    else:
        content = value
    return (
        node.type.name,
        node.gp,
        node.object,
        node.path,
        node.offset,
        None if node.attributes is None else _describe(node.attributes),
        None if node.tag is None else _describe(node.tag),
        content,
    )


def _mixed_payload(wire: Wire, elements: int) -> bytes:
    """A list of named integer vectors, reals, and a character vector."""
    names = wire.pair(
        wire.string_vector([b"value"]), wire.nil(), tag=wire.symbol("names")
    )
    children = [
        wire.integer(wire.flags(RType.INTEGER, attributes=True))
        + wire.integer(1)
        + wire.integer(index)
        + names
        for index in range(elements)
    ]
    children.append(wire.real_vector([0.5 * index for index in range(500)]))
    children.append(
        wire.string_vector([f"cell-{index}".encode() for index in range(elements)])
    )
    return wire.document(wire.vector(children))


def test_small_wire_reads_come_from_the_read_ahead_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scarf._readers._rds import _parser

    wire = Wire()
    payload = _mixed_payload(wire, 2_000)
    original = RandomAccessStorage.read_at

    def parse() -> tuple[object, int]:
        reads = 0

        def counted(storage, offset, size, **kwargs):
            nonlocal reads
            reads += 1
            return original(storage, offset, size, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(RandomAccessStorage, "read_at", counted)
            document = open_rds(io.BytesIO(payload))
            parse_reads = reads
        with document:
            return _describe(document.root), parse_reads

    buffered, buffered_reads = parse()
    # Without the window and the bulk string scan, as the parser read before,
    # every integer and header is its own storage read.
    monkeypatch.setattr(_parser, "_BUFFERED_READ_BYTES", 0)
    monkeypatch.setattr(
        _parser._WireReader, "scan_char_elements", lambda *args, **kwargs: 0
    )
    unbuffered, unbuffered_reads = parse()

    assert buffered == unbuffered
    content = buffered[-1]
    assert isinstance(content, list)
    assert content[-1][-1] == [f"cell-{index}" for index in range(2_000)]
    assert content[0][-1] == [0]
    assert len(payload) < 4 * 65_536
    # The header probe and one read per 64 KiB window, against several reads
    # per element without the window.
    assert buffered_reads <= 8
    assert unbuffered_reads > 10_000


def _character_elements(wire: Wire, count: int) -> list[bytes]:
    """CHARSXP elements of every encoding flag, NA, empty, and one long string."""
    elements: list[bytes] = []
    for index in range(count):
        kind = index % 6
        if kind == 0:
            elements.append(wire.char(f"cell-{index}".encode(), gp=1 << 6))
        elif kind == 1:
            elements.append(wire.char("gène-é".encode(), gp=1 << 3))
        elif kind == 2:
            elements.append(wire.char("caf\xe9".encode("latin-1"), gp=1 << 2))
        elif kind == 3:
            elements.append(wire.char(b"\xff\x00raw", gp=1 << 1))
        elif kind == 4:
            elements.append(wire.char(None))
        else:
            elements.append(wire.char(b"", gp=0))
    # A string longer than the read-ahead window.
    elements[count // 2] = wire.char(b"x" * 70_000, gp=1 << 6)
    return elements


def _character_payload(wire: Wire, elements: list[bytes]) -> bytes:
    return wire.document(
        wire.integer(RType.STRING) + wire.integer(len(elements)) + b"".join(elements)
    )


def _without_bulk_scan(monkeypatch: pytest.MonkeyPatch) -> None:
    from scarf._readers._rds import _parser

    monkeypatch.setattr(
        _parser._WireReader, "scan_char_elements", lambda *args, **kwargs: 0
    )


@pytest.mark.parametrize("byte_order", ["xdr", "little", "big"])
def test_bulk_string_scan_matches_the_checked_parse(
    byte_order: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scarf._readers._rds import _parser

    wire = Wire("native" if byte_order == "little" else "xdr")
    payload = _character_payload(wire, _character_elements(wire, 20_000))
    if byte_order == "big":
        payload = b"B\n" + payload[2:]
    starts = 0
    original_start = _parser._Parser._start_object

    def counted_start(parser, path, depth):
        nonlocal starts
        starts += 1
        return original_start(parser, path, depth)

    def parse() -> tuple[list[str | bytes | None], bytes, int]:
        nonlocal starts
        starts = 0
        with monkeypatch.context() as patch:
            patch.setattr(_parser._Parser, "_start_object", counted_start)
            document = open_rds(io.BytesIO(payload))
        with document:
            strings = document.root.value
            descriptors = strings._index_storage.read_at(
                strings.descriptor_offset, len(strings) * 24
            )
            return strings.read_block(0, len(strings)), descriptors, starts

    values, descriptors, scanned_starts = parse()
    _without_bulk_scan(monkeypatch)
    checked_values, checked_descriptors, checked_starts = parse()

    assert values == checked_values
    assert descriptors == checked_descriptors
    assert values[:6] == ["cell-0", "gène-é", "café", b"\xff\x00raw", None, ""]
    assert values[10_000] == "x" * 70_000
    # The scan opens no parser object per element.
    assert scanned_starts == 1
    assert checked_starts == 20_001


def test_bulk_string_scan_keeps_the_temporary_storage_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wire = Wire()
    elements = [wire.char(f"cell-{index}".encode()) for index in range(20_000)]
    payload = _character_payload(wire, elements)
    # The 20,000 descriptors take 480,000 bytes of temporary storage.
    limits = RdsLimits(max_temp_bytes=400_000)

    def failure() -> tuple[str, int, int, str]:
        with pytest.raises(RdsLimitError) as caught:
            open_rds(io.BytesIO(payload), limits=limits)
        error = caught.value
        return error.limit, error.actual, error.maximum, error.path

    scanned = failure()
    _without_bulk_scan(monkeypatch)
    assert scanned == failure() == ("max_temp_bytes", 480_000, 400_000, "$")


@pytest.mark.parametrize(
    ("case", "error_type", "message"),
    [
        ("attributes", RdsFormatError, "CHAR node cannot have attributes"),
        ("tag", RdsFormatError, "CHAR node cannot have a tag"),
        ("reference", RdsFormatError, "character vector element has type REFERENCE"),
        ("unknown-type", RdsFormatError, "unknown R node type 127"),
        ("negative-length", RdsFormatError, "invalid string length -2"),
        ("long-string", RdsLimitError, "max_string_bytes exceeded: 9 > 8"),
        ("truncated-bytes", RdsFormatError, "unexpected end of stream while skipping"),
        ("truncated-header", RdsFormatError, "unexpected end of stream"),
        ("depth", RdsLimitError, "max_depth exceeded: 1 > 0"),
    ],
)
def test_bulk_string_scan_reports_malformed_elements_as_the_checked_parse(
    case: str,
    error_type: type[Exception],
    message: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wire = Wire()
    elements = [wire.char(f"ok-{index}".encode()) for index in range(9_000)]
    malformed = {
        "attributes": wire.integer(wire.flags(RType.CHAR, attributes=True))
        + wire.integer(1)
        + b"x"
        + wire.nil(),
        "tag": wire.integer(wire.flags(RType.CHAR, tag=True)) + wire.integer(1) + b"x",
        "reference": wire.integer((1 << 8) | RType.REFERENCE),
        "unknown-type": wire.integer(0x7F) + wire.integer(1) + b"x",
        "negative-length": wire.integer(wire.flags(RType.CHAR)) + wire.integer(-2),
        "long-string": wire.char(b"too-long!"),
        "truncated-bytes": wire.integer(wire.flags(RType.CHAR)) + wire.integer(5),
        "truncated-header": wire.integer(wire.flags(RType.CHAR)),
        "depth": None,
    }[case]
    limits = RdsLimits(max_string_bytes=8, max_depth=0 if case == "depth" else 512)
    if malformed is not None:
        # The malformed element sits in the second scan block.
        elements[8_500] = malformed
        if case.startswith("truncated"):
            elements = elements[:8_501]
    payload = _character_payload(wire, elements)

    def failure() -> tuple[type[Exception], str, str, int | None]:
        with pytest.raises(error_type, match=message) as caught:
            open_rds(io.BytesIO(payload), limits=limits)
        error = caught.value
        assert isinstance(error, RdsFormatError | RdsLimitError)
        return type(error), error.message, error.path, error.offset

    scanned = failure()
    _without_bulk_scan(monkeypatch)
    assert scanned == failure()
    assert scanned[2] == {"depth": "$[0]", "truncated-header": "$[8500].length"}.get(
        case, "$[8500]"
    )


@pytest.mark.parametrize(
    ("case", "found", "path"),
    [
        ("altrep", "ALTREP", "$.attributes"),
        ("character", "STRING", "$.attributes"),
        ("language", "LANGUAGE", "$.attributes"),
        # The pairlist ends in an integer vector instead of NULL.
        ("improper", "INTEGER", "$.attributes.cdr"),
    ],
)
def test_attributes_that_are_not_a_pairlist_are_malformed_input(
    case: str,
    found: str,
    path: str,
) -> None:
    wire = Wire()
    attributes = {
        "altrep": wire.integer(RType.ALTREP)
        + wire.pair(wire.symbol("wrap_integer"), wire.nil())
        + wire.integer_vector([1])
        + wire.nil(),
        "character": wire.string_vector([b"names"]),
        "language": wire.pair(
            wire.symbol("f"),
            wire.nil(),
            tag=wire.symbol("names"),
            r_type=RType.LANGUAGE,
        ),
        "improper": wire.pair(
            wire.string_vector([b"value"]),
            wire.integer_vector([2]),
            tag=wire.symbol("names"),
        ),
    }[case]
    payload = wire.document(
        wire.integer(wire.flags(RType.INTEGER, attributes=True))
        + wire.integer(1)
        + wire.integer(7)
        + attributes
    )
    with pytest.raises(
        RdsFormatError, match=rf"^attributes must be a pairlist, found {found} at "
    ) as caught:
        open_rds(io.BytesIO(payload))
    assert caught.value.path == path


def test_a_mutated_attribute_header_is_malformed_input() -> None:
    wire = Wire()
    names = wire.pair(
        wire.string_vector([b"value"]), wire.nil(), tag=wire.symbol("names")
    )
    vector = wire.integer(wire.flags(RType.INTEGER, attributes=True)) + wire.integer(1)
    payload = wire.document(vector + wire.integer(7) + names)
    with open_rds(io.BytesIO(payload)) as document:
        assert get_attribute(document.root, "names").value[0] == "value"
    # The fuzzer's type@offset=0xee mutation: the attribute pairlist header
    # becomes an ALTREP header, which then parses its cells as ALTREP fields.
    offset = len(wire.header()) + len(vector) + 4
    mutated = payload[:offset] + struct.pack(">i", 0xEE) + payload[offset + 4 :]
    with pytest.raises(
        RdsFormatError, match=r"^attributes must be a pairlist, found ALTREP at "
    ) as caught:
        open_rds(io.BytesIO(mutated))
    assert (caught.value.path, caught.value.offset) == ("$.attributes", offset)


class _CountingStream(io.BytesIO):
    """A stream that counts the bytes read from it."""

    def __init__(self, data: bytes) -> None:
        super().__init__(data)
        self.bytesRead = 0

    def read(self, size: int | None = -1) -> bytes:
        data = super().read(size)
        self.bytesRead += len(data)
        return data


@pytest.mark.parametrize(
    "compress",
    [
        gzip.compress,
        bz2.compress,
        lzma.compress,
        zstandard.ZstdCompressor().compress,
        # The decoders stop at trailing bytes that do not form a stream, so the
        # digest reads the rest itself.
        lambda data: bz2.compress(data) + b"\x01" * 100_000,
        lambda data: lzma.compress(data) + b"\x01" * 200_000,
    ],
    ids=["gzip", "bzip2", "xz", "zstd", "bzip2-trailing", "xz-trailing"],
)
def test_compressed_input_is_read_once_for_its_digest_and_payload(
    compress: Callable[[bytes], bytes],
) -> None:
    wire = Wire()
    payload = wire.document(
        wire.string_vector([f"cell-{index}".encode() for index in range(5_000)])
    )
    compressed = compress(payload)
    stream = _CountingStream(b"lead" + compressed)
    stream.seek(4)
    with open_rds(stream) as document:
        assert document.source.source_sha256 == hashlib.sha256(compressed).hexdigest()
        assert document.source.payload_sha256 == hashlib.sha256(payload).hexdigest()
        assert document.source.source_bytes == len(compressed)
        assert document.root.value[4_999] == "cell-4999"
    # The format probe reads eight bytes; then the decoder and the digest
    # share one pass over the input.
    assert stream.bytesRead == 8 + len(compressed)
    assert stream.tell() == 4


def test_compressed_input_shorter_than_its_reported_size_is_rejected() -> None:
    class _Overstated(io.BytesIO):
        def seek(self, offset: int, whence: int = 0) -> int:
            position = super().seek(offset, whence)
            return position + 10 if whence == io.SEEK_END else position

    wire = Wire()
    stream = _Overstated(gzip.compress(wire.document(wire.integer_vector([1, 2]))))
    with pytest.raises(
        OSError, match="^Input stream ended while computing its digest$"
    ):
        open_rds(stream)
    assert stream.tell() == 0
    assert not stream.closed


def test_a_failed_read_of_compressed_input_is_not_reported_as_corrupt_input() -> None:
    class _Disconnecting(io.BytesIO):
        def read(self, size: int | None = -1) -> bytes:
            if self.tell() >= 8:
                raise OSError("device disconnected")
            return super().read(size)

    wire = Wire()
    stream = _Disconnecting(
        gzip.compress(wire.document(wire.integer_vector(list(range(1_000)))))
    )
    with pytest.raises(OSError, match="^device disconnected$") as caught:
        open_rds(stream)
    assert not isinstance(caught.value, RdsFormatError)
    assert stream.tell() == 0


def test_attribute_lookup_passes_over_other_names() -> None:
    wire = Wire()
    attributes = wire.pair(
        wire.string_vector([b"g1", b"g2"]),
        wire.pair(wire.integer_vector([2, 1]), wire.nil(), tag=wire.symbol("dim")),
        tag=wire.symbol("names"),
    )
    payload = wire.document(wire.integer_vector([4, 5], attributes=attributes))
    with open_rds(io.BytesIO(payload)) as document:
        assert [name for name, _ in iter_attributes(document.root)] == ["names", "dim"]
        assert get_attribute(document.root, "names").value[:] == ["g1", "g2"]
        assert get_attribute(document.root, "dim").value[:].tolist() == [2, 1]
        assert get_attribute(document.root, "class") is None


def test_bytecode_references_share_the_cell_they_name() -> None:
    wire = Wire()
    # Compiled R code writes a language cell that it uses in two places as a
    # numbered definition, and refers to that number at the second place.
    defined_call = (
        wire.integer(RType.BYTECODE_DEFINITION)
        + wire.integer(0)
        + wire.integer(RType.LANGUAGE)
        + wire.nil()
        + wire.integer(0)
        + wire.symbol("f")
        + wire.integer(0)
        + wire.nil()
    )
    # A pairlist of two cells: a reference to the call, then an integer.
    arguments = (
        wire.integer(RType.PAIRLIST)
        + wire.nil()
        + wire.integer(RType.BYTECODE_REFERENCE)
        + wire.integer(0)
        + wire.integer(RType.PAIRLIST)
        + wire.nil()
        + wire.integer(0)
        + wire.integer_vector([7])
        + wire.integer(0)
        + wire.nil()
    )
    bytecode = (
        wire.integer(RType.BYTECODE)
        + wire.integer(1)
        + wire.integer_vector([12])
        + wire.integer(2)
        + defined_call
        + arguments
    )
    with open_rds(io.BytesIO(wire.document(bytecode))) as document:
        call, first = document.root.value.constants
        assert call.type is RType.LANGUAGE
        assert (call.attributes, call.tag) == (None, None)
        assert symbol_name(call.value.car) == "f"
        assert call.value.cdr.is_null
        second = first.value.cdr
        assert [cell.type for cell in iter_pairlist(first)] == [RType.PAIRLIST] * 2
        assert first.value.car is call
        assert second.value.car.value[0] == 7
        assert second.value.cdr.is_null


def test_arrays_that_export_their_bytes_are_parsed_like_bytes() -> None:
    wire = Wire()
    payload = wire.document(wire.integer_vector([5, 6]))
    for source in (array.array("B", payload), np.frombuffer(payload, dtype=np.uint8)):
        with open_rds(source) as document:
            assert document.source.name == "<bytes>"
            assert document.source.source_sha256 == hashlib.sha256(payload).hexdigest()
            np.testing.assert_array_equal(document.root.value[:], [5, 6])


@pytest.mark.parametrize(
    "integer",
    [np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32, np.int64, np.uint64],
    ids=lambda kind: kind.__name__,
)
def test_lazy_vectors_read_at_numpy_integer_positions(integer: type) -> None:
    wire = Wire()
    root = wire.vector(
        [
            wire.integer_vector([10, 20, 30, 40, 50]),
            wire.string_vector([b"a", None, b"ccc"]),
        ]
    )
    with open_rds(io.BytesIO(wire.document(root))) as document:
        numbers, strings = (node.value for node in document.root.value)
        assert numbers.read_block(integer(1), integer(4)).tolist() == [20, 30, 40]
        assert numbers[integer(2)] == 30
        assert strings.read_block(integer(1), integer(3)) == [None, "ccc"]
        assert strings[integer(2)] == "ccc"


class _RecordingStorage:
    """A payload too large to build: it records each read and returns zeros."""

    def __init__(self) -> None:
        self.reads: list[tuple[int, int]] = []

    def read_at(self, offset: int, size: int, *, path: str = "$") -> bytes:
        self.reads.append((offset, size))
        return bytes(size)


@pytest.mark.parametrize(
    "integer", [int, np.int32, np.uint32, np.int64], ids=lambda kind: kind.__name__
)
def test_lazy_reads_past_2_gib_ask_for_exact_byte_offsets(integer: type) -> None:
    storage = _RecordingStorage()
    reals = LazyAtomicVector(
        storage,  # type: ignore[arg-type]
        offset=64,
        length=2**30,
        r_type=RType.REAL,
        byte_order=">",
        path="$",
    )
    strings = LazyStringVector(
        storage,  # type: ignore[arg-type]
        descriptor_offset=64,
        length=2**28,
        payload_storage=storage,  # type: ignore[arg-type]
        decoded_storage=None,
        default_encoding=None,
        path="$",
    )

    start = 2**29 + 5
    assert reals.read_block(integer(start), integer(start + 2)).tolist() == [0.0, 0.0]
    # 8-byte element 2**29 + 5 starts 2**32 + 40 bytes into a vector at byte 64.
    assert storage.reads == [(4_294_967_400, 16)]
    # 24-byte descriptor 2**27 + 1 starts 3 * 2**30 + 24 bytes into an index at
    # byte 64. A descriptor of zeros describes an empty string.
    assert strings[integer(2**27 + 1)] == ""
    assert storage.reads[1] == (3_221_225_560, 24)
    assert strings.read_block(integer(2**27), integer(2**27 + 2)) == ["", ""]
    assert (3_221_225_536, 48) in storage.reads
    # A 32-bit numpy integer overflows at these offsets, so the storage is
    # asked with Python integers.
    assert {type(value) for read in storage.reads for value in read} == {int}


@pytest.mark.parametrize(
    "shape",
    [
        "pair attributes",
        "vector attributes",
        "altrep",
        "environment",
        "bytecode",
        "language cell",
    ],
)
def test_deep_nesting_through_every_recursive_node_raises_the_depth_limit(
    shape: str,
) -> None:
    wire = Wire()
    # Each opening nests the next one: as the attributes of a pairlist cell or
    # of a vector, as the class of an ALTREP node, as the enclosure of an
    # environment, as the code of a bytecode body, and as the attributes of a
    # language cell among a body's constants.
    opening = {
        "pair attributes": wire.integer(wire.flags(RType.PAIRLIST, attributes=True)),
        "vector attributes": wire.integer(wire.flags(RType.INTEGER, attributes=True))
        + wire.integer(0)
        + wire.integer(RType.PAIRLIST),
        "altrep": wire.integer(RType.ALTREP),
        "environment": wire.integer(RType.ENVIRONMENT) + wire.integer(0),
        "bytecode": wire.integer(RType.BYTECODE) + wire.integer(0),
        "language cell": wire.integer(RType.BYTECODE)
        + wire.integer(0)
        + wire.nil()
        + wire.integer(1)
        + wire.integer(RType.BYTECODE_ATTR_LANGUAGE)
        + wire.integer(RType.PAIRLIST),
    }[shape]

    with pytest.raises(RdsLimitError, match="max_depth exceeded"):
        open_rds(io.BytesIO(wire.document(opening * 5_000 + wire.nil())))


@pytest.mark.parametrize(
    ("error", "text"),
    [
        (
            RdsError("Unexpected tag", path="$.x", offset=5),
            "Unexpected tag at $.x (byte 5)",
        ),
        (
            RdsFormatError("Bad header", path="$", offset=0),
            "Bad header at $ (byte 0)",
        ),
        (
            RdsLimitError("max_depth", 70, 64, path="$.y", offset=7),
            "max_depth exceeded: 70 > 64 at $.y (byte 7)",
        ),
        (
            RdsClosedError("RDS document is closed", path="$.z"),
            "RDS document is closed at $.z",
        ),
    ],
    ids=["RdsError", "RdsFormatError", "RdsLimitError", "RdsClosedError"],
)
def test_errors_survive_a_pickle_round_trip(error: RdsError, text: str) -> None:
    # A worker process reports a failed import by pickling its error.
    error.add_note("Recorded while the import cleaned up")

    restored = pickle.loads(pickle.dumps(error))

    assert type(restored) is type(error)
    assert str(restored) == text
    assert restored.args == (text,)
    assert vars(restored) == vars(error)
    assert restored.__notes__ == ["Recorded while the import cleaned up"]
