"""The reader of Matrix Market files: headers, entries and their checks.

The expected rows, columns and values are the ones each test wrote into its
file.
"""

import gzip

import numpy as np
import pytest

from scarf._readers._matrix_market import (
    matrix_market_entries,
    matrix_market_header,
)

_BANNER = "%%MatrixMarket matrix coordinate {field} general\n"


def _write(tmp_path, text: str, name: str = "m.mtx", compress: bool = False):
    path = tmp_path / name
    data = text.encode()
    path.write_bytes(gzip.compress(data, mtime=0) if compress else data)
    return path


def _entries(path, **options) -> list:
    header = matrix_market_header(path, fields=("integer", "real", "pattern"))
    return [
        (rows.tolist(), columns.tolist(), None if values is None else values.tolist())
        for rows, columns, values in matrix_market_entries(header, 2, **options)
    ]


def test_header_holds_the_field_the_dimensions_and_the_lines_before_the_entries(
    tmp_path,
) -> None:
    text = _BANNER.format(field="Integer") + "% a comment\n\n3 2 4\n1 1 5\n"
    for compress in (False, True):
        header = matrix_market_header(_write(tmp_path, text, compress=compress))
        assert header.field == "integer"
        assert (header.n_rows, header.n_columns, header.n_entries) == (3, 2, 4)
        # The banner, the comment, the blank line and the dimensions line.
        assert header.header_lines == 4
    assert matrix_market_header(_write(tmp_path, text), name="shown").path == "shown"


@pytest.mark.parametrize(
    ("sizes", "expected"),
    [
        # R writes 100000 as 1e+05.
        ("1e+05 4 5", (100_000, 4, 5)),
        ("4.0 3.0 7.0", (4, 3, 7)),
        ("4 3E0 0.0", (4, 3, 0)),
        ("2.5e1 -0.0 1e3", (25, 0, 1_000)),
    ],
)
def test_sizes_written_as_whole_floats_are_read(tmp_path, sizes, expected) -> None:
    header = matrix_market_header(
        _write(tmp_path, _BANNER.format(field="integer") + sizes + "\n")
    )
    sizes_read = (header.n_rows, header.n_columns, header.n_entries)
    assert sizes_read == expected
    assert all(type(size) is int for size in sizes_read)


def test_entries_come_in_chunks_from_zero_with_the_fields_values(tmp_path) -> None:
    text = (
        _BANNER.format(field="integer") + "% a comment\n\n3 2 3\n1 1 5\n3 2 7\n2 1 1\n"
    )
    assert _entries(_write(tmp_path, text)) == [
        ([0, 2], [0, 1], [5, 7]),
        ([1], [0], [1]),
    ]
    assert _entries(_write(tmp_path, text, "m.mtx.gz", compress=True)) == [
        ([0, 2], [0, 1], [5, 7]),
        ([1], [0], [1]),
    ]
    pattern = _BANNER.format(field="pattern") + "2 2 2\n1 2\n2 1\n"
    assert _entries(_write(tmp_path, pattern, "p.mtx")) == [([0, 1], [1, 0], None)]
    # A real matrix keeps its numbers, as scipy writes counts in one.
    real = _BANNER.format(field="real") + "1 1 1\n1 1 3.71E2\n"
    assert _entries(_write(tmp_path, real, "r.mtx")) == [([0], [0], [371.0])]


def test_entries_are_int64_coordinates_and_values_of_the_field(tmp_path) -> None:
    integer = _write(tmp_path, _BANNER.format(field="integer") + "2 2 1\n2 1 7\n")
    ((rows, columns, values),) = matrix_market_entries(matrix_market_header(integer), 5)
    assert rows.dtype == columns.dtype == values.dtype == np.int64
    real = _write(tmp_path, _BANNER.format(field="real") + "2 2 1\n2 1 7\n", "r.mtx")
    ((_, _, values),) = matrix_market_entries(matrix_market_header(real), 5)
    assert values.dtype == np.float64


def test_a_value_dtype_reads_the_values_whatever_the_field_declares(tmp_path) -> None:
    # A matrix that declares integers and holds 5.0 and 2.5.
    path = _write(
        tmp_path, _BANNER.format(field="integer") + "2 2 2\n1 1 5.0\n2 2 2.5\n"
    )
    header = matrix_market_header(path)
    with pytest.raises(ValueError, match="Could not parse Matrix Market coordinates"):
        list(matrix_market_entries(header, 10))
    ((rows, columns, values),) = matrix_market_entries(
        header, 10, value_dtype=np.float64
    )
    assert values.dtype == np.float64
    assert (rows.tolist(), columns.tolist(), values.tolist()) == (
        [0, 1],
        [0, 1],
        [5.0, 2.5],
    )


def test_separator_and_index_offset_reach_the_entries(tmp_path) -> None:
    path = _write(tmp_path, _BANNER.format(field="integer") + "2 2 2\n0,1,4\n1,0,2\n")
    header = matrix_market_header(path)
    found = [
        (rows.tolist(), columns.tolist(), values.tolist())
        for rows, columns, values in matrix_market_entries(
            header, 10, separator=",", index_offset=0
        )
    ]
    assert found == [([0, 1], [1, 0], [4, 2])]
    # With the default offset the coordinates of 0 lie outside the matrix.
    with pytest.raises(ValueError, match="outside the declared dimensions, 2 by 2"):
        list(matrix_market_entries(header, 10, separator=","))


def test_a_space_separator_stands_for_tabs_and_runs_of_spaces(tmp_path) -> None:
    path = _write(
        tmp_path, _BANNER.format(field="integer") + "2 2 2\n1\t2\t4\n2   1  3\n"
    )
    assert _entries(path) == [([0, 1], [1, 0], [4, 3])]


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("1 1 -1\n", "counts must be finite non-negative integers, but .* holds -1.0$"),
        ("1 1 nan\n", "counts must be finite non-negative integers, but .* holds nan$"),
        ("1 1 2.5\n", "counts must be finite non-negative integers, but .* holds 2.5$"),
    ],
)
def test_counts_must_be_whole_numbers_of_at_least_zero(tmp_path, body, message) -> None:
    path = _write(tmp_path, _BANNER.format(field="real") + "2 2 1\n" + body)
    header = matrix_market_header(path)
    with pytest.raises(ValueError, match=message):
        list(matrix_market_entries(header, 10, counts=True))
    with pytest.raises(ValueError, match=r"holds .*\. Read it another way$"):
        list(
            matrix_market_entries(header, 10, counts=True, remedy="Read it another way")
        )
    # Without counts=True the values are read as they are.
    assert len(list(matrix_market_entries(header, 10))) == 1


def test_counts_written_as_real_values_are_counts(tmp_path) -> None:
    path = _write(tmp_path, _BANNER.format(field="real") + "2 2 2\n1 1 3.0\n2 2 0\n")
    ((_, _, values),) = matrix_market_entries(
        matrix_market_header(path), 10, counts=True
    )
    assert values.tolist() == [3.0, 0.0]


@pytest.mark.parametrize(
    "comment", ['% made by "tool\n', '%"\n', '%%  "quoted" and "open\n']
)
def test_a_comment_that_holds_an_unbalanced_quote_hides_no_entry(
    tmp_path, comment
) -> None:
    # The comment stands before the dimensions line and among the entries.
    text = (
        _BANNER.format(field="integer")
        + comment
        + "2 2 3\n1 1 5\n"
        + comment
        + "2 1 7\n2 2 1\n"
    )
    for compress in (False, True):
        path = _write(tmp_path, text, "q.mtx.gz" if compress else "q.mtx", compress)
        assert _entries(path) == [([0, 1], [0, 0], [5, 7]), ([1], [1], [1])]


def test_a_matrix_without_entries_holds_none_and_one_that_declares_none_holds_none(
    tmp_path,
) -> None:
    empty = _write(tmp_path, _BANNER.format(field="integer") + "2 2 0\n")
    assert _entries(empty) == []
    # A matrix that declares no entries and holds one anyway is refused.
    held = _write(tmp_path, _BANNER.format(field="integer") + "2 2 0\n1 1 1\n", "h.mtx")
    with pytest.raises(ValueError, match="header declares 0 entries, but 1 were read"):
        _entries(held)


@pytest.mark.parametrize(
    ("declared", "body", "read"),
    [(2, "1 1 1\n", 1), (1, "1 1 1\n1 1 2\n", 2)],
)
def test_the_number_of_entries_must_be_the_one_declared(
    tmp_path, declared, body, read
) -> None:
    path = _write(tmp_path, _BANNER.format(field="integer") + f"1 1 {declared}\n{body}")
    with pytest.raises(
        ValueError, match=f"header declares {declared} entries, but {read} were read"
    ):
        _entries(path)


@pytest.mark.parametrize(
    "entry",
    ["0 1 1", "1 0 1", "3 1 1", "1 4 1"],
    ids=["row 0", "column 0", "row 3", "column 4"],
)
def test_a_coordinate_outside_the_dimensions_is_refused(tmp_path, entry) -> None:
    path = _write(tmp_path, _BANNER.format(field="integer") + f"2 3 1\n{entry}\n")
    with pytest.raises(ValueError, match="outside the declared dimensions, 2 by 3"):
        _entries(path)


def test_without_checks_entries_outside_the_matrix_and_another_count_are_yielded(
    tmp_path,
) -> None:
    # Two rows by two columns that declare five entries and hold three, of
    # which one names row 3, one column 7 and one row and column 0.
    path = _write(
        tmp_path, _BANNER.format(field="integer") + "2 2 5\n3 1 4\n1 7 2\n0 0 1\n"
    )
    header = matrix_market_header(path)
    with pytest.raises(ValueError, match="outside the declared dimensions, 2 by 2"):
        list(matrix_market_entries(header, 10))
    ((rows, columns, values),) = matrix_market_entries(header, 10, checks=False)
    assert rows.dtype == columns.dtype == values.dtype == np.int64
    assert (rows.tolist(), columns.tolist(), values.tolist()) == (
        [2, 0, -1],
        [0, 6, -1],
        [4, 2, 1],
    )
    found = list(matrix_market_entries(header, 2, checks=False, index_offset=0))
    assert [chunk[1].tolist() for chunk in found] == [[1, 7], [0]]


def test_without_checks_a_line_cut_short_is_an_entry_without_column_or_value(
    tmp_path,
) -> None:
    # The second entry holds no value and the third its row alone. The column
    # of the fourth is no whole number, and the one of the fifth is larger
    # than any integer of 64 bits.
    path = _write(
        tmp_path,
        _BANNER.format(field="integer") + "3 3 5\n1 2 5\n2 3\n3\n2 1.5 4\n1 1e300 6\n",
    )
    header = matrix_market_header(path)
    for offset, columns in ((-1, [1, 2, -1, -1, -1]), (0, [2, 3, -1, -1, -1])):
        ((rows, found, values),) = matrix_market_entries(
            header, 10, checks=False, value_dtype=np.float64, index_offset=offset
        )
        assert rows.tolist() == [row + offset for row in (1, 2, 3, 2, 1)]
        assert found.dtype == np.int64
        assert found.tolist() == columns
        assert np.isnan(values).tolist() == [False, True, True, False, False]
        assert values[[0, 3, 4]].tolist() == [5.0, 4.0, 6.0]
    # Integers hold no value that an entry lacks.
    short = _write(
        tmp_path, _BANNER.format(field="integer") + "3 3 3\n1 2 5\n2 3\n3\n", "s.mtx"
    )
    header = matrix_market_header(short)
    with pytest.raises(ValueError, match="Could not parse Matrix Market coordinates"):
        list(matrix_market_entries(header, 10, checks=False))
    # With the checks, a line without its column is no entry.
    with pytest.raises(ValueError, match="Could not parse Matrix Market coordinates"):
        list(matrix_market_entries(header, 10, value_dtype=np.float64))


def test_files_that_are_no_text_or_cut_short_are_refused_by_name(tmp_path) -> None:
    binary = tmp_path / "binary.mtx"
    binary.write_bytes(b"\xff\xfe\x00 binary")
    with pytest.raises(ValueError, match="binary.mtx is not a text file that Scarf"):
        matrix_market_header(binary)
    data = gzip.compress(
        (
            _BANNER.format(field="integer")
            + "50000 2 50000\n"
            + "".join(f"{row} 1 1\n" for row in range(1, 50_001))
        ).encode(),
        mtime=0,
    )
    head = tmp_path / "head.mtx.gz"
    head.write_bytes(data[:20])
    with pytest.raises(ValueError, match="head.mtx.gz is cut short or corrupt"):
        matrix_market_header(head)
    cut = tmp_path / "cut.mtx.gz"
    cut.write_bytes(data[: len(data) // 2])
    header = matrix_market_header(cut)
    with pytest.raises(ValueError, match="cut.mtx.gz is cut short or corrupt"):
        list(matrix_market_entries(header, 1000))


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("not a Matrix Market banner\n1 1 0\n", "coordinate matrix format"),
        (
            "%%MatrixMarket matrix array integer general\n1 1 0\n",
            "coordinate matrix format",
        ),
        (
            "%%MatrixMarket matrix coordinate complex general\n1 1 0\n",
            "integer or real coordinate values",
        ),
        (
            "%%MatrixMarket matrix coordinate pattern general\n1 1 0\n",
            "integer or real coordinate values, but .* holds 'pattern' values",
        ),
        (
            "%%MatrixMarket matrix coordinate integer symmetric\n1 1 0\n",
            "general symmetry, but .* is 'symmetric'",
        ),
        (
            "%%MatrixMarket matrix coordinate integer general\n",
            "dimensions line must contain three integers, but .* ends before it",
        ),
        (
            "%%MatrixMarket matrix coordinate integer general\none 1 0\n",
            "dimensions line must contain three integers, but .* has 'one 1 0'",
        ),
        (
            "%%MatrixMarket matrix coordinate integer general\n1 1\n",
            "dimensions line must contain three integers",
        ),
        (
            "%%MatrixMarket matrix coordinate integer general\n-1 1 0\n",
            "dimensions cannot be negative",
        ),
        (
            "%%MatrixMarket matrix coordinate integer general\n-1e0 1 0\n",
            "dimensions cannot be negative",
        ),
        (
            "%%MatrixMarket matrix coordinate integer general\n4.5 3 7\n",
            "dimensions line must contain three integers, but .* has '4.5 3 7'",
        ),
        (
            "%%MatrixMarket matrix coordinate integer general\n4 3 1e-1\n",
            "dimensions line must contain three integers, but .* has '4 3 1e-1'",
        ),
        (
            "%%MatrixMarket matrix coordinate integer general\nnan 3 7\n",
            "dimensions line must contain three integers, but .* has 'nan 3 7'",
        ),
        (
            "%%MatrixMarket matrix coordinate integer general\n4 inf 7\n",
            "dimensions line must contain three integers, but .* has '4 inf 7'",
        ),
    ],
)
def test_malformed_headers_are_refused(tmp_path, text, message) -> None:
    with pytest.raises(ValueError, match=message):
        matrix_market_header(_write(tmp_path, text))


# Text of 10,000 characters from a header, and how a message quotes it: its
# first 37 and last 38 characters around "...", 80 characters with the quotes.
_LONG = "a" * 5_000 + "z" * 5_000
_QUOTED = "'" + "a" * 37 + "..." + "z" * 38 + "'"


@pytest.mark.parametrize(
    ("text", "shown"),
    [
        (_LONG + "\n2 2 0\n", f"begins {_QUOTED}"),
        (_BANNER.format(field=_LONG) + "2 2 0\n", f"holds {_QUOTED} values"),
        (
            "%%MatrixMarket matrix coordinate integer " + _LONG + "\n2 2 0\n",
            f"is {_QUOTED}",
        ),
        (
            _BANNER.format(field="integer") + "1 1 " + _LONG + "\n",
            "has '1 1 " + "a" * 33 + "..." + "z" * 38 + "'",
        ),
        # Python reads whole numbers of up to 4,300 digits from text.
        (
            _BANNER.format(field="integer") + "-1 1 " + "0" * 4_000 + "\n",
            "declares '-1 1 " + "0" * 32 + "..." + "0" * 38 + "'",
        ),
    ],
    ids=["banner", "field", "symmetry", "dimensions", "negative dimensions"],
)
def test_a_header_quotes_its_long_text_cut_to_80_characters(
    tmp_path, text, shown
) -> None:
    path = _write(tmp_path, text)
    with pytest.raises(ValueError) as refused:
        matrix_market_header(path, fields=("integer", "real", "pattern"))
    message = str(refused.value)
    assert shown in message
    # The message's own words take at most 91 characters beside the file.
    assert len(message) <= 91 + len(_QUOTED) + len(str(path))


@pytest.mark.parametrize(
    "entry",
    ["1 1", "axis 1 1", "1 1 1.5", "1 1 one"],
    ids=["short", "text row", "fraction", "text value"],
)
def test_entries_that_do_not_parse_are_refused(tmp_path, entry) -> None:
    path = _write(tmp_path, _BANNER.format(field="integer") + f"2 2 1\n{entry}\n")
    with pytest.raises(ValueError, match="Could not parse Matrix Market coordinates"):
        list(matrix_market_entries(matrix_market_header(path), 10))


@pytest.mark.parametrize("chunk_rows", [1, 2, 1000])
@pytest.mark.parametrize(
    ("field", "body", "wider"),
    [
        # A pattern matrix whose entries carry a value.
        ("pattern", "1 2 1\n2 3 1\n4 1 1\n", 1),
        # An integer matrix whose entries carry a fourth field: the first,
        # one within the entries, and the last.
        ("integer", "1 2 1 1\n2 3 2 1\n3 1 3 1\n", 1),
        ("integer", "1 2 1\n2 3 2 9\n3 1 3\n", 2),
        ("integer", "1 2 1\n2 3 2\n3 1 3 1\n", 3),
    ],
)
def test_entries_of_more_fields_than_their_field_are_refused_wherever_chunks_start(
    tmp_path, field, body, wider, chunk_rows
) -> None:
    # pandas reads the first field of a wider first entry as an index, so
    # every coordinate shifts, and drops the last field of one that starts a
    # chunk; neither is an error of its own.
    path = _write(tmp_path, _BANNER.format(field=field) + "4 4 3\n" + body)
    header = matrix_market_header(path, fields=("integer", "real", "pattern"))
    n_fields = 2 if field == "pattern" else 3
    message = (
        f"Each entry of a Matrix Market {field} matrix holds {n_fields} fields, .*"
        f"but (entry {wider} of .*m.mtx holds more"
        f"|line {wider + 2} of .*m.mtx holds {n_fields + 1})$"
    )
    with pytest.raises(ValueError, match=message):
        list(matrix_market_entries(header, chunk_rows))


def test_entries_of_two_fields_more_are_refused_naming_their_line(tmp_path) -> None:
    path = _write(
        tmp_path, _BANNER.format(field="integer") + "4 4 3\n1 2 1\n2 3 2\n3 1 3 1 1\n"
    )
    header = matrix_market_header(path)
    with pytest.raises(ValueError, match="but line 5 of .*m.mtx holds 5$"):
        list(matrix_market_entries(header, 1000))
    # pandas 3.1 refuses a line of too many fields that starts a chunk as any
    # other; earlier releases cut it to the chunk's width, whose fourth field
    # the reader refuses.
    with pytest.raises(
        ValueError,
        match="but (line 5 of .*m.mtx holds 5|entry 3 of .*m.mtx holds more)$",
    ):
        list(matrix_market_entries(header, 1))
