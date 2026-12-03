"""One column of an H5AD table read at a time, and the layout of tables and matrices.

``read_table_column`` reads a column in each layout: a dataset, the group that
AnnData writes for a categorical or a nullable column, a field of the compound
dataset that AnnData 0.6 wrote, and integer codes whose categories AnnData 0.6
and 0.7 kept apart from them. With ``present_column`` it gives the array that
an import stores. The expected values are written down in each test, or come
from pandas and anndata reading the same data.
"""

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from tests.test_h5ad_import_columns import GROUP_COLUMNS, N_CELLS, N_FEATURES, make_counts

from scarf._readers._h5ad_columns import (
    SPARSE_KEYS,
    categories_problem,
    column_encoding,
    column_order,
    column_place,
    index_key,
    is_column,
    is_table_column,
    present_column,
    read_column,
    read_table_column,
    sparse_encoding,
    sparse_shape,
    table_column_names,
    table_members,
    values_problem,
)

NAN = float("nan")
# The groups in which AnnData 0.7 and older writers keep categories.
CATEGORY_GROUPS = ("__categories", "categories")


def shown(h5, table, key, category_groups=(), start=0, stop=None):
    """Returns a column as an import stores it, and its missing rows as a list."""
    values, missing = read_table_column(
        h5, h5[table], key, category_groups, start, stop
    )
    assert missing.dtype == np.bool_ and missing.shape == values.shape
    return present_column(values, missing), missing.tolist()


def test_group_columns_read_as_an_import_stores_them(write_h5ad):
    obs = pd.DataFrame(index=[f"cell{i}" for i in range(N_CELLS)])
    for name, (written, _, _) in GROUP_COLUMNS.items():
        obs[name] = written
    path = write_h5ad(make_counts(), obs=obs)

    with h5py.File(path, "r") as h5:
        for name, (written, dtype, stored) in GROUP_COLUMNS.items():
            assert isinstance(h5["obs"][name], h5py.Group), name
            column, missing = shown(h5, "obs", name)
            assert column.dtype == np.dtype(dtype), name
            np.testing.assert_array_equal(column, np.array(stored, dtype=dtype))
            assert missing == pd.isna(written).tolist(), name


def test_nullable_text_reads_as_text_whichever_way_anndata_writes_it(write_h5ad):
    note = ["fresh", None, "frozen", "γδ T cell", None, "fresh"] * 2
    obs = pd.DataFrame(index=[f"cell{i}" for i in range(N_CELLS)])
    obs["note"] = pd.array(note, dtype="string")
    for as_categorical in (False, True):
        with ad.settings.override(allow_write_nullable_strings=True):
            path = write_h5ad(
                make_counts(),
                obs=obs,
                name=f"note_{as_categorical}.h5ad",
                convert_strings_to_categoricals=as_categorical,
            )

        with h5py.File(path, "r") as h5:
            column, missing = shown(h5, "obs", "note")

        assert column.dtype == np.dtype("<U9")
        assert column.tolist() == ["nan" if text is None else text for text in note]
        assert missing == [text is None for text in note]


def test_dataset_columns_give_the_values_that_h5py_reads(tmp_path):
    with h5py.File(tmp_path / "datasets.h5ad", "w") as h5:
        obs = h5.create_group("obs")
        obs.create_dataset("score", data=np.array([0.5, NAN, -2.0], dtype="float32"))
        obs.create_dataset("n_genes", data=np.array([7, 0, 65_000], dtype="uint16"))
        obs.create_dataset("flag", data=np.array([True, False, True]))
        obs.create_dataset("plate", data=np.array([b"p1", b"p22", b""]))
        obs.create_dataset(
            "donor", data=["δ1", "d2", "d3"], dtype=h5py.string_dtype("utf-8")
        )

        for key, dtype, expected in [
            ("score", "float32", [0.5, NAN, -2.0]),
            ("n_genes", "uint16", [7, 0, 65_000]),
            ("flag", "bool", [True, False, True]),
            ("plate", "S3", [b"p1", b"p22", b""]),
            ("donor", "O", ["δ1".encode(), b"d2", b"d3"]),
        ]:
            column, missing = shown(h5, "obs", key, CATEGORY_GROUPS)
            assert column.dtype == np.dtype(dtype), key
            np.testing.assert_array_equal(column, np.array(expected, dtype=dtype))
            # A NaN that a dataset stores is a value, not a missing row.
            assert missing == [False, False, False], key


@pytest.fixture
def layouts(tmp_path):
    """An open file with six rows of obs in each layout, and a compound var of three."""
    path = tmp_path / "layouts.h5ad"
    with h5py.File(path, "w") as h5:
        obs = h5.create_group("obs")
        obs.create_dataset("n", data=np.arange(10, 16, dtype="int32"))
        stage = obs.create_group("stage")
        stage.create_dataset("codes", data=np.array([1, -1, 0, 0, 2, 1], dtype="int8"))
        stage.create_dataset("categories", data=np.array([b"late", b"early"]))
        depth = obs.create_group("depth")
        depth.create_dataset("values", data=np.array([3, 1, 4, 1, 5, 9], dtype="int64"))
        depth.create_dataset("mask", data=np.array([0, 0, 1, 0, 0, 1], dtype=bool))
        # AnnData 0.7 wrote the codes as a column and the categories beside it.
        obs.create_dataset("batch", data=np.array([1, 0, -1, 1, 2, 0], dtype="int8"))
        obs.create_group("__categories").create_dataset(
            "batch", data=["b0", "β1"], dtype=h5py.string_dtype("utf-8")
        )
        # AnnData 0.6 wrote a table as one compound dataset, with the
        # categories of its codes in uns.
        rows = np.zeros(3, dtype=[("index", "S2"), ("length", "<i8"), ("kind", "u1")])
        rows["index"] = [b"g1", b"g2", b"g3"]
        rows["length"] = [100, 250, 75]
        rows["kind"] = [1, 3, 0]
        h5.create_dataset("var", data=rows)
        h5.create_dataset("uns/kind_categories", data=np.array([0.5, 2.5, 4.5]))
    with h5py.File(path, "r") as h5:
        yield h5


def test_a_row_range_gives_those_rows_in_each_layout(layouts):
    h5 = layouts
    for table, key, start, stop, dtype, values, missing in [
        ("obs", "n", 2, 5, "int32", [12, 13, 14], [False] * 3),
        ("obs", "n", 4, None, "int32", [14, 15], [False] * 2),
        ("obs", "n", 0, 99, "int32", [10, 11, 12, 13, 14, 15], [False] * 6),
        ("obs", "stage", 1, 4, "<U5", ["nan", "late", "late"], [True, False, False]),
        ("obs", "stage", 3, 6, "<U5", ["late", "nan", "early"], [False, True, False]),
        ("obs", "stage", 6, None, "<U5", [], []),
        ("obs", "depth", 1, 4, "float64", [1.0, NAN, 1.0], [False, True, False]),
        # Rows without a missing value keep the dtype that the column stores.
        ("obs", "depth", 3, 5, "int64", [1, 5], [False, False]),
        (
            "obs",
            "batch",
            1,
            5,
            "<U3",
            ["b0", "nan", "β1", "nan"],
            [False, True, False, True],
        ),
        ("var", "length", 1, 3, "int64", [250, 75], [False, False]),
        ("var", "kind", 0, 2, "float64", [2.5, NAN], [False, True]),
        ("var", "index", 2, 3, "S2", [b"g3"], [False]),
    ]:
        column, rows = shown(h5, table, key, CATEGORY_GROUPS, start, stop)
        case = str((key, start, stop))
        assert column.dtype == np.dtype(dtype), case
        np.testing.assert_array_equal(column, np.array(values, dtype=dtype), case)
        assert rows == missing, case


def test_integer_codes_take_the_categories_that_older_files_keep_apart(layouts):
    h5 = layouts

    batch, batch_missing = shown(h5, "obs", "batch", CATEGORY_GROUPS)
    kind, kind_missing = shown(h5, "var", "kind")

    # A code below zero, or past the last category, is a missing row.
    assert batch.dtype == np.dtype("<U3")
    assert batch.tolist() == ["β1", "b0", "nan", "β1", "nan", "b0"]
    assert batch_missing == [False, False, True, False, True, False]
    assert kind.dtype == np.float64
    np.testing.assert_array_equal(kind, [2.5, NAN, 0.5])
    assert kind_missing == [False, True, False]
    # The codes stay codes when no group named holds their categories.
    codes, none_missing = shown(h5, "obs", "batch", ("categories",))
    assert codes.dtype == np.int8
    assert codes.tolist() == [1, 0, -1, 1, 2, 0]
    assert none_missing == [False] * 6
    # A column of integers without categories is not a column of codes.
    assert shown(h5, "var", "length")[0].tolist() == [100, 250, 75]


def test_categories_beside_the_columns_win_over_those_in_uns(tmp_path):
    with h5py.File(tmp_path / "both.h5ad", "w") as h5:
        obs = h5.create_group("obs")
        obs.create_dataset("phase", data=np.array([0, 1, 1], dtype="int8"))
        obs.create_dataset("ratio", data=np.array([0.0, 1.0, 1.0]))
        obs.create_group("categories").create_dataset(
            "phase", data=np.array([b"G1", b"S"])
        )
        h5.create_dataset("uns/phase_categories", data=np.array([b"x", b"y"]))
        h5.create_dataset("uns/ratio_categories", data=np.array([b"x", b"y"]))

        assert shown(h5, "obs", "phase", CATEGORY_GROUPS)[0].tolist() == [
            "G1",
            "S",
            "S",
        ]
        # The categories in uns are found without naming a group.
        assert shown(h5, "obs", "phase")[0].tolist() == ["x", "y", "y"]
        # Only integers are codes: numbers of another type keep their values.
        assert shown(h5, "obs", "ratio")[0].tolist() == [0.0, 1.0, 1.0]


def test_a_missing_field_and_a_group_of_another_layout_are_refused(layouts):
    h5 = layouts
    with pytest.raises(KeyError, match="Column 'absent' was not found in '/var'"):
        read_table_column(h5, h5["var"], "absent", ())
    with pytest.raises(KeyError):
        read_table_column(h5, h5["obs"], "absent", ())
    # The group that holds the categories of other columns is no column.
    with pytest.raises(ValueError, match=r"`/obs/__categories` is a group with keys"):
        read_table_column(h5, h5["obs"], "__categories", ())
    assert not is_column(h5["obs/__categories"])


# How the refusal of values that are not one value each goes on after the
# name of the column.
ONE_PER_ROW = "needs one text value, number or boolean per row; found"
ONE_PER_CATEGORY = "needs one text value, number or boolean per category; found"


def store_values(holder, name, layout):
    """Stores three values of a layout that holds no one value for each."""
    if layout == "arrays":
        stored = holder.create_dataset(name, (3,), dtype=h5py.vlen_dtype(np.int64))
        for position, values in enumerate([[1, 2], [3], [1, 2, 3]]):
            stored[position] = values
    elif layout == "rows":
        holder.create_dataset(name, data=np.array([[1, 2], [3, 4], [5, 6]]))
    elif layout == "element arrays":
        # A dtype of two integers, which h5py reads as a second dimension.
        stored = holder.create_dataset(name, (3,), dtype=np.dtype(("<i8", (2,))))
        stored[...] = np.array([[1, 2], [3, 4], [5, 6]])
    elif layout == "records":
        records = np.array(
            [(1, 0.5), (2, 1.5), (3, 2.5)], dtype=[("a", "<i8"), ("b", "<f8")]
        )
        holder.create_dataset(name, data=records)
    elif layout == "scalar":
        holder.create_dataset(name, data=5)
    elif layout == "empty":
        holder.create_dataset(name, data=h5py.Empty("i8"))
    elif layout == "opaque":
        holder.create_dataset(name, data=np.array([b"a\xff", b"cd", b"ef"], dtype="V2"))
    elif layout == "references":
        stored = holder.create_dataset(name, (3,), dtype=h5py.ref_dtype)
        for position in range(3):
            stored[position] = holder.file.ref
    else:
        holder.create_group(name).create_dataset("values", data=np.arange(3))


FOUND = {
    "arrays": "a variable-length array of int64",
    "element arrays": "an array of shape (2,) of int64",
    "records": "a record of the fields 'a', 'b'",
    "opaque": "2 opaque bytes",
    "references": "an HDF5 reference",
}


@pytest.mark.parametrize("layout", list(FOUND))
def test_a_column_that_holds_no_one_value_per_row_is_refused(tmp_path, layout):
    with h5py.File(tmp_path / "values.h5ad", "w") as h5:
        obs = h5.create_group("obs")
        store_values(obs, "x", layout)

        assert (
            values_problem(obs["x"].dtype) == f"{ONE_PER_ROW} {FOUND[layout]} per row"
        )
        with pytest.raises(ValueError) as refused:
            read_table_column(h5, obs, "x", CATEGORY_GROUPS)
    assert type(refused.value) is ValueError
    assert str(refused.value) == (
        f"Column '/obs/x' {ONE_PER_ROW} {FOUND[layout]} per row"
    )


def test_a_field_of_several_values_per_row_is_refused(tmp_path):
    with h5py.File(tmp_path / "fields.h5ad", "w") as h5:
        rows = np.zeros(2, dtype=[("index", "S2"), ("pair", "<i4", (2,))])
        var = h5.create_dataset("var", data=rows)

        with pytest.raises(ValueError) as refused:
            read_table_column(h5, var, "pair", ())
        assert str(refused.value) == (
            f"Column '/var/pair' {ONE_PER_ROW} an array of shape (2,) of int32 per row"
        )
        assert read_table_column(h5, var, "index", ())[0].tolist() == [b"", b""]
    assert values_problem(np.dtype("float32")) is None
    assert values_problem(np.dtype("S4")) is None
    assert values_problem(h5py.string_dtype()) is None


FOUND_CATEGORIES = {
    **{layout: f"{found} per category" for layout, found in FOUND.items()},
    "rows": "categories of shape (3, 2)",
    "scalar": "categories of shape ()",
    "empty": "an empty dataset with no shape",
    "group": "a group",
}


@pytest.mark.parametrize("layout", list(FOUND_CATEGORIES))
@pytest.mark.parametrize("version", ["0.7", "0.6"])
def test_codes_whose_categories_are_not_one_value_each_are_refused(
    tmp_path, layout, version
):
    with h5py.File(tmp_path / "categories.h5ad", "w") as h5:
        obs = h5.create_group("obs")
        obs.create_dataset("x", data=np.array([0, 1, 2, 0, 1, -1], dtype="int8"))
        if version == "0.7":
            store_values(obs.create_group("__categories"), "x", layout)
            where = "/obs/__categories/x"
        else:
            store_values(h5.create_group("uns"), "x_categories", layout)
            where = "/uns/x_categories"
        found = f"{ONE_PER_CATEGORY} {FOUND_CATEGORIES[layout]} in {where!r}"

        assert categories_problem(h5[where]) == found
        with pytest.raises(ValueError) as refused:
            read_table_column(h5, obs, "x", CATEGORY_GROUPS)
    assert type(refused.value) is ValueError
    assert str(refused.value) == f"Column '/obs/x' {found}"


def test_categories_of_one_value_each_have_no_problem(layouts):
    assert categories_problem(layouts["obs/__categories/batch"]) is None
    assert categories_problem(layouts["uns/kind_categories"]) is None
    assert categories_problem(layouts["obs/stage/categories"]) is None


def test_columns_and_members_of_a_table_that_anndata_writes(write_h5ad):
    obs = pd.DataFrame(
        {
            "score": np.arange(N_CELLS) / 2,
            "cell_type": pd.Categorical(["B", "T", None] * 4),
            "n_umi": pd.array([5, None, 7] * 4, dtype="Int64"),
        },
        index=[f"cell{i}" for i in range(N_CELLS)],
    )
    path = write_h5ad(make_counts(), obs=obs)
    written = ad.read_h5ad(path)

    with h5py.File(path, "r") as h5:
        table = h5["obs"]
        # The listed columns in their order, then the index.
        assert table_column_names(table) == [*written.obs.columns, "_index"]
        assert column_order(table) == tuple(written.obs.columns)
        assert column_order(h5["X"]) is None
        members = table_members(table)
        assert members.unresolved == ()
        assert [name for name, _ in members.members] == table_column_names(table)
        assert [column_encoding(node) for _, node in members.members] == [
            "array",
            "categorical",
            "nullable-integer",
            "string-array",
        ]
        assert all(is_column(node) for _, node in members.members)
        assert all(is_table_column(node) for _, node in members.members)
        assert column_encoding(table) == "dataframe"
        # A sparse matrix group is no column, and names its layout and shape.
        matrix = h5["X"]
        assert not is_column(matrix) and not is_table_column(matrix)
        assert SPARSE_KEYS == set(matrix.keys())
        assert sparse_encoding(matrix) == "csr"
        assert sparse_shape(matrix) == written.shape == (N_CELLS, N_FEATURES)


def test_a_node_without_an_encoding_and_one_that_is_no_table(tmp_path):
    with h5py.File(tmp_path / "types.h5", "w") as h5:
        plain = h5.create_dataset("plain", data=np.arange(3))
        fixed = h5.create_dataset("fixed", data=np.arange(3))
        fixed.attrs["encoding-type"] = np.bytes_(b"array")
        two_dimensions = h5.create_dataset("embedding", data=np.zeros((3, 2)))
        # A committed datatype is neither a dataframe group nor a dataset.
        h5["var"] = np.dtype("f8")

        assert column_encoding(plain) == "unknown"
        assert column_encoding(fixed) == "array"
        assert type(column_encoding(fixed)) is str
        assert isinstance(h5["var"], h5py.Datatype)
        assert table_column_names(h5["var"]) == []
        assert not is_column(h5["var"]) and not is_table_column(h5["var"])
        # More than one dimension decodes but is no column of a table.
        assert is_column(two_dimensions) and not is_table_column(two_dimensions)


def test_column_place_names_a_column_or_an_index_of_a_table():
    assert column_place("pbmc.h5ad", "obs", "_index", index=True) == (
        "the obs index '_index' of 'pbmc.h5ad'"
    )
    assert column_place("pbmc.h5ad", "raw/var", "gene ids", index=False) == (
        "the raw/var column 'gene ids' of 'pbmc.h5ad'"
    )
    # A long path is cut to 80 characters and keeps the name of its file.
    place = column_place(
        "/data/" + "run_" * 30 + "/pbmc.h5ad", "var", "id", index=False
    )
    assert place.startswith("the var column 'id' of '/data/run_run_")
    assert place.endswith("run_/pbmc.h5ad'")
    assert len(place) == len("the var column 'id' of ") + 80


@pytest.mark.parametrize(
    ("attributes", "expected"),
    [
        ({"shape": np.array([4, 3])}, (4, 3)),
        ({"shape": (4, 3)}, (4, 3)),
        ({"h5sparse_shape": [2, 5]}, (2, 5)),
        # AnnData's attribute decides where a group carries both.
        ({"shape": [4, 3], "h5sparse_shape": [2, 5]}, (4, 3)),
        ({"shape": np.array([[7], [9]], dtype="uint64")}, (7, 9)),
        ({"shape": [1, 2, 3]}, None),
        ({"shape": [4], "h5sparse_shape": [2, 5]}, None),
        ({}, None),
    ],
)
def test_sparse_shape_reads_the_two_extents_of_a_matrix_group(
    tmp_path, attributes, expected
):
    with h5py.File(tmp_path / "matrix.h5ad", "w") as h5:
        group = h5.create_group("X")
        for name, value in attributes.items():
            group.attrs[name] = value

        found = sparse_shape(group)

    assert found == expected
    if expected is not None:
        assert [type(extent) for extent in found] == [int, int]


def add_member(table, name):
    """Returns an edit that adds a member named ``name`` to ``table``."""

    def edit(h5):
        h5[table].create_dataset(name, data=np.arange(4))

    return edit


def set_attribute(table, name, value, *, text=False):
    """Returns an edit that sets an attribute, as text of variable length with ``text``."""

    def edit(h5):
        if text:
            h5[table].attrs.create(name, value, dtype=h5py.string_dtype())
        else:
            h5[table].attrs[name] = value

    return edit


def add_nested_member(h5):
    # Older AnnData nested a column named "a/b" into groups, which here also
    # hold a member whose name is not UTF-8 text.
    group = h5["obs"].create_group("a")
    group.create_dataset("b", data=np.arange(4))
    group.create_dataset(b"x\xe9", data=np.arange(4))
    h5["obs"].attrs.create("column-order", ["a/b"], dtype=h5py.string_dtype())


@pytest.mark.parametrize(
    ("table", "edit", "refusal"),
    [
        pytest.param(
            "obs",
            set_attribute("obs", "column-order", np.array([b"k\xe9"])),
            "the column-order attribute of the obs table of 'refused.h5ad' holds "
            "b'k\\xe9'",
            id="fixed-width-column-order",
        ),
        pytest.param(
            # h5py reads text of variable length that is not UTF-8 as lone
            # surrogates, one for each byte.
            "var",
            set_attribute(
                "var", "column-order", np.array([b"k\xe9"], dtype=object), text=True
            ),
            "the column-order attribute of the var table of 'refused.h5ad' holds "
            "b'k\\xe9'",
            id="column-order-of-variable-length",
        ),
        pytest.param(
            "var",
            set_attribute("var", "_index", np.bytes_(b"_ind\xe9")),
            "the _index attribute of the var table of 'refused.h5ad' holds "
            "b'_ind\\xe9'",
            id="index-attribute",
        ),
        pytest.param(
            "obs",
            add_member("obs", b"n\xe9"),
            "the obs table of 'refused.h5ad' holds a member named b'n\\xe9'",
            id="member-name",
        ),
        pytest.param(
            "obs",
            add_nested_member,
            "the obs table of 'refused.h5ad' holds a member named b'a/x\\xe9'",
            id="nested-member-name",
        ),
    ],
)
def test_names_of_a_table_that_are_not_utf8_are_refused(
    tmp_path, monkeypatch, table, edit, refusal
):
    # A relative path, which the refusals name as given.
    monkeypatch.chdir(tmp_path)
    with h5py.File("refused.h5ad", "w") as h5:
        for name in ("obs", "var"):
            group = h5.create_group(name)
            group.attrs["_index"] = "_index"
            group.create_dataset("_index", data=np.array([b"r1", b"r2", b"r3", b"r4"]))
        edit(h5)

        for read in (table_members, table_column_names):
            with pytest.raises(ValueError) as refused:
                read(h5[table])
            assert type(refused.value) is ValueError
            assert str(refused.value) == (
                f"H5AD column names must be UTF-8 text; {refusal}"
            )
        # The other table of the file reads.
        other = "var" if table == "obs" else "obs"
        assert table_column_names(h5[other]) == ["_index"]


def write_file_with_a_named_index(path, attribute, *, text, dataset_name):
    """Writes three cells whose obs index is ``dataset_name``, named by ``attribute``."""
    with h5py.File(path, "w") as h5:
        counts = sp.csr_matrix(np.arange(1, 13, dtype=np.float32).reshape(3, 4))
        matrix = h5.create_group("X")
        matrix.attrs["encoding-type"] = "csr_matrix"
        matrix.attrs["shape"] = counts.shape
        for key in ("data", "indices", "indptr"):
            matrix.create_dataset(key, data=getattr(counts, key))
        obs = h5.create_group("obs")
        obs.create_dataset(dataset_name, data=np.array([b"c1", b"c2", b"c3"]))
        if text:
            obs.attrs.create("_index", attribute, dtype=h5py.string_dtype())
        else:
            obs.attrs["_index"] = np.bytes_(attribute)
        var = h5.create_group("var")
        var.attrs["_index"] = "_index"
        var.create_dataset("_index", data=np.array([b"g1", b"g2", b"g3", b"g4"]))


@pytest.mark.parametrize("text", [False, True], ids=["fixed-width", "variable-length"])
def test_reader_ignores_an_index_name_that_is_not_utf8(
    tmp_path, open_h5ad, scarf_warnings, text
):
    """`index_key` refuses such a name, and the reader then finds the ids without it."""
    path = tmp_path / "unreadable_name.h5ad"
    write_file_with_a_named_index(
        path, b"barc\xf6de", text=text, dataset_name="barcode"
    )
    with (
        h5py.File(path, "r") as h5,
        pytest.raises(ValueError, match="must be UTF-8 text"),
    ):
        index_key(h5["obs"])

    with open_h5ad(path) as reader:
        assert reader.cell_ids().tolist() == ["cell_0", "cell_1", "cell_2"]

    assert any("`_index` attribute of `obs` is not UTF-8" in m for m in scarf_warnings)


def test_reader_reads_an_index_dataset_without_reading_the_name(tmp_path, open_h5ad):
    """A file with an `_index` dataset gives the ids that 0.32.5 reads from it."""
    path = tmp_path / "index.h5ad"
    write_file_with_a_named_index(
        path, b"barc\xf6de", text=False, dataset_name="_index"
    )

    with open_h5ad(path) as reader:
        assert reader.cellIdsKey == "_index"
        assert reader.cell_ids().tolist() == [b"c1", b"c2", b"c3"]
        assert reader.feat_ids().tolist() == [b"g1", b"g2", b"g3", b"g4"]


def test_group_columns_of_another_layout_are_refused_as_the_decoder_refuses_them(
    tmp_path,
):
    with h5py.File(tmp_path / "groups.h5ad", "w") as h5:
        obs = h5.create_group("obs")
        awkward = obs.create_group("awkward")
        awkward.attrs["encoding-type"] = "awkward-array"
        awkward.create_dataset("node0-offsets", data=np.arange(3))
        short = obs.create_group("short_mask")
        short.create_dataset("values", data=np.arange(4))
        short.create_dataset("mask", data=np.zeros(3, dtype=bool))

        for key, reason in [
            ("awkward", "is a group with keys ['node0-offsets']"),
            ("short_mask", "expected one boolean for each of the 4 values"),
        ]:
            with pytest.raises(ValueError) as by_decoder:
                read_column(obs[key])
            with pytest.raises(ValueError) as by_table:
                # A range of rows does not hide what the whole column lacks.
                read_table_column(h5, obs, key, CATEGORY_GROUPS, 0, 2)
            assert reason in str(by_decoder.value), key
            assert str(by_table.value) == str(by_decoder.value)
