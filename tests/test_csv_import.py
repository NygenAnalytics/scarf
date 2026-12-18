"""CSV files with cell names, and with cell columns of every type."""

import numpy as np
import pytest

import scarf


@pytest.fixture
def import_csv(tmp_path, load_datastore):
    """Returns a function that imports lines of text and opens the store."""

    def _import(*lines, workspace=None, dtype=None, **reader_kwargs):
        path = tmp_path / "counts.csv"
        path.write_text("\n".join(lines) + "\n")
        reader = scarf.CSVReader(str(path), **reader_kwargs)
        store = tmp_path / "csv.zarr"
        scarf.CSVtoZarr(
            reader, str(store), "RNA", workspace=workspace, dtype=dtype
        ).dump()
        return load_datastore(store, default_assay="RNA", workspace=workspace)

    return _import


@pytest.mark.parametrize("batch_size", [1, 2, 100])
@pytest.mark.parametrize("has_header", [True, False])
@pytest.mark.parametrize("id_column", [0, 2])
def test_cells_take_the_names_of_the_id_column(
    import_csv, batch_size, has_header, id_column
):
    # Names that look like numbers or like missing values stay as they are written
    names = ["007", "NA", "x9", "1e3", "long name"]
    rows = [[str(i), str(i * 2)] for i in range(5)]
    for row, name in zip(rows, names):
        row.insert(id_column, name)
    header = ["g1", "g2"]
    header.insert(id_column, "cell")
    lines = [",".join(row) for row in ([header] if has_header else []) + rows]

    ds = import_csv(
        *lines, id_column=id_column, has_header=has_header, batch_size=batch_size
    )

    assert ds.cells.fetch_all("ids").tolist() == names
    assert ds.cells.fetch_all("names").tolist() == names
    np.testing.assert_array_equal(
        ds.RNA.rawData.compute(), [[i, i * 2] for i in range(5)]
    )
    if has_header:
        assert ds.RNA.feats.fetch_all("ids").tolist() == ["g1", "g2"]


@pytest.mark.parametrize("batch_size", [1, 2, 100])
def test_cell_columns_of_every_type_are_imported(import_csv, batch_size):
    ds = import_csv(
        "whole,g1,flag,label,g2,part,code,gaps",
        "4,1,True,b,5,0.5,01,",
        "5,2,False,,6,1.5,02,2",
        "6,3,True,a longer label,7,,x3,3",
        batch_size=batch_size,
        # In another order than in the file
        cell_data_cols=["part", "label", "code", "flag", "gaps", "whole"],
    )

    found = {x: ds.cells.fetch_all(x) for x in ds.cells.columns}
    assert found["whole"].tolist() == [4, 5, 6] and found["whole"].dtype.kind == "i"
    assert found["flag"].tolist() == [True, False, True]
    assert found["flag"].dtype == bool
    assert found["label"].tolist() == ["b", "nan", "a longer label"]
    assert found["code"].tolist() == ["01", "02", "x3"]
    np.testing.assert_array_equal(found["part"], [0.5, 1.5, np.nan])
    np.testing.assert_array_equal(found["gaps"], [np.nan, 2, 3])
    np.testing.assert_array_equal(ds.RNA.rawData.compute(), [[1, 5], [2, 6], [3, 7]])
    assert ds.RNA.rawData.dtype.kind == "i"


def test_the_reader_yields_cell_columns_in_the_order_asked_for(tmp_path):
    path = tmp_path / "counts.csv"
    path.write_text("a,g1,b\n1,5,9\n2,6,8\n")

    reader = scarf.CSVReader(str(path), cell_data_cols=["b", "a"])

    ((counts, cells),) = reader.consume()
    assert counts.tolist() == [[5], [6]]
    assert cells.tolist() == [[9, 1], [8, 2]]


def test_text_among_the_counts_is_named(import_csv):
    with pytest.raises(ValueError, match=r"not numbers: \['cell'\].*`id_column`"):
        import_csv("cell,g1", "1,1", "2,1", "x,1", batch_size=2)


def test_a_cell_column_that_the_file_lacks_is_named(import_csv):
    with pytest.raises(ValueError, match=r"does not have: \['batch'\]"):
        import_csv("g1,g2", "1,2", cell_data_cols=["batch"])


def test_a_file_that_changes_meanwhile_fails_in_the_name_of_csvtozarr(tmp_path):
    path = tmp_path / "counts.csv"
    path.write_text("g1,g2\n1,2\n3,4\n")
    writer = scarf.CSVtoZarr(
        scarf.CSVReader(str(path)), str(tmp_path / "csv.zarr"), "RNA"
    )
    path.write_text("g1,g2\n1,2\n")

    with pytest.raises(AssertionError, match="bug in CSVtoZarr"):
        writer.dump()


@pytest.mark.parametrize("batch_size", [1, 2, 100])
def test_fractions_after_whole_numbers_are_kept(import_csv, batch_size):
    ds = import_csv("g1,g2", "1,2", "3,4", "0.5,", batch_size=batch_size)

    counts = ds.RNA.rawData.compute()
    np.testing.assert_array_equal(counts, [[1, 2], [3, 4], [0.5, np.nan]])


def test_import_into_a_workspace(import_csv):
    ds = import_csv(
        "g1,g2,batch", "1,2,x", "3,4,y", cell_data_cols=["batch"], workspace="w"
    )

    assert ds.cells.fetch_all("batch").tolist() == ["x", "y"]
    np.testing.assert_array_equal(ds.RNA.rawData.compute(), [[1, 2], [3, 4]])


@pytest.mark.parametrize("lines", [["g1,g2"], ["batch", "1"]])
def test_a_file_without_counts_is_refused(import_csv, lines):
    with pytest.raises(ValueError, match="holds no counts"):
        import_csv(*lines, cell_data_cols=["batch"] if lines[0] == "batch" else None)
