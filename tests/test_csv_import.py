"""CSV files with cell names, and with cell columns of every type."""

import subprocess
import sys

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
    assert list(cells) == ["b", "a"]
    assert cells["b"].tolist() == [9, 8] and cells["a"].tolist() == [1, 2]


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


NAMES = ["007", "NA", "x9", "", "long name", " padded", "True"]


def layouts():
    """Files of the same seven cells, and the arguments that read them."""

    def lines(header, rows, sep=","):
        return [sep.join(x) for x in ([header] if header else []) + rows]

    rows = [[n, str(i), str(i * 2)] for i, n in enumerate(NAMES)]
    numbered = [["1", *row] for row in rows]
    picked = lines(["row", "cell", "g1", "g2"], numbered)
    too_long = lines(["cell", "g1", "g2"], rows)
    too_long.insert(3, "bad,1,2,3")
    return {
        "R table": (lines(["g1", "g2"], rows), {}),
        "R table of tabs": (lines(["g1", "g2"], rows, "\t"), dict(sep="\t")),
        "R table below a line": (
            ["# R", *lines(["g1", "g2"], rows)],
            dict(skip_rows=1),
        ),
        "blank header field": (lines(["", "g1", "g2"], rows), {}),
        "repeated header": (lines(["g1", "g1", "g2"], rows), {}),
        "selected by name": (
            picked,
            dict(pandas_kwargs=dict(usecols=["cell", "g1", "g2"])),
        ),
        "selected by number": (picked, dict(pandas_kwargs=dict(usecols=[1, 2, 3]))),
        "a line that is skipped": (
            too_long,
            dict(pandas_kwargs=dict(on_bad_lines="skip")),
        ),
        "an empty line at the end": ([*lines(["cell", "g1", "g2"], rows), ""], {}),
    }


@pytest.mark.parametrize("engine", ["c", "python"])
@pytest.mark.parametrize("batch_size", [1, 3, 7, 100])
@pytest.mark.parametrize("layout", layouts())
def test_names_stay_beside_their_counts_in_every_layout(
    import_csv, layout, batch_size, engine
):
    if (layout, batch_size, engine) == ("a line that is skipped", 1, "c"):
        pytest.skip("pandas' C engine does not check the first line of a batch")
    lines, arguments = layouts()[layout]
    pandas_kwargs = arguments.pop("pandas_kwargs", {}) | {"engine": engine}
    given = dict(pandas_kwargs)

    ds = import_csv(
        *lines,
        id_column=0,
        batch_size=batch_size,
        pandas_kwargs=pandas_kwargs,
        **arguments,
    )

    assert ds.cells.fetch_all("ids").tolist() == NAMES
    counts = ds.RNA.rawData.compute()
    np.testing.assert_array_equal(counts, [[i, i * 2] for i in range(len(NAMES))])
    assert counts.dtype.kind == "i"
    # The dictionary of the caller stays as it was
    assert pandas_kwargs == given


@pytest.mark.parametrize("batch_size", [2, 3, 100])
@pytest.mark.parametrize("sep", [",", r"\s+"])
def test_labels_that_begin_as_numbers_stay_as_they_are_written(
    import_csv, sep, batch_size
):
    labels = ["001", "1", "002", "001", "P7", "010"]
    between = "\t" if sep == r"\s+" else sep
    rows = [between.join(["sample", "g1"])]
    rows += [between.join([x, str(i)]) for i, x in enumerate(labels)]

    ds = import_csv(*rows, sep=sep, cell_data_cols=["sample"], batch_size=batch_size)

    assert ds.cells.fetch_all("sample").tolist() == labels
    np.testing.assert_array_equal(ds.RNA.rawData.compute()[:, 0], range(6))


def test_cell_columns_skip_the_lines_that_the_counts_skip(import_csv):
    ds = import_csv(
        "g1,g2,age",
        "1,2,31",
        "3,4,32,9",
        "5,6,33",
        cell_data_cols=["age"],
        pandas_kwargs=dict(on_bad_lines="skip"),
    )

    assert ds.cells.fetch_all("age").tolist() == [31, 33]
    np.testing.assert_array_equal(ds.RNA.rawData.compute(), [[1, 2], [5, 6]])


@pytest.mark.parametrize("id_column", [3, -1])
def test_an_id_column_that_the_file_lacks_is_refused(import_csv, id_column):
    with pytest.raises(ValueError, match="`id_column` must be from 0 to 1"):
        import_csv("g1,g2", "1,2", id_column=id_column)


def test_options_of_pandas_must_be_a_dictionary(import_csv):
    with pytest.raises(TypeError, match="`pandas_kwargs` must be a dictionary"):
        import_csv("g1,g2", "1,2", pandas_kwargs=["sep"])


MEASURE = """
import resource, sys
import scarf

scarf.set_verbosity("CRITICAL")
for path in sys.argv[1:]:
    reader = scarf.CSVReader(path, id_column=0, cell_data_cols=["label"], batch_size=500)
    scarf.CSVtoZarr(reader, path + ".zarr", "RNA").dump()
    print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
"""


@pytest.mark.skipif(sys.platform != "linux", reason="reads the peak memory in kB")
def test_the_memory_of_an_import_does_not_grow_with_the_file(tmp_path):
    header = ",".join(["cell", "label", *(f"g{i}" for i in range(1000))])
    counts = ",".join(["1", "0"] * 500)
    paths = []
    for n_cells in (1000, 20_000):
        paths.append(tmp_path / f"{n_cells}.csv")
        with open(paths[-1], "w") as file:
            file.write(header + "\n")
            file.writelines(f"cell{i},a{i % 9},{counts}\n" for i in range(n_cells))

    run = subprocess.run(
        [sys.executable, "-c", MEASURE, *map(str, paths)],
        capture_output=True,
        text=True,
        check=True,
    )

    small, large = (int(x) / 1000 for x in run.stdout.split())
    size = paths[1].stat().st_size / 1e6
    assert size > 40
    # One copy of the whole file as numbers would take four times its size
    assert large - small < size
