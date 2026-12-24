"""`DataStore.run_regulon_inference` and `get_regulons`, on counts with known regulons.

Factor A drives the genes a0 to a19, and B drives b0 to b19. Each has a motif that ranks these genes first. These genes
and factors must not end up in a regulon:

- `late` genes follow A, but its motif ranks them last.
- `falling` genes are ranked first by the motif of A, but their counts fall when A rises.
- `chance` genes follow no factor.
- Factor C has a motif, but drives no gene.
- Factor D follows B, but has no motif.
"""

import hashlib
import shutil
from collections import Counter
from pathlib import Path

import cytearc.regulons
import numpy as np
import pandas as pd
import polars as pl
import pytest

import scarf
from scarf.regulons import recurring_targets
from tests.test_interrupted_runs import Stops

TFS = ["TFA", "TFB", "TFC", "TFD"]
REGULONS = {
    "TFA(+)": {f"a{i}" for i in range(20)},
    "TFB(+)": {f"b{i}" for i in range(20)},
}
LATE, FALLING = ["late0", "late1"], ["falling0", "falling1", "falling2"]
CHANCE = [f"chance{i}" for i in range(6)]
N_CELLS = 140


def counts_of_known_regulons():
    """Returns the counts, the gene names, and which cells are valid. The links of the others are reversed."""
    rng = np.random.default_rng(0)
    a, b = rng.gamma(1.5, 1.5, (2, N_CELLS)) * (rng.random((2, N_CELLS)) < 0.5)
    valid = rng.random(N_CELLS) < 0.85
    driven_by_a = np.where(valid, a, a.max() - a)
    rates = {
        "TFA": 3 * a + 0.3,
        "TFB": 3 * b + 0.3,
        "TFC": np.full(N_CELLS, 2.0),
        "TFD": 3 * b + 0.3,
        **dict.fromkeys([*REGULONS["TFA(+)"], *LATE], 3 * driven_by_a + 0.3),
        **dict.fromkeys(REGULONS["TFB(+)"], 3 * b + 0.3),
        **dict.fromkeys(FALLING, 9 / (1 + 3 * a)),
        **dict.fromkeys(CHANCE, np.full(N_CELLS, 2.0)),
        # No cell has a count of these, so they are not valid
        **dict.fromkeys(["absent0", "absent1", "absent2"], np.zeros(N_CELLS)),
    }
    names = [str(x) for x in rng.permutation(sorted(rates))]
    counts = np.column_stack([rng.poisson(rates[x]) for x in names])
    return counts.astype(np.uint32), names, valid


COUNTS, NAMES, VALID = counts_of_known_regulons()


def write_rankings(path, first, names=NAMES, n_ranked=5100, n_motifs=40, prefix="m"):
    """Writes a file in which motif i ranks the genes `first[i]` first and the other ones of `names` last."""
    rng = np.random.default_rng(1)
    ranked = [*names, *(f"filler{i}" for i in range(n_ranked - len(names)))]
    ranks = np.stack([rng.permutation(n_ranked) for _ in range(n_motifs)])
    for motif, genes in enumerate(first):
        others = [x for x in names if x not in genes]
        order = [*genes, *rng.permutation(ranked[len(names) :]), *others]
        ranks[motif, [ranked.index(x) for x in order]] = np.arange(n_ranked)
    columns = {x: ranks[:, i].astype(np.int32) for i, x in enumerate(ranked)}
    motifs = [f"{prefix}{i}" for i in range(n_motifs)]
    pl.DataFrame({**columns, "motifs": motifs}).write_ipc(path)
    return str(path)


def write_motif_table(path, factors, similar=()):
    """Writes a file that assigns motif i to the i-th factor directly, and the motifs of `similar` by similarity.

    `similar` holds pairs of a motif number and a factor.
    """
    direct = [(f"m{i}", x, "gene is directly annotated") for i, x in enumerate(factors)]
    rows = direct + [(f"m{i}", x, "motif similar to m0") for i, x in similar]
    pd.DataFrame(rows, columns=["#motif_id", "gene_name", "description"]).assign(
        motif_similarity_qvalue=0.0, orthologous_identity=1.0
    ).to_csv(path, sep="\t", index=False)
    return str(path)


# The genes that the motifs of A and B rank first
FIRST = [[*sorted(REGULONS["TFA(+)"]), *FALLING], sorted(REGULONS["TFB(+)"])]


@pytest.fixture(scope="module")
def motif_files(tmp_path_factory):
    folder = tmp_path_factory.mktemp("motifs")
    return {
        "rankings": write_rankings(folder / "human.feather", FIRST),
        # D follows B, and a motif similar to that of B is not a direct annotation of D
        "motif_table": write_motif_table(
            folder / "human.tbl", ["TFA", "TFB", "TFC"], similar=[(1, "TFD")]
        ),
    }


def new_store(path, counts=COUNTS, names=NAMES, valid=VALID, workspace=None):
    """Opens a new store with the cells `I`, whose variable genes are all genes but the factors."""
    n_cells = len(counts)
    root = scarf.load_zarr(path, "w")
    cells = np.array([f"c{i}" for i in range(n_cells)])
    scarf.writers.create_cell_data(root, workspace, cells, cells)
    scarf.writers.create_zarr_count_assay(
        root, "RNA", workspace, (60, 25), n_cells, [f"id-{x}" for x in names], names
    )[:] = counts
    ds = open_store(path, workspace=workspace)
    ds.cells.update_key(valid, "I")
    ds.RNA.feats.insert("I__hvgs", ~np.isin(names, TFS) & ds.RNA.feats.fetch_all("I"))
    ds.RNA.set_feature_stats("I")
    return ds


def open_store(path, **kwargs):
    return scarf.DataStore(
        str(path),
        nthreads=1,
        min_features_per_cell=0,
        min_cells_per_feature=0,
        **kwargs,
    )


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    path = tmp_path_factory.mktemp("store") / "s.zarr"
    new_store(path)
    return path


@pytest.fixture
def copy_store(store, tmp_path):
    """Returns a function that opens a new copy of the store."""

    def _copy(name="s.zarr"):
        return open_store(shutil.copytree(store, tmp_path / name))

    return _copy


@pytest.fixture
def ds(copy_store):
    return copy_store()


@pytest.fixture(scope="module")
def inferred(store, tmp_path_factory, motif_files):
    """The store after a run with quick fits."""
    path = shutil.copytree(store, tmp_path_factory.mktemp("inferred") / "s.zarr")
    with pytest.MonkeyPatch.context() as patch:
        record_fits(patch, quick_fit)
        infer(open_store(path), motif_files)
    return path


@pytest.fixture
def ds_inferred(inferred, tmp_path):
    return open_store(shutil.copytree(inferred, tmp_path / "inferred.zarr"))


SEEDS_OF_4466 = [533675907, 346818301, 18203411]

SETTINGS = {
    "cell_key": "I",
    "feat_key": "hvgs",
    "tfs": TFS,
    "n_fits": 3,
    "cells_per_fit": 50,
}


def quick_fit(
    expression, gene_names, tf_names, *, targets, seed, nthreads, progress=None
):
    """Links by squared correlation, which take no time, with noise that depends on the seed."""
    names = np.asarray(gene_names)
    tf, target = (np.flatnonzero(np.isin(names, x)) for x in (tf_names, targets))
    r = np.corrcoef(np.asarray(expression, dtype=float).T)[np.ix_(tf, target)]
    noise = np.random.default_rng(seed).random(r.shape)
    links = pd.DataFrame(
        {
            "TF": np.repeat(names[tf], len(target)),
            "target": np.tile(names[target], len(tf)),
            "importance": (100 * r**2 + noise).ravel(),
            "correlation": r.ravel(),
        }
    )
    progress(len(target), len(target))
    return links[links["TF"] != links["target"]].sort_values(
        "importance", ascending=False, ignore_index=True
    )


def record_fits(monkeypatch, fit):
    """Makes `fit` the function that fits networks, and returns the list of its calls with their input and links."""
    made = []

    def recorded(expression, gene_names, tf_names, **kwargs):
        links = fit(expression, gene_names, tf_names, **kwargs)
        made.append(
            {
                "expression": np.array(expression),
                "genes": list(gene_names),
                "tfs": list(tf_names),
                "links": links,
                **kwargs,
            }
        )
        return links

    monkeypatch.setattr(cytearc.regulons, "infer_grn", recorded)
    return made


@pytest.fixture
def fits(monkeypatch):
    return record_fits(monkeypatch, quick_fit)


def as_sets(regulons):
    return regulons.groupby("source")["target"].agg(set).to_dict()


def stored_files(ds):
    root = Path(ds.z.store.root)
    return {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}


def rows_of(expression, genes, counts=COUNTS, names=NAMES):
    """The cells whose counts of `genes` are the rows of `expression`."""
    cells = {
        tuple(x): i for i, x in enumerate(counts[:, [names.index(g) for g in genes]])
    }
    assert len(cells) == len(counts)
    return [cells[tuple(x)] for x in expression]


@pytest.fixture(scope="module")
def fitted(store, tmp_path_factory, motif_files):
    """A store whose networks were fitted by CyteArc, and these fits."""
    ds = open_store(shutil.copytree(store, tmp_path_factory.mktemp("fitted") / "s"))
    with pytest.MonkeyPatch.context() as patch:
        made = record_fits(patch, cytearc.regulons.infer_grn)
        infer(ds, motif_files, n_fits=2)
    return ds, made


def test_the_known_regulons_are_found(fitted):
    regulons = fitted[0].get_regulons()

    assert as_sets(regulons) == REGULONS
    assert set(zip(regulons["source"], regulons["TF"])) == {
        ("TFA(+)", "TFA"),
        ("TFB(+)", "TFB"),
    }
    assert regulons.columns.tolist() == ["source", "TF", "target", "weight", "votes"]
    for _, regulon in regulons.groupby("source"):
        assert regulon["weight"].is_monotonic_decreasing
        assert regulon["weight"].min() > 0


def test_their_activity_follows_what_drives_them(fitted):
    ds = fitted[0]
    ds.add_gene_set_assay(gene_sets=ds.get_regulons(), assay_label="ACTIVITY")

    activity = ds.ACTIVITY.rawData.compute()[VALID]
    for i, regulon in enumerate(("TFA(+)", "TFB(+)")):
        assert ds.ACTIVITY.feats.fetch_all("names")[i] == regulon
        share = COUNTS[:, np.isin(NAMES, list(REGULONS[regulon]))].sum(axis=1)
        share = (share / COUNTS.sum(axis=1))[VALID]
        both = np.corrcoef(activity.T, share)[2, :2]
        assert both[i] > 0.6 and both[1 - i] < 0.2


def assert_links_are_stored(ds, fits):
    names = np.array(NAMES)
    for i, fit in enumerate(fits):
        stored = ds.zw[f"RNA/regulons/regulons/fit_{i}"]
        assert names[stored["tf_index"][:]].tolist() == fit["links"]["TF"].tolist()
        assert (
            names[stored["target_index"][:]].tolist() == fit["links"]["target"].tolist()
        )
        for column in ("importance", "correlation"):
            np.testing.assert_array_equal(stored[column][:], fit["links"][column])


def test_the_links_of_cytearc_are_stored(fitted):
    ds, fits = fitted

    assert len(fits) == 2 and min(len(x["links"]) for x in fits) > 100
    assert_links_are_stored(ds, fits)


def test_each_network_gets_raw_counts_of_its_own_cells(
    ds, fits, motif_files, monkeypatch
):
    real, reads = scarf.regulons.show_dask_progress, []

    def reading(counts, message, nthreads):
        reads.append((message, nthreads))
        return real(counts, message, nthreads)

    monkeypatch.setattr(scarf.regulons, "show_dask_progress", reading)
    ds.RNA.sf = 7
    infer(ds, motif_files, nthreads=3)

    assert reads == [("Reading the counts of the drawn cells", 3)]

    valid = set(np.flatnonzero(VALID))
    drawn = [rows_of(x["expression"], x["genes"]) for x in fits]
    assert [len(x) for x in drawn] == [50] * 3
    assert all(len(set(x)) == 50 and set(x) <= valid for x in drawn)
    assert len({tuple(sorted(x)) for x in drawn}) == 3
    # Kept as they were, since other seeds change the regulons of every user
    assert [x["seed"] for x in fits] == SEEDS_OF_4466
    for fit in fits:
        assert fit["nthreads"] == 3
        assert sorted(fit["tfs"]) == TFS
        assert sorted(fit["genes"]) == sorted(x for x in NAMES if "absent" not in x)
        assert set(fit["targets"]) == set(fit["genes"]) - set(TFS)
    assert_links_are_stored(ds, fits)


def test_runs_with_neighbouring_seeds_share_no_network(ds, fits, motif_files):
    for seed in (1, 2, 3, 2**40):
        infer(ds, motif_files, random_seed=seed)

    cells = {tuple(sorted(rows_of(x["expression"], x["genes"]))) for x in fits}
    seeds = {x["seed"] for x in fits}
    assert len(fits) == len(cells) == len(seeds) == 12
    # The largest seed that CyteArc takes
    assert max(seeds) < 2**32


def test_one_network_takes_all_cells_if_there_are_fewer(ds, fits, motif_files):
    infer(ds, motif_files, n_fits=1, cells_per_fit=10_000)

    cells = rows_of(fits[0]["expression"], fits[0]["genes"])
    assert sorted(cells) == np.flatnonzero(VALID).tolist()
    assert len(fits) == 1
    regulons = ds.get_regulons()
    assert as_sets(regulons) == REGULONS
    assert set(regulons["votes"]) == {1}


@pytest.mark.parametrize("cells_per_fit", [10_000, VALID.sum() // 2 + 1])
def test_several_networks_take_half_of_fewer_cells(
    ds, fits, motif_files, cells_per_fit
):
    infer(ds, motif_files, cells_per_fit=cells_per_fit)

    drawn = [rows_of(x["expression"], x["genes"]) for x in fits]
    assert [len(set(x)) for x in drawn] == [VALID.sum() // 2] * 3
    assert len({tuple(sorted(x)) for x in drawn}) == 3


def test_targets_are_those_of_half_of_the_networks(ds, fits, motif_files, tmp_path):
    """Each network is pruned here, and its pairs are counted one by one."""
    from cytearc.regulons import (
        RankingDatabase,
        modules_from_adjacencies,
        prune_modules,
        read_motif_annotations,
        regulons_from_motifs,
    )

    # Only some of the networks have a target that follows a factor by chance
    path = write_rankings(tmp_path / "r.feather", [[*FIRST[0], *CHANCE], FIRST[1]])
    infer(ds, motif_files, rankings=path, n_fits=5, cells_per_fit=30)

    pairs, weights = Counter(), Counter()
    for fit in fits:
        motifs = prune_modules(
            modules_from_adjacencies(fit["links"]),
            [RankingDatabase(path)],
            read_motif_annotations(motif_files["motif_table"], categories=["direct"]),
        )
        for row in regulons_from_motifs(motifs).itertuples():
            pairs[row.source, row.target] += 1
            weights[row.source, row.target] += row.weight
    kept = {x: n for x, n in pairs.items() if n >= 3}
    assert any(n < 3 for n in pairs.values())
    found = ds.get_regulons()
    assert dict(zip(zip(found["source"], found["target"]), found["votes"])) == kept
    for row in found.itertuples():
        pair = row.source, row.target
        assert row.weight == pytest.approx(weights[pair] / pairs[pair], rel=1e-12)


@pytest.mark.parametrize("n_networks", range(1, 8))
def test_a_vote_is_a_count_of_pairs(n_networks):
    rng = np.random.default_rng(n_networks)
    networks, held = [], []
    for i in range(n_networks):
        pairs = {(f"F{x}", f"g{y}") for x, y in rng.integers(0, 4, (9, 2))}
        # A network can be without any supported target
        pairs = sorted(pairs) if i != 2 else []
        held.append({pair: float(w) for pair, w in zip(pairs, rng.random(len(pairs)))})
        rows = [(f"{f}(+)", f, g, w) for (f, g), w in held[-1].items()]
        networks.append(
            pd.DataFrame(rows, columns=["source", "TF", "target", "weight"])
        )

    found = recurring_targets(networks)

    expected = {}
    for pair in {x for pairs in held for x in pairs}:
        own = [pairs[pair] for pairs in held if pair in pairs]
        # One network alone decides nothing beside another one
        if len(own) >= n_networks / 2 and (len(own) > 1 or n_networks == 1):
            expected[pair] = (len(own), pytest.approx(sum(own) / len(own)))
    got = {(x.TF, x.target): (x.votes, x.weight) for x in found.itertuples()}
    assert got == expected and len(found) == len(expected) > 0
    n_pairs = len({x for pairs in held for x in pairs})
    assert len(expected) < n_pairs or n_networks == 1
    order = list(zip(found["source"], -found["weight"]))
    assert order == sorted(order)


def infer(ds, motif_files, **changes):
    ds.run_regulon_inference(**SETTINGS | motif_files | changes)


def change_cells(ds):
    ds.cells.update_key(np.arange(N_CELLS) != np.flatnonzero(VALID)[0], "I")


def change_genes(ds):
    ds.RNA.feats.insert(
        "I__hvgs",
        ds.RNA.feats.fetch_all("I__hvgs") & (np.array(NAMES) != "b3"),
        overwrite=True,
    )


@pytest.mark.parametrize(
    "prepare, changes, n_made",
    [
        (None, {}, 0),
        (None, {"nthreads": 2}, 0),
        (None, {"n_fits": np.int64(2)}, 0),
        (None, {"n_fits": 5}, 2),
        (None, {"random_seed": 4467}, 3),
        (None, {"cells_per_fit": 51}, 3),
        (None, {"tfs": TFS[:3]}, 3),
        (None, {"feat_key": "I"}, 3),
        (None, {"label": "other"}, 3),
        (change_cells, {}, 3),
        (change_genes, {}, 3),
    ],
)
def test_networks_are_used_again_only_for_the_same_input(
    ds_inferred, copy_store, fits, motif_files, prepare, changes, n_made
):
    ds = ds_inferred
    if prepare is not None:
        prepare(ds)

    infer(ds, motif_files, **changes)

    assert len(fits) == n_made
    # The regulons are those of a store that never held others
    new = copy_store("new.zarr")
    if prepare is not None:
        prepare(new)
    infer(new, motif_files, **changes)
    label = changes.get("label", "regulons")
    pd.testing.assert_frame_equal(
        ds.get_regulons(label=label), new.get_regulons(label=label)
    )


def test_other_motif_files_need_no_new_network(
    ds_inferred, fits, motif_files, tmp_path
):
    ds = ds_inferred
    first = [sorted(REGULONS["TFA(+)"])[:15], sorted(REGULONS["TFB(+)"])]
    fewer = write_rankings(tmp_path / "fewer.feather", first)

    infer(ds, motif_files, rankings=[fewer])
    assert as_sets(ds.get_regulons()) == {
        "TFA(+)": set(first[0]),
        "TFB(+)": set(first[1]),
    }
    content = hashlib.sha256(Path(fewer).read_bytes()).hexdigest()
    assert record_of(ds)["rankings"] == {"fewer.feather": content}

    # A target needs the support of one of several files
    infer(ds, motif_files, rankings=[fewer, motif_files["rankings"]])
    assert as_sets(ds.get_regulons()) == REGULONS
    # One file has the motif of A, and another one that of B
    other = write_rankings(tmp_path / "other.feather", FIRST, prefix="other")
    table = cytearc.regulons.read_motif_annotations(motif_files["motif_table"])
    table = table[table["TF"] != "TFD"].replace({"m1": "other1"})
    files = [motif_files["rankings"], other]
    infer(ds, motif_files, rankings=files, motif_table=table)
    assert as_sets(ds.get_regulons()) == REGULONS
    infer(
        ds,
        motif_files,
        motif_table=write_motif_table(tmp_path / "b.tbl", ["TFX", "TFB"]),
    )
    assert list(as_sets(ds.get_regulons())) == ["TFB(+)"]
    assert not fits


UNRANKED = [f"a{i}" for i in range(8)]


@pytest.mark.parametrize("missing", [[UNRANKED], [UNRANKED[:3], UNRANKED[3:]]])
def test_genes_without_a_rank_cost_only_themselves(
    tmp_path, fits, motif_files, scarf_messages, missing
):
    """8 of the 20 targets of factor A are missing in the ranking file, or in one of two."""
    # With 12 more genes that follow A, which its motif ranks last, a fifth of what follows A has no rank
    late = COUNTS[:, [NAMES.index("late0")]]
    later = np.random.default_rng(1).poisson(late, (N_CELLS, 12))
    names = [*NAMES, *(f"later{i}" for i in range(12))]
    counts = np.hstack([COUNTS, later]).astype(np.uint32)
    ds = new_store(tmp_path / "s.zarr", counts, names)

    def write(name, genes=()):
        ranked = [x for x in names if x not in genes]
        first = [[x for x in y if x not in genes] for y in FIRST]
        return write_rankings(tmp_path / f"{name}.feather", first, names=ranked)

    files = [write(i, genes) for i, genes in enumerate(missing)]
    # The rankings do not have the motif of C, and have two of A
    table = cytearc.regulons.read_motif_annotations(motif_files["motif_table"])
    table = table[table["TF"] != "TFD"].replace({"m2": "of C"})
    table = pd.concat([table, table[table["TF"] == "TFA"].replace({"m0": "m5"})])
    del scarf_messages[:]

    infer(ds, motif_files, rankings=files, motif_table=table)

    regulons = as_sets(ds.get_regulons())
    assert regulons["TFA(+)"] == REGULONS["TFA(+)"] - set(UNRANKED)
    assert regulons["TFB(+)"] == REGULONS["TFB(+)"]
    told = [x for x in scarf_messages if x.startswith("The rankings hold")]
    assert len(told) == 1
    assert "hold 55 of the 63 genes" in told[0]
    assert "a motif of 2 of the 3 factors in `motif_table`" in told[0]
    # The networks have links to all genes, for use with other files
    del fits[:]
    infer(ds, motif_files, rankings=write("all"))
    assert not fits and as_sets(ds.get_regulons()) == REGULONS


def test_a_file_means_its_direct_annotations(ds_inferred, fits, motif_files):
    ds = ds_inferred
    from_file, regulons = record_of(ds), ds.get_regulons()
    path = motif_files["motif_table"]

    direct = cytearc.regulons.read_motif_annotations(path, categories=["direct"])
    infer(ds, motif_files, motif_table=direct)
    pd.testing.assert_frame_equal(ds.get_regulons(), regulons)
    assert record_of(ds) == from_file

    # D, which follows B, gets the targets that the motif of B supports
    every = cytearc.regulons.read_motif_annotations(path)
    infer(ds, motif_files, motif_table=every)
    assert as_sets(ds.get_regulons()) == REGULONS | {"TFD(+)": REGULONS["TFB(+)"]}
    assert record_of(ds)["motif_table"] != from_file["motif_table"]
    assert not fits


def record_of(ds):
    return ds.zw["RNA/regulons/regulons/targets"].attrs["made_from"]


class Stopped(BaseException):
    """An interruption, which no `except Exception` holds up."""


@pytest.mark.parametrize(
    "module, function, call, n_left",
    [
        ("cytearc.regulons", "infer_grn", 1, 3),
        ("cytearc.regulons", "infer_grn", 3, 1),
        # The second array of the second network, and the last network's last one
        ("scarf.regulons", "create_zarr_obj_array", 6, 2),
        ("scarf.regulons", "create_zarr_obj_array", 12, 1),
        ("cytearc.regulons", "modules_from_adjacencies", 2, 0),
        # The fourth of the five arrays that hold the regulons
        ("scarf.datastore.datastore", "create_zarr_obj_array", 4, 0),
    ],
)
def test_a_stopped_run_goes_on_with_the_next_network(
    ds_inferred,
    copy_store,
    fits,
    motif_files,
    monkeypatch,
    module,
    function,
    call,
    n_left,
):
    # Regulons of a former run must not be taken for those of the stopped one
    ds = ds_inferred
    with monkeypatch.context() as patch:
        real, calls = getattr(__import__(module, fromlist=["x"]), function), []

        def stopping(*args, **kwargs):
            calls.append(1)
            if len(calls) == call:
                raise Stopped
            return real(*args, **kwargs)

        patch.setattr(f"{module}.{function}", stopping)
        with pytest.raises(Stopped):
            infer(ds, motif_files, random_seed=1)
    with pytest.raises(KeyError, match="no regulons 'regulons'"):
        ds.get_regulons()

    del fits[:]
    later = open_store(ds.z.store.root)
    infer(later, motif_files, random_seed=1)
    assert len(fits) == n_left
    new = copy_store("new.zarr")
    infer(new, motif_files, random_seed=1)
    pd.testing.assert_frame_equal(later.get_regulons(), new.get_regulons())


FITTED = "RNA/regulons/regulons"


def made_without_attributes(copies, name, folder):
    """The store as a run leaves it that stops once the group `name` exists, before its attributes are written."""
    first = next(x for x in copies if Path(x, FITTED, name, ".zgroup").exists())
    copy = Path(shutil.copytree(first, folder / f"{name}.zarr"))
    # Zarr writes the two files of a new group in either order
    Path(copy, FITTED, name, ".zattrs").unlink(missing_ok=True)
    return copy


@pytest.mark.slow
def test_a_run_stopped_after_any_write_is_completed_by_the_next(
    ds, copy_store, fits, motif_files, tmp_path
):
    whole = copy_store("whole.zarr")
    infer(whole, motif_files, random_seed=1)
    # Its own patches, as leaving `Stops` undoes them all
    with (
        pytest.MonkeyPatch.context() as patch,
        Stops(Path(ds.z.store.root), tmp_path / "stops", patch) as copies,
    ):
        infer(ds, motif_files, random_seed=1)
    states = copies[::5] + [
        made_without_attributes(copies, x, tmp_path)
        for x in ("fit_0", "fit_2", "targets")
    ]

    for copy in states:
        later = open_store(copy)
        infer(later, motif_files, random_seed=1)
        pd.testing.assert_frame_equal(later.get_regulons(), whole.get_regulons())


def test_a_run_stops_when_another_one_takes_its_networks(
    ds, copy_store, fits, motif_files, monkeypatch
):
    """While a run fits its second network, another session finishes one with the same label and other cells."""
    quick_and_recorded = cytearc.regulons.infer_grn

    def overtaken(*args, **kwargs):
        if len(fits) == 1:
            monkeypatch.setattr(cytearc.regulons, "infer_grn", quick_and_recorded)
            infer(open_store(ds.z.store.root), motif_files, random_seed=1)
        return quick_and_recorded(*args, **kwargs)

    monkeypatch.setattr(cytearc.regulons, "infer_grn", overtaken)
    with pytest.raises(RuntimeError, match="Another run replaced"):
        infer(ds, motif_files)

    # The first network and the second one of the older run, and three of the newer one
    assert len(fits) == 5
    alone = copy_store("alone.zarr")
    infer(alone, motif_files, random_seed=1)
    pd.testing.assert_frame_equal(ds.get_regulons(), alone.get_regulons())
    for i in range(3):
        for column in ("tf_index", "target_index", "importance"):
            name = f"RNA/regulons/regulons/fit_{i}/{column}"
            np.testing.assert_array_equal(ds.zw[name][:], alone.zw[name][:])


def test_wrong_input_is_refused_before_a_network_is_fitted(
    ds_inferred, fits, motif_files, tmp_path, subtests
):
    ds = ds_inferred
    ds.RNA.feats.insert("I__none", np.zeros(len(NAMES), dtype=bool))
    ds.cells.insert("three", np.arange(N_CELLS) < 3)
    ds.RNA.feats.insert("three__hvgs", ds.RNA.feats.fetch_all("I__hvgs"))
    before = stored_files(ds)
    mouse = [x.capitalize() for x in NAMES]
    table = cytearc.regulons.read_motif_annotations(motif_files["motif_table"])
    other_motifs = write_rankings(tmp_path / "v9.feather", FIRST, prefix="old")
    cases = [
        ({"tfs": None}, ValueError, "`tfs`, `rankings` and `motif_table`"),
        ({"rankings": None}, ValueError, "`tfs`, `rankings` and `motif_table`"),
        ({"motif_table": None}, ValueError, "`tfs`, `rankings` and `motif_table`"),
        ({"tfs": "TFA"}, TypeError, "`tfs` must be a list of names, not a str$"),
        ({"tfs": set(TFS)}, TypeError, "`tfs` must be a list of names, not a set$"),
        ({"tfs": []}, ValueError, "names 0 of the valid genes"),
        ({"tfs": ["Tfa", "Tfb", "TFC"]}, ValueError, "names 1 .* and 3 if upper"),
        ({"tfs": [f"id-{x}" for x in TFS]}, ValueError, "such as 'id-TFA'"),
        ({"n_fits": 0}, ValueError, "n_fits must be an integer of at least 1, got 0"),
        (
            {"n_fits": 2.5},
            ValueError,
            "n_fits must be an integer of at least 1, got 2.5",
        ),
        (
            {"cells_per_fit": 1},
            ValueError,
            "cells_per_fit must be an .* at least 2, got 1",
        ),
        (
            {"random_seed": -1},
            ValueError,
            "random_seed must be an .* at least 0, got -1",
        ),
        ({"nthreads": 0}, ValueError, "nthreads must be an .* at least 1, got 0"),
        ({"label": "a/b"}, ValueError, "`label` must not hold a slash"),
        ({"feat_key": "absent"}, ValueError, "I__absent does not exist"),
        ({"feat_key": "none"}, ValueError, "`feat_key` selects no valid gene of RNA"),
        ({"cell_key": "three"}, ValueError, "selects 3 cells, .* too few to fit 3"),
        ({"rankings": str(tmp_path / "none.feather")}, FileNotFoundError, "none"),
        ({"rankings": motif_files["motif_table"]}, ValueError, "Feather"),
        ({"rankings": []}, ValueError, "ranking database"),
        (
            {"rankings": write_rankings(tmp_path / "mouse.feather", [], names=mouse)},
            ValueError,
            "mouse.feather ranks 0 of the 51 genes",
        ),
        (
            {"rankings": write_rankings(tmp_path / "x.feather", [], n_ranked=900)},
            ValueError,
            "900 ranked features",
        ),
        (
            {"motif_table": write_motif_table(tmp_path / "mouse.tbl", ["Tfa"])},
            ValueError,
            "no motif of the 4 factors .* such as 'Tfa'",
        ),
        (
            {"rankings": other_motifs},
            ValueError,
            "no motif of `motif_table`. They have .* 'old0', .* has 'm0'",
        ),
        (
            # The rankings have the motif of X, but not that of A
            {"motif_table": table.replace({"TFA": "X", "m1": "z", "m2": "z"})},
            ValueError,
            "no motif of the 4 factors .* such as 'X'",
        ),
        ({"motif_table": table[["motif", "TF"]]}, ValueError, "annotations must"),
    ]
    for changes, error, message in cases:
        with subtests.test(message), pytest.raises(error, match=message):
            infer(ds, motif_files, **changes)
    assert not fits
    assert stored_files(ds) == before


def test_an_assay_without_genes_is_refused(tmp_path, write_store, load_datastore):
    path = write_store(
        "s.zarr",
        [f"c{i}" for i in range(9)],
        {"ADT": (np.ones((9, 3), dtype=np.uint32), ["x", "y", "z"], ["x", "y", "z"])},
    )
    ds = load_datastore(path)

    with pytest.raises(TypeError, match="ADT is not an RNA assay"):
        ds.run_regulon_inference(
            cell_key="I", feat_key="I", tfs=["x"], rankings="r", motif_table="t"
        )


def test_a_store_that_is_read_only_is_refused_and_read(ds_inferred, fits, motif_files):
    ds = ds_inferred
    regulons = ds.get_regulons()
    before = stored_files(ds)
    reader = open_store(ds.z.store.root, zarr_mode="r")

    for changes in ({}, {"random_seed": 1}, {"label": "other"}):
        with pytest.raises(ValueError, match="read-only"):
            infer(reader, motif_files, **changes)

    assert not fits
    assert stored_files(ds) == before
    pd.testing.assert_frame_equal(reader.get_regulons(), regulons)


def test_each_assay_has_its_own_regulons(tmp_path, fits, motif_files):
    """In the second assay, two of the targets of factor A fall when it rises."""
    path = tmp_path / "two.zarr"
    ds = new_store(path)
    counts = COUNTS.copy()
    for target, other in (("a0", "falling0"), ("a1", "falling1")):
        counts[:, NAMES.index(target)] = COUNTS[:, NAMES.index(other)]
    scarf.writers.create_zarr_count_assay(
        ds.z, "URNA", None, (60, 25), N_CELLS, [f"u-{x}" for x in NAMES], NAMES
    )[:] = counts
    ds = open_store(path, default_assay="RNA")
    ds.URNA.feats.insert("I__hvgs", ds.RNA.feats.fetch_all("I__hvgs"))

    infer(ds, motif_files, from_assay="URNA")
    with pytest.raises(KeyError, match="RNA has no regulons 'regulons'"):
        ds.get_regulons()
    infer(ds, motif_files)

    in_urna = as_sets(ds.get_regulons(from_assay="URNA"))
    assert in_urna["TFA(+)"] == REGULONS["TFA(+)"] - {"a0", "a1"}
    assert in_urna["TFB(+)"] == REGULONS["TFB(+)"]
    assert as_sets(ds.get_regulons()) == REGULONS


def test_genes_that_share_a_name_are_left_out(
    tmp_path, fits, motif_files, scarf_warnings
):
    names = NAMES.copy()
    # Twins of a target, of a factor, and of a gene that is neither
    for absent, name in (("absent0", "a7"), ("absent1", "TFD"), ("absent2", "late0")):
        names[names.index(absent)] = name
    counts = COUNTS.copy()
    # The twins of the genes named absent need counts to be valid
    for i, name in enumerate(names):
        if names.count(name) == 2:
            counts[:3, i] += 1
    ds = new_store(tmp_path / "twins.zarr", counts=counts, names=names)
    hvgs = ds.RNA.feats.fetch_all("I__hvgs") & (np.array(names) != "late0")
    ds.RNA.feats.insert("I__hvgs", hvgs, overwrite=True)
    del scarf_warnings[:]

    infer(ds, motif_files)

    assert scarf_warnings == [
        "Genes that share their name with another gene are left out: TFD, a7"
    ]
    for fit in fits:
        assert sorted(fit["tfs"]) == ["TFA", "TFB", "TFC"]
        assert not {"a7", "late0", "TFD"} & set(fit["genes"])
    assert as_sets(ds.get_regulons())["TFA(+)"] == REGULONS["TFA(+)"] - {"a7"}


def test_factors_need_counts_in_one_of_a_hundred_cells(tmp_path, fits, motif_files):
    # 300 valid cells, of which 3 have a count of factor C and 2 one of D
    counts = np.tile(COUNTS[VALID], (3, 1))[:310]
    counts = counts + np.random.default_rng(0).integers(0, 2, counts.shape)
    valid = np.arange(310) < 300
    for name, n in (("TFC", 3), ("TFD", 2)):
        counts[:, NAMES.index(name)] = (np.arange(310) < n) | ~valid
    ds = new_store(tmp_path / "rare.zarr", counts.astype(np.uint32), valid=valid)

    infer(ds, motif_files, n_fits=1)

    assert sorted(fits[0]["tfs"]) == ["TFA", "TFB", "TFC"]
    with pytest.raises(ValueError, match="Less than 1% of the 300 cells"):
        infer(ds, motif_files, tfs=["TFD"])


def test_cells_and_genes_of_the_latest_graph_are_used(ds, fits, motif_files):
    ds.cells.insert("some", VALID & (np.arange(N_CELLS) < 120))
    hvgs = ds.RNA.feats.fetch_all("I__hvgs")
    ds.RNA.feats.insert("some__hvgs", hvgs & (np.array(NAMES) != "b2"))
    with pytest.raises(KeyError, match="`cell_key` was not given"):
        infer(ds, motif_files, cell_key=None, feat_key=None)
    ds.make_graph(cell_key="some", feat_key="hvgs", k=3, dims=2, n_centroids=3)

    infer(ds, motif_files, cell_key=None, feat_key=None)

    cells = rows_of(fits[0]["expression"], fits[0]["genes"])
    assert max(cells) < 120
    assert "a1" in fits[0]["targets"]
    assert not {"TFA", "b2"} & set(fits[0]["targets"])


def test_nothing_that_recurs_is_an_error(ds_inferred, motif_files, tmp_path):
    ds = ds_inferred
    none = write_rankings(tmp_path / "none.feather", [])

    with pytest.raises(ValueError, match="2 of the 3 networks, .* 0, 0, 0") as error:
        infer(ds, motif_files, rankings=none)
    # More genes or cells would not help when the files are the reason
    assert "If these are few, use motif files that fit the data" in str(error.value)

    with pytest.raises(KeyError, match="no regulons 'regulons'"):
        ds.get_regulons()
    with pytest.raises(KeyError, match="no regulons 'other'"):
        ds.get_regulons(label="other")


def test_regulons_of_a_workspace(tmp_path, fits, motif_files):
    ds = new_store(tmp_path / "w.zarr", workspace="w")

    infer(ds, motif_files)

    assert as_sets(ds.get_regulons()) == REGULONS
    assert "regulons" in ds.z["w/RNA"] and "RNA" not in ds.z
