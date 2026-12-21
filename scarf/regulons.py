"""Regulons, which are transcription factors with the genes that they are predicted to regulate.

`DataStore.run_regulon_inference` puts the steps in this module together. CyteArc does the calculations.
"""

import hashlib
import os
from typing import Any

import numpy as np
import pandas as pd
import zarr

from .assay import RNAassay
from .stored_results import digest, new_result, reusable_result
from .utils import cytearc_output, logger, show_dask_progress, tqdmbar
from .writers import create_zarr_obj_array


def examples(names: Any) -> str:
    """Returns the first names, to show in an error how a file or an assay names its genes."""
    return ", ".join(f"'{x}'" for x in list(names)[:3])


def genes_to_fit(
    assay: RNAassay, cell_key: str, feat_idx: np.ndarray, tfs: list[str]
) -> pd.DataFrame:
    """Returns the target genes and the transcription factors that predict them, by their positions in the assay.

    Genes that share their name with another valid gene are left out, because regulons and motif files tell genes by
    name. So are factors that less than 1% of the cells have a count of.

    Args:
        assay: The assay whose counts are used.
        cell_key: The cells that networks are fitted on.
        feat_idx: Positions of the genes whose factors are looked for.
        tfs: Names of transcription factors.

    Returns:
        A table with the columns `name`, `is_tf` and `is_target`.

    Raises:
        ValueError: If no gene or no factor can be used, or if `tfs` looks like the factors of another species.
    """
    valid = assay.feats.active_index("I")
    names = pd.Series(assay.feats.fetch_all("names")[valid].astype(str), index=valid)
    is_tf, is_target = names.isin(tfs), names.index.isin(feat_idx)
    n_alike = names.str.upper().isin({str(x).upper() for x in tfs}).sum()
    if not is_tf.any() or n_alike > 2 * is_tf.sum():
        raise ValueError(
            f"`tfs` names {is_tf.sum()} of the valid genes of {assay.name}, and {n_alike} if upper and lower case "
            f"count as the same. It has names such as {examples(tfs)}, and {assay.name} has {examples(names)}. "
            f"Provide factors of the same species, with the same kind of names."
        )
    repeated = names.duplicated(keep=False) & (is_tf | is_target)
    if repeated.any():
        logger.warning(
            "Genes that share their name with another gene are left out: "
            f"{', '.join(sorted(set(names[repeated])))}"
        )
    is_target &= ~repeated
    if not is_target.any():
        raise ValueError(
            f"`feat_key` selects no valid gene of {assay.name}, so there is nothing to fit"
        )

    assay.set_feature_stats(cell_key)
    counted_in = assay.feats.fetch_all(f"{assay._load_stats_loc(cell_key)}_normed_n")
    n_cells = assay.cells.active_index(cell_key).size
    is_tf &= ~repeated & (counted_in[valid] >= 0.01 * n_cells)
    if not is_tf.any():
        raise ValueError(
            f"Less than 1% of the {n_cells} cells of cell key '{cell_key}' have a count of any factor in `tfs`"
        )
    logger.info(
        f"Using the {is_tf.sum()} of {len(tfs)} factors in `tfs` that are valid genes of {assay.name} and that at "
        f"least 1% of the cells have a count of"
    )
    genes = pd.DataFrame({"name": names, "is_tf": is_tf, "is_target": is_target})
    return genes[genes["is_tf"] | genes["is_target"]]


def read_motif_files(
    rankings: str | os.PathLike | list,
    motif_table: str | os.PathLike | pd.DataFrame,
    genes: pd.DataFrame,
) -> tuple[list, pd.DataFrame, pd.Series, dict[str, Any]]:
    """Opens the files that tell which genes have which motif, and which factors bind it.

    Args:
        rankings: One ranking file of genes by motifs, or several.
        motif_table: The file that assigns motifs to factors, of which the direct annotations are used, or a table
            that CyteArc reads such a file into.
        genes: The genes of the networks, from `genes_to_fit`.

    Returns:
        The opened rankings, the rows of the table whose motif they hold, the names of the target genes that all of
        them rank, and what tells the content of the files.

    Raises:
        ValueError: If the files name other genes, motifs or factors, or if CyteArc cannot use them.
    """
    from cytearc.regulons import (
        RankingDatabase,
        prune_modules,
        read_motif_annotations,
    )

    targets, factors = (genes["name"][genes[x]] for x in ("is_target", "is_tf"))
    if isinstance(rankings, (str, os.PathLike)):
        rankings = [rankings]
    with cytearc_output():
        databases = [RankingDatabase(x) for x in rankings]
        if not isinstance(motif_table, pd.DataFrame):
            motif_table = read_motif_annotations(motif_table, categories=["direct"])
    is_ranked = pd.Series(True, index=targets.index)
    for database in databases:
        in_file = targets.isin(database.featureNames)
        if 2 * in_file.sum() < len(targets):
            raise ValueError(
                f"{database.name} ranks {in_file.sum()} of the {len(targets)} genes that networks are fitted for. It "
                f"has names such as {examples(database.featureNames)}, and the assay has {examples(targets)}. "
                f"Provide rankings of the same species, with the same kind of gene names."
            )
        is_ranked &= in_file
    ranked = targets[is_ranked]
    # CyteArc checks the files on one module of all ranked genes, so that its errors come before the fits
    module = pd.DataFrame({"target": ranked}).assign(
        source="", TF="", direction="", context="", weight=1.0
    )
    with cytearc_output():
        prune_modules(module, databases, motif_table)
    motifs = np.concatenate([x.rowNames for x in databases])
    usable = motif_table[motif_table["motif"].isin(motifs)]
    if usable.empty:
        raise ValueError(
            f"The rankings hold no motif of `motif_table`. They have motifs such as {examples(motifs)}, and "
            f"`motif_table` has {examples(motif_table['motif'])}. Provide files of the same version of one motif "
            f"collection."
        )
    if not factors.isin(usable["TF"]).any():
        raise ValueError(
            f"The rankings hold no motif of the {len(factors)} factors that are used. `motif_table` has factors such "
            f"as {examples(usable['TF'])}, and the assay has {examples(factors)}. Provide the table of the same "
            f"species."
        )
    logger.info(
        f"The rankings hold {len(ranked)} of the {len(targets)} genes that networks are fitted for, and only these "
        f"can become targets. They hold a motif of {usable['TF'].nunique()} of the {motif_table['TF'].nunique()} "
        f"factors in `motif_table`, which should be nearly all if the files are of the same version."
    )
    content = {}
    for database in databases:
        with open(database.path, "rb") as file:
            content[database.name] = hashlib.file_digest(file, "sha256").hexdigest()
    rows = digest(pd.util.hash_pandas_object(motif_table, index=False))
    return databases, usable, ranked, {"rankings": content, "motif_table": rows}


def fit_networks(
    assay: RNAassay,
    stored: zarr.Group,
    genes: pd.DataFrame,
    cells: list[np.ndarray],
    seeds: list[int],
    nthreads: int,
) -> None:
    """Finds the factors whose raw counts help to predict those of each target gene, in each selection of cells.

    The links of a factor and a target, by their positions in the assay, are stored as `fit_0`, `fit_1` and so on.
    Networks that are stored already are used again if they were made from the same cells, genes and seed.

    Args:
        assay: The assay whose counts are used.
        stored: The group that holds the networks.
        genes: The genes of the networks, from `genes_to_fit`.
        cells: Positions of the cells of each network.
        seeds: The seed of each network.
        nthreads: Number of threads that read the counts and fit genes.
    """
    from cytearc.regulons import infer_grn

    inputs = [
        {
            "cells": digest(x),
            "targets": digest(genes.index[genes["is_target"]]),
            "tfs": digest(genes.index[genes["is_tf"]]),
            "random_seed": seed,
        }
        for x, seed in zip(cells, seeds)
    ]
    missing = [
        i
        for i, asked in enumerate(inputs)
        if reusable_result(stored, f"fit_{i}", asked) is None
    ]
    if len(missing) < len(cells):
        logger.info(
            f"Using {len(cells) - len(missing)} networks that are stored in {stored.path}"
        )
    if not missing:
        return
    # Read together, since the cells of one network are spread over all chunks
    read = np.unique(np.concatenate([cells[i] for i in missing]))
    counts = show_dask_progress(
        assay.rawData[:, genes.index.to_numpy()][read, :].astype(np.float32),
        "Reading the counts of the drawn cells",
        nthreads,
    )
    names = genes["name"].to_numpy()
    targets = names[genes["is_target"]]
    position = pd.Series(genes.index, index=names)
    for i in missing:
        title = f"Fitting network {i + 1} of {len(cells)}"
        with tqdmbar(total=len(targets), desc=title) as bar, cytearc_output():
            links = infer_grn(
                counts[np.searchsorted(read, cells[i])],
                names,
                names[genes["is_tf"]],
                targets=targets,
                seed=seeds[i],
                nthreads=nthreads,
                progress=lambda done, _: bar.update(done - bar.n),
            )
        columns = {
            "tf_index": position[links["TF"]],
            "target_index": position[links["target"]],
            "importance": links["importance"],
            "correlation": links["correlation"],
        }
        with new_result(stored, f"fit_{i}", inputs[i]) as fit:
            for name, values in columns.items():
                create_zarr_obj_array(fit, name, values.to_numpy(), values.dtype)


def supported_targets(
    assay: RNAassay,
    fit: Any,
    databases: list,
    motif_table: pd.DataFrame,
    ranked: pd.Series,
    nthreads: int,
) -> pd.DataFrame:
    """Returns the targets of each factor that a motif of the factor supports, in the network that `fit` holds.

    Only the genes in `ranked` can be targets. CyteArc would drop a whole group of targets if a fifth of it had no
    rank.
    """
    from cytearc.regulons import (
        modules_from_adjacencies,
        prune_modules,
        regulons_from_motifs,
    )

    names = assay.feats.fetch_all("names").astype(str)
    links = pd.DataFrame(
        {
            "TF": names[fit["tf_index"][:]],
            "target": names[fit["target_index"][:]],
            "importance": fit["importance"][:],
            "correlation": fit["correlation"][:],
        }
    )
    links = links[links["target"].isin(ranked)]
    with cytearc_output():
        motifs = prune_modules(
            modules_from_adjacencies(links), databases, motif_table, nthreads=nthreads
        )
    return regulons_from_motifs(motifs)


def recurring_targets(networks: list[pd.DataFrame]) -> pd.DataFrame:
    """Returns the targets that a factor has in at least half of the networks, the strongest first.

    Two networks or more must have a target, unless there is only one. `weight` is the mean weight in the networks
    that have the target, and `votes` is the number of them.

    Raises:
        ValueError: If there are none.
    """
    targets = (
        pd.concat([x for x in networks if len(x)] or networks)
        .groupby(["source", "TF", "target"])["weight"]
        .agg(weight="mean", votes="size")
        .reset_index()
    )
    needed = min(len(networks), max(2, (len(networks) + 1) // 2))
    targets = targets[targets["votes"] >= needed]
    if targets.empty:
        raise ValueError(
            f"No target of a factor is supported by a motif in {needed} of the {len(networks)} networks, which have "
            f"{', '.join(str(len(x)) for x in networks)} such targets. The log tells how many of the genes are ranked "
            f"and how many of the factors have a motif. If these are few, use motif files that fit the data better. "
            f"Otherwise, use more genes or more cells."
        )
    return targets.sort_values(
        ["source", "weight", "target"], ascending=[True, False, True], ignore_index=True
    )
