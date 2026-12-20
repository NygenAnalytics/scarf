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
from .utils import controlled_compute, cytearc_output, logger, tqdmbar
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
        ValueError: If no factor can be used, or if `tfs` looks like the factors of another species.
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

    assay.set_feature_stats(cell_key)
    stats: Any = assay.z[assay._get_summary_stats_loc(cell_key)[1]]
    n_cells = assay.cells.active_index(cell_key).size
    is_tf &= ~repeated & (stats["normed_n"][:][valid] >= 0.01 * n_cells)
    if not is_tf.any():
        raise ValueError(
            f"Less than 1% of the {n_cells} cells of cell key '{cell_key}' have a count of any factor in `tfs`"
        )
    logger.info(
        f"Using the {is_tf.sum()} of {len(tfs)} factors in `tfs` that are valid genes of {assay.name} and that at "
        f"least 1% of the cells have a count of"
    )
    genes = pd.DataFrame(
        {"name": names, "is_tf": is_tf, "is_target": is_target & ~repeated}
    )
    return genes[genes["is_tf"] | genes["is_target"]]


def read_motif_files(
    rankings: str | os.PathLike | list,
    motif_table: str | os.PathLike | pd.DataFrame,
    genes: pd.DataFrame,
) -> tuple[list, pd.DataFrame, dict[str, Any]]:
    """Opens the files that tell which genes have which motif, and which factors bind it.

    Args:
        rankings: One ranking file of genes by motifs, or several.
        motif_table: The file that assigns motifs to factors, of which the direct annotations are used, or a table
            that CyteArc reads such a file into.
        genes: The genes of the networks, from `genes_to_fit`.

    Returns:
        The opened rankings, the table, and what tells the content of both.

    Raises:
        ValueError: If the files name other genes or factors, or if CyteArc cannot use them.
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
    for database in databases:
        n_ranked = targets.isin(database.featureNames).sum()
        if 2 * n_ranked < len(targets):
            raise ValueError(
                f"{database.name} ranks {n_ranked} of the {len(targets)} genes that networks are fitted for. It has "
                f"names such as {examples(database.featureNames)}, and the assay has {examples(targets)}. Provide "
                f"rankings of the same species, with the same kind of gene names."
            )
    # CyteArc checks the files on one module of all genes, so that its errors come before the fits
    module = {"source": "", "TF": "", "direction": "", "context": "", "weight": 1.0}
    with cytearc_output():
        prune_modules(
            pd.DataFrame({"target": targets, **module}), databases, motif_table
        )
    if not factors.isin(motif_table["TF"]).any():
        raise ValueError(
            f"`motif_table` has no motif of the {len(factors)} factors that are used. It has factors such as "
            f"{examples(motif_table['TF'])}, and the assay has {examples(factors)}. Provide the table of the same "
            f"species."
        )
    content = {}
    for database in databases:
        with open(database.path, "rb") as file:
            content[database.name] = hashlib.file_digest(file, "sha256").hexdigest()
    rows = digest(pd.util.hash_pandas_object(motif_table, index=False))
    return databases, motif_table, {"rankings": content, "motif_table": rows}


def fit_network(
    counts: np.ndarray, genes: pd.DataFrame, seed: int, nthreads: int, name: str
) -> pd.DataFrame:
    """Finds the factors whose counts help to predict those of each target gene.

    Args:
        counts: Raw counts, with a row for each cell and a column for each row of `genes`.
        genes: The genes of the network, from `genes_to_fit`.
        seed: Seeds the fit.
        nthreads: Number of threads that fit genes.
        name: What the progress bar is called.

    Returns:
        A table with one row for each link of a factor and a target, which are given by their positions in the assay.
    """
    from cytearc.regulons import infer_grn

    names = genes["name"].to_numpy()
    targets = names[genes["is_target"]]
    with tqdmbar(total=len(targets), desc=name) as bar, cytearc_output():
        links = infer_grn(
            counts,
            names,
            names[genes["is_tf"]],
            targets=targets,
            seed=seed,
            nthreads=nthreads,
            progress=lambda done, _: bar.update(done - bar.n),
        )
    position = pd.Series(genes.index, index=names)
    return pd.DataFrame(
        {
            "tf_index": position[links["TF"]].to_numpy(),
            "target_index": position[links["target"]].to_numpy(),
            "importance": links["importance"],
            "correlation": links["correlation"],
        }
    )


def fit_networks(
    assay: RNAassay,
    stored: zarr.Group,
    genes: pd.DataFrame,
    cells: list[np.ndarray],
    random_seed: int,
    nthreads: int,
) -> None:
    """Fits a network on each selection of cells, and stores its links as `fit_0`, `fit_1` and so on.

    Networks that are stored already are used again if they were made from the same cells, genes and seed.

    Args:
        assay: The assay whose counts are used.
        stored: The group that holds the networks.
        genes: The genes of the networks, from `genes_to_fit`.
        cells: Positions of the cells of each network.
        random_seed: Seeds the first network. Each network after it adds one.
        nthreads: Number of threads that fit genes.
    """
    inputs = [
        {
            "cells": digest(x),
            "targets": digest(genes.index[genes["is_target"]]),
            "tfs": digest(genes.index[genes["is_tf"]]),
            "random_seed": random_seed + i,
        }
        for i, x in enumerate(cells)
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
    counts = controlled_compute(
        assay.rawData[:, genes.index.to_numpy()][read, :].astype(np.float32),
        assay.nthreads,
    )
    for i in missing:
        links = fit_network(
            counts[np.searchsorted(read, cells[i])],
            genes,
            random_seed + i,
            nthreads,
            f"Fitting network {i + 1} of {len(cells)}",
        )
        with new_result(stored, f"fit_{i}", inputs[i]) as fit:
            for name in links:
                create_zarr_obj_array(
                    fit, name, links[name].to_numpy(), links[name].dtype
                )


def supported_targets(
    assay: RNAassay,
    fit: Any,
    databases: list,
    motif_table: pd.DataFrame,
    nthreads: int,
) -> pd.DataFrame:
    """Returns the targets of each factor that a motif of the factor supports, in the network that `fit` holds."""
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
    with cytearc_output():
        motifs = prune_modules(
            modules_from_adjacencies(links), databases, motif_table, nthreads=nthreads
        )
    return regulons_from_motifs(motifs)


def recurring_targets(networks: list[pd.DataFrame]) -> pd.DataFrame:
    """Returns the targets that a factor has in at least half of the networks, the strongest first.

    `weight` is the mean weight in the networks that have the target, and `votes` is the number of them.

    Raises:
        ValueError: If there are none.
    """
    targets = (
        pd.concat([x for x in networks if len(x)] or networks)
        .groupby(["source", "TF", "target"])["weight"]
        .agg(weight="mean", votes="size")
        .reset_index()
    )
    targets = targets[2 * targets["votes"] >= len(networks)]
    if targets.empty:
        raise ValueError(
            f"No target of a factor is supported by a motif in at least half of the {len(networks)} networks, which "
            f"have {', '.join(str(len(x)) for x in networks)} such targets. Use more genes or more cells."
        )
    return targets.sort_values(
        ["source", "weight", "target"], ascending=[True, False, True], ignore_index=True
    )
