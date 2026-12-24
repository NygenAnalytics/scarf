"""Contigs of a few cells, written by hand, with the labels and clonotypes that scirpy's rules give them.

Each cell is named for what it tests, and has a barcode in Cell Ranger's form. The receptor type, subtype and chain
pairing of each cell, and the clonotypes below, are derived by hand from the rules of scirpy (Sturm et al. 2020),
which CyteArc follows.
"""

import csv
from pathlib import Path

import numpy as np

BARCODES = {
    "pair": "AAACCTGAGAAACCAT-1",
    "same_pair": "AAACCTGAGAAACCGC-1",
    "synonymous_alpha": "AAACCTGAGAAACCTA-1",
    "same_beta": "AAACCTGAGAAACGAG-1",
    "near_beta": "AAACCTGAGAAAGTGG-1",
    "two_alphas": "AAACCTGAGAACAACT-1",
    "two_betas": "AAACCTGAGAACAATC-1",
    "three_alphas": "AAACCTGAGAACTCGG-1",
    "kappa": "AAACCTGAGAACTGTA-1",
    "lambda": "AAACCTGAGAAGAAGC-1",
    "t_and_b": "AAACCTGAGAAGATTC-1",
    "gamma_delta": "AAACCTGAGAAGCCCA-1",
    "unproductive": "AAACCTGAGAAGGACA-1",
}
# A cell of the store without contigs, and a barcode of the files that names no cell
WITHOUT_CONTIGS = "AAACCTGAGAAGGCCT-1"
NO_CELL = "TTTGTCATCTTTACGT-1"

GENES = {
    "TRA": ("TRAV1-2", "", "TRAJ33", "TRAC"),
    "TRB": ("TRBV20-1", "TRBD1", "TRBJ2-7", "TRBC2"),
    "IGH": ("IGHV3-23", "IGHD3-10", "IGHJ4", "IGHM"),
    "IGK": ("IGKV1-39", "", "IGKJ1", "IGKC"),
    "IGL": ("IGLV2-14", "", "IGLJ2", "IGLC2"),
    "TRG": ("TRGV9", "", "TRGJP", "TRGC1"),
    "TRD": ("TRDV2", "TRDD3", "TRDJ1", "TRDC"),
}
# Junctions as amino acids and nucleotides. The synonymous alpha differs from alpha_a in its first codon only, and
# beta_c from beta_a in one residue.
JUNCTIONS = {
    "alpha_a": ("CAVSF", "TGTGCTGTGAGCTTT"),
    "alpha_syn": ("CAVSF", "TGCGCTGTGAGCTTT"),
    "alpha_b": ("CALNF", "TGTGCTCTGAACTTT"),
    "alpha_c": ("CAMGF", "TGTGCTATGGGCTTT"),
    "beta_a": ("CASSLF", "TGTGCCAGCAGCCTGTTT"),
    "beta_b": ("CASRQF", "TGTGCCAGCCGCCAGTTT"),
    "beta_c": ("CASSPF", "TGTGCCAGCAGCCCGTTT"),
    "heavy": ("CARDYW", "TGTGCGAGAGATTACTGG"),
    "kappa": ("CQQYNF", "TGTCAGCAGTATAACTTT"),
    "lambda": ("CQSYDF", "TGTCAGTCCTATGACTTT"),
    "gamma": ("CATWDF", "TGTGCCACCTGGGACTTT"),
    "delta": ("CALGEF", "TGTGCTCTGGGGGAGTTT"),
}
# The contigs of each cell: locus, junction, UMIs and whether it is productive
CONTIGS = {
    "pair": [("TRA", "alpha_a", 5, True), ("TRB", "beta_a", 7, True)],
    "same_pair": [("TRA", "alpha_a", 4, True), ("TRB", "beta_a", 6, True)],
    "synonymous_alpha": [("TRA", "alpha_syn", 3, True), ("TRB", "beta_a", 5, True)],
    "same_beta": [("TRA", "alpha_b", 2, True), ("TRB", "beta_a", 9, True)],
    "near_beta": [("TRB", "beta_c", 4, True)],
    "two_alphas": [
        ("TRA", "alpha_c", 3, True),
        ("TRA", "alpha_a", 9, True),
        ("TRB", "beta_b", 5, True),
    ],
    "two_betas": [
        ("TRA", "alpha_c", 2, True),
        ("TRB", "beta_a", 1, True),
        ("TRB", "beta_b", 4, True),
    ],
    "three_alphas": [
        ("TRA", "alpha_a", 3, True),
        ("TRA", "alpha_b", 4, True),
        ("TRA", "alpha_c", 5, True),
        ("TRB", "beta_b", 6, True),
    ],
    "kappa": [("IGH", "heavy", 10, True), ("IGK", "kappa", 8, True)],
    "lambda": [("IGH", "heavy", 6, True), ("IGL", "lambda", 5, True)],
    "t_and_b": [("TRA", "alpha_b", 3, True), ("IGH", "heavy", 2, True)],
    "gamma_delta": [("TRG", "gamma", 3, True), ("TRD", "delta", 4, True)],
    "unproductive": [("TRB", "beta_b", 3, False)],
}
NO_CELL_CONTIGS = [("TRA", "alpha_c", 7, True), ("TRB", "beta_c", 8, True)]

# Receptor type, subtype and chain pairing of each cell
LABELS = {
    "pair": ("TCR", "TRA+TRB", "single pair"),
    "same_pair": ("TCR", "TRA+TRB", "single pair"),
    "synonymous_alpha": ("TCR", "TRA+TRB", "single pair"),
    "same_beta": ("TCR", "TRA+TRB", "single pair"),
    "near_beta": ("TCR", "TRA+TRB", "orphan VDJ"),
    "two_alphas": ("TCR", "TRA+TRB", "extra VJ"),
    "two_betas": ("TCR", "TRA+TRB", "extra VDJ"),
    "three_alphas": ("multichain", "multichain", "multichain"),
    "kappa": ("BCR", "IGH+IGK", "single pair"),
    "lambda": ("BCR", "IGH+IGL", "single pair"),
    "t_and_b": ("ambiguous", "ambiguous", "ambiguous"),
    "gamma_delta": ("TCR", "TRG+TRD", "single pair"),
    "unproductive": ("no IR", "no IR", "no IR"),
    "without_contigs": ("no IR", "no IR", "no IR"),
}
# The chains of the slots, ranked by UMIs: VJ_1, VJ_2, VDJ_1 and VDJ_2
SLOT_JUNCTIONS = {
    "two_alphas": ("alpha_a", "alpha_c", "beta_b", None),
    "two_betas": ("alpha_c", None, "beta_b", "beta_a"),
    "near_beta": (None, None, "beta_c", None),
    "t_and_b": ("alpha_b", None, "heavy", None),
}

# The cells of each clonotype of two or more cells, for each setting. The other cells with a chain are alone in theirs.
# By default, two cells share a clonotype when both arms agree, an arm agreeing when one chain of each cell is
# identical: two_alphas and two_betas share alpha_c and beta_b.
CLONOTYPES = {
    "default": [{"pair", "same_pair"}, {"two_alphas", "two_betas"}],
    "primary_only": [{"pair", "same_pair"}],
    "amino_acids": [
        {"pair", "same_pair", "synonymous_alpha"},
        {"two_alphas", "two_betas"},
    ],
    "vdj_arm": [
        {
            "pair",
            "same_pair",
            "synonymous_alpha",
            "same_beta",
            "two_alphas",
            "two_betas",
        },
        {"kappa", "lambda"},
    ],
    "one_residue_apart": [
        {
            "pair",
            "same_pair",
            "synonymous_alpha",
            "same_beta",
            "near_beta",
            "two_alphas",
            "two_betas",
        },
        {"kappa", "lambda"},
    ],
}
SETTINGS = {
    "default": {},
    "primary_only": {"dual_ir": "primary_only"},
    "amino_acids": {"sequence": "aa"},
    "vdj_arm": {"receptor_arms": "VDJ"},
    "one_residue_apart": {
        "receptor_arms": "VDJ",
        "sequence": "aa",
        "metric": "hamming",
        "max_distance": 1,
    },
}
WITH_CHAIN = [x for x, (kind, _, _) in LABELS.items() if kind != "no IR"]

CSV_COLUMNS = [
    "barcode",
    "is_cell",
    "contig_id",
    "high_confidence",
    "length",
    "chain",
    "v_gene",
    "d_gene",
    "j_gene",
    "c_gene",
    "full_length",
    "productive",
    "cdr3",
    "cdr3_nt",
    "reads",
    "umis",
    "raw_clonotype_id",
    "raw_consensus_id",
]
AIRR_COLUMNS = [
    "cell_id",
    "sequence_id",
    "productive",
    "v_call",
    "d_call",
    "j_call",
    "c_call",
    "junction",
    "junction_aa",
    "consensus_count",
    "duplicate_count",
    "is_cell",
]


def contig_rows(
    cells: dict[str, list] | None = None, unmatched: bool = False
) -> list[tuple]:
    """Returns the barcode, contig number, locus, junction, UMIs and productivity of each contig."""
    cells = CONTIGS if cells is None else cells
    rows = []
    named = [(BARCODES[x], contigs) for x, contigs in cells.items()]
    if unmatched:
        named.append((NO_CELL, NO_CELL_CONTIGS))
    for barcode, contigs in named:
        for number, (locus, junction, umis, productive) in enumerate(contigs, start=1):
            rows.append((barcode, number, locus, junction, umis, productive))
    return rows


def write_cellranger(path: Path, rows: list[tuple], extra: dict | None = None) -> Path:
    """Writes contigs as Cell Ranger 5's `filtered_contig_annotations.csv` does."""
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(CSV_COLUMNS)
        for barcode, number, locus, junction, umis, productive in rows:
            v, d, j, c = GENES[locus]
            aa, nt = JUNCTIONS[junction]
            writer.writerow(
                [
                    barcode,
                    "true",
                    f"{barcode}_contig_{number}",
                    "true",
                    500,
                    locus,
                    v,
                    d,
                    j,
                    c,
                    "true",
                    str(productive).lower(),
                    aa,
                    nt,
                    100 * umis,
                    umis,
                    "clonotype1",
                    "clonotype1_concat_ref_1",
                ]
            )
    return path


def write_airr(path: Path, rows: list[tuple]) -> Path:
    """Writes contigs as Cell Ranger 5's `airr_rearrangement.tsv` does, which has no locus field."""
    with open(path, "w") as handle:
        handle.write("\t".join(AIRR_COLUMNS) + "\n")
        for barcode, number, locus, junction, umis, productive in rows:
            v, d, j, c = GENES[locus]
            aa, nt = JUNCTIONS[junction]
            fields = [
                barcode,
                f"{barcode}_contig_{number}",
                "T" if productive else "F",
                v,
                d,
                j,
                c,
                nt,
                aa,
                100 * umis,
                umis,
                "T",
            ]
            handle.write("\t".join(map(str, fields)) + "\n")
    return path


def cell_ids(names=None) -> list[str]:
    """The IDs of the cells, in another order than the files, and the cell without contigs."""
    names = list(LABELS) if names is None else names
    ids = [BARCODES.get(x, WITHOUT_CONTIGS) for x in names]
    return list(np.random.default_rng(3).permutation(ids))


def name_of(barcode: str) -> str:
    """The name of the cell that a cell ID, with or without a prefix or a suffix, names."""
    for name, known in [*BARCODES.items(), ("without_contigs", WITHOUT_CONTIGS)]:
        if known in barcode:
            return name
    raise KeyError(barcode)
