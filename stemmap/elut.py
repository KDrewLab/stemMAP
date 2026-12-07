"""Reading CF-MS elution files (proteins x fractions of PSM counts).

Matches the original reader (protein_complex_maps ``Elut.load``: ``read_table(index_col=0).astype(float)``),
with clearer errors and tolerance for known text columns such as ``Gene_Name``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

#: Text columns that may appear next to the fractions (e.g. Supplemental Table 11); dropped on load.
KNOWN_TEXT_COLUMNS = {"Gene_Name", "gene_name", "GeneName", "Gene", "genenames", "Protein_Name", "Description"}


def experiment_name(path) -> str:
    """Default experiment name: file name up to the first '.' (as the original output file names)."""
    return Path(str(path)).name.split(".")[0]


def _clean(df: pd.DataFrame, source: str) -> pd.DataFrame:
    text_cols = [c for c in df.columns if c in KNOWN_TEXT_COLUMNS]
    df = df.drop(columns=text_cols)
    bad = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    if bad:
        raise ValueError(f"{source}: non-numeric fraction column(s) {bad[:5]}; "
                         f"expected protein IDs in the first column and PSM counts in the rest")
    df.index = df.index.astype(str)
    dup = df.index[df.index.duplicated()].unique()
    if len(dup):
        raise ValueError(f"{source}: {len(dup)} duplicated protein ID(s), e.g. {list(dup[:5])}")
    if df.shape[1] < 2:
        raise ValueError(f"{source}: need at least 2 fractions, found {df.shape[1]}")
    df = df.astype(float)
    if (df.values < 0).any():
        raise ValueError(f"{source}: negative PSM counts found")
    if np.isnan(df.values).any():
        raise ValueError(f"{source}: empty cells found; fill missing PSM counts with 0")
    df.index.name = None
    return df


def load_elut(path, sep: str = "\t") -> pd.DataFrame:
    """Load one elution file: first column = protein IDs (its header is ignored), other columns = fractions."""
    df = pd.read_csv(path, sep=sep, index_col=0)
    return _clean(df, str(path))


def load_elution_workbook(path) -> tuple[dict, dict]:
    """Load an Excel workbook with one experiment per sheet (e.g. stem.MAP Supplemental Table 11).

    Each sheet: ``UniProt_ACC`` (or first column), optional ``Gene_Name``, then fractions.
    Returns ``({sheet: DataFrame}, {protein: gene name})``.
    """
    sheets = pd.read_excel(path, sheet_name=None, index_col=0)
    out, genes = {}, {}
    for name, df in sheets.items():
        for gcol in ("Gene_Name", "gene_name", "Gene"):
            if gcol in df.columns:
                genes.update({str(k): v for k, v in df[gcol].dropna().items()})
                break
        out[str(name)] = _clean(df, f"{path}[{name}]")
    return out, genes


def summarize(df: pd.DataFrame, min_psms: int = 2) -> dict:
    """Proteins, fractions and proteins passing the PSM filter (summed PSMs >= min_psms)."""
    sums = df.sum(axis=1)
    return {"proteins": int(len(df)), "fractions": int(df.shape[1]),
            f"proteins_psms_ge_{min_psms}": int((sums >= min_psms).sum()),
            "total_psms": float(sums.sum())}
