"""Human -> target-species ortholog mapping from InParanoiDB 9 (one-to-one groups only).

Rule (DECISIONS 1.1; reproduces the stem.MAP human-mouse mapping, 16,996 rows):
keep rows with ``Inparalog-score == 1.0``; keep groups with exactly one human and one target protein.
Optional ``seed_score_filter`` also requires ``Seed-score == 1.0`` (off by default; not used for stem.MAP).
For human data (taxid 9606) no mapping is needed: ``identity_mapping``.
"""

from __future__ import annotations

import itertools as it
from pathlib import Path

import pandas as pd

from .io import download

HUMAN_TAXID = 9606
SQLTABLE_URL = "https://inparanoidb.sbc.su.se/download/sqltable/{human}&{target}&prot"
SQLTABLE_COLUMNS = ["Group-id", "Bitscore", "Species", "Inparalog-score", "Protein-name", "Seed-score"]


def download_sqltable(target_taxid: int, cache_dir) -> Path:
    """Download the InParanoiDB 9 human-vs-target table (tab-separated, no header) once into ``cache_dir``."""
    dest = Path(cache_dir) / f"inparanoid9_sqltable_{HUMAN_TAXID}_{target_taxid}.txt"
    if not dest.exists():
        download(SQLTABLE_URL.format(human=HUMAN_TAXID, target=target_taxid), dest)
    return dest


def read_sqltable(path) -> pd.DataFrame:
    """Read an InParanoiDB table: the raw download (tab, no header) or a CSV with the standard header."""
    with open(path) as fh:
        first = fh.readline()
    if first.startswith("Group-id"):
        df = pd.read_csv(path, sep="," if "," in first else "\t")
    else:
        df = pd.read_csv(path, sep="\t", header=None, names=SQLTABLE_COLUMNS)
    missing = set(SQLTABLE_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing InParanoiDB column(s) {sorted(missing)}")
    df["Species"] = df["Species"].astype(str)
    df["Protein-name"] = df["Protein-name"].astype(str)
    return df


def one_to_one_mapping(table: pd.DataFrame, target_taxid: int, seed_score_filter: bool = False,
                       target_label: str = "Target") -> pd.DataFrame:
    """Return ``Group-id, Human_id, <target_label>_id`` for one-to-one ortholog groups (group order of the input)."""
    human, target = f"{HUMAN_TAXID}.fa", f"{target_taxid}.fa"
    t = table[table["Inparalog-score"] == 1.0]
    if seed_score_filter:
        t = t[t["Seed-score"] == 1.0]
    t = t[t["Species"].isin([human, target])]
    counts = t.groupby(["Group-id", "Species"]).size().unstack(fill_value=0)
    for sp in (human, target):
        if sp not in counts.columns:
            counts[sp] = 0
    good = counts.index[(counts[human] == 1) & (counts[target] == 1)]
    t = t[t["Group-id"].isin(good)]
    h = t[t["Species"] == human][["Group-id", "Protein-name"]].rename(columns={"Protein-name": "Human_id"})
    g = t[t["Species"] == target][["Group-id", "Protein-name"]].rename(columns={"Protein-name": f"{target_label}_id"})
    out = h.merge(g, on="Group-id", how="inner")
    order = pd.Index(table["Group-id"].unique())
    out = out.iloc[order.get_indexer(out["Group-id"]).argsort(kind="stable")].reset_index(drop=True)
    return out


def load_mapping(path) -> pd.DataFrame:
    """Read a mapping file (e.g. ``inparanoid_mapping_human_mouse_20230828.csv``: ``[index,]Group-id,Human_id,<X>_id``)."""
    df = pd.read_csv(path)
    df = df.loc[:, [c for c in df.columns if not str(c).startswith("Unnamed")]]
    if "Human_id" not in df.columns or df.shape[1] < 2:
        raise ValueError(f"{path}: expected columns Group-id, Human_id, <target>_id")
    return df


def as_dict(mapping: pd.DataFrame) -> dict:
    """Human ID -> target ID dictionary (last column is the target)."""
    target_col = [c for c in mapping.columns if c not in ("Group-id", "Human_id")][-1]
    d = dict(zip(mapping["Human_id"].astype(str), mapping[target_col].astype(str)))
    if len(d) != len(mapping):
        raise ValueError("mapping is not one-to-one (duplicated Human_id)")
    if len(set(d.values())) != len(d):
        raise ValueError("mapping is not one-to-one (duplicated target ID)")
    return d


def identity_mapping(proteins) -> dict:
    """Human data: every protein maps to itself."""
    return {str(p): str(p) for p in proteins}


def map_pairs(pairs: pd.DataFrame, mapping: dict, cols=("id1", "id2")) -> tuple[pd.DataFrame, dict]:
    """Map both IDs of each pair; pairs with an unmapped protein are dropped. Returns (mapped pairs, counts)."""
    a, b = cols
    out = pairs.copy()
    out[a] = out[a].astype(str).map(mapping)
    out[b] = out[b].astype(str).map(mapping)
    keep = out[a].notna() & out[b].notna()
    out = out[keep].reset_index(drop=True)
    return out, {"input": int(len(pairs)), "mapped": int(keep.sum()), "dropped_unmapped": int((~keep).sum())}


def map_complexes(complexes, mapping: dict, rule: str = "all_members", min_size: int = 2):
    """Map complexes (iterables of human IDs).

    ``rule='all_members'`` (default; reproduces stem.MAP's 378 train / 378 test complexes): drop a complex if any
    member is unmapped. ``rule='drop_unmapped'``: drop unmapped members and keep complexes with >= ``min_size`` members.
    """
    if rule not in ("all_members", "drop_unmapped"):
        raise ValueError("rule must be 'all_members' or 'drop_unmapped'")
    out = []
    for c in complexes:
        members = [str(p) for p in c]
        mapped = [mapping.get(p) for p in members]
        if rule == "all_members":
            if all(m is not None for m in mapped) and len(mapped) >= min_size:
                out.append(mapped)
        else:
            kept = [m for m in mapped if m is not None]
            if len(set(kept)) >= min_size:
                out.append(kept)
    return out


def complex_pairs(complexes) -> set:
    """All unordered within-complex pairs as frozensets."""
    return {frozenset(p) for c in complexes for p in it.combinations(sorted(set(c)), 2)}
