"""Labelled train/test pairs and complexes for training and evaluation (design v2 section 5.2, DECISIONS 1.3).

Steps (counts reported at each checkpoint, Table 1 of the methods):
1. read the human pair lists (train/test x positive/negative) and complexes;
2. subsample training negatives in human to ``n_train_negatives`` (skipped if already <= n);
3. map to the target species (pairs with an unmapped protein dropped);
4. overlap handling: duplicates removed; a positive in both train and test is kept in one set (chosen at random);
   a pair labelled both positive and negative is dropped everywhere;
5. keep pairs present in the feature matrix;
6. training positives only: keep those with average correlation over the experiments >= ``min_avg_corr``.

Own pairs (``benchmark_source='own_pairs'``): the four pair files are given by the user, normally already in the target
species' IDs (``mapping=None``: step 3 skipped). Because the prior features come from hu.MAP 3.0, step 3b removes
own **test** pairs that are hu.MAP 3.0 **training** pairs and own **training** pairs that are hu.MAP 3.0 **test** pairs
(positives and negatives of hu.MAP 3.0, unordered pairs), see ``humap3_pair_keys`` / ``remove_humap3_overlap``.

Reproduction (Erin's files + 20230828 mapping + published matrix) gives 2,767 / 9,753 / 2,782 / 237,820 after mapping,
2,487 / 8,827 / 2,519 / 216,523 in the matrix and 1,452 training positives after the filter
(``Test_training_mapped_20231027`` and ``Comparing_individual_correlation-scores_vs_labels_in_test_and_training_20240321`` notebooks).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .features import PairTable
from .orthologs import map_complexes

SETS = ("train_pos", "train_neg", "test_pos", "test_neg")

#: hu.MAP 3.0 website benchmark (default when no pair files are given).
HUMAP3_BENCHMARK_URL = "https://humap3.proteincomplexes.org/static/downloads/humap3/ComplexPortal_reduced_20230309.{}"
HUMAP3_BENCHMARK_FILES = {
    "train_pos": "train_ppis.txt", "train_neg": "neg_train_ppis.txt",
    "test_pos": "test_ppis.txt", "test_neg": "neg_test_ppis.txt",
    "train_complexes": "train.txt", "test_complexes": "test.txt",
}


def load_pairs(path) -> pd.DataFrame:
    """Two whitespace-separated protein IDs per line (no header)."""
    df = pd.read_csv(path, sep=r"\s+", header=None, usecols=[0, 1], names=["id1", "id2"], dtype=str, engine="python")
    return df


def load_complexes(path) -> list:
    """One complex per line, members separated by whitespace."""
    with open(path) as fh:
        return [line.split() for line in fh if line.strip()]


def write_complexes(complexes, path) -> None:
    with open(path, "w") as fh:
        for c in complexes:
            fh.write("\t".join(c) + "\n")


@dataclass
class Benchmark:
    """Result of ``build``: labelled feature-matrix rows and the full mapped pair lists."""

    train_rows: np.ndarray                 # row indices into the feature matrix
    train_labels: np.ndarray               # 1 / -1
    test_rows: np.ndarray
    test_labels: np.ndarray
    mapped_pairs: dict                     # set name -> DataFrame(id1, id2) in the target species, after overlap handling
    counts: pd.DataFrame                   # checkpoints x sets
    avg_corr_train: pd.DataFrame = field(default=None)   # average correlation of training pairs (for the histograms)


def _unique_pairs(df: pd.DataFrame) -> pd.DataFrame:
    a = df["id1"].astype(str).to_numpy(); b = df["id2"].astype(str).to_numpy()
    lo = np.where(a < b, a, b); hi = np.where(a < b, b, a)
    out = pd.DataFrame({"id1": lo, "id2": hi})
    out = out[out.id1 != out.id2]
    return out.drop_duplicates().reset_index(drop=True)


def _handle_overlaps(sets: dict, rng: np.random.Generator) -> tuple[dict, dict]:
    """Remove duplicates, resolve train/test positives, drop label conflicts. Returns (sets, report)."""
    sets = {k: _unique_pairs(v) for k, v in sets.items()}
    keys = {k: set(zip(v.id1, v.id2)) for k, v in sets.items()}
    pos = keys["train_pos"] | keys["test_pos"]
    neg = keys["train_neg"] | keys["test_neg"]
    conflicts = pos & neg
    both_pos = (keys["train_pos"] & keys["test_pos"]) - conflicts
    both_neg = (keys["train_neg"] & keys["test_neg"]) - conflicts
    drop = {k: set(conflicts) for k in SETS}
    for pair in sorted(both_pos):
        drop["test_pos" if rng.random() < 0.5 else "train_pos"].add(pair)
    for pair in sorted(both_neg):
        drop["test_neg" if rng.random() < 0.5 else "train_neg"].add(pair)
    out = {}
    for k, v in sets.items():
        keep = np.array([p not in drop[k] for p in zip(v.id1, v.id2)], dtype=bool)   # array: an empty list would select no columns
        out[k] = v[keep].reset_index(drop=True)
    report = {"label_conflicts_dropped": len(conflicts), "positives_in_train_and_test": len(both_pos),
              "negatives_in_train_and_test": len(both_neg)}
    return out, report


def _pair_keys(df: pd.DataFrame) -> set:
    u = _unique_pairs(df)
    return set(zip(u.id1, u.id2))


def map_pairs(df: pd.DataFrame, mapping) -> pd.DataFrame:
    """Map both IDs with ``mapping`` (dict); pairs with an unmapped protein are dropped. ``mapping=None`` = no mapping."""
    df = df[["id1", "id2"]].astype(str)
    if mapping is None:
        return df.reset_index(drop=True)
    a = df.id1.map(mapping); b = df.id2.map(mapping)
    keep = a.notna() & b.notna()
    return pd.DataFrame({"id1": a[keep].to_numpy(), "id2": b[keep].to_numpy()})


def humap3_pair_keys(humap3_pair_lists: dict, mapping) -> dict:
    """hu.MAP 3.0 benchmark pairs (human IDs; positives and negatives) mapped to the target species, as unordered pairs.

    Returns ``{"train": set, "test": set}`` of (lo, hi) tuples. ``mapping=None`` for human data.
    """
    out = {}
    for split in ("train", "test"):
        keys = set()
        for lab in ("pos", "neg"):
            keys |= _pair_keys(map_pairs(humap3_pair_lists[f"{split}_{lab}"], mapping))
        out[split] = keys
    return out


def remove_humap3_overlap(sets: dict, humap3_keys: dict) -> tuple[dict, pd.DataFrame]:
    """Remove own test pairs that are hu.MAP 3.0 training pairs, and own training pairs that are hu.MAP 3.0 test pairs.

    ``sets``: set name -> DataFrame(id1, id2) in the target species. Pairs are matched unordered. Returns the filtered
    sets and a report table (one row per set: pairs before, removed, after, and which hu.MAP 3.0 split was checked).
    """
    out, rows = {}, []
    for k in SETS:
        v = sets[k][["id1", "id2"]].astype(str).reset_index(drop=True)
        other = "test" if k.startswith("train") else "train"
        a = v.id1.to_numpy(); b = v.id2.to_numpy()
        lo = np.where(a < b, a, b); hi = np.where(a < b, b, a)
        hit = np.fromiter(((x, y) in humap3_keys[other] for x, y in zip(lo, hi)), bool, len(v))
        out[k] = v[~hit].reset_index(drop=True)
        rows.append({"set": k, "checked_against": f"hu.MAP 3.0 {other} pairs (pos + neg)",
                     "pairs": len(v), "removed": int(hit.sum()), "kept": int((~hit).sum())})
    return out, pd.DataFrame(rows).set_index("set")


def _rows_in_matrix(pairs: pd.DataFrame, featmat: PairTable, sorted_keys, order) -> np.ndarray:
    """Row indices of ``pairs`` in the feature matrix (pairs not in the matrix are skipped)."""
    prot = featmat.proteins
    ia = np.searchsorted(prot, pairs.id1.to_numpy(str)); ib = np.searchsorted(prot, pairs.id2.to_numpy(str))
    ia = np.clip(ia, 0, len(prot) - 1); ib = np.clip(ib, 0, len(prot) - 1)
    ok = (prot[ia] == pairs.id1.to_numpy(str)) & (prot[ib] == pairs.id2.to_numpy(str))
    n = np.int64(len(prot))
    lo = np.minimum(ia, ib).astype(np.int64); hi = np.maximum(ia, ib).astype(np.int64)
    k = lo[ok] * n + hi[ok]
    pos = np.searchsorted(sorted_keys, k)
    pos = np.clip(pos, 0, len(sorted_keys) - 1)
    hit = sorted_keys[pos] == k
    return np.sort(order[pos[hit]])


def average_correlation(featmat: PairTable, rows, columns=None) -> np.ndarray:
    """Mean over experiments of the correlation columns (values rounded to 4 decimals in float64, as the published matrix)."""
    cols = columns or [c for c in featmat.values.columns if c.startswith("pearsonR_")]
    v = np.round(featmat.values[cols].to_numpy()[rows].astype(np.float64), 4)
    return v.mean(axis=1)


def build(pair_lists: dict, mapping: dict, featmat: PairTable, *, n_train_negatives: int = 10000,
          min_avg_corr: float = 0.1, seed: int = 42, corr_columns=None, humap3_keys: dict | None = None) -> Benchmark:
    """Build the labelled benchmark.

    ``pair_lists``: set name -> DataFrame(id1, id2), human IDs mapped with ``mapping`` (``mapping=None``: already in
    the target species' IDs). ``humap3_keys`` (own pairs only, from ``humap3_pair_keys``): remove the hu.MAP 3.0
    overlap after mapping; the report is ``counts.attrs["humap3_overlap"]``.
    """
    rng = np.random.default_rng(seed)
    counts = {}
    sets = {k: pair_lists[k][["id1", "id2"]].astype(str).reset_index(drop=True) for k in SETS}
    counts["input (human)" if mapping is not None else "input"] = {k: len(v) for k, v in sets.items()}

    if len(sets["train_neg"]) > n_train_negatives:
        idx = rng.choice(len(sets["train_neg"]), n_train_negatives, replace=False)
        sets["train_neg"] = sets["train_neg"].iloc[np.sort(idx)].reset_index(drop=True)
    counts["after negative subsampling"] = {k: len(v) for k, v in sets.items()}

    mapped = {k: map_pairs(v, mapping) for k, v in sets.items()}
    if mapping is not None:
        counts["mapped to target"] = {k: len(v) for k, v in mapped.items()}
    humap3_report = None
    if humap3_keys is not None:
        mapped, humap3_report = remove_humap3_overlap(mapped, humap3_keys)
        counts["after removing hu.MAP 3.0 overlap"] = {k: len(v) for k, v in mapped.items()}

    mapped, overlap = _handle_overlaps(mapped, rng)
    counts["after overlap handling"] = {k: len(v) for k, v in mapped.items()}

    keys = featmat.key()
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    rows = {k: _rows_in_matrix(v, featmat, sorted_keys, order) for k, v in mapped.items()}
    counts["in feature matrix"] = {k: len(v) for k, v in rows.items()}

    avg_pos = average_correlation(featmat, rows["train_pos"], corr_columns)
    avg_neg = average_correlation(featmat, rows["train_neg"], corr_columns)
    avg_df = pd.DataFrame({"avg_corr": np.concatenate([avg_pos, avg_neg]),
                           "label": np.r_[np.ones(len(avg_pos), int), -np.ones(len(avg_neg), int)]})
    rows["train_pos"] = rows["train_pos"][avg_pos >= min_avg_corr]
    counts[f"training positives avg corr >= {min_avg_corr}"] = {k: len(v) for k, v in rows.items()}

    table = pd.DataFrame(counts).T[list(SETS)]
    table.attrs["overlap"] = overlap
    if humap3_report is not None:
        table.attrs["humap3_overlap"] = humap3_report
    return Benchmark(
        train_rows=np.r_[rows["train_pos"], rows["train_neg"]],
        train_labels=np.r_[np.ones(len(rows["train_pos"]), int), -np.ones(len(rows["train_neg"]), int)],
        test_rows=np.r_[rows["test_pos"], rows["test_neg"]],
        test_labels=np.r_[np.ones(len(rows["test_pos"]), int), -np.ones(len(rows["test_neg"]), int)],
        mapped_pairs=mapped, counts=table, avg_corr_train=avg_df)


def kept_fraction_table(avg_corr_train: pd.DataFrame, cutoffs=np.round(np.arange(0, 0.51, 0.05), 2)) -> pd.DataFrame:
    """Share of training positives and negatives kept at each average-correlation cutoff (to choose ``min_avg_corr``)."""
    pos = avg_corr_train.query("label == 1").avg_corr.to_numpy()
    neg = avg_corr_train.query("label == -1").avg_corr.to_numpy()
    return pd.DataFrame({"cutoff": cutoffs,
                         "positives_kept": [(pos >= c).sum() for c in cutoffs],
                         "positives_kept_frac": [(pos >= c).mean() if len(pos) else np.nan for c in cutoffs],
                         "negatives_above": [(neg >= c).sum() for c in cutoffs]})


def map_benchmark_complexes(complexes: dict, mapping: dict, rule: str = "all_members") -> tuple[dict, pd.DataFrame]:
    """Map train/test complexes (``{'train': [...], 'test': [...]}``); returns mapped complexes and counts."""
    out = {k: map_complexes(v, mapping, rule=rule) for k, v in complexes.items()}
    counts = pd.DataFrame({"input": {k: len(v) for k, v in complexes.items()},
                           "mapped": {k: len(v) for k, v in out.items()}})
    return out, counts
