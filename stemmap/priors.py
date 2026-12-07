"""hu.MAP 3.0 prior-weighted features (DECISIONS 1.4).

``humap3_<col> = <col> x hu.MAP 3.0 score`` for every correlation column ``<col>`` (``pearsonR_<exp>``).
Pairs with no hu.MAP score: each prior cell gets an independent uniform draw in ``random_range`` ([1e-6, 9e-6]).
Pairs with a score and correlation 0 keep 0. In the training set, priors of ``fraction`` (10 %) of the positives and,
separately, 10 % of the negatives are replaced with such draws (``replace_training_priors``).

Reproduces ``featmat_with_priors_20240129`` (product), ``Running_predictions_10_percent_randomized_priors_retrainv2_20240813``
(random fill where hu.MAP score is missing) and ``Serial_Ablation_Test_for_priors_random_small_numbers_v1_20240730``
(training replacement). The 2024 random draws were not seeded; here every draw comes from ``seed``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .features import PairTable

HUMAP3_SCORES_FILE = "humap3_all_ppis_202305.pairsWprob"


@dataclass
class MappedScores:
    """hu.MAP 3.0 scores mapped to the target species, as int64 keys of the feature matrix's protein codes."""

    keys: np.ndarray        # int64 i * n + j (i < j), codes into featmat.proteins; only pairs of proteins in the matrix
    scores: np.ndarray      # float64
    counts: dict


def load_mapped_scores(path, mapping: dict, featmat: PairTable) -> MappedScores:
    """Read hu.MAP 3.0 ``id1 id2 score`` (tab-separated, no header; ``.gz`` allowed), map both IDs, keep matrix proteins.

    ``mapping``: human ID -> target ID (identity for human data).
    """
    import pyarrow as pa
    import pyarrow.csv as pacsv

    tbl = pacsv.read_csv(str(path), read_options=pacsv.ReadOptions(column_names=["id1", "id2", "score"]),
                         parse_options=pacsv.ParseOptions(delimiter="\t"),
                         convert_options=pacsv.ConvertOptions(column_types={"id1": pa.string(), "id2": pa.string(),
                                                                            "score": pa.float64()}))
    n_input = tbl.num_rows
    prot = featmat.proteins
    n = np.int64(len(prot))
    codes = []
    mapped_both = None
    for col in ("id1", "id2"):
        arr = tbl.column(col).combine_chunks().dictionary_encode()
        dic = arr.dictionary.to_numpy(zero_copy_only=False)
        target = np.array([mapping.get(h) for h in dic], dtype=object)
        has_map = np.array([t is not None for t in target])
        tgt = np.where(has_map, target, "").astype(str)
        pos = np.clip(np.searchsorted(prot, tgt), 0, len(prot) - 1)
        in_mat = has_map & (prot[pos] == tgt)
        idx = arr.indices.to_numpy(zero_copy_only=False)
        mapped_both = has_map[idx] if mapped_both is None else (mapped_both & has_map[idx])
        codes.append(np.where(in_mat, pos, -1)[idx])
    score = tbl.column("score").to_numpy()
    del tbl
    a, b = codes
    ok = (a >= 0) & (b >= 0) & (a != b)
    lo = np.minimum(a[ok], b[ok]).astype(np.int64); hi = np.maximum(a[ok], b[ok]).astype(np.int64)
    keys = lo * n + hi
    sc = score[ok]
    # a pair listed twice (either order): keep the highest score
    order = np.lexsort((-sc, keys))
    keys, sc = keys[order], sc[order]
    first = np.r_[True, keys[1:] != keys[:-1]]
    counts = {"humap3_pairs": int(n_input), "both_proteins_mapped": int(mapped_both.sum()),
              "both_in_feature_matrix_proteins": int(ok.sum()), "duplicate_pairs_dropped": int((~first).sum())}
    return MappedScores(keys=keys[first], scores=sc[first], counts=counts)


def add_prior_features(featmat: PairTable, mapped: MappedScores, rng: np.random.Generator,
                       random_range=(1e-6, 9e-6), corr_columns=None) -> dict:
    """Add ``humap3_<col>`` columns to ``featmat.values`` (in place). Returns coverage counts."""
    cols = corr_columns or [c for c in featmat.values.columns if c.startswith("pearsonR_")]
    keys = featmat.key()
    order = np.argsort(keys, kind="stable")
    sk = keys[order]
    del keys
    pos = np.clip(np.searchsorted(sk, mapped.keys), 0, len(sk) - 1)
    hit = sk[pos] == mapped.keys
    rows = order[pos[hit]]
    del sk, order, pos
    score = np.zeros(len(featmat), dtype=np.float64)
    has = np.zeros(len(featmat), dtype=bool)
    score[rows] = mapped.scores[hit]
    has[rows] = True
    lo, hi = random_range
    n_missing = int((~has).sum())
    for c in cols:
        r = np.round(featmat.values[c].to_numpy().astype(np.float64), 4)       # as the published (4-decimal) matrix
        prior = (r * score).astype(np.float32)
        prior[~has] = rng.uniform(lo, hi, size=n_missing).astype(np.float32)   # independent draw per cell
        featmat.values[f"humap3_{c}"] = prior
        del r, prior
    return {"pairs": int(len(featmat)), "pairs_with_humap3_score": int(has.sum()), "pairs_random_fill": n_missing,
            "share_with_score": float(has.mean())}


def replace_training_priors(train: pd.DataFrame, labels, rng: np.random.Generator, fraction: float = 0.10,
                            random_range=(1e-6, 9e-6), prior_columns=None) -> tuple[pd.DataFrame, np.ndarray]:
    """Replace all prior cells of ``fraction`` of the positives and, separately, of the negatives (stratified).

    Returns (new frame, boolean mask of replaced rows). Counts per label = ``round(fraction * n)`` (as pandas ``sample(frac=)``).
    """
    cols = prior_columns or [c for c in train.columns if c.startswith("humap3_")]
    labels = np.asarray(labels)
    out = train.copy()
    replaced = np.zeros(len(out), dtype=bool)
    lo, hi = random_range
    for lab in np.unique(labels):
        idx = np.flatnonzero(labels == lab)
        k = int(round(fraction * len(idx)))
        pick = rng.choice(idx, size=k, replace=False)
        replaced[pick] = True
    for c in cols:
        v = out[c].to_numpy(dtype=np.float32, copy=True)
        v[replaced] = rng.uniform(lo, hi, size=int(replaced.sum())).astype(np.float32)
        out[c] = v
    return out, replaced
