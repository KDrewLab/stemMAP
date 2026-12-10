"""Clustering sweep: thresholds, ClusterOne + MCL runs and the clique metric (design v2 section 7, DECISIONS 1.5 / 1.6).

The clustering and the metric are Kevin Drew's Python 3 ``protein_complex_maps`` (``py3-migration``), called unchanged:

- ``protein_complex_maps.clustering.network_clustering`` (ClusterOne, then MCL on each ClusterOne cluster, then
  ``trim2threshold``) and ``protein_complex_maps.preprocessing_util.complexes.complex_merge --merge_threshold 1.0``
  (exact duplicates removed), one subprocess per combination, as the 2024 sweep;
- ``protein_complex_maps.evaluation.psweep_comparison.compare2goldstandard`` with ``--normalize_by_combinations``
  defaults (10,000 samples, pseudocount 1): weighted clique precision / recall against the training complexes.

Differences from the 2024 run (decided 2026-12-08, arajar4):

- **Thresholds** are fractions of the ``>= network_min_score`` network (default: 12 of the 21 published values), because each
  model spreads its scores differently; explicit score thresholds are still accepted.
- **Input network per run** = only the pairs with score >= that run's threshold. ``network_clustering.py`` itself gives
  ClusterOne only those pairs and treats lower or missing scores as 0 in the MCL and trim steps, so clusters should be
  identical to passing the whole network (checked in B6.3 against the published ii52 / ii1058; if they differ, pass the
  whole network with ``filter_network=False``).
- **Metric** is seeded: the subprocess fixes ``PYTHONHASHSEED`` (set iteration order) and seeds ``random`` and
  ``numpy.random``, so a rerun gives the same numbers. Unseeded 2024 values vary by about +-0.005-0.007 in recall.

Each combination writes its own folder with a ``result.json`` at the end, so an interrupted sweep resumes where it stopped.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

CLUSTERING_MODULE = "protein_complex_maps.clustering.network_clustering"
MERGE_MODULE = "protein_complex_maps.preprocessing_util.complexes.complex_merge"

METRIC_KEYS = ("weighted_clique_precision", "weighted_clique_recall", "precision_measure", "recall_measure",
               "totalClusters", "totalProteins", "numOfClusters", "grand_f1score")

# Runs inside a fresh interpreter: PYTHONHASHSEED must be set before Python starts to fix set iteration order.
_METRIC_CODE = r"""
import sys, json, random
import numpy as np
cluster_file, gs_file, seed, samples = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
random.seed(seed); np.random.seed(seed)
from protein_complex_maps.evaluation import psweep_comparison as ps
gs = [l.split() for l in open(gs_file) if l.split()]
r = ps.compare2goldstandard({"cluster_filename": cluster_file, "gs_boot_iteration": 1, "gs_complexes": gs,
                             "ex_complexes": [], "id_delimin": "ii", "short_name": "run", "samples": samples,
                             "exact": False, "max_clique": None, "pseudocount": 1, "normalize_by_combinations": True})
keys = %r
def conv(v):
    if isinstance(v, (list, tuple)):
        return [conv(x) for x in v]
    if v is None:
        return None
    return float(v)
print("METRIC_JSON " + json.dumps({k: conv(r[k]) for k in keys}))
""" % (METRIC_KEYS,)


# ------------------------------------------------------------------------------------------------------------------
# Network and thresholds
# ------------------------------------------------------------------------------------------------------------------

def read_network_scores(path) -> np.ndarray:
    """Scores (3rd column) of a ``.pairsWprob`` network, in file order; checks that the file is sorted high to low."""
    scores = pd.read_csv(path, sep=r"\s+", header=None, usecols=[2], engine="c", dtype={2: np.float64})[2].to_numpy()
    if len(scores) and np.any(np.diff(scores) > 0):
        raise ValueError(f"{path}: scores must be sorted from high to low (as written by training.write_pairs_wprob)")
    return scores


def threshold_for_fraction(scores_desc: np.ndarray, fraction: float) -> float:
    """Score of the pair at rank round(fraction x N): keeping pairs >= it keeps that share of the network (plus ties)."""
    if not 0 < fraction <= 1:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    n = len(scores_desc)
    k = min(n, max(1, int(round(fraction * n))))
    return float(scores_desc[k - 1])


def n_pairs_at_or_above(scores_desc: np.ndarray, threshold: float) -> int:
    return int(np.searchsorted(-scores_desc, -threshold, side="right"))


def plan(scores_desc: np.ndarray, cfg: dict) -> pd.DataFrame:
    """One row per clustering run: ii, threshold, fraction requested / kept, pairs, ClusterOne and MCL settings."""
    n = len(scores_desc)
    rows = []

    def add(threshold, fraction, density, overlap, inflation, source):
        rows.append({"threshold": threshold, "fraction_requested": fraction,
                     "n_pairs": n_pairs_at_or_above(scores_desc, threshold), "density": float(density),
                     "overlap": float(overlap), "inflation": float(inflation), "source": source})

    if cfg.get("sweep_thresholds"):
        levels = [(float(t), None) for t in cfg["sweep_thresholds"]]
    else:
        levels = [(threshold_for_fraction(scores_desc, f), float(f)) for f in cfg["sweep_fractions"]]
    for thr, fr in levels:
        for infl in cfg["mcl_inflations"]:
            add(thr, fr, cfg["clusterone_density"], cfg["clusterone_max_overlap"], infl, "sweep")
    for c in cfg.get("clustering_combinations") or []:
        if isinstance(c, dict):
            fr = c.get("fraction")
            thr = threshold_for_fraction(scores_desc, fr) if fr is not None else float(c["threshold"])
            add(thr, fr, c["density"], c["overlap"], c["inflation"], "extra")
        else:
            add(float(c[0]), None, c[1], c[2], c[3], "extra")
    df = pd.DataFrame(rows)
    df = df.drop_duplicates(["threshold", "density", "overlap", "inflation"]).reset_index(drop=True)
    df.insert(0, "ii", range(len(df)))
    df["fraction_kept"] = df["n_pairs"] / n
    return df


def threshold_table(plan_df: pd.DataFrame, n_network: int) -> pd.DataFrame:
    """Preview shown before clustering: one row per threshold with its score cutoff and network size."""
    t = (plan_df.groupby("threshold", sort=False)
         .agg(fraction_requested=("fraction_requested", "first"), n_pairs=("n_pairs", "first"),
              runs=("ii", "size")).reset_index())
    t["fraction_kept"] = t["n_pairs"] / n_network
    return t.sort_values("threshold", ascending=False).reset_index(drop=True)


def write_threshold_network(network_path, threshold: float, out_path) -> int:
    """Copy the leading pairs with score >= threshold (the network is sorted high to low). Returns the pair count."""
    out_path = Path(out_path)
    tmp = out_path.with_name(out_path.name + ".partial")
    n = 0
    with open(network_path) as src, open(tmp, "w") as dst:
        for line in src:
            parts = line.split()
            if len(parts) < 3:
                continue
            if float(parts[2]) < threshold:
                break
            dst.write(line)
            n += 1
    tmp.replace(out_path)
    return n


# ------------------------------------------------------------------------------------------------------------------
# One clustering run
# ------------------------------------------------------------------------------------------------------------------

def _env(seed: int) -> dict:
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = str(seed)
    return env


def read_clusters(path) -> list:
    with open(path) as fh:
        return [line.split() for line in fh if line.split()]


def cluster_sets(path) -> set:
    """Clusters as a set of frozensets (line order and member order ignored)."""
    return {frozenset(c) for c in read_clusters(path)}


def run_combination(row, network_file, out_dir, *, clusterone_jar, mcl_bin, seed: int = 42, python=None,
                    trim2threshold: bool = True) -> dict:
    """ClusterOne + MCL (``network_clustering``) and duplicate removal (``complex_merge``) for one row of ``plan``.

    Writes ``<out_dir>/ii<N>/clusters.ii<N>.txt`` (raw), ``clusters.ii<N>.nr.txt`` (non-redundant) and ``run.log``.
    """
    python = python or sys.executable
    ii = int(row["ii"])
    d = Path(out_dir) / f"ii{ii}"
    d.mkdir(parents=True, exist_ok=True)
    raw = d / f"clusters.ii{ii}.txt"
    nr = d / f"clusters.ii{ii}.nr.txt"
    cmd = [python, "-m", CLUSTERING_MODULE, "--input_network", str(network_file), "--output_file", str(d / "clusters.txt"),
           "--ppi_threshold_score", repr(float(row["threshold"])), "--clusterone_jar", str(clusterone_jar),
           "--clusterone_size", "2", "--clusterone_density", str(row["density"]),
           "--clusterone_max_overlap", str(row["overlap"]), "--clusterone_seed_method", "nodes",
           "--mcl_bin", str(mcl_bin), "--mcl_inflation", str(row["inflation"]),
           "--twostep_combination", "clusterone", "mcl", "--starting_id_num", str(ii), "--random_seed", str(seed),
           "--procs", "1", "--temp_dir", str(d / "tmp")]
    if not trim2threshold:
        raise NotImplementedError("network_clustering.py has trim2threshold always on (store_true with default True)")
    t0 = time.time()
    with open(d / "run.log", "w") as log:
        log.write(" ".join(cmd) + "\n")
        log.flush()
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=_env(seed), check=True)
        if not raw.exists():
            raise RuntimeError(f"ii{ii}: network_clustering wrote no cluster file; see {d / 'run.log'}")
        merge = [python, "-m", MERGE_MODULE, "--cluster_filename", str(raw), "--output_filename", str(nr),
                 "--merge_threshold", "1.0"]
        log.write(" ".join(merge) + "\n")
        log.flush()
        subprocess.run(merge, stdout=log, stderr=subprocess.STDOUT, env=_env(seed), check=True)
    clusters = read_clusters(nr)
    return {"ii": ii, "raw_file": str(raw), "nr_file": str(nr), "clusters_raw": len(read_clusters(raw)),
            "clusters": len(clusters), "proteins": len({p for c in clusters for p in c}),
            "cluster_seconds": round(time.time() - t0, 1)}


# ------------------------------------------------------------------------------------------------------------------
# Clique metric
# ------------------------------------------------------------------------------------------------------------------

def clique_metric(cluster_file, gold_standard_file, *, seed: int = 42, samples: int = 10000, python=None) -> dict:
    """Weighted clique precision / recall of ``cluster_file`` vs ``gold_standard_file`` (seeded, reproducible)."""
    python = python or sys.executable
    if os.path.getsize(cluster_file) == 0:
        return {k: None for k in METRIC_KEYS}
    out = subprocess.run([python, "-c", _METRIC_CODE, str(cluster_file), str(gold_standard_file), str(seed),
                          str(samples)], capture_output=True, text=True, env=_env(seed))
    if out.returncode != 0:
        raise RuntimeError(f"clique metric failed for {cluster_file}:\n{out.stderr[-2000:]}")
    line = [x for x in out.stdout.splitlines() if x.startswith("METRIC_JSON ")]
    if not line:
        raise RuntimeError(f"clique metric printed no result for {cluster_file}:\n{out.stdout[-2000:]}")
    return json.loads(line[-1][len("METRIC_JSON "):])


# ------------------------------------------------------------------------------------------------------------------
# Whole sweep
# ------------------------------------------------------------------------------------------------------------------

def run_sweep(network_path, plan_df: pd.DataFrame, out_dir, gold_standard_file, *, clusterone_jar, mcl_bin,
              seed: int = 42, samples: int = 10000, filter_network: bool = True, progress: bool = True) -> pd.DataFrame:
    """Run every row of ``plan_df`` (skipping finished ones) and return the plan with cluster counts and metric."""
    out_dir = Path(out_dir)
    net_dir = out_dir / "networks"
    net_dir.mkdir(parents=True, exist_ok=True)
    results = []
    t_start = time.time()
    for k, row in plan_df.iterrows():
        res_file = out_dir / f"ii{int(row['ii'])}" / "result.json"
        if res_file.exists():
            results.append(json.loads(res_file.read_text()))
            continue
        net = Path(network_path)
        if filter_network and row["fraction_kept"] < 1.0:     # a run that keeps the whole network uses the file as is
            net = net_dir / f"network_ge_{row['threshold']!r}.pairsWprob"
            if not net.exists():
                write_threshold_network(network_path, float(row["threshold"]), net)
        res = run_combination(row, net, out_dir, clusterone_jar=clusterone_jar, mcl_bin=mcl_bin, seed=seed)
        t0 = time.time()
        res.update(clique_metric(res["nr_file"], gold_standard_file, seed=seed, samples=samples))
        res["metric_seconds"] = round(time.time() - t0, 1)
        res["input_network"] = str(net)
        res_file.write_text(json.dumps(res, indent=1))
        results.append(res)
        if progress:
            print(f"  ii{res['ii']}: threshold {row['threshold']:.6g}, inflation {row['inflation']:g} -> "
                  f"{res['clusters']:,} clusters, P {res['weighted_clique_precision']:.3f}, "
                  f"R {res['weighted_clique_recall']:.3f} ({res['cluster_seconds'] + res['metric_seconds']:.0f} s; "
                  f"{k + 1}/{len(plan_df)}, {time.time() - t_start:.0f} s total)", flush=True)
    res_df = pd.DataFrame(results)
    cols = [c for c in res_df.columns if c != "ii"]
    out = plan_df.merge(res_df[["ii"] + cols], on="ii", how="left")
    out.drop(columns=["numOfClusters"], errors="ignore").to_csv(out_dir / "sweep_results.csv", index=False)
    return out


def f_beta(precision, recall, beta: float):
    p, r = np.asarray(precision, float), np.asarray(recall, float)
    b2 = beta * beta
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((p > 0) | (r > 0), (1 + b2) * p * r / (b2 * p + r), 0.0)


def same_clusters(a, b) -> bool:
    """True if two cluster files hold the same clusters (order of lines and members ignored)."""
    return cluster_sets(a) == cluster_sets(b)


__all__ = ["read_network_scores", "threshold_for_fraction", "n_pairs_at_or_above", "plan", "threshold_table",
           "write_threshold_network", "run_combination", "clique_metric", "run_sweep", "read_clusters", "cluster_sets",
           "same_clusters", "f_beta"]
