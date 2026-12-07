"""Generate colab/stemMAP_complex_map_pipeline.ipynb from the cell sources below.

Edit the cells here (readable diffs), then run:
    python tools/build_notebook.py
Cells marked PENDING are filled in as the matching stemmap module is built (B1-B7).
"""

from pathlib import Path

import nbformat as nbf

REPO = "KDrewLab/stemMAP"
BRANCH = "colab_notebook"
PCM = "git+https://github.com/KDrewLab/protein_complex_maps@py3-migration"

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


def pending(step, what):
    code(f'print("PENDING ({step}): {what}")')


# ---------------------------------------------------------------------------------------------
md(f"""
# Protein complex map from CF-MS elution files (stem.MAP pipeline)

This notebook turns one or more co-fractionation mass spectrometry (CF-MS) experiments into a protein complex map,
following the stem.MAP methods (bioRxiv 10.64898/2026.11.04.764359):

1. **Features** — per-experiment Pearson correlation of elution profiles (Poisson-noise resampled).
2. **Priors** — hu.MAP 3.0 human pair scores mapped to your species, multiplied with the correlations.
3. **Benchmark** — labelled train/test pairs from the hu.MAP 3.0 Complex Portal benchmark, mapped to your species.
4. **Model** — a new AutoGluon classifier, trained on every run.
5. **Clustering** — ClusterOne then MCL, swept over score thresholds.
6. **Final map** — a high-precision and a high-recall clustering, merged and evaluated once on the test complexes.

**How to use:** run the cells top to bottom. Set your inputs in the **Config** cell. All outputs go to a run folder on
Google Drive, so a disconnected session can resume (`resume_from`).

To reproduce stem.MAP, set `preset = "reproduce_stemMAP"` in the Config cell — inputs are fetched from public sources.
""")

md("## 0. Setup")
code(f"""
# Installs: stemmap (this repository), the Python 3 protein_complex_maps, AutoGluon, MCL, ClusterOne.
%pip install -q "stemmap[autogluon] @ git+https://github.com/{REPO}@{BRANCH}" "protein_complex_maps @ {PCM}"
!apt-get -qq install -y mcl > /dev/null
!java -version 2>&1 | head -1
!wget -q -nc https://paccanarolab.org/static_content/clusterone/cluster_one-1.0.jar -O /content/cluster_one-1.0.jar
import os
os.environ["CLUSTERONE_JAR"] = "/content/cluster_one-1.0.jar"
os.environ["MCL_BIN"] = "/usr/bin/mcl"
""")
code("""
# Google Drive: holds the run folder (outputs, resumable stages) and, optionally, your input files.
from google.colab import drive
drive.mount("/content/drive")
""")

md("""
## 1. Config

Change the values below, then run the cell. `preset = "reproduce_stemMAP"` fills in the stem.MAP inputs and settings
(the values marked † in the design); anything you set explicitly in `overrides` wins over the preset.
""")
code("""
from stemmap import config

preset = "custom"            # "custom" or "reproduce_stemMAP"
runtime_profile = "free"     # "free" (12 GB RAM, 2 CPUs) or "pro"
run_folder = "/content/drive/MyDrive/complex_map_runs/my_run"

overrides = dict(
    # elut_files=["/content/drive/MyDrive/my_data/exp1.elut", "/content/drive/MyDrive/my_data/exp2.elut"],
    # experiment_names=["exp1", "exp2"],
    # species_taxid=10090,          # 9606 = human (no ortholog mapping)
    # min_psms=2, poisson_iterations=100,
    # min_avg_corr=0.1,
    # mcl_inflations=[1.2, 2, 5],
    # seed=42,
)

cfg = config.make_config(preset=preset, runtime_profile=runtime_profile, run_folder=run_folder, **overrides)
print(config.summary(cfg))
print("saved:", config.save_run_config(cfg, run_folder))
""")

md("""
## 2. Load elution files

Each file: tab-separated, first column protein IDs (UniProt accessions), then one column of PSM counts per fraction.
Files can be Drive paths, URLs or public Drive IDs (`drive:<id>`); remote files are cached in the run folder.
""")
code("""
from pathlib import Path
import pandas as pd
from stemmap import elut, io

run_dir = Path(cfg["run_folder"]); cache_dir = run_dir / "inputs"
if not cfg["elut_files"]:
    raise ValueError("Set elut_files in the Config cell (or use preset='reproduce_stemMAP').")
names = cfg["experiment_names"] or [elut.experiment_name(f) for f in cfg["elut_files"]]
elution = {}
for name, spec in zip(names, cfg["elut_files"]):
    path = io.resolve_input(spec, cache_dir, filename=f"{name}.elut")
    elution[name] = elut.load_elut(path)
summary = pd.DataFrame({n: elut.summarize(d, cfg["min_psms"]) for n, d in elution.items()}).T
summary
""")

md("# Stage 1 — Model")
md("""
### 3. Features

Per experiment: proteins with >= `min_psms` PSMs; Pearson correlation of every pair, averaged over
`poisson_iterations` copies of the data with Poisson noise added (seeded); rounded to 4 decimals.
Experiments are joined on the protein pair (missing = 0). With `preset='reproduce_stemMAP'` the published
stem.MAP matrix is loaded instead (`feature_matrix`). Saved as `features.parquet` in the run folder (reused on re-run).
""")
code("""
import time
from stemmap import features

feat_path = run_dir / "features.parquet"
if feat_path.exists():
    featmat = features.read_parquet(feat_path)
    print(f"reused {feat_path}")
elif cfg["feature_matrix"]:
    src = io.resolve_input(cfg["feature_matrix"], cache_dir)
    featmat = features.load_published_matrix(src, progress=True)
    featmat.values = featmat.values[[c for c in featmat.values.columns if c.startswith("pearsonR_")]]
else:
    per_exp = {}
    for name, df in elution.items():
        t0 = time.time()
        per_exp[f"pearsonR_{name}"] = features.pearson_poisson(
            df, min_psms=cfg["min_psms"], iterations=cfg["poisson_iterations"], seed=cfg["seed"])
        print(f"{name}: {len(per_exp[f'pearsonR_{name}']):,} pairs in {time.time() - t0:.0f} s")
    featmat = features.merge_experiments(per_exp)
    del per_exp
    features.write_parquet(featmat, feat_path)
print(f"feature matrix: {len(featmat):,} pairs x {featmat.values.shape[1]} experiments ({featmat.memory_mb():,.0f} MB)")
featmat.values.describe().T
""")
md("""
### 4. Orthologs and priors

**Orthologs.** hu.MAP 3.0 scores and the benchmark are human. They are mapped to your species with InParanoiDB 9,
keeping only one-to-one ortholog groups (`Inparalog-score == 1.0`; exactly one human and one target protein per group).
Human data (`species_taxid = 9606`) needs no mapping. A ready-made mapping can be given in `mapping_file`.
""")
code("""
from stemmap import orthologs

map_path = run_dir / "ortholog_mapping.csv"
if cfg["species_taxid"] == orthologs.HUMAN_TAXID:
    ortholog_map = None
    to_target = orthologs.identity_mapping(featmat.proteins)
    print("human data: no ortholog mapping")
else:
    if map_path.exists():
        ortholog_map = orthologs.load_mapping(map_path)
    elif cfg["mapping_file"]:
        ortholog_map = orthologs.load_mapping(io.resolve_input(cfg["mapping_file"], cache_dir, filename="mapping_file.csv"))
    else:
        table = orthologs.read_sqltable(orthologs.download_sqltable(cfg["species_taxid"], cache_dir))
        ortholog_map = orthologs.one_to_one_mapping(table, cfg["species_taxid"], seed_score_filter=cfg["seed_score_filter"])
    ortholog_map.to_csv(map_path, index=False)
    to_target = orthologs.as_dict(ortholog_map)
    covered = len(set(featmat.proteins) & set(to_target.values()))
    print(f"one-to-one ortholog pairs: {len(ortholog_map):,}")
    print(f"feature-matrix proteins with a human ortholog: {covered:,} of {len(featmat.proteins):,} "
          f"({covered / len(featmat.proteins):.0%})")
""")
md("""
**Priors.** hu.MAP 3.0 human pair scores, mapped to your species, are multiplied with each correlation column
(`humap3_pearsonR_<experiment> = pearsonR_<experiment> x score`). Pairs without a hu.MAP score get a tiny random value
in `prior_random_range` in each prior column (so the model cannot read "missing" as a signal).
""")
code("""
import numpy as np
from stemmap import priors

humap_path = io.resolve_input(config.HUMAP3_SCORES_URL, cache_dir)
mapped_scores = priors.load_mapped_scores(humap_path, to_target, featmat)
rng = np.random.default_rng(cfg["seed"])
prior_coverage = priors.add_prior_features(featmat, mapped_scores, rng, random_range=cfg["prior_random_range"])
print("hu.MAP 3.0:", mapped_scores.counts)
print(f"feature-matrix pairs with a hu.MAP 3.0 score: {prior_coverage['pairs_with_humap3_score']:,} of {prior_coverage['pairs']:,} "
      f"({prior_coverage['share_with_score']:.1%}; stem.MAP: 19.6%)")
del mapped_scores
""")
md("""
### 5. Benchmark

Known complex-forming pairs (positives) and non-interacting pairs (negatives) from the hu.MAP 3.0 Complex Portal benchmark,
split into train and test, mapped to your species. Training negatives are subsampled in human to `n_train_negatives`.
Only pairs present in your feature matrix are used. **Training positives** whose average correlation over your experiments
is below `min_avg_corr` are removed (no co-elution evidence to learn from); use the histogram and table below to choose it.
The train/test **complexes** are used later to score the clusterings (train) and the final map (test).
""")
code("""
import json
import numpy as np
import matplotlib.pyplot as plt
from stemmap import benchmark as bm

pair_specs = cfg["benchmark_pair_files"] or {k: bm.HUMAP3_BENCHMARK_URL.format(bm.HUMAP3_BENCHMARK_FILES[k]) for k in bm.SETS}
cx_specs = cfg["benchmark_complex_files"] or {k: bm.HUMAP3_BENCHMARK_URL.format(bm.HUMAP3_BENCHMARK_FILES[f"{k}_complexes"])
                                              for k in ("train", "test")}
pair_lists = {k: bm.load_pairs(io.resolve_input(v, cache_dir, filename=f"benchmark_{k}.txt")) for k, v in pair_specs.items()}
complexes_h = {k: bm.load_complexes(io.resolve_input(v, cache_dir, filename=f"complexes_{k}.txt")) for k, v in cx_specs.items()}

bench = bm.build(pair_lists, to_target, featmat, n_train_negatives=cfg["n_train_negatives"],
                 min_avg_corr=cfg["min_avg_corr"], seed=cfg["seed"])
complexes, cx_counts = bm.map_benchmark_complexes(complexes_h, to_target)

bench_dir = run_dir / "benchmark"; bench_dir.mkdir(exist_ok=True)
bench.counts.to_csv(bench_dir / "counts.csv")
for k, df in bench.mapped_pairs.items():
    df.to_csv(bench_dir / f"{k}_pairs.txt", sep="\\t", header=False, index=False)
for k, cx in complexes.items():
    bm.write_complexes(cx, bench_dir / f"{k}_complexes.txt")
np.savez(bench_dir / "rows.npz", train_rows=bench.train_rows, train_labels=bench.train_labels,
         test_rows=bench.test_rows, test_labels=bench.test_labels)
print("overlap handling:", bench.counts.attrs["overlap"])
print(cx_counts.to_string())
if cfg["preset"] == "reproduce_stemMAP":
    ref = config.STEMMAP_REFERENCE["benchmark_counts"]
    print("published (mapped / in matrix):", list(ref["mapped"].values()), "/", list(ref["in_matrix"].values()),
          "; training positives after filter:", ref["train_pos_after_filter"])
bench.counts
""")
code("""
# Choose min_avg_corr: average correlation of training positives vs negatives
fig, ax = plt.subplots(figsize=(7, 3.5))
a = bench.avg_corr_train
ax.hist(a.query("label == -1").avg_corr, bins=60, alpha=0.6, density=True, label="training negatives")
ax.hist(a.query("label == 1").avg_corr, bins=60, alpha=0.6, density=True, label="training positives")
ax.axvline(cfg["min_avg_corr"], color="k", ls="--", label=f"min_avg_corr = {cfg['min_avg_corr']}")
ax.set_xlabel("average Pearson correlation over experiments"); ax.set_ylabel("density"); ax.legend()
plt.show()
bm.kept_fraction_table(bench.avg_corr_train)
""")
md("""
### 6. Compatibility check

Is there enough to train on? The verdict counts the **usable training positives** (mapped, present in your data,
average correlation >= `min_avg_corr`): fewer than `min_train_positives` (500) = poor (the notebook stops unless
`override_compatibility = True`), up to `good_train_positives` (1,000) = reduced, above = good.
""")
code("""
from stemmap import compatibility

compat = compatibility.assess(
    species_taxid=cfg["species_taxid"], n_proteins=len(featmat.proteins),
    n_proteins_with_ortholog=len(set(featmat.proteins) & set(to_target.values())), n_pairs=len(featmat),
    prior_coverage=prior_coverage, bench_counts=bench.counts, complex_counts=cx_counts,
    min_train_positives=cfg["min_train_positives"], good_train_positives=cfg["good_train_positives"],
    min_test_positives=cfg["min_test_positives"])
(run_dir / "compatibility.json").write_text(json.dumps(compat, indent=2, default=float))
print(f"VERDICT: {compat['verdict'].upper()}")
for w in compat["warnings"]:
    print("warning:", w)
compatibility.check(compat, override=cfg["override_compatibility"])
compatibility.report_table(compat)
""")
md("""
### 7. Train

A new AutoGluon classifier (balanced accuracy) on the training pairs: the `pearsonR_*` and `humap3_*` columns are the
features. Before training, the prior cells of `prior_replace_fraction` of the positives and, separately, of the negatives
are replaced with tiny random values, so the model also learns to score pairs without a hu.MAP 3.0 score. The 13 base
models of the methods (`base_models`) and the 10 % holdout (`holdout_frac`) are passed explicitly. If the run folder
already holds a trained model and `resume_from` is set, that model is reused.
""")
code("""
from stemmap import training

model_dir = run_dir / "model"
if cfg["resume_from"] and (model_dir / "predictor.pkl").exists():
    predictor = training.load(model_dir)
    print("resumed: using the trained model in", model_dir)
else:
    train_df = training.training_table(featmat, bench.train_rows, bench.train_labels)
    train_df, replaced = priors.replace_training_priors(
        train_df, bench.train_labels, np.random.default_rng([cfg["seed"], 7]),
        fraction=cfg["prior_replace_fraction"], random_range=cfg["prior_random_range"])
    train_df.assign(prior_replaced=replaced).to_csv(bench_dir / "training_table.csv")
    print(f"training pairs: {len(train_df):,} ({(bench.train_labels == 1).sum():,} positives, "
          f"{(bench.train_labels == -1).sum():,} negatives); priors replaced on {replaced.sum():,} pairs")
    predictor = training.train(train_df, model_dir, seed=cfg["seed"], time_limit=cfg["autogluon_time_limit"],
                               holdout_frac=cfg["holdout_frac"],
                               hyperparameters=training.hyperparameters_for(cfg["base_models"]), verbosity=1)
    print(f"trained in {predictor.fit_seconds_:.0f} s")
model_summary = training.summary(predictor)
print(f"AutoGluon {model_summary['autogluon_version']}; rows train / validation: "
      f"{model_summary['n_train_rows']:,} / {model_summary['n_val_rows']:,} (stem.MAP: 9,251 / 1,028)")
print("model used for prediction:", model_summary["best_model"], "| ensemble weights:",
      {k: round(v, 3) for k, v in model_summary["ensemble_weights"].items()}, "(stem.MAP: LightGBM 0.667, NeuralNetTorch 0.333)")
if model_summary["base_models_missing"]:
    print("WARNING: base models that did not train (time limit or error):", model_summary["base_models_missing"])
model_summary["leaderboard"][["model", "score_val", "fit_time", "pred_time_val"]]
""")
md("""
### 8. Pair-level evaluation

Precision-recall of the model on the **test** pairs, as `prcurve.py --complete_benchmark --add_tiny_noise`
(protein_complex_maps): test pairs missing from your feature matrix count as score 0, and a tiny random value
(< 1e-6) breaks ties. Each experiment's correlation is shown for comparison. The test set is used here and in the final
map only, never to choose settings.
""")
code("""
from stemmap import evaluation

pred_dir = run_dir / "predictions"; pred_dir.mkdir(exist_ok=True)
cols = training.feature_columns(featmat.values.columns)
bc = bench.counts
n_missing = {k: int(bc.loc["after overlap handling", k] - bc.loc["in feature matrix", k]) for k in ("test_pos", "test_neg")}
ev_rng = np.random.default_rng([cfg["seed"], 8])
test_scores = training.predict_positive_proba(predictor, featmat.values.iloc[bench.test_rows][cols])
curves = {}
for name, s in [("model", test_scores)] + [(c, featmat.values[c].to_numpy()[bench.test_rows]) for c in cols
                                           if c.startswith("pearsonR_")]:
    lab, sc = evaluation.complete_test_scores(s, bench.test_labels, n_missing["test_pos"], n_missing["test_neg"], ev_rng)
    curves[name] = evaluation.pr_curve(lab, sc)
print(f"test pairs: {curves['model']['n_pos']:,} positives, {curves['model']['n_neg']:,} negatives "
      f"(of which not in the feature matrix: {n_missing['test_pos']:,} / {n_missing['test_neg']:,})")
pr_table = pd.DataFrame({k: {"average_precision": v["average_precision"], "auc": v["auc"]} for k, v in curves.items()}).T
pr_table.to_csv(pred_dir / "test_pr_summary.csv")
curves["model"]["markers"].to_csv(pred_dir / "test_pr_markers_model.csv", index=False)
evaluation.plot_pr(curves)
plt.title("Test pairs (complete benchmark)"); plt.savefig(pred_dir / "test_pr_curve.png", dpi=150, bbox_inches="tight"); plt.show()
display(pr_table)
curves["model"]["markers"]
""")
md("""
### 9. Predict

Score every pair of the feature matrix (in chunks of `predict_chunk_rows`), save all scores, and write the network:
pairs with score >= `network_min_score`, highest first, as `ID1<TAB>ID2<TAB>score` (`.pairsWprob`).
""")
code("""
import time

scores_path = pred_dir / "all_pair_scores.npy"
if cfg["resume_from"] and scores_path.exists():
    scores = np.load(scores_path)
    print("resumed: loaded the saved scores")
else:
    t0 = time.time()
    scores = training.predict_in_chunks(predictor, featmat, chunk_rows=cfg["predict_chunk_rows"])
    np.save(scores_path, scores)
    print(f"scored {len(scores):,} pairs in {time.time() - t0:.0f} s")
network_path = pred_dir / f"network_min{cfg['network_min_score']}.pairsWprob"
n_net = training.write_pairs_wprob(featmat, scores, network_path, min_score=cfg["network_min_score"])
print(f"network: {n_net:,} pairs with score >= {cfg['network_min_score']} -> {network_path}")
if cfg["preset"] == "reproduce_stemMAP":
    print(f"stem.MAP network (score >= 0.1): {config.STEMMAP_REFERENCE['network_pairs_min_0.1']:,} pairs")
pd.Series(scores).describe(percentiles=[0.5, 0.9, 0.99, 0.999]).to_frame("score")
""")

md("# Stage 2 — Clustering")
md("### 10. Threshold sweep")
pending("B6", "stemmap.sweep: ClusterOne + MCL over thresholds x inflations; clique precision/recall vs train complexes; resumable")

md("# Stage 3 — Final map")
md("### 11. Pick a high-precision and a high-recall clustering")
pending("B6", "stemmap.selection: precision-vs-recall plot, Pareto front, F-beta picks")
md("### 12. Final map")
pending("B7", "stemmap.final_map: union, size filter, IDs, gene names; test evaluation")
md("### 13. Cytoscape tables and exports")
pending("B7", "stemmap.final_map: edge and node tables; .pairsWprob exports")
md("### 14. Outputs")
pending("B7", "zip of all outputs + run_config.json")


def main():
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {
        "colab": {"provenance": [], "name": "stemMAP_complex_map_pipeline.ipynb"},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    }
    out = Path(__file__).resolve().parents[1] / "colab" / "stemMAP_complex_map_pipeline.ipynb"
    out.parent.mkdir(exist_ok=True)
    nbf.write(nb, out)
    print(f"wrote {out} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
