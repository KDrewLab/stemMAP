"""Generate colab/stemMAP_complex_map_pipeline.ipynb from the cell sources below.

Edit the cells here (readable diffs), then run:
    python tools/build_notebook.py
Cells marked PENDING are filled in as the matching stemmap module is built (B1-B7).
"""

from pathlib import Path

import json
import sys

import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stemmap import config  # noqa: E402  (form defaults = the stem.MAP reproduction inputs)

FORM = config.form_defaults()

REPO = "KDrewLab/stemMAP"
BRANCH = "colab_notebook"
PCM = "git+https://github.com/KDrewLab/protein_complex_maps@py3-migration"

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text, title):
    """Code cell shown as a Colab form: only the title (and any # @param fields) is visible; double-click shows the code."""
    src = f'# @title {title} {{ display-mode: "form" }}\n' + text.strip("\n")
    cells.append(nbf.v4.new_code_cell(src, metadata={"cellView": "form"}))


def fill(text):
    """Put the Config form's default values (repr of config.form_defaults()) into the {FORM_<key>} placeholders."""
    for k, v in FORM.items():
        text = text.replace("{FORM_" + k + "}", json.dumps(v) if isinstance(v, str) else repr(v))   # Colab forms use "..."
    assert "{FORM_" not in text, "unfilled form placeholder"
    return text


def pending(step, what, title):
    code(f'print("PENDING ({step}): {what}")', title)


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

**How to use:** fill in the fields of the **Config** form, then run the cells top to bottom (Runtime → Run all).
The code of each cell is hidden; double-click a cell (or "Show code") to see it. All outputs go to a run folder on
Google Drive, so a disconnected session can resume (`resume_from`).

The Config form is **pre-filled to reproduce stem.MAP** (inputs fetched from public sources): set `run_folder` and run.
For your own data, choose `preset = custom` and replace the pre-filled inputs.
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
""", "Install packages, MCL and ClusterOne")
code("""
# Google Drive: holds the run folder (outputs, resumable stages) and, optionally, your input files.
from google.colab import drive
drive.mount("/content/drive")
""", "Mount Google Drive")

md("""
## Using your own input files

**1. Put your files on Google Drive**
- Upload your elution files (and, if you have them, your train/test pair files) to a folder in your Google Drive,
  e.g. `My Drive/complex_map_inputs/` (drive.google.com → New → File upload).
- Files someone **shared with you**: in Drive, right-click → *Organize* → *Add shortcut* → choose a folder in My Drive (otherwise
  Colab cannot see them).

**2. Get each file's path in Colab**
- Run the **Mount Google Drive** cell above and allow access.
- Open the **Files** panel (folder icon in the left sidebar) → `drive` → `MyDrive` → your folder.
- Right-click a file → **Copy path**. It looks like `/content/drive/MyDrive/complex_map_inputs/exp1.elut`.
- Paths are case-sensitive and spaces are fine; shared drives are under `/content/drive/Shareddrives/<drive name>/`.
- To list a folder: `!ls "/content/drive/MyDrive/complex_map_inputs"` in a new code cell.

**3. Fill in the Config form below**
- `preset` → **custom**.
- `run_folder` → a Drive folder for the outputs, e.g. `/content/drive/MyDrive/complex_map_runs/my_run` (created if missing).
- `elut_files` → your copied paths, **comma-separated**.
- `experiment_names` → one short name per file, same order (or empty: names are taken from the file names).
- `species_taxid` → NCBI taxonomy ID of your species (10090 mouse, 9606 human, …).
- `mapping_file` → **clear it** (the ortholog table for your species is downloaded; not needed for human).
- `feature_matrix` → **clear it** (features are computed from your elution files).
- Benchmark → keep `hu.MAP 3.0` (pre-filled stem.MAP pair files, or clear all four boxes for the hu.MAP 3.0 website files),
  **or** choose `My own pairs` and paste the paths of your four pair files (tick `pairs_are_human` if they use human UniProt IDs).
- Everything else can stay at the stem.MAP defaults. Then run the Config cell and the cells below (Runtime → Run all).

**File formats** (protein IDs are always **UniProt accessions**, e.g. `Q8WZ42`; they link your data to the ortholog table, hu.MAP 3.0
and the benchmark)

*Elution file* — required, one file per experiment
- Plain text, **tab-separated** (any extension, e.g. `.elut`, `.tsv`, `.txt`).
- **Header row**: first cell empty (or any label, ignored), then one name per fraction.
- **First column**: protein ID, one row per protein, no duplicates. No other index column.
- **Other columns**: PSM (spectral) counts per fraction, in elution order; numbers >= 0, no empty cells (use 0); at least 2 fractions.
- Optional text columns named `Gene_Name`, `GeneName`, `Gene`, `gene_name`, `genenames`, `Protein_Name` or `Description` are ignored;
  any other text column stops the run.

```
<TAB>frac_01<TAB>frac_02<TAB>frac_03<TAB>...
A0A087WPF7<TAB>1<TAB>0<TAB>2<TAB>...
P62334<TAB>0<TAB>5<TAB>11<TAB>...
```

*Pair files* — optional (benchmark), four files: train positives, train negatives, test positives, test negatives
- Plain text, **no header row**, one pair per line: two protein IDs separated by a tab or a space (extra columns are ignored).
- `hu.MAP 3.0` boxes: human IDs. `My own pairs`: your species' IDs (or human IDs with `pairs_are_human` ticked).
- Order within a pair does not matter; duplicate pairs are removed.

```
Q8C2Q3<TAB>O70133
Q9JKY5 Q8VD75
```

*Ortholog mapping file* (`mapping_file`) — optional; normally left empty (downloaded from InParanoiDB)
- **CSV** (comma-separated) with header `Group-id,Human_id,<Species>_id`; the last column is your species' ID.
- One row per one-to-one ortholog pair: each human ID and each target ID appears once. An unnamed index column is ignored.

```
Group-id,Human_id,Mouse_id
1,Q8WZ42,A2ASS6
```

*Feature matrix* (`feature_matrix`) — optional; normally left empty (computed from your elution files)
- **Parquet** file, one row per protein pair: column `ID` = the two protein IDs separated by one space (`P12345 Q67890`), plus one
  column per experiment named `pearsonR_<experiment>`; other columns are ignored.

*Benchmark complexes* — optional, via `other_settings`; default = the hu.MAP 3.0 train/test complexes
- Plain text, one complex per line, **human** protein IDs separated by spaces:
  `other_settings = {"benchmark_complex_files": {"train": "<path>", "test": "<path>"}}`.

The Config cell stops with a clear message if `feature_matrix` or `mapping_file` still hold the stem.MAP values while your own
files (or another species) are given.
""")

md("""
## 1. Config

The form is **pre-filled with the stem.MAP reproduction inputs** (`preset = reproduce_stemMAP`): to reproduce stem.MAP, only set
`run_folder` (a folder on your Google Drive) and run the cell. **For your own data**, follow *Using your own input files* above.

**Benchmark.** `hu.MAP 3.0`: the four pair boxes hold human-ID pair files that are mapped to your species (pre-filled: the stem.MAP
files); clear all four to use the hu.MAP 3.0 website files. `My own pairs`: your four pair files (in **your species' IDs**; tick
`pairs_are_human` for human UniProt IDs). Because the model's prior features come from hu.MAP 3.0, your **test** pairs that are
hu.MAP 3.0 **training** pairs and your **training** pairs that are hu.MAP 3.0 **test** pairs are removed (hu.MAP 3.0 positives and
negatives; counts shown in step 5).

`other_settings` takes any other setting as a Python dict, e.g. `{"holdout_frac": 0.2, "clique_samples": 5000}`. Two settings come
only from the reproduce preset: the extra ii52 clustering combination and the `stemMAP` ID prefix.
""")
code(fill("""
# @markdown ### Run
preset = {FORM_preset}  # @param ["custom", "reproduce_stemMAP"]
runtime_profile = "free"  # @param ["free", "pro"]
run_folder = "/content/drive/MyDrive/complex_map_runs/my_run"  # @param {type:"string"}
# @markdown ### Elution data
elut_files = {FORM_elut_files}  # @param {type:"string"}
experiment_names = {FORM_experiment_names}  # @param {type:"string"}
species_taxid = {FORM_species_taxid}  # @param {type:"string"}
# @markdown <small>10090 = mouse; 9606 = human (no ortholog mapping)</small>
mapping_file = {FORM_mapping_file}  # @param {type:"string"}
feature_matrix = {FORM_feature_matrix}  # @param {type:"string"}
min_psms = {FORM_min_psms}  # @param {type:"integer"}
poisson_iterations = {FORM_poisson_iterations}  # @param {type:"integer"}
# @markdown ### Benchmark
benchmark_source = {FORM_benchmark_source}  # @param ["hu.MAP 3.0 (default)", "My own pairs"]
# @markdown <small>Pair files — hu.MAP 3.0: human-ID files, mapped (pre-filled: stem.MAP files; clear all four = hu.MAP 3.0 website files). My own pairs: your files.</small>
train_positives = {FORM_train_positives}  # @param {type:"string"}
train_negatives = {FORM_train_negatives}  # @param {type:"string"}
test_positives = {FORM_test_positives}  # @param {type:"string"}
test_negatives = {FORM_test_negatives}  # @param {type:"string"}
pairs_are_human = {FORM_pairs_are_human}  # @param {type:"boolean"}
n_train_negatives = {FORM_n_train_negatives}  # @param {type:"integer"}
min_avg_corr = {FORM_min_avg_corr}  # @param {type:"number"}
# @markdown ### Clustering
# @markdown <small>The network holds the pairs with score >= 0.1. Empty sweep_fractions = the default sweep: 9 thresholds covering the top 0.17 % to 7.2 % of that network. To also cluster larger networks, list your own fractions up to 1.0 (= the whole >= 0.1 network); see section 10.</small>
mcl_inflations = {FORM_mcl_inflations}  # @param {type:"string"}
sweep_fractions = {FORM_sweep_fractions}  # @param {type:"string"}
# @markdown ### Run control
seed = {FORM_seed}  # @param {type:"integer"}
resume_from = {FORM_resume_from}  # @param ["none", "model", "clustering", "final"]
override_compatibility = {FORM_override_compatibility}  # @param {type:"boolean"}
other_settings = {FORM_other_settings}  # @param {type:"string"}

from stemmap import config

cfg = config.from_form(
    preset=preset, runtime_profile=runtime_profile, run_folder=run_folder,
    elut_files=elut_files, experiment_names=experiment_names, species_taxid=species_taxid,
    mapping_file=mapping_file, feature_matrix=feature_matrix, min_psms=min_psms, poisson_iterations=poisson_iterations,
    benchmark_source=benchmark_source, pairs_are_human=pairs_are_human,
    train_positives=train_positives, train_negatives=train_negatives,
    test_positives=test_positives, test_negatives=test_negatives,
    n_train_negatives=n_train_negatives, min_avg_corr=min_avg_corr,
    mcl_inflations=mcl_inflations, sweep_fractions=sweep_fractions,
    seed=seed, resume_from=resume_from, override_compatibility=override_compatibility, other_settings=other_settings)
if config.uses_stemmap_inputs(cfg):
    print("WARNING: preset is 'custom' but elut_files are still the stem.MAP files - replace the pre-filled values with your inputs.")
print(config.summary(cfg))
print("saved:", config.save_run_config(cfg, run_folder))
"""), "1. Config — pre-filled for stem.MAP; set run_folder, then run")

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
""", "2. Load elution files")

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
""", "3. Features")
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
""", "4a. Ortholog mapping")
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
""", "4b. hu.MAP 3.0 priors")
md("""
### 5. Benchmark

Known complex-forming pairs (positives) and non-interacting pairs (negatives) from the hu.MAP 3.0 Complex Portal benchmark,
split into train and test, mapped to your species — or your own pairs (`benchmark_source = My own pairs`), with the pairs
that overlap the hu.MAP 3.0 benchmark removed. Training negatives are subsampled to `n_train_negatives`.
Only pairs present in your feature matrix are used. **Training positives** whose average correlation over your experiments
is below `min_avg_corr` are removed (no co-elution evidence to learn from); use the histogram and table below to choose it.
The train/test **complexes** are used later to score the clusterings (train) and the final map (test).
""")
code("""
import json
import numpy as np
import matplotlib.pyplot as plt
from stemmap import benchmark as bm

humap3_specs = {k: bm.HUMAP3_BENCHMARK_URL.format(bm.HUMAP3_BENCHMARK_FILES[k]) for k in bm.SETS}
cx_specs = cfg["benchmark_complex_files"] or {k: bm.HUMAP3_BENCHMARK_URL.format(bm.HUMAP3_BENCHMARK_FILES[f"{k}_complexes"])
                                              for k in ("train", "test")}
complexes_h = {k: bm.load_complexes(io.resolve_input(v, cache_dir, filename=f"complexes_{k}.txt")) for k, v in cx_specs.items()}

if cfg["benchmark_source"] == "own_pairs":
    # your own pairs; hu.MAP 3.0 train/test pairs are only used to remove the overlap
    pair_lists = {k: bm.load_pairs(io.resolve_input(v, cache_dir, filename=f"own_{k}.txt"))
                  for k, v in cfg["benchmark_pair_files"].items()}
    humap3_lists = {k: bm.load_pairs(io.resolve_input(v, cache_dir, filename=f"humap3_website_{k}.txt"))
                    for k, v in humap3_specs.items()}
    humap3_keys = bm.humap3_pair_keys(humap3_lists, to_target)
    bench = bm.build(pair_lists, to_target if cfg["pairs_are_human"] else None, featmat,
                     n_train_negatives=cfg["n_train_negatives"], min_avg_corr=cfg["min_avg_corr"], seed=cfg["seed"],
                     humap3_keys=humap3_keys)
else:
    pair_specs = cfg["benchmark_pair_files"] or humap3_specs
    pair_lists = {k: bm.load_pairs(io.resolve_input(v, cache_dir, filename=f"benchmark_{k}.txt")) for k, v in pair_specs.items()}
    bench = bm.build(pair_lists, to_target, featmat, n_train_negatives=cfg["n_train_negatives"],
                     min_avg_corr=cfg["min_avg_corr"], seed=cfg["seed"])
complexes, cx_counts = bm.map_benchmark_complexes(complexes_h, to_target)

bench_dir = run_dir / "benchmark"; bench_dir.mkdir(exist_ok=True)
bench.counts.to_csv(bench_dir / "counts.csv")
if "humap3_overlap" in bench.counts.attrs:
    hu_ov = bench.counts.attrs["humap3_overlap"]
    hu_ov.to_csv(bench_dir / "humap3_overlap_removed.csv")
    print("removed because they overlap the hu.MAP 3.0 benchmark (your test vs hu.MAP 3.0 train, your train vs hu.MAP 3.0 test):")
    print(hu_ov.to_string()); print()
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
""", "5. Benchmark pairs and complexes")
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
""", "5b. Choose min_avg_corr (histogram and kept-fraction table)")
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
""", "6. Compatibility check")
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
""", "7. Train the model")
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
""", "8. Pair-level evaluation (test PR curve)")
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
""", "9. Predict all pairs and write the network")

md("# Stage 2 — Clustering")
md("""
### 10. Threshold sweep

Each run clusters the network with ClusterOne + MCL (two-stage) and scores the clusters against the **training** complexes
(weighted clique precision and recall, seeded so the numbers repeat).

- **Network:** the pairs with score >= 0.1 (`network_min_score`) from step 9.
- **Thresholds** are set as fractions of that network (`sweep_fractions`): each fraction keeps that share of the
  highest-scoring pairs, so the sweep fits any model's score scale. Each threshold is run with every MCL inflation
  (`mcl_inflations`), plus any `clustering_combinations`.
- **Default sweep:** 9 thresholds covering the top 0.17 % to 7.2 % of the network
  (`0.001695, 0.005357, 0.007747, 0.010221, 0.01581, 0.020008, 0.027324, 0.037753, 0.071881`), with MCL inflations
  1.2, 3 and 7. On the stem.MAP network, larger networks did not raise recall but took much longer to cluster.
- **To change it,** set `sweep_fractions` (and `mcl_inflations`) in the Clustering part of the Config form, e.g. add
  `0.153039, 0.257044, 1.0` to the default list to also cluster the top 15 %, the top 26 % and the whole >= 0.1 network.
- The table printed first shows each threshold's score cutoff and network size. Large networks take much longer to
  cluster (about 1 hour for 1.5 million pairs on a fast CPU).
- **Resumable:** each finished run is saved in `sweep/ii<N>/` on Drive. If the session disconnects, run the cells again
  and the sweep continues where it stopped.
""")
code("""
import os
from stemmap import sweep

sweep_dir = run_dir / "sweep"; sweep_dir.mkdir(exist_ok=True)
net_scores = sweep.read_network_scores(network_path)
sweep_plan = sweep.plan(net_scores, cfg)
sweep_plan.to_csv(sweep_dir / "plan.csv", index=False)
preview = sweep.threshold_table(sweep_plan, len(net_scores))
print(f"{len(sweep_plan)} clustering runs: {len(preview)} thresholds x MCL inflations {cfg['mcl_inflations']}"
      f" (+ extra runs from clustering_combinations)")
print(preview.round(6).to_string(index=False)); print()
if (preview["n_pairs"] > 1_000_000).any():
    print("Note: thresholds keeping more than 1 million pairs can take hours each; remove their fractions from "
          "sweep_fractions to speed the sweep up."); print()

sweep_table = sweep.run_sweep(network_path, sweep_plan, sweep_dir, bench_dir / "train_complexes.txt",
                              clusterone_jar=os.environ["CLUSTERONE_JAR"], mcl_bin=os.environ["MCL_BIN"],
                              seed=cfg["seed"], samples=cfg["clique_samples"])
sweep_cols = ["ii", "threshold", "fraction_kept", "n_pairs", "overlap", "inflation", "clusters", "proteins",
              "weighted_clique_precision", "weighted_clique_recall"]
sweep_table[sweep_cols].sort_values("weighted_clique_precision", ascending=False).round(4)
""", "10. Threshold sweep (ClusterOne + MCL)")

md("# Stage 3 — Final map")
md("""
### 11. Pick clusterings

The final map is the union of the clusterings you pick here. Usually that is one **high-precision** clustering and one
**high-recall** clustering, but you can pick more.

- **Suggestions:** the run with the best F-beta for `beta_precision` (below 1 favours precision) and for `beta_recall`
  (above 1 favours recall). The top 3 for each are printed; `*` marks runs within 0.01 of the best, which are equally good
  choices (the score of a single run varies by about that much).
- **The plot:** every run (hover over a point for its settings), the Pareto front (runs that no other run beats on
  both precision and recall), the suggestions and your picks. With the stem.MAP inputs, the stem.MAP picks are also shown.
- **`cluster_picks`:**
  - leave empty for the preset's picks: the F-beta suggestions, or with `reproduce_stemMAP` the stem.MAP picks
    (ii52 and ii1058, matched by their settings);
  - type `auto` for the F-beta suggestions;
  - or type run numbers from the plot or the table, e.g. `36, 4, 18`.
- Picks are ordered by precision. In the final map each complex is labelled with the most precise pick it came from
  (`Complex_confidence` 1 = most precise).
""")
code("""
cluster_picks = ""  # @param {type:"string"}
beta_precision = 0.5  # @param {type:"number"}
beta_recall = 2.0  # @param {type:"number"}

from stemmap import selection

P, R = selection.P, selection.R
picks_setting = selection.parse_picks(cluster_picks, cfg["cluster_picks"])
suggestions = selection.fbeta_suggestions(sweep_table, beta_precision, beta_recall)
show = ["ii", "threshold", "fraction_kept", "overlap", "inflation", "clusters", "proteins", P, R]
for side in ("precision", "recall"):
    s = suggestions[side]
    top = s["top"][show + [s["column"]]].round(4)
    top.insert(0, "", np.where(s["top"]["close_to_best"], "*", ""))
    print(f"Suggested for {side}: best {s['column']} (* = within 0.01 of the best)")
    print(top.rename(columns={P: "precision", R: "recall"}).to_string(index=False)); print()

picks = selection.resolve_picks(sweep_table, picks_setting, beta_precision, beta_recall)
print("Picked (confidence 1 = most precise):")
print(picks[["confidence", "ii", "chosen_by"] + show[1:]].rename(columns={P: "precision", R: "recall"})
      .round(4).to_string(index=False))

reference = None
if config.uses_stemmap_inputs(cfg):
    reference = {f"stem.MAP {k}": (v["precision"], v["recall"]) for k, v in config.STEMMAP_REFERENCE["picks"].items()}
sel_dir = run_dir / "selection"
selection.write_selection(sweep_table, picks, sel_dir, beta_precision=beta_precision, beta_recall=beta_recall,
                          cluster_picks=picks_setting)
fig = selection.pr_plot(sweep_table, picks, beta_precision=beta_precision, beta_recall=beta_recall, reference=reference,
                        title="Clustering runs: precision vs recall on the training complexes")
fig.write_html(sel_dir / "pr_plot.html", include_plotlyjs="cdn")
for ext in ("png", "pdf"):
    selection.pr_plot_static(sweep_table, picks, sel_dir / f"pr_plot.{ext}", beta_precision=beta_precision,
                             beta_recall=beta_recall, reference=reference)
print(f"saved: {sel_dir}")
fig.show()
""", "11. Pick clusterings")
md("### 12. Final map")
pending("B7", "stemmap.final_map: union, size filter, IDs, gene names; test evaluation", "12. Final map")
md("### 13. Cytoscape tables and exports")
pending("B7", "stemmap.final_map: edge and node tables; .pairsWprob exports", "13. Cytoscape tables and exports")
md("### 14. Outputs")
pending("B7", "zip of all outputs + run_config.json", "14. Outputs")


def check_syntax():
    """Compile every code cell (IPython % / ! lines skipped) so a broken cell fails here, not on Colab."""
    for k, c in enumerate(cells):
        if c.cell_type == "code":
            src = "\n".join("" if ln.lstrip().startswith(("%", "!")) else ln for ln in c.source.splitlines())
            compile(src, f"<cell {k}>", "exec")


def main():
    check_syntax()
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
