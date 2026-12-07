"""Species / data compatibility check (DECISIONS 1.9, design v2 section 5.2).

Verdict from the number of **usable training positives**: mapped training positives present in the feature matrix with
average correlation >= ``min_avg_corr``. poor (< ``min_train_positives``, default 500): stop unless overridden;
reduced (between); good (> ``good_train_positives``, default 1,000). A warning is given when the usable test positives
are below ``min_test_positives`` (200). Prior coverage of the candidate pairs is reported separately (not part of the verdict).
"""

from __future__ import annotations

import pandas as pd

#: Common mammals (NCBI taxonomy IDs); other species get a "check case by case" note.
KNOWN_MAMMALS = {9606: "human", 10090: "mouse", 10116: "rat", 9913: "cattle", 9823: "pig", 9544: "rhesus macaque",
                 9598: "chimpanzee", 9615: "dog", 9685: "cat", 9796: "horse", 9986: "rabbit", 10029: "Chinese hamster",
                 9940: "sheep", 13616: "opossum"}

#: stem.MAP (mouse ESC, 3 experiments) reference values for the report.
MOUSE_REFERENCE = {
    "species_taxid": 10090,
    "feature_matrix_proteins": 14896,
    "proteins_with_ortholog_share": 0.913,
    "candidate_pairs": 96618838,
    "pairs_with_humap3_score_share": 18959664 / 96618838,
    "usable_train_positives": 1452,
    "train_negatives_in_matrix": 8827,
    "test_positives_in_matrix": 2519,
    "train_complexes": 378,
    "test_complexes": 378,
}


def assess(*, species_taxid, n_proteins, n_proteins_with_ortholog, n_pairs, prior_coverage: dict, bench_counts: pd.DataFrame,
           complex_counts: pd.DataFrame, min_train_positives=500, good_train_positives=1000, min_test_positives=200,
           mammal: bool | None = None) -> dict:
    """Return the compatibility report (dict) with a ``verdict`` of 'good', 'reduced' or 'poor'."""
    last = bench_counts.iloc[-1]
    in_matrix = bench_counts.loc["in feature matrix"]
    usable_pos = int(last["train_pos"])
    if usable_pos < min_train_positives:
        verdict = "poor"
    elif usable_pos <= good_train_positives:
        verdict = "reduced"
    else:
        verdict = "good"
    warnings = []
    if int(in_matrix["test_pos"]) < min_test_positives:
        warnings.append(f"only {int(in_matrix['test_pos'])} test positives in the feature matrix (< {min_test_positives}): "
                        "pair-level evaluation will be noisy")
    if mammal is None:
        mammal = True if species_taxid in KNOWN_MAMMALS else None
    if mammal is False:
        warnings.append("non-mammalian species: hu.MAP priors and the human benchmark may transfer poorly; check the results case by case")
    elif mammal is None:
        warnings.append(f"taxid {species_taxid} is not in the known-mammal list: the pipeline was validated on mammals; check the results case by case")
    rep = {
        "species_taxid": species_taxid,
        "verdict": verdict,
        "usable_train_positives": usable_pos,
        "train_negatives_in_matrix": int(in_matrix["train_neg"]),
        "test_positives_in_matrix": int(in_matrix["test_pos"]),
        "test_negatives_in_matrix": int(in_matrix["test_neg"]),
        "feature_matrix_proteins": int(n_proteins),
        "proteins_with_ortholog_share": n_proteins_with_ortholog / n_proteins if n_proteins else 0.0,
        "candidate_pairs": int(n_pairs),
        "pairs_with_humap3_score_share": prior_coverage.get("share_with_score"),
        "train_complexes": int(complex_counts.loc["train", "mapped"]),
        "test_complexes": int(complex_counts.loc["test", "mapped"]),
        "warnings": warnings,
    }
    return rep


def report_table(rep: dict) -> pd.DataFrame:
    """Side-by-side table: this run vs the stem.MAP mouse reference."""
    rows = [k for k in MOUSE_REFERENCE if k != "species_taxid" and k in rep]

    def fmt(k, v):
        if v is None:
            return "-"
        return f"{v:.1%}" if k.endswith("_share") else f"{int(v):,}"

    return pd.DataFrame({"this run": [fmt(k, rep[k]) for k in rows],
                         "stem.MAP (mouse)": [fmt(k, MOUSE_REFERENCE[k]) for k in rows]}, index=rows)


class IncompatibleData(RuntimeError):
    pass


def check(rep: dict, override: bool = False) -> None:
    """Raise ``IncompatibleData`` on a 'poor' verdict unless ``override``."""
    if rep["verdict"] == "poor" and not override:
        raise IncompatibleData(
            f"Only {rep['usable_train_positives']} usable training positives (need >= 500). The model would have too few "
            "examples to learn from. Set override_compatibility=True to continue anyway.")
