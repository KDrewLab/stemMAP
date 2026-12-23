"""Choosing clusterings from the sweep.

The sweep table (``sweep.run_sweep``) has one row per clustering run with its weighted clique precision and recall
against the training complexes. This module

* marks the Pareto front (runs that no other run beats on both precision and recall),
* suggests runs by F-beta: ``beta_precision`` (default 0.5) favours precision, ``beta_recall`` (default 2) favours recall,
* turns the ``cluster_picks`` setting into a list of runs,
* draws the precision-vs-recall plot (interactive, with run details on hover) and
* writes the picked clusterings to ``selection/``.

``cluster_picks`` is either ``"auto"`` (the best F-beta run for each beta) or a list of picks. A pick is a run number
(the ``ii`` column) or a dict of run settings: ``fraction`` or ``threshold``, plus ``density``, ``overlap`` and
``inflation``. Any number of picks is allowed. Picks are ordered by precision, highest first; that order is their
``confidence`` level in the final map (1 = most precise pick).
"""
from __future__ import annotations

import json
import shutil
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .sweep import f_beta

P, R = "weighted_clique_precision", "weighted_clique_recall"
SETTING_KEYS = ("density", "overlap", "inflation")
HOVER_COLUMNS = ["ii", "threshold", "fraction_kept", "density", "overlap", "inflation", "clusters", "proteins", P, R]


def add_scores(table: pd.DataFrame, beta_precision: float = 0.5, beta_recall: float = 2.0) -> pd.DataFrame:
    """Copy of the sweep table with ``F<beta>`` columns and a ``pareto`` column."""
    t = table.copy()
    for b in (beta_precision, beta_recall):
        t[f"F{b:g}"] = f_beta(t[P], t[R], b)
    t["pareto"] = pareto_front(t)
    return t


def pareto_front(table: pd.DataFrame) -> pd.Series:
    """True for runs that no other run matches or beats on both precision and recall (with one strictly better)."""
    p, r = table[P].to_numpy(float), table[R].to_numpy(float)
    keep = np.ones(len(table), dtype=bool)
    for i in range(len(table)):
        better = (p >= p[i]) & (r >= r[i]) & ((p > p[i]) | (r > r[i]))
        keep[i] = not better.any()
    return pd.Series(keep, index=table.index, name="pareto")


def fbeta_suggestions(table: pd.DataFrame, beta_precision: float = 0.5, beta_recall: float = 2.0, top: int = 3,
                      tie_margin: float = 0.01) -> dict:
    """Top runs for each beta. ``close_to_best`` marks runs within ``tie_margin`` of the best F-beta: a single clique
    metric draw varies by about 0.01 between seeds, so such runs are equally good choices."""
    t = add_scores(table, beta_precision, beta_recall)
    out = {}
    for name, b in (("precision", beta_precision), ("recall", beta_recall)):
        col = f"F{b:g}"
        best = t.sort_values([col, P if name == "precision" else R], ascending=False).head(top).copy()
        best["close_to_best"] = best[col] >= best[col].iloc[0] - tie_margin
        out[name] = {"beta": b, "column": col, "best_ii": int(best["ii"].iloc[0]), "top": best}
    return out


def _matches(table: pd.DataFrame, spec: dict) -> pd.DataFrame:
    missing = [k for k in SETTING_KEYS if k not in spec]
    if missing or ("fraction" in spec) == ("threshold" in spec):
        raise ValueError(f"pick {spec} needs 'fraction' or 'threshold' (one of them) and {', '.join(SETTING_KEYS)}")
    m = np.ones(len(table), dtype=bool)
    for k in SETTING_KEYS:
        m &= np.isclose(table[k].astype(float), float(spec[k]), rtol=0, atol=1e-9)
    if "fraction" in spec:
        fr = pd.to_numeric(table.get("fraction_requested"), errors="coerce")
        m &= np.isclose(fr.astype(float), float(spec["fraction"]), rtol=0, atol=1e-9)
    else:
        m &= np.isclose(table["threshold"].astype(float), float(spec["threshold"]), rtol=0, atol=1e-12)
    return table[m]


def parse_picks(text, default):
    """Form text -> ``cluster_picks``: empty = ``default`` (the preset's picks), 'auto', or run numbers ('36, 4, 18')."""
    t = str(text or "").strip()
    if not t:
        return default
    if t.lower() == "auto":
        return "auto"
    try:
        return [int(x) for x in t.replace(";", ",").split(",") if x.strip()]
    except ValueError:
        raise ValueError(f"cluster picks {text!r}: leave empty, type auto, or give run numbers like 36, 4, 18") from None


def resolve_picks(table: pd.DataFrame, picks="auto", beta_precision: float = 0.5, beta_recall: float = 2.0):
    """Rows of the sweep table for ``picks``, ordered by precision (highest first), with ``confidence`` (1, 2, ...)
    and ``chosen_by``. Raises ValueError for a pick that matches no run or more than one run, or a repeated run."""
    t = add_scores(table, beta_precision, beta_recall)
    chosen = []
    if isinstance(picks, str):
        if picks != "auto":
            raise ValueError("cluster_picks must be 'auto' or a list of run numbers / run settings")
        sug = fbeta_suggestions(table, beta_precision, beta_recall, top=1)
        for name in ("precision", "recall"):
            ii = sug[name]["best_ii"]
            if ii not in [c[0] for c in chosen]:
                chosen.append((ii, f"best F{sug[name]['beta']:g}"))
    else:
        picks = list(picks)
        if not picks:
            raise ValueError("cluster_picks is empty: give 'auto' or at least one run")
        for pk in picks:
            if isinstance(pk, (int, np.integer)) and not isinstance(pk, bool):
                if int(pk) not in set(t["ii"].astype(int)):
                    raise ValueError(f"run {pk} is not in the sweep (runs {int(t['ii'].min())}-{int(t['ii'].max())})")
                chosen.append((int(pk), "picked by run number"))
            elif isinstance(pk, dict):
                hit = _matches(t, pk)
                if len(hit) != 1:
                    raise ValueError(f"pick {pk} matches {len(hit)} runs; it must match exactly one")
                chosen.append((int(hit["ii"].iloc[0]), "picked by settings"))
            else:
                raise ValueError(f"pick {pk!r} must be a run number or a dict of run settings")
        ids = [c[0] for c in chosen]
        dup = sorted({i for i in ids if ids.count(i) > 1})
        if dup:
            raise ValueError(f"run(s) {dup} picked more than once")
    how = dict(chosen)
    out = t[t["ii"].astype(int).isin(how)].copy()
    out["chosen_by"] = out["ii"].astype(int).map(how)
    out = out.sort_values([P, R], ascending=False).reset_index(drop=True)
    out.insert(0, "confidence", range(1, len(out) + 1))
    if len(out) == 1:
        warnings.warn("only one clustering picked: the final map will be that clustering alone", stacklevel=2)
    if len(out) > 1 and (np.diff(out[R].to_numpy(float)) < 0).any():
        warnings.warn("a more precise pick also has higher recall than a less precise one; check the picks on the plot",
                      stacklevel=2)
    return out


def pr_plot(table: pd.DataFrame, picks: pd.DataFrame | None = None, *, beta_precision: float = 0.5,
            beta_recall: float = 2.0, reference: dict | None = None, title: str = "Clustering sweep"):
    """Interactive precision-vs-recall plot (plotly). All runs, the Pareto front, the F-beta suggestions, the picks and,
    optionally, reference points (``{"label": (precision, recall)}``). Hovering a point shows the run's settings."""
    import plotly.graph_objects as go

    t = add_scores(table, beta_precision, beta_recall)
    sug = fbeta_suggestions(table, beta_precision, beta_recall, top=1)
    fcols = [f"F{beta_precision:g}", f"F{beta_recall:g}"]
    cols = [c for c in HOVER_COLUMNS if c in t.columns] + fcols
    labels = {"ii": "run", "fraction_kept": "share of network", P: "precision", R: "recall"}
    tmpl = "<br>".join(f"{labels.get(c, c)}: %{{customdata[{i}]}}" for i, c in enumerate(cols)) + "<extra></extra>"

    def data(df):
        return df[cols].round(4).to_numpy()

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t[R], y=t[P], mode="markers", name="runs", customdata=data(t), hovertemplate=tmpl,
                             marker=dict(size=9, color="#9db4cf", line=dict(width=1, color="white"))))
    front = t[t["pareto"]].sort_values(R)
    fig.add_trace(go.Scatter(x=front[R], y=front[P], mode="lines+markers", name="Pareto front", customdata=data(front),
                             hovertemplate=tmpl, line=dict(color="#3b6ea5", width=2), marker=dict(size=9, color="#3b6ea5")))
    names = {}
    for name in ("precision", "recall"):
        names.setdefault(sug[name]["best_ii"], []).append(f"best F{sug[name]['beta']:g}")
    s_ii = {k: " / ".join(v) for k, v in names.items()}
    srows = t[t["ii"].astype(int).isin(s_ii)]
    fig.add_trace(go.Scatter(x=srows[R], y=srows[P], mode="markers+text", name="F-beta suggestions",
                             text=[f"{s_ii[int(i)]} (run {int(i)})" for i in srows["ii"]], textposition="top right",
                             customdata=data(srows), hovertemplate=tmpl,
                             marker=dict(size=16, symbol="diamond-open", color="#c05a2b", line=dict(width=2.5))))
    if picks is not None and len(picks):
        fig.add_trace(go.Scatter(x=picks[R], y=picks[P], mode="markers+text", name="picked",
                                 text=[f"pick {int(c)}: run {int(i)}" for c, i in zip(picks["confidence"], picks["ii"])],
                                 textposition="bottom left", customdata=data(picks), hovertemplate=tmpl,
                                 marker=dict(size=13, symbol="star", color="#1f3b5c", line=dict(width=1, color="white"))))
    for lab, (p, r) in (reference or {}).items():
        fig.add_trace(go.Scatter(x=[r], y=[p], mode="markers+text", name=lab, text=[lab], textposition="top left",
                                 hovertemplate=f"{lab}<br>precision: {p:.4f}<br>recall: {r:.4f}<extra></extra>",
                                 marker=dict(size=11, symbol="x-thin-open", color="#555555", line=dict(width=2))))
    fig.update_layout(title=title, xaxis_title="weighted clique recall (training complexes)",
                      yaxis_title="weighted clique precision (training complexes)", template="simple_white",
                      height=560, legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0), hovermode="closest")
    fig.update_xaxes(showgrid=True, gridcolor="#eeeeee")
    fig.update_yaxes(showgrid=True, gridcolor="#eeeeee")
    return fig


def pr_plot_static(table: pd.DataFrame, picks: pd.DataFrame | None, path, *, beta_precision: float = 0.5,
                   beta_recall: float = 2.0, reference: dict | None = None):
    """The same plot as a static image (PNG or PDF, by suffix) for the outputs; runs are labelled by number."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = add_scores(table, beta_precision, beta_recall)
    sug = fbeta_suggestions(table, beta_precision, beta_recall, top=1)
    fig, ax = plt.subplots(figsize=(8, 6), dpi=150)
    ax.scatter(t[R], t[P], s=30, c="#9db4cf", edgecolors="white", linewidths=0.8, zorder=2, label="runs")
    front = t[t["pareto"]].sort_values(R)
    ax.plot(front[R], front[P], "-o", color="#3b6ea5", ms=5, lw=1.8, zorder=3, label="Pareto front")
    for _, row in t.iterrows():
        ax.annotate(str(int(row["ii"])), (row[R], row[P]), xytext=(3, 3), textcoords="offset points", fontsize=6,
                    color="#555555")
    srows = t[t["ii"].astype(int).isin({sug["precision"]["best_ii"], sug["recall"]["best_ii"]})]
    ax.scatter(srows[R], srows[P], s=140, marker="D", facecolors="none", edgecolors="#c05a2b", linewidths=2, zorder=4,
               label=f"best F{beta_precision:g} / F{beta_recall:g}")
    if picks is not None and len(picks):
        ax.scatter(picks[R], picks[P], s=150, marker="*", c="#1f3b5c", edgecolors="white", zorder=5, label="picked")
    for lab, (p, r) in (reference or {}).items():
        ax.scatter([r], [p], s=70, marker="x", c="#555555", zorder=4)
        ax.annotate(lab, (r, p), xytext=(-4, 6), textcoords="offset points", fontsize=7, ha="right", color="#555555")
    ax.set_xlabel("weighted clique recall (training complexes)")
    ax.set_ylabel("weighted clique precision (training complexes)")
    ax.grid(alpha=0.25, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return Path(path)


def write_selection(table: pd.DataFrame, picks: pd.DataFrame, out_dir, *, beta_precision: float = 0.5,
                    beta_recall: float = 2.0, cluster_picks="auto") -> dict:
    """Write ``selection/``: one cluster file per pick (``pick<confidence>_ii<run>.txt``), ``picks.json`` and
    ``sweep_table_scored.csv``. Returns the picks.json content."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    add_scores(table, beta_precision, beta_recall).to_csv(out_dir / "sweep_table_scored.csv", index=False)
    rows = []
    for _, r in picks.iterrows():
        dst = out_dir / f"pick{int(r['confidence'])}_ii{int(r['ii'])}.txt"
        shutil.copyfile(r["nr_file"], dst)
        rows.append({"confidence": int(r["confidence"]), "ii": int(r["ii"]), "chosen_by": r["chosen_by"],
                     "threshold": float(r["threshold"]),
                     "fraction_requested": None if pd.isna(r.get("fraction_requested")) else float(r["fraction_requested"]),
                     "density": float(r["density"]), "overlap": float(r["overlap"]), "inflation": float(r["inflation"]),
                     "clusters": int(r["clusters"]), "proteins": int(r["proteins"]), "precision": float(r[P]),
                     "recall": float(r[R]), "cluster_file": dst.name})
    info = {"cluster_picks_setting": cluster_picks, "beta_precision": beta_precision, "beta_recall": beta_recall,
            "picks": rows}
    (out_dir / "picks.json").write_text(json.dumps(info, indent=1, default=str))
    return info


__all__ = ["add_scores", "pareto_front", "fbeta_suggestions", "parse_picks", "resolve_picks", "pr_plot", "pr_plot_static",
           "write_selection"]
