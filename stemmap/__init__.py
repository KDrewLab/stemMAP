"""stemmap: build a protein complex map from CF-MS elution files, following the stem.MAP methods.

Modules (built step by step; see colab/stemMAP_complex_map_pipeline.ipynb):
    config        settings, the ``reproduce_stemMAP`` preset, runtime profiles, published constants
    elut          read elution files                                  (B1)
    features      Poisson-resampled Pearson features, merging         (B1)
    orthologs     InParanoiDB one-to-one mapping                      (B2)
    benchmark     labelled train/test pairs and complexes             (B3)
    priors        hu.MAP 3.0 prior-weighted features                  (B4)
    compatibility species / data compatibility report                 (B4)
    training      AutoGluon training and chunked prediction           (B5)
    evaluation    pair-level precision-recall                         (B5)
    sweep         clustering sweep and clique metric (protein_complex_maps py3)  (B6)
    selection     Pareto front and F-beta picks                       (B6)
    final_map     final complex map, IDs, gene names, Cytoscape tables (B7)
"""

__version__ = "0.1.0.dev0"
