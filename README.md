# CSE382-ML-Project 


## Classification model 3, PCA and LDA (Person B)

Run from the project root with the virtual environment active:

```
python -m src.classification_model3 --model hgb
python -m src.pca_analysis
python -m src.lda_analysis
```

Results and plots are written to `outputs/phase2/`. Fitted models are saved to `artifacts/` (local only, not committed).

## Clustering (Person E)

From the project root, with the project environment active:

```powershell
python -m pip install -r requirements.txt
python -m src.clustering.clustering_phase2
python -m src.clustering.clustering_phase2 --view
```

The training command uses `data/H2_cleaned_deduplicated.csv` (52,145 bookings).
The view command reads the saved comparison in `outputs/clustering/phase2/`.
That directory includes the search results, assignments, cluster profiles,
and two types of DBSCAN PCA plots. The `*_sample_fit.png` plots come from
separate 3,000-row visualization fits. The other DBSCAN PCA plots display
labels from the full-data models. Numerical results use the full-data
models. To build the figures and tables from six saved fits, run
`python -m src.clustering.clustering_phase2 --collect`.
The [Milestone 2 clustering report](docs/clustering_phase2.md) lists the six
independent model commands. Keep `artifacts/` local and exclude it from the
submission ZIP.
