# Model Validation Suite with Regularization Experiments

Files
- `regularization_suite.py`: full pipeline (split, baseline, dropout, L2, early stopping, plots, test evaluation)
- `heart_disease_dataset.csv`: dataset (3,069 rows, target `heart_disease`)
- `report_heart.md`: findings report
- `outputs/`: learning curves, validation comparison, test summary (mean over 3 seeds) and per-seed results

Run
```
pip install torch scikit-learn matplotlib pandas
python regularization_suite.py --csv heart_disease_dataset.csv --target heart_disease --seeds 3
```
Takes roughly 8-10 minutes on CPU. Results are written to `outputs/`. Small numeric differences between machines are normal.
