# Regularization Experiments on Heart Disease Data

**Setup.** Dataset: heart_disease_dataset.csv (3,069 rows, 16 numeric features, binary target `heart_disease`, 61% / 39% classes, no missing values). Stratified 60/20/20 train/val/test split; scaler fit on train only. Model: MLP 16→512→512→2 (ReLU), Adam lr 1e-3, batch 64, up to 200 epochs. Hyperparameters were tuned on the validation set only. Test results are the mean over 3 seeds (new split and initialization per seed). All numbers and plots come from `outputs/`.

**Selected hyperparameters:** dropout p = 0.6, L2 weight decay = 0.01, early-stopping patience = 10 (best weights restored).

## Test results (3 seeds)
| Model | Test acc | Test loss | Train-test gap | Epochs |
|---|---|---|---|---|
| Baseline | 0.579 ± 0.008 | 3.165 ± 0.115 | 0.421 | 200 |
| Dropout (0.6) | 0.580 ± 0.014 | 0.987 ± 0.030 | 0.414 | 200 |
| L2 (0.01) | 0.609 ± 0.027 | 0.728 ± 0.059 | 0.214 | 200 |
| Early stopping | 0.656 ± 0.016 | 0.626 ± 0.003 | 0.025 | 12 |
| Dropout + L2 + ES | 0.656 ± 0.005 | **0.622 ± 0.003** | **0.006** | 17 |

## Findings
- **The baseline overfits severely.** Training accuracy reaches 100% by about epoch 25 and training loss falls to ~5e-5. Validation loss is lowest at epoch ~1 and then climbs to ~3.2, and validation accuracy falls to about 58% (see `outputs/learning_curves.png`).
- **Dropout** cut test loss by about 3× (3.17 to 0.99), but accuracy and the train-test gap stayed close to the baseline's. The model still memorizes the training set and is only less overconfident.
- **L2 weight decay** helped more: the gap halved (0.42 to 0.21), accuracy rose to 61%, and test loss dropped to 0.73.
- **Early stopping** was the strongest single technique: the highest accuracy (65.6%), a near-zero gap (0.025) and low loss, using only about 12 epochs.
- **Combined** gave the best result overall: the same 65.6% accuracy, the lowest test loss (0.622), a gap of only 0.006, and the lowest variance across seeds.

## Caveats
- **The data has weak signal.** Logistic regression and random forest in 5-fold CV reach only about 63-65%, versus 61% for always predicting the majority class. Only `age` correlates meaningfully with the target (|r| = 0.29). So ~65% is close to the ceiling for this data, and the main benefit of regularization here is removing the overfitting rather than raising accuracy a lot.
- 3 seeds on a ~614-row test set is a small sample. Accuracy differences of 1-2 pp (baseline vs dropout) are not meaningful. The differences in loss and gap are large and consistent.
- Hyperparameters were tuned on a single seed using final validation loss, and the best value was at the edge of both grids (dropout 0.6, weight decay 0.01). A wider grid might do better.

## Recommendation
Use **early stopping** (optionally with dropout + L2). It gives the best accuracy and loss and the smallest generalization gap for a fraction of the training time.
