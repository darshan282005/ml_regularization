"""Model validation & regularization suite.

Trains a baseline MLP and regularized variants (dropout, L2 weight decay,
early stopping, and a combination), tunes hyperparameters on the validation
set only, then evaluates once on a held-out test set.

Usage:
    python regularization_suite.py                       # built-in digits dataset
    python regularization_suite.py --csv data.csv --target label
"""
import argparse
import copy
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn

DEVICE = "cpu"


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
@dataclass
class Splits:
    X_train: torch.Tensor
    y_train: torch.Tensor
    X_val: torch.Tensor
    y_val: torch.Tensor
    X_test: torch.Tensor
    y_test: torch.Tensor
    n_features: int
    n_classes: int


def load_raw(csv_path, target):
    if csv_path:
        df = pd.read_csv(csv_path).dropna()
        y = pd.factorize(df[target])[0]
        X = df.drop(columns=[target]).select_dtypes("number").to_numpy(dtype=np.float32)
        return X, y
    data = load_digits()
    return data.data.astype(np.float32), data.target


def make_splits(X, y, seed=0, val_size=0.2, test_size=0.2):
    """Stratified train/val/test split; the scaler is fit on train only (no leakage)."""
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=val_size / (1 - test_size), stratify=y_tmp, random_state=seed)

    scaler = StandardScaler().fit(X_train)
    to_x = lambda a: torch.tensor(scaler.transform(a), dtype=torch.float32)
    to_y = lambda a: torch.tensor(a, dtype=torch.long)
    return Splits(to_x(X_train), to_y(y_train), to_x(X_val), to_y(y_val),
                  to_x(X_test), to_y(y_test), X.shape[1], int(y.max()) + 1)


# --------------------------------------------------------------------------- #
# Model & training
# --------------------------------------------------------------------------- #
def build_mlp(n_in, n_out, hidden=(512, 512), dropout=0.0):
    layers, prev = [], n_in
    for h in hidden:
        layers += [nn.Linear(prev, h), nn.ReLU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        prev = h
    layers.append(nn.Linear(prev, n_out))
    return nn.Sequential(*layers)


@torch.no_grad()
def evaluate(model, X, y):
    model.eval()
    logits = model(X)
    loss = nn.functional.cross_entropy(logits, y).item()
    acc = (logits.argmax(1) == y).float().mean().item()
    return loss, acc


def train(splits, *, dropout=0.0, weight_decay=0.0, patience=None,
          epochs=200, lr=1e-3, batch_size=64, seed=0):
    """Train one model; returns (model, history).

    weight_decay -> L2 penalty (applied via the optimizer).
    patience     -> early stopping on val loss; best weights are restored.
    """
    torch.manual_seed(seed)
    model = build_mlp(splits.n_features, splits.n_classes, dropout=dropout).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(splits.X_train, splits.y_train),
        batch_size=batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed))

    hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val, best_state, best_epoch, bad_epochs = float("inf"), None, 0, 0

    for epoch in range(epochs):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            nn.functional.cross_entropy(model(xb), yb).backward()
            opt.step()

        # Train metrics in eval mode so dropout doesn't distort the curve comparison.
        tr_loss, tr_acc = evaluate(model, splits.X_train, splits.y_train)
        va_loss, va_acc = evaluate(model, splits.X_val, splits.y_val)
        for k, v in zip(hist, (tr_loss, va_loss, tr_acc, va_acc)):
            hist[k].append(v)

        if va_loss < best_val - 1e-4:
            best_val, best_epoch, bad_epochs = va_loss, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad_epochs += 1
            if patience is not None and bad_epochs >= patience:
                break

    if patience is not None and best_state is not None:
        model.load_state_dict(best_state)
    hist["best_epoch"] = best_epoch
    hist["stopped_epoch"] = len(hist["val_loss"]) - 1
    return model, hist


# --------------------------------------------------------------------------- #
# Hyperparameter tuning (validation set only)
# --------------------------------------------------------------------------- #
def tune(splits, name, grid, fixed=None, seed=0):
    """Pick the config with the lowest *validation* loss at its final/restored state."""
    fixed = fixed or {}
    best = None
    for cfg in grid:
        model, hist = train(splits, seed=seed, **fixed, **cfg)
        val_loss, _ = evaluate(model, splits.X_val, splits.y_val)
        print(f"  [{name}] {cfg} -> val_loss={val_loss:.4f}")
        if best is None or val_loss < best[0]:
            best = (val_loss, cfg)
    print(f"  [{name}] selected {best[1]}")
    return best[1]


# --------------------------------------------------------------------------- #
# Plotting
# --------------------------------------------------------------------------- #
COLORS = {"Baseline": "#6b7280", "Dropout": "#2563eb", "L2": "#d97706",
          "Early stopping": "#059669", "Dropout + L2 + ES": "#dc2626"}


def plot_curves(histories, out_path):
    names = list(histories)
    fig, axes = plt.subplots(2, len(names), figsize=(4.2 * len(names), 7), sharey="row")
    for col, name in enumerate(names):
        h = histories[name]
        ax = axes[0, col]
        ax.plot(h["train_loss"], label="train", color=COLORS[name], lw=1.8)
        ax.plot(h["val_loss"], label="validation", color=COLORS[name], lw=1.8, ls="--")
        ax.axvline(h["best_epoch"], color="black", ls=":", lw=1, label="best val epoch")
        ax.set_title(name)
        ax.set_yscale("log")
        ax.grid(alpha=0.3)
        if col == 0:
            ax.set_ylabel("Cross-entropy loss (log)")
        ax.legend(fontsize=8)

        ax = axes[1, col]
        ax.plot(h["train_acc"], color=COLORS[name], lw=1.8)
        ax.plot(h["val_acc"], color=COLORS[name], lw=1.8, ls="--")
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        if col == 0:
            ax.set_ylabel("Accuracy")
    fig.suptitle("Learning curves (solid = train, dashed = validation)", y=1.0)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_val_overlay(histories, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for name, h in histories.items():
        axes[0].plot(h["val_loss"], label=name, color=COLORS[name], lw=1.8)
        axes[1].plot(h["val_acc"], label=name, color=COLORS[name], lw=1.8)
    axes[0].set(title="Validation loss", xlabel="Epoch", ylabel="Cross-entropy", yscale="log")
    axes[1].set(title="Validation accuracy", xlabel="Epoch", ylabel="Accuracy")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", help="Path to a CSV dataset (optional)")
    parser.add_argument("--target", help="Target column name (required with --csv)")
    parser.add_argument("--out", default="outputs")
    parser.add_argument("--seeds", type=int, default=5, help="Seeds for final test evaluation")
    args = parser.parse_args()
    if args.csv and not args.target:
        parser.error("--target is required with --csv")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    X, y = load_raw(args.csv, args.target)
    print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features, {len(np.unique(y))} classes")

    # ---- 1. Tune on validation set (seed 0 split) ----
    splits0 = make_splits(X, y, seed=0)
    print("Tuning on validation set:")
    p = tune(splits0, "dropout", [{"dropout": d} for d in (0.2, 0.4, 0.6)])["dropout"]
    wd = tune(splits0, "L2", [{"weight_decay": w} for w in (1e-5, 1e-4, 1e-3, 1e-2)])["weight_decay"]
    patience = 10

    variants = {
        "Baseline": {},
        "Dropout": {"dropout": p},
        "L2": {"weight_decay": wd},
        "Early stopping": {"patience": patience},
        "Dropout + L2 + ES": {"dropout": p, "weight_decay": wd, "patience": patience},
    }

    # ---- 2. Learning curves (seed 0) ----
    histories = {name: train(splits0, seed=0, **cfg)[1] for name, cfg in variants.items()}
    plot_curves(histories, out / "learning_curves.png")
    plot_val_overlay(histories, out / "validation_comparison.png")

    # ---- 3. Test evaluation over several seeds (new split + init each seed) ----
    rows = []
    for seed in range(args.seeds):
        splits = make_splits(X, y, seed=seed)
        for name, cfg in variants.items():
            model, hist = train(splits, seed=seed, **cfg)
            test_loss, test_acc = evaluate(model, splits.X_test, splits.y_test)
            val_loss, val_acc = evaluate(model, splits.X_val, splits.y_val)
            rows.append({"model": name, "seed": seed,
                         "train_acc": evaluate(model, splits.X_train, splits.y_train)[1],
                         "val_acc": val_acc, "test_acc": test_acc, "test_loss": test_loss,
                         "gap_train_test": hist["train_acc"][hist["best_epoch"]] - test_acc
                         if cfg.get("patience") else hist["train_acc"][-1] - test_acc,
                         "epochs_run": hist["stopped_epoch"] + 1})
    results = pd.DataFrame(rows)
    results.to_csv(out / "test_results_per_seed.csv", index=False)

    summary = (results.groupby("model", sort=False)
               .agg(test_acc_mean=("test_acc", "mean"), test_acc_std=("test_acc", "std"),
                    test_loss_mean=("test_loss", "mean"), test_loss_std=("test_loss", "std"),
                    gap_mean=("gap_train_test", "mean"), epochs_mean=("epochs_run", "mean"))
               .round(4))
    summary.to_csv(out / "test_summary.csv")
    print(f"\nSelected: dropout={p}, weight_decay={wd}, patience={patience}")
    print(f"\nTest results (mean over {args.seeds} seeds):\n{summary.to_string()}")


if __name__ == "__main__":
    main()
