# save / load prediction csvs so everyone's results have the same columns
# columns: patch_id, label, pred, p_nc, p_g3, p_g4, p_g5, maxprob, entropy, mi
#
# usage:
#   save_results("results/ensemble.csv", names, labels, probs, samples=samples)
#   df = load_results("results/ensemble.csv")
# probs is [N, 4], samples is [T, N, 4] (all mc passes / ensemble models), skip samples for baseline

from pathlib import Path

import numpy as np
import pandas as pd

CLASS_NAMES = ["NC", "G3", "G4", "G5"]
PROB_COLS = ["p_nc", "p_g3", "p_g4", "p_g5"]
COLUMNS = ["patch_id", "label", "pred", *PROB_COLS, "maxprob", "entropy", "mi"]
EPS = 1e-12  # so we never take log(0)


def entropy(probs):
    probs = np.asarray(probs, dtype=np.float64)
    return -(probs * np.log(probs + EPS)).sum(axis=-1)


def mutual_information(samples):
    # entropy of the mean minus mean of the entropies
    samples = np.asarray(samples, dtype=np.float64)
    return entropy(samples.mean(axis=0)) - entropy(samples).mean(axis=0)


def make_results_table(names, labels, probs, samples=None):
    probs = np.asarray(probs, dtype=np.float64)
    if samples is not None:
        samples = np.asarray(samples, dtype=np.float64)
        if not np.allclose(samples.mean(axis=0), probs, atol=1e-5):
            raise ValueError("probs must be the mean of samples over the first axis")
    df = pd.DataFrame({"patch_id": list(names), "label": np.asarray(labels, dtype=int)})
    df["pred"] = probs.argmax(axis=1)
    for c, col in enumerate(PROB_COLS):
        df[col] = probs[:, c]
    df["maxprob"] = probs.max(axis=1)
    df["entropy"] = entropy(probs)
    df["mi"] = mutual_information(samples) if samples is not None else np.nan  # no mi for baseline
    return df[COLUMNS]


def save_results(path, names, labels, probs, samples=None):
    df = make_results_table(names, labels, probs, samples)
    check_results(df)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def check_results(df):
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if not df["label"].isin(range(4)).all() or not df["pred"].isin(range(4)).all():
        raise ValueError("label and pred must be integers 0-3")
    # catches saving logits instead of probabilities
    sums = df[PROB_COLS].sum(axis=1)
    if not np.allclose(sums, 1.0, atol=1e-3):
        raise ValueError(f"Probabilities must sum to 1 (found {sums.min():.4f}..{sums.max():.4f})")
    if not (df["pred"] == df[PROB_COLS].to_numpy().argmax(axis=1)).all():
        raise ValueError("pred must equal the argmax of p_nc..p_g5")
    if df["patch_id"].duplicated().any():
        raise ValueError("Duplicate patch_id rows")


def load_results(path):
    df = pd.read_csv(path)
    check_results(df)
    return df