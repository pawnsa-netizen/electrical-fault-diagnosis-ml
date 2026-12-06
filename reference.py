"""Reproduce the electrical fault diagnosis comparison from the supplied CSV."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
LABELS = list(range(1, 13))


def scores(y, pred):
    binary = confusion_matrix(y != 1, pred != 1, labels=[False, True])
    tn, fp, fn, tp = binary.ravel()
    return {
        "accuracy": float(np.mean(y == pred)),
        "macro_f1": classification_report(y, pred, labels=sorted(set(y)), zero_division=0,
                                          output_dict=True)["macro avg"]["f1-score"],
        "false_alarms": fp if tn + fp else np.nan,
        "missed_faults": fn,
        "fault_precision": tp / max(tp + fp, 1) if tn + fp else np.nan,
        "fault_recall": tp / max(tp + fn, 1),
    }


def explore(x, y, out):
    healthy = y.eq(1)
    for idx, name in enumerate(x.columns):
        fig, (hist, box) = plt.subplots(1, 2, figsize=(8, 3.5))
        samples = [x.loc[mask, name].dropna() for mask in [healthy, ~healthy]]
        bins = np.histogram_bin_edges(pd.concat(samples), bins=25)
        for sample, label in zip(samples, ["Healthy", "Faulty"]):
            hist.hist(sample, bins=bins, density=True, alpha=.55, label=label)
        hist.set(xlabel=name, ylabel="Density")
        hist.legend()
        box.boxplot(samples)
        box.set(xticks=[1, 2], xticklabels=["Healthy", "Faulty"], ylabel=name)
        fig.tight_layout()
        fig.savefig(out / f"feature-{idx + 1}.png", dpi=140)
        plt.close(fig)
    if len(x.columns) >= 2:
        a, b = x.columns[:2]
        for mask, label in [(healthy, "Healthy"), (~healthy, "Faulty")]:
            plt.scatter(x.loc[mask, a], x.loc[mask, b], s=9, alpha=.35, label=label)
        plt.xlabel(a)
        plt.ylabel(b)
        plt.legend()
        plt.tight_layout()
        plt.savefig(out / "scatter.png", dpi=140)
        plt.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--target", default="Target")
    parser.add_argument("--skiprows", type=int, default=1)
    parser.add_argument("--features", nargs="+", default="i25a i25b i25c ira irb irc isa isb isc v25a v25b v25c pg qg pr qr ps qs".split())
    parser.add_argument("--group")
    parser.add_argument("--row-split", action="store_true",
                        help="Run the conventional split for comparison only.")
    parser.add_argument("--load")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.target in args.features or args.group in args.features:
        parser.error("Exclude target and run identifier from features.")
    raw = pd.read_csv(args.csv, skiprows=args.skiprows)
    y = pd.to_numeric(raw[args.target], errors="coerce")
    if y.isna().any() or set(y) != set(LABELS):
        raise ValueError("Verify that the target contains all labels 1–12 and no invalid labels.")
    y = y.astype(int)
    x = raw[args.features].apply(pd.to_numeric, errors="coerce").replace(
        [np.inf, -np.inf], np.nan)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"raw_dtype": raw[args.features].dtypes,
                  "missing_raw": raw[args.features].isna().sum(),
                  "missing_after_conversion": x.isna().sum(),
                  "min": x.min(), "max": x.max()}).to_csv(out / "data_audit.csv")
    y.value_counts().sort_index().to_csv(out / "class_counts.csv")
    # Preserve ambiguous signatures while preventing cross-partition overlap.
    fingerprints = pd.util.hash_pandas_object(x, index=False)
    if args.group:
        groups = raw[args.group]
        if groups.isna().any() or groups.groupby(fingerprints).nunique().gt(1).any():
            raise ValueError("Run IDs must be complete and identical across repeated signatures.")
    else:
        groups = fingerprints
    if args.row_split:
        tr, te = train_test_split(np.arange(len(x)), test_size=.25,
                                  stratify=y, random_state=SEED)
    else:
        eligible = np.flatnonzero(~groups.isin(groups[y.eq(1)]))
        fixed_train = np.flatnonzero(groups.isin(groups[y.eq(1)]))
        split = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED)
        inner_train, inner_test = max(
            split.split(x.iloc[eligible], y.iloc[eligible], groups.iloc[eligible]),
            key=lambda pair: min(y.iloc[eligible[pair[0]]].nunique(),
                                 y.iloc[eligible[pair[1]]].nunique()),
        )
        tr = np.concatenate([fixed_train, eligible[inner_train]])
        te = eligible[inner_test]
        assert not set(fingerprints.iloc[tr]) & set(fingerprints.iloc[te])
    conflicts = int(y.groupby(fingerprints).nunique().gt(1).sum())
    train, test = x.iloc[tr], x.iloc[te]
    y_train, y_test = y.iloc[tr], y.iloc[te]
    if set(y_train) != set(LABELS) or set(y_test) != set(LABELS if args.row_split else LABELS[1:]):
        raise ValueError("The split lacks one or more classes. Review class and group coverage.")
    (out / "dataset_summary.txt").write_text(
        f"Raw rows: {len(raw)}\nUnique sensor signatures: {fingerprints.nunique()}\n"
        f"Signatures with conflicting labels: {conflicts}\n"
        f"Shared signatures: {len(set(fingerprints.iloc[tr]) & set(fingerprints.iloc[te]))}\n"
        f"Train rows: {len(tr)}\nTest rows: {len(te)}\n")
    train.assign(**{args.target: y_train}).to_csv(out / "clean_train.csv", index=False)
    test.assign(**{args.target: y_test}).to_csv(out / "clean_test.csv", index=False)
    if train.isna().all().any():
        raise ValueError("At least one training feature has no valid measurements.")
    explore(train, y_train, out)
    rng = np.random.default_rng(SEED)
    noise = rng.standard_normal(test.shape)
    missing = rng.random(test.shape)
    subset = rng.choice(len(test), size=max(1, round(.8 * len(test))), replace=False)
    scenarios = {"test": (test, y_test), "80% of test rows": (test.iloc[subset], y_test.iloc[subset])}
    for fraction in [.05, .10, .20]:
        scenarios[f"noise {fraction:.0%} of training SD"] = (
            test + fraction * noise * train.std().fillna(0).to_numpy(), y_test)
        scenarios[f"missing {fraction:.0%} of readings"] = (test.mask(missing < fraction), y_test)
    if args.load:
        load = pd.to_numeric(raw.loc[x.index, args.load], errors="coerce")
        high_load = load.iloc[te].ge(load.iloc[tr].quantile(.75))
        if not high_load.any():
            raise ValueError("No test samples meet the training-derived high-load cutoff.")
        scenarios["high load test subset"] = (test.loc[high_load], y_test.loc[high_load])
    if "R" in raw and "R" not in x:
        resistance = pd.to_numeric(raw["R"])
        high = resistance.iloc[te].ge(resistance.iloc[tr].quantile(.75))
        if high.any():
            scenarios["high resistance test subset"] = (test.loc[high], y_test.loc[high])
    models = {
        "logistic": make_pipeline(SimpleImputer(), StandardScaler(),
                                  LogisticRegression(max_iter=2000, random_state=SEED)),
        "forest": make_pipeline(SimpleImputer(),
                                RandomForestClassifier(n_estimators=150, random_state=SEED)),
    }
    results = []
    for name, model in models.items():
        model.fit(train, y_train)
        pred = model.predict(test)
        pd.DataFrame(classification_report(y_test, pred, labels=LABELS, zero_division=0,
                                           output_dict=True)).T.to_csv(out / f"{name}-classes.csv")
        pd.DataFrame(confusion_matrix(y_test, pred, labels=LABELS), index=LABELS,
                     columns=LABELS).to_csv(out / f"{name}-confusion.csv")
        importance = permutation_importance(model, test, y_test, scoring="f1_macro",
                                            n_repeats=5, random_state=SEED)
        pd.DataFrame({"mean_f1_drop": importance.importances_mean,
                      "sd": importance.importances_std}, index=x.columns).sort_values(
                          "mean_f1_drop", ascending=False).to_csv(out / f"{name}-importance.csv")
        for scenario, (features, labels) in {"train": (train, y_train), **scenarios}.items():
            results.append({"model": name, "scenario": scenario, "rows": len(labels),
                            "classes_present": labels.nunique(),
                            **scores(labels, model.predict(features))})
    pd.DataFrame(results).to_csv(out / "comparison.csv", index=False)


if __name__ == "__main__":
    main()
