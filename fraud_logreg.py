"""
Logistic regression baseline for Kaggle's IEEE-CIS Fraud Detection competition.

Data: https://www.kaggle.com/competitions/ieee-fraud-detection/data
Download with:  kaggle competitions download -c ieee-fraud-detection
                unzip ieee-fraud-detection.zip -d ieee-fraud-detection

Expected layout (next to this script):
    ieee-fraud-detection/
        train_transaction.csv  train_identity.csv
        test_transaction.csv   test_identity.csv

Usage:
    python fraud_logreg.py                      # uses ./ieee-fraud-detection
    python fraud_logreg.py --data-dir path/ --out submission.csv

What it does:
  1. Loads train/test transaction + identity tables and left-joins them on TransactionID.
  2. Adds simple features (log amount, cents, hour/day from TransactionDT, email domain parts,
     card/address combos, per-card amount ratios).
  3. Drops columns that are almost entirely missing or constant.
  4. Preprocesses: numeric -> median impute + missing flag + robust clip + standardize;
                   categorical -> impute + one-hot (rare levels grouped).
  5. Validates on a *time-based* holdout (last 20% of TransactionDT), like the real leaderboard.
  6. Refits on all training data and writes a submission (TransactionID, isFraud).
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

TARGET = "isFraud"
ID = "TransactionID"

# Columns the competition stores as categoricals (even though some look numeric).
CATEGORICAL_BASE = (
    ["ProductCD", "P_emaildomain", "R_emaildomain", "DeviceType", "DeviceInfo"]
    + [f"card{i}" for i in range(1, 7)]
    + ["addr1", "addr2"]
    + [f"M{i}" for i in range(1, 10)]
    + [f"id_{i}" for i in range(12, 39)]
)


# --------------------------------------------------------------------------- loading
def load_split(data_dir: str, split: str) -> pd.DataFrame:
    for name in (f"{split}_transaction.csv", f"{split}_identity.csv"):
        if not os.path.exists(os.path.join(data_dir, name)):
            raise FileNotFoundError(
                f"{name} not found in {data_dir!r}. Unzip ieee-fraud-detection.zip into that folder "
                f"(e.g. `unzip ieee-fraud-detection.zip -d ieee-fraud-detection`) or pass --data-dir."
            )
    trans = pd.read_csv(os.path.join(data_dir, f"{split}_transaction.csv"))
    ident = pd.read_csv(os.path.join(data_dir, f"{split}_identity.csv"))
    # Known quirk: test_identity uses "id-01" while train uses "id_01".
    ident.columns = [c.replace("-", "_") for c in ident.columns]
    df = trans.merge(ident, on=ID, how="left")
    # Downcast floats to save memory (~590k rows x ~430 cols).
    fcols = df.select_dtypes("float64").columns
    df[fcols] = df[fcols].astype(np.float32)
    return df


# --------------------------------------------------------------------------- features
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    amt = df["TransactionAmt"].astype(float)
    df["amt_log"] = np.log1p(amt)
    df["amt_cents"] = (amt - np.floor(amt)).round(3)

    # TransactionDT is seconds from an unknown reference point.
    dt = df["TransactionDT"]
    df["hour"] = ((dt // 3600) % 24).astype("int16")
    df["weekday"] = ((dt // (3600 * 24)) % 7).astype("int16")

    for col in ["P_emaildomain", "R_emaildomain"]:
        if col in df:
            s = df[col].fillna("missing").astype(str)
            df[f"{col}_vendor"] = s.str.split(".").str[0]
            df[f"{col}_suffix"] = s.str.split(".").str[-1]
    if {"P_emaildomain", "R_emaildomain"} <= set(df.columns):
        df["email_match"] = (df["P_emaildomain"] == df["R_emaildomain"]).astype("int8")

    if "DeviceInfo" in df:
        df["DeviceInfo_brand"] = (
            df["DeviceInfo"].fillna("missing").astype(str).str.split(r"[ /_\-]").str[0].str.lower()
        )

    # Rough "user" key: card + address. Popular trick in this competition.
    key_cols = [c for c in ["card1", "card2", "addr1"] if c in df]
    uid = pd.Series("", index=df.index)
    for c in key_cols:
        uid = uid + "_" + df[c].astype("string").fillna("nan")
    df["uid"] = uid
    return df


def add_group_stats(train: pd.DataFrame, test: pd.DataFrame):
    """Amount relative to the mean for the same card/uid, computed on train+test (no target used)."""
    both = pd.concat([train, test], axis=0, ignore_index=True)
    for key in ["card1", "uid"]:
        if key not in both:
            continue
        mean = both.groupby(key)["TransactionAmt"].transform("mean")
        std = both.groupby(key)["TransactionAmt"].transform("std")
        cnt = both.groupby(key)["TransactionAmt"].transform("count")
        both[f"amt_div_mean_{key}"] = both["TransactionAmt"] / (mean + 1e-3)
        both[f"amt_z_{key}"] = (both["TransactionAmt"] - mean) / (std.fillna(0) + 1e-3)
        both[f"count_{key}"] = np.log1p(cnt)
    n = len(train)
    return both.iloc[:n].reset_index(drop=True), both.iloc[n:].reset_index(drop=True)


# --------------------------------------------------------------------------- column selection
def select_columns(train: pd.DataFrame, max_missing: float):
    drop = {TARGET, ID, "TransactionDT", "uid"}  # uid is too high-cardinality to one-hot
    cat_candidates = set(CATEGORICAL_BASE) | {
        c for c in train.columns if c.endswith(("_vendor", "_suffix", "_brand"))
    }
    cats, nums = [], []
    for c in train.columns:
        if c in drop:
            continue
        col = train[c]
        if col.isna().mean() > max_missing or col.nunique(dropna=True) <= 1:
            continue
        if c in cat_candidates or col.dtype == object:
            cats.append(c)
        else:
            nums.append(c)
    return nums, cats


def _to_str(X):
    return pd.DataFrame(X).astype("string").fillna("missing").astype(object).values


def clip_outliers(X):
    # Clip standardized-ish extremes so a few huge values don't dominate the linear model.
    return np.clip(X, -1e6, 1e6)


def build_model(nums, cats, C: float) -> Pipeline:
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("clip", FunctionTransformer(clip_outliers, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
        # Clip to +/-5 SD and use float32 to halve memory on the full ~590k-row matrix.
        ("clip_z", FunctionTransformer(lambda X: np.clip(X, -5, 5).astype(np.float32),
                                       feature_names_out="one-to-one")),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        ("str", FunctionTransformer(_to_str, feature_names_out="one-to-one")),
        ("onehot", OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            min_frequency=200,     # group rare levels (e.g. card1 has ~13k values)
            max_categories=60,
            sparse_output=True,
            dtype=np.float32,
        )),
    ])
    pre = ColumnTransformer(
        [("num", numeric, nums), ("cat", categorical, cats)],
        sparse_threshold=0.0,  # dense output; fine for lbfgs at this size
    )
    clf = LogisticRegression(
        C=C,
        solver="lbfgs",
        max_iter=2000,
        class_weight="balanced",  # ~3.5% fraud rate
    )
    return Pipeline([("pre", pre), ("clf", clf)])


# --------------------------------------------------------------------------- evaluation
def threshold_metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": thr,
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall (TPR)": recall_score(y, pred, zero_division=0),
        "specificity (TNR)": tn / (tn + fp) if tn + fp else 0.0,
        "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
        "npv": tn / (tn + fn) if tn + fn else 0.0,
        "f1": f1_score(y, pred, zero_division=0),
        "mcc": matthews_corrcoef(y, pred),
        "cohen_kappa": cohen_kappa_score(y, pred),
        "flagged_share": pred.mean(),
    }


def print_confusion(m, title):
    tn, fp, fn, tp = m["TN"], m["FP"], m["FN"], m["TP"]
    w = max(12, max(len(f"{v:,}") for v in (tn, fp, fn, tp)) + 2)
    print(f"\n{title}  (threshold = {m['threshold']:.4f})")
    print(f"{'':>14}{'pred legit':>{w}}{'pred fraud':>{w}}")
    print(f"{'actual legit':>14}{tn:>{w},}{fp:>{w},}")
    print(f"{'actual fraud':>14}{fn:>{w},}{tp:>{w},}")


def report(y_va, p_va, y_tr, p_tr, model, thr, out_dir, top_n):
    line = "=" * 64
    print(f"\n{line}\nHOLDOUT EVALUATION (latest {len(y_va):,} transactions)\n{line}")
    print(f"Fraud cases: {int(y_va.sum()):,} of {len(y_va):,} ({y_va.mean():.2%})")

    # Threshold-free metrics, train vs holdout (a big gap means overfitting).
    rows = {
        "ROC-AUC": (roc_auc_score(y_tr, p_tr), roc_auc_score(y_va, p_va)),
        "PR-AUC (avg precision)": (average_precision_score(y_tr, p_tr),
                                   average_precision_score(y_va, p_va)),
        "Log loss": (log_loss(y_tr, p_tr), log_loss(y_va, p_va)),
        "Brier score": (brier_score_loss(y_tr, p_tr), brier_score_loss(y_va, p_va)),
    }
    print(f"\n{'Metric':<26}{'train':>10}{'holdout':>10}")
    for k, (a, b) in rows.items():
        print(f"{k:<26}{a:>10.4f}{b:>10.4f}")
    print("(Log loss / Brier look poor because class_weight='balanced' inflates probabilities;"
          " ranking metrics are unaffected.)")

    # Confusion matrices at the chosen threshold and at the F1-optimal threshold.
    prec, rec, thr_curve = precision_recall_curve(y_va, p_va)
    f1s = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    best_thr = float(thr_curve[np.argmax(f1s)])

    results = [threshold_metrics(y_va, p_va, thr), threshold_metrics(y_va, p_va, best_thr)]
    print_confusion(results[0], "Confusion matrix @ chosen threshold")
    print_confusion(results[1], "Confusion matrix @ best-F1 threshold")

    print(f"\n{'Metric':<22}{'chosen':>12}{'best-F1':>12}")
    for k in results[0]:
        if k in ("TN", "FP", "FN", "TP"):
            continue
        print(f"{k:<22}{results[0][k]:>12.4f}{results[1][k]:>12.4f}")

    print("\nClassification report @ chosen threshold")
    print(classification_report(y_va, (p_va >= thr).astype(int),
                                target_names=["legit", "fraud"], digits=4, zero_division=0))

    # Recall if investigators could only review the top-k% riskiest transactions.
    print("Recall when reviewing the top-k% highest-scored transactions")
    order = np.argsort(-p_va)
    for k in (0.5, 1, 2, 5, 10):
        n = max(1, int(len(p_va) * k / 100))
        caught = y_va[order[:n]].sum()
        print(f"  top {k:>4}% ({n:>7,} txns): recall {caught / y_va.sum():.2%}, "
              f"precision {caught / n:.2%}")

    # Largest coefficients (inputs are standardized, so magnitudes are comparable-ish).
    coef_df = None
    try:
        names = model.named_steps["pre"].get_feature_names_out()
        coefs = model.named_steps["clf"].coef_.ravel()
        coef_df = (pd.DataFrame({"feature": names, "coef": coefs})
                   .assign(abs=lambda d: d.coef.abs())
                   .sort_values("abs", ascending=False).drop(columns="abs"))
        print(f"\nTop {top_n} coefficients (+ pushes toward fraud, - toward legit)")
        for _, r in coef_df.head(top_n).iterrows():
            print(f"  {r.coef:+8.4f}  {r.feature}")
    except Exception as e:  # feature names are a nicety; never fail the run over them
        print(f"(Could not extract feature names: {e})")

    if out_dir:
        save_report(out_dir, y_va, p_va, results, rows, coef_df, top_n)


def save_report(out_dir, y, p, results, rows, coef_df, top_n):
    os.makedirs(out_dir, exist_ok=True)
    summary = pd.DataFrame(results).set_index("threshold")
    summary.to_csv(os.path.join(out_dir, "threshold_metrics.csv"))
    pd.DataFrame(rows, index=["train", "holdout"]).T.to_csv(os.path.join(out_dir, "ranking_metrics.csv"))
    if coef_df is not None:
        coef_df.to_csv(os.path.join(out_dir, "coefficients.csv"), index=False)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print(f"\nSaved CSVs to {out_dir}/ (install matplotlib for plots)")
        return

    fig, axes = plt.subplots(2, 3, figsize=(17, 10))

    # 1-2: confusion matrices (counts + row-normalized %)
    for ax, m, title in zip(axes[0, :2], results, ["Chosen threshold", "Best-F1 threshold"]):
        cm = np.array([[m["TN"], m["FP"]], [m["FN"], m["TP"]]])
        pct = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}\n({pct[i, j]:.1%})", ha="center", va="center",
                        color="white" if pct[i, j] > 0.5 else "black", fontsize=12)
        ax.set_xticks([0, 1], ["legit", "fraud"])
        ax.set_yticks([0, 1], ["legit", "fraud"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"{title} = {m['threshold']:.3f}")

    # 3: score distributions
    ax = axes[0, 2]
    bins = np.linspace(0, 1, 51)
    ax.hist(p[y == 0], bins=bins, alpha=0.6, density=True, label="legit")
    ax.hist(p[y == 1], bins=bins, alpha=0.6, density=True, label="fraud")
    ax.axvline(results[0]["threshold"], ls="--", c="k", lw=1, label="chosen thr")
    ax.set_title("Predicted probability by class")
    ax.set_xlabel("P(fraud)")
    ax.legend()

    # 4: ROC
    fpr, tpr, _ = roc_curve(y, p)
    ax = axes[1, 0]
    ax.plot(fpr, tpr, lw=2, label=f"AUC = {roc_auc_score(y, p):.4f}")
    ax.plot([0, 1], [0, 1], ls="--", c="grey", lw=1)
    ax.set_title("ROC curve")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(loc="lower right")

    # 5: precision-recall
    prec, rec, _ = precision_recall_curve(y, p)
    ax = axes[1, 1]
    ax.plot(rec, prec, lw=2, label=f"AP = {average_precision_score(y, p):.4f}")
    ax.axhline(y.mean(), ls="--", c="grey", lw=1, label=f"baseline = {y.mean():.3f}")
    ax.set_title("Precision-recall curve")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend()

    # 6: top coefficients
    ax = axes[1, 2]
    if coef_df is not None:
        top = coef_df.head(top_n).iloc[::-1]
        ax.barh(top.feature.str.slice(0, 35), top.coef,
                color=np.where(top.coef > 0, "tab:red", "tab:blue"))
        ax.set_title(f"Top {top_n} coefficients")
        ax.tick_params(axis="y", labelsize=8)
    else:
        ax.axis("off")

    fig.tight_layout()
    path = os.path.join(out_dir, "evaluation.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"\nSaved plots to {path} and CSVs to {out_dir}/")


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                       "ieee-fraud-detection"))
    ap.add_argument("--out", default="submission.csv")
    ap.add_argument("--valid-frac", type=float, default=0.2)
    ap.add_argument("--max-missing", type=float, default=0.90)
    ap.add_argument("--C", type=float, nargs="+", default=[0.01, 0.1, 1.0],
                    help="Inverse regularization strengths to try on the holdout")
    ap.add_argument("--skip-test", action="store_true", help="Only run validation")
    ap.add_argument("--threshold", type=float, default=0.5,
                    help="Probability cut-off for the confusion matrix (a best-F1 cut-off is also shown)")
    ap.add_argument("--report-dir", default="reports",
                    help="Where to save plots and metrics; pass '' to skip saving")
    ap.add_argument("--top-features", type=int, default=20,
                    help="How many of the largest coefficients to list")
    args = ap.parse_args()

    t0 = time.time()
    print("Loading data...")
    train = load_split(args.data_dir, "train")
    test = None if args.skip_test else load_split(args.data_dir, "test")
    print(f"  train {train.shape}" + ("" if test is None else f", test {test.shape}"))
    print(f"  fraud rate: {train[TARGET].mean():.4f}")

    train = add_features(train)
    if test is not None:
        test = add_features(test)
        train, test = add_group_stats(train, test)
    else:
        train, _ = add_group_stats(train, train.iloc[:0])

    nums, cats = select_columns(train, args.max_missing)
    print(f"Using {len(nums)} numeric and {len(cats)} categorical columns")

    # Time-based split: the test set is later in time than train, so validate the same way.
    train = train.sort_values("TransactionDT").reset_index(drop=True)
    cut = int(len(train) * (1 - args.valid_frac))
    tr, va = train.iloc[:cut], train.iloc[cut:]
    X_tr, y_tr = tr[nums + cats], tr[TARGET].values
    X_va, y_va = va[nums + cats], va[TARGET].values

    best_C, best_auc, best_model, best_p = None, -1.0, None, None
    for C in args.C:
        model = build_model(nums, cats, C)
        model.fit(X_tr, y_tr)
        p = model.predict_proba(X_va)[:, 1]
        auc = roc_auc_score(y_va, p)
        ap_ = average_precision_score(y_va, p)
        print(f"  C={C:<6g} holdout ROC-AUC={auc:.4f}  PR-AUC={ap_:.4f}  ({time.time()-t0:.0f}s)")
        if auc > best_auc:
            best_C, best_auc, best_model, best_p = C, auc, model, p
    print(f"Best C={best_C} (ROC-AUC {best_auc:.4f})")

    # Full report for the best model on the holdout.
    p_tr = best_model.predict_proba(X_tr)[:, 1]
    report(y_va, best_p, y_tr, p_tr, best_model, args.threshold, args.report_dir, args.top_features)

    if test is None:
        return

    print("Refitting on full training data...")
    final = build_model(nums, cats, best_C)
    final.fit(train[nums + cats], train[TARGET].values)
    preds = final.predict_proba(test[nums + cats])[:, 1]
    pd.DataFrame({ID: test[ID], TARGET: preds}).to_csv(args.out, index=False)
    print(f"Wrote {args.out} ({len(test)} rows) in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
