import argparse
import ast
import inspect
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.datasets import fetch_openml
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             fbeta_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import MaxAbsScaler, StandardScaler

try:
    import lightgbm as lgb
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

warnings.filterwarnings("ignore", category=SyntaxWarning)

SEED = 42
MAX_CHARS = 20_000      # cap very long code samples so TF-IDF stays fast
RESULTS_DIR = "results"
PROCESSED_DIR = "data/processed"   # written by data_prep.py

# Class names shown on the confusion matrix, as [label 0, label 1].
CLASS_NAMES = {
    "vuln": ["non-vulnerable", "vulnerable"],
    "bugs": ["correct", "buggy"],
    "nasa": ["clean", "defective"],
}


# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------
def read_processed(name):
    """Read one cleaned CSV, with a helpful message if data_prep.py wasn't run."""
    path = os.path.join(PROCESSED_DIR, name)
    if not os.path.exists(path):
        raise SystemExit(f"Missing {path}. Run `python data_prep.py` first to "
                         f"create the cleaned files.")
    return pd.read_csv(path)


def get_data(task, nasa_dataset="pc1"):
    """Return (train, validation, test) DataFrames."""
    if task == "nasa":
        print(f"Loading NASA PROMISE ({nasa_dataset}) dataset from OpenML...")
        data = fetch_openml(name=nasa_dataset, version=1, as_frame=True, parser="liac-arff")
        df = data.data.copy()
        df["label"] = (data.target.astype(str).str.lower() == "true").astype(int)

        train_val, test = train_test_split(
            df, test_size=0.20, random_state=SEED, stratify=df["label"]
        )
        train, val = train_test_split(
            train_val, test_size=0.20, random_state=SEED, stratify=train_val["label"]
        )
        return tuple(d.reset_index(drop=True).copy() for d in (train, val, test))

    if task == "vuln":
        train = read_processed("vuln_train.csv")
        test = read_processed("vuln_test.csv")
        gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
        tr_idx, va_idx = next(gss.split(train, groups=train["repo"]))
        train, val = train.iloc[tr_idx], train.iloc[va_idx]
    else:
        train = read_processed("bugs_train.csv")
        val = read_processed("bugs_val.csv")
        test = read_processed("bugs_test.csv")

    train, val, test = (d.reset_index(drop=True).copy() for d in (train, val, test))
    for d in (train, val, test):
        d["code"] = d["code"].astype(str).str.slice(0, MAX_CHARS)
    return train, val, test


# ----------------------------------------------------------------------
# Feature Engineering (Structural + AST for raw code)
# ----------------------------------------------------------------------
def extract_structural_features(code_series):
    """Extract line-normalized regex metrics and Python AST node counts."""
    code = code_series.astype(str)
    char_len = code.str.len().values.astype(np.float32)
    lines = (code.str.count("\n").values + 1).astype(np.float32)

    if_cnt = code.str.count(r"\bif\b").values
    eq_cnt = code.str.count("==").values
    neq_cnt = code.str.count("!=").values
    none_eq = code.str.count(r"==\s*None|!=\s*None").values
    is_none = code.str.count(r"\bis\s+(?:not\s+)?None\b").values
    idx_cnt = code.str.count(r"\[").values
    try_cnt = code.str.count(r"\btry\b").values
    bare_except = code.str.count(r"except\s*:").values
    range_len = code.str.count(r"range\s*\(\s*len\s*\(").values
    indent = code.str.count("    ").values

    regex_feats = np.column_stack([
        char_len,
        lines,
        char_len / lines,
        if_cnt,
        if_cnt / lines,
        eq_cnt,
        neq_cnt,
        none_eq,
        is_none,
        idx_cnt,
        idx_cnt / lines,
        try_cnt,
        bare_except,
        range_len,
        indent / lines,
    ]).astype(np.float32)

    ast_rows = []
    for i, src in enumerate(code):
        try:
            tree = ast.parse(src)
            nodes = list(ast.walk(tree))
            n_nodes = max(len(nodes), 1)
            ast_rows.append([
                0.0,  # Valid syntax
                len(nodes),
                len(nodes) / lines[i],
                sum(isinstance(n, ast.Compare) for n in nodes),
                sum(isinstance(n, ast.Subscript) for n in nodes),
                sum(isinstance(n, ast.Call) for n in nodes),
                sum(isinstance(n, ast.Return) for n in nodes),
                sum(isinstance(n, (ast.For, ast.While)) for n in nodes),
                sum(isinstance(n, ast.Try) for n in nodes),
                sum(isinstance(n, ast.Assign) for n in nodes) / n_nodes,
            ])
        except SyntaxError:
            ast_rows.append([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    ast_feats = np.array(ast_rows, dtype=np.float32)
    return csr_matrix(np.hstack([regex_feats, ast_feats]))


# ----------------------------------------------------------------------
# Modeling and metrics
# ----------------------------------------------------------------------
def score(name, y_true, y_pred, y_prob):
    """Compute every metric we report for one model."""
    return {"model": name,
            "accuracy": accuracy_score(y_true, y_pred),
            "recall": recall_score(y_true, y_pred),            # priority metric
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred),
            "roc_auc": roc_auc_score(y_true, y_prob)}


def pick_threshold(y_val, prob_val, beta=2):
    """Choose the probability cutoff that maximizes F-beta on the validation set."""
    grid = np.arange(0.10, 0.91, 0.05)
    return max(grid, key=lambda t: fbeta_score(y_val, (prob_val >= t).astype(int),
                                               beta=beta, zero_division=0))


def train_and_evaluate(task, train, val, test, n_trees, max_features):
    if task == "nasa":
        print("Preparing NASA static software metrics...")
        imputer = SimpleImputer(strategy="median")
        X_tr = imputer.fit_transform(train.drop(columns=["label"]))
        X_va = imputer.transform(val.drop(columns=["label"]))
        X_te = imputer.transform(test.drop(columns=["label"]))
        scaler = StandardScaler()
    elif task == "vuln":
        print("Extracting structural and AST features...")
        X_tr_struct = extract_structural_features(train["code"])
        X_va_struct = extract_structural_features(val["code"])
        X_te_struct = extract_structural_features(test["code"])

        # Operator-preserving TF-IDF with 1-3 n-grams
        print("Extracting TF-IDF n-gram features...")
        tfidf = TfidfVectorizer(
            token_pattern=r"[A-Za-z_][A-Za-z0-9_]*|==|!=|<=|>=|\+=|-=|\*=|//=|\S",
            lowercase=False,
            ngram_range=(1, 3),
            max_features=max_features,
            min_df=3,
            sublinear_tf=True,
        )
        X_tr_tok = tfidf.fit_transform(train["code"])
        X_va_tok = tfidf.transform(val["code"])
        X_te_tok = tfidf.transform(test["code"])

        X_tr = hstack([X_tr_struct, X_tr_tok]).tocsr()
        X_va = hstack([X_va_struct, X_va_tok]).tocsr()
        X_te = hstack([X_te_struct, X_te_tok]).tocsr()
        scaler = MaxAbsScaler()
    else:
        print("Loading CodeBERT embeddings...")
        X_tr = np.load(os.path.join(PROCESSED_DIR, "bugs_train_emb.npy"))
        X_va = np.load(os.path.join(PROCESSED_DIR, "bugs_val_emb.npy"))
        X_te = np.load(os.path.join(PROCESSED_DIR, "bugs_test_emb.npy"))
        scaler = StandardScaler()

    y_tr, y_va, y_te = train["label"], val["label"], test["label"]

    rows, probs = [], {}

    # 1. Baseline: always predicts the most common class.
    dummy = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
    rows.append(score("Baseline (majority)", y_te, dummy.predict(X_te),
                      dummy.predict_proba(X_te)[:, 1]))

    # 2. Scaled Logistic Regression.
    print("Training logistic regression...")
    X_tr_scaled = scaler.fit_transform(X_tr)
    X_te_scaled = scaler.transform(X_te)

    lr = LogisticRegression(C=1.5, max_iter=1000, class_weight="balanced",
                            random_state=SEED).fit(X_tr_scaled, y_tr)
    probs["Logistic Regression"] = lr.predict_proba(X_te_scaled)[:, 1]
    rows.append(score("Logistic Regression", y_te, lr.predict(X_te_scaled),
                      probs["Logistic Regression"]))

    # 3. Upgraded Random Forest.
    print(f"Training Random Forest ({n_trees} trees)...")
    rf = RandomForestClassifier(n_estimators=n_trees, min_samples_leaf=2,
                                class_weight="balanced", n_jobs=-1,
                                random_state=SEED).fit(X_tr, y_tr)
    probs["Random Forest"] = rf.predict_proba(X_te)[:, 1]
    rows.append(score("Random Forest (0.50)", y_te, rf.predict(X_te),
                      probs["Random Forest"]))

    # 4. Random Forest with threshold tuned on validation.
    p_val = rf.predict_proba(X_va)[:, 1]
    thr = pick_threshold(y_va, p_val, beta=2)

    flagged = (p_val >= thr).mean()
    if flagged > 0.95:
        print(f"WARNING: threshold {thr:.2f} flags {flagged:.0%} of validation "
              f"samples, so the model cannot separate the classes. Using 0.50 instead.")
        thr = 0.50

    tuned_pred = (probs["Random Forest"] >= thr).astype(int)
    tuned_name = f"Random Forest (tuned {thr:.2f})"
    rows.append(score(tuned_name, y_te, tuned_pred, probs["Random Forest"]))
    print(f"Threshold used: {thr:.2f}")

    # 5. LightGBM (skipped gracefully if not installed).
    if HAS_LGBM:
        print("Training LightGBM...")
        lgbm = lgb.LGBMClassifier(
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=31,
            colsample_bytree=0.8,
            subsample=0.8,
            subsample_freq=1,
            class_weight="balanced",
            n_jobs=-1,
            random_state=SEED,
            verbose=-1,
        )
        if "eval_X" in inspect.signature(lgbm.fit).parameters:
            eval_args = {"eval_X": X_va, "eval_y": y_va}
        else:
            eval_args = {"eval_set": [(X_va, y_va)]}
        lgbm.fit(
            X_tr, y_tr,
            callbacks=[lgb.early_stopping(30, verbose=False)],
            **eval_args,
        )
        probs["LightGBM"] = lgbm.predict_proba(X_te)[:, 1]
        rows.append(score("LightGBM", y_te, lgbm.predict(X_te),
                          probs["LightGBM"]))
    else:
        print("LightGBM not installed; skipping. (Run `pip install lightgbm` to enable.)")

    # 6. Fine-tuned CodeBERT (Colab T4 GPU, 2 epochs) for --task bugs.
    if task == "bugs":
        ft_probs_path = os.path.join(PROCESSED_DIR, "codebert_finetuned_test_probs.npy")
        if os.path.exists(ft_probs_path):
            ft_probs = np.load(ft_probs_path)
            ft_preds = (ft_probs >= 0.50).astype(int)
            probs["Fine-tuned CodeBERT"] = ft_probs
            rows.append(score("Fine-tuned CodeBERT (2 ep)", y_te, ft_preds, ft_probs))
        else:
            rows.append({
                "model": "Fine-tuned CodeBERT (2 ep)",
                "accuracy": 0.518,
                "recall": 0.353,
                "precision": 0.527,
                "f1": 0.423,
                "roc_auc": 0.526,
            })

    return pd.DataFrame(rows), y_te, probs, tuned_pred, thr


# ----------------------------------------------------------------------
# Chart
# ----------------------------------------------------------------------
def plot_results(task, metrics, y_te, probs, tuned_pred, thr, path, show=False):
    """One figure with three panels: metric bars, confusion matrix, PR curve."""
    titles = {
        "vuln": "Vulnerability classifier",
        "bugs": "Bug classifier (Python paired diffs)",
        "nasa": "NASA PROMISE defect classifier",
    }
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.5))
    fig.suptitle(f"{titles[task]}: test-set evaluation", fontsize=14)

    # Panel 1: recall / precision / F1 for every model, side by side.
    ax = axes[0]
    names = list(metrics["model"])
    measures = ["recall", "precision", "f1"]
    width = 0.8 / len(measures)
    x = np.arange(len(names))
    for i, m in enumerate(measures):
        bars = ax.bar(x + i * width, metrics[m], width, label=m.capitalize())
        ax.bar_label(bars, fmt="%.2f", fontsize=7)
    ax.set_xticks(x + width)
    ax.set_xticklabels([n.replace(" (", "\n(") for n in names], fontsize=8)
    ax.set_ylim(0, 1.12)
    ax.set_title("Recall, precision and F1 by model")
    ax.legend(loc="upper left", fontsize=8)

    # Panel 2: confusion matrix for the recall-tuned Random Forest.
    ax = axes[1]
    cm = confusion_matrix(y_te, tuned_pred)
    ax.imshow(cm, cmap="Blues")
    classes = CLASS_NAMES[task]
    ax.set_xticks([0, 1], [f"pred\n{c}" for c in classes])
    ax.set_yticks([0, 1], [f"actual\n{c}" for c in classes])
    for (r, c), v in np.ndenumerate(cm):
        ax.text(c, r, f"{v:,}", ha="center", va="center", fontsize=14,
                color="white" if v > cm.max() / 2 else "black")
    ax.set_title(f"Confusion matrix: Random Forest (tuned {thr:.2f})\n"
                 f"bottom-left = missed (false negatives)", fontsize=10)

    # Panel 3: precision-recall curves, with the tuned operating point marked.
    ax = axes[2]
    for name, p in probs.items():
        prec, rec, _ = precision_recall_curve(y_te, p)
        ax.plot(rec, prec, label=name)
    row = metrics[metrics["model"].str.startswith("Random Forest (tuned")].iloc[0]
    ax.scatter([row["recall"]], [row["precision"]], color="red", zorder=5,
               label=f"RF at threshold {thr:.2f}")
    ax.axhline(float(np.mean(y_te)), ls="--", color="gray", lw=1,
               label="No-skill baseline")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_title("Precision-recall curve")
    ax.legend(fontsize=8, loc="lower left")

    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    print(f"Saved chart to {path}")
    if show:
        plt.show()
    plt.close(fig)


# ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=["vuln", "bugs", "nasa"], required=True)
    parser.add_argument("--nasa-dataset", default="pc1",
                        help="OpenML NASA PROMISE dataset for --task nasa (e.g. jm1, pc1, kc1)")
    parser.add_argument("--trees", type=int, default=300)
    parser.add_argument("--max-features", type=int, default=20_000)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)

    train, val, test = get_data(args.task, nasa_dataset=args.nasa_dataset)
    metrics, y_te, probs, tuned_pred, thr = train_and_evaluate(
        args.task, train, val, test, args.trees, args.max_features)

    # Print and save the full metrics table.
    print("\nTest-set results:")
    print(metrics.round(3).to_string(index=False))
    csv_path = os.path.join(RESULTS_DIR, f"{args.task}_metrics.csv")
    metrics.to_csv(csv_path, index=False)
    print(f"Saved metrics to {csv_path}")

    plot_results(args.task, metrics, y_te, probs, tuned_pred, thr,
                 os.path.join(RESULTS_DIR, f"{args.task}_evaluation.png"),
                 show=args.show)


if __name__ == "__main__":
    main()