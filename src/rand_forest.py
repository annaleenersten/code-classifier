import ast
import gc
import warnings
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

warnings.filterwarnings("ignore", category=SyntaxWarning)

# Switch between "vuln" and "bugs"
DATASET = "vuln"

# 1. Load data cleanly
train_data = pd.read_csv(f"data/processed/{DATASET}_train.csv", usecols=["code", "label"]).dropna()
test_data = pd.read_csv(f"data/processed/{DATASET}_test.csv", usecols=["code", "label"]).dropna()


# 2. Extract line-normalized structural + Python AST features
def extract_code_metrics(df):
    code = df["code"].astype(str)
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


X_train_metrics = extract_code_metrics(train_data)
X_test_metrics = extract_code_metrics(test_data)

# 3. Operator-preserving, case-sensitive n-gram TF-IDF
vectorizer = TfidfVectorizer(
    max_features=8000,
    ngram_range=(1, 3),
    token_pattern=r"[A-Za-z_]\w*|==|!=|<=|>=|\+=|-=|\*=|//=|[^\s\w]",
    min_df=3,
    sublinear_tf=True,
    lowercase=False,
)
X_train_tokens = vectorizer.fit_transform(train_data["code"].astype(str))
X_test_tokens = vectorizer.transform(test_data["code"].astype(str))

# 4. Combine structural metrics + code tokens
X_train = hstack([X_train_metrics, X_train_tokens]).tocsr()
y_train = train_data["label"].values.astype(np.int8)

X_test = hstack([X_test_metrics, X_test_tokens]).tocsr()
y_test = test_data["label"].values.astype(np.int8)

# Clear raw text tables from RAM
del train_data, test_data
gc.collect()

# 5. Train full-depth parallel Random Forest
rf_engine = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    min_samples_leaf=2,
    class_weight="balanced",
    n_jobs=-1,
    random_state=42,
)
rf_engine.fit(X_train, y_train)

# 6. Evaluate Results
preds = rf_engine.predict(X_test)
probs = rf_engine.predict_proba(X_test)[:, 1]

print(f"=== {DATASET.upper()} | Upgraded Random Forest ===")
print(f"Test Accuracy:  {accuracy_score(y_test, preds):.2%}")
print(f"Test Recall:    {recall_score(y_test, preds):.4f}")
print(f"Test Precision: {precision_score(y_test, preds, zero_division=0):.4f}")
print(f"Test F1 Score:  {f1_score(y_test, preds):.4f}")
print(f"Test ROC-AUC:   {roc_auc_score(y_test, probs):.4f}")
