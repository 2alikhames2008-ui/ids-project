

# ==================== FILE: requirements.txt ====================


# ==================== FILE: download_data.py ====================

pandas>=2.0
numpy>=1.24
scikit-learn>=1.3
streamlit>=1.40
matplotlib>=3.7
joblib>=1.3

"""
Download the NSL-KDD dataset (KDDTrain+.txt and KDDTest+.txt) into ./data

NSL-KDD is the cleaned version of KDD Cup 99 and one of the most used public
benchmarks for network intrusion detection research.

Official page: https://www.unb.ca/cic/datasets/nsl.html
This script uses a public GitHub mirror of the same two files so the download
works without filling a form. If the mirror is down, download the files from
the official page and put them in the data folder with the same names.

Usage:
    python download_data.py
"""

import os
import urllib.request

DATA_DIR = "data"

FILES = {
    "KDDTrain+.txt": "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.txt",
    "KDDTest+.txt": "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest%2B.txt",
}

EXPECTED_MIN_BYTES = 1_000_000


def download(name, url):
    path = os.path.join(DATA_DIR, name)
    if os.path.exists(path) and os.path.getsize(path) > EXPECTED_MIN_BYTES:
        print("[skip] %s already exists (%.1f MB)" % (name, os.path.getsize(path) / 1e6))
        return path

    print("[get ] %s" % url)
    urllib.request.urlretrieve(url, path)
    size = os.path.getsize(path)
    if size < EXPECTED_MIN_BYTES:
        raise RuntimeError("Download looks too small (%d bytes). Delete %s and try again." % (size, path))
    print("[ok  ] %s saved (%.1f MB)" % (name, size / 1e6))
    return path


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    for name, url in FILES.items():
        download(name, url)
    print("\nDone. Data folder:", os.path.abspath(DATA_DIR))


if __name__ == "__main__":
    main()


# ==================== FILE: preprocess.py ====================

"""
Shared loading / cleaning / feature code for the IDS project.

Both train_model.py and the Streamlit dashboard import from this file, so the
exact same cleaning and encoding is used for training and for new traffic.
"""

import os

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------- columns
# NSL-KDD has 41 features + label + difficulty score.
COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins",
    "logged_in", "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate", "label", "difficulty",
]

CATEGORICAL = ["protocol_type", "service", "flag"]
NUMERIC = [c for c in COLUMNS if c not in CATEGORICAL + ["label", "difficulty"]]

# ------------------------------------------------------- attack categories
# The 39 attack names in NSL-KDD, grouped into the 4 classic categories.
ATTACK_CATEGORY = {
    "normal": "Normal",
    # Denial of Service
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS",
    "smurf": "DoS", "teardrop": "DoS", "mailbomb": "DoS",
    "processtable": "DoS", "udpstorm": "DoS", "apache2": "DoS", "worm": "DoS",
    # Probe / scanning
    "satan": "Probe", "ipsweep": "Probe", "nmap": "Probe",
    "portsweep": "Probe", "mscan": "Probe", "saint": "Probe",
    # Remote to Local
    "guess_passwd": "R2L", "ftp_write": "R2L", "imap": "R2L", "phf": "R2L",
    "multihop": "R2L", "warezmaster": "R2L", "warezclient": "R2L",
    "spy": "R2L", "xlock": "R2L", "xsnoop": "R2L", "snmpguess": "R2L",
    "snmpgetattack": "R2L", "httptunnel": "R2L", "sendmail": "R2L",
    "named": "R2L",
    # User to Root
    "buffer_overflow": "U2R", "loadmodule": "U2R", "perl": "U2R",
    "rootkit": "U2R", "sqlattack": "U2R", "xterm": "U2R", "ps": "U2R",
}


def _read(path):
    df = pd.read_csv(path, header=None, names=COLUMNS)
    # The raw files carry a trailing comma on some lines -> an empty column.
    df = df.dropna(axis=1, how="all")
    for c in CATEGORICAL + ["label"]:
        df[c] = df[c].astype(str).str.strip()
    return df


def load_raw(data_dir="data"):
    """Load the two raw files as DataFrames."""
    train_path = os.path.join(data_dir, "KDDTrain+.txt")
    test_path = os.path.join(data_dir, "KDDTest+.txt")
    for p in (train_path, test_path):
        if not os.path.exists(p):
            raise FileNotFoundError(
                "%s not found. Run: python download_data.py" % p
            )
    return _read(train_path), _read(test_path)


def clean(df):
    """Remove duplicates, fix missing / infinite values. Returns (df, report)."""
    report = {}
    before = len(df)

    # 1) duplicates: identical network flows repeated in the capture
    df = df.drop_duplicates()
    report["duplicates_removed"] = before - len(df)

    # 2) missing values in the numeric features
    missing_before = int(df[NUMERIC].isna().sum().sum())
    report["missing_values"] = missing_before
    if missing_before:
        df[NUMERIC] = df[NUMERIC].fillna(df[NUMERIC].median(numeric_only=True))

    # 3) infinite values (happen with rate features when a count is 0)
    df[NUMERIC] = df[NUMERIC].replace([np.inf, -np.inf], np.nan)
    inf_fixed = int(df[NUMERIC].isna().sum().sum())
    report["infinite_values"] = inf_fixed
    if inf_fixed:
        df[NUMERIC] = df[NUMERIC].fillna(df[NUMERIC].median(numeric_only=True))

    report["rows_after_clean"] = len(df)
    return df.reset_index(drop=True), report


def add_labels(df, task="binary"):
    """
    task="binary"    -> label 0 = normal, 1 = attack
    task="multiclass"-> label = Normal / DoS / Probe / R2L / U2R
    """
    df = df.copy()
    if task == "binary":
        df["target"] = (df["label"] != "normal").astype(int)
    elif task == "multiclass":
        unknown = sorted(set(df["label"]) - set(ATTACK_CATEGORY))
        if unknown:
            raise ValueError("Unknown attack names: %s" % unknown)
        df["target"] = df["label"].map(ATTACK_CATEGORY)
    else:
        raise ValueError("task must be 'binary' or 'multiclass'")
    return df


def build_preprocessor():
    """
    One-hot encode the 3 categorical columns, scale the 38 numeric ones.

    Why scaling? Logistic Regression is sensitive to feature size
    (src_bytes can be millions while serror_rate is 0..1). Trees do not need
    it, but scaling does not hurt them either, so one shared preprocessor
    keeps the comparison fair.
    """
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
            ("num", StandardScaler(), NUMERIC),
        ]
    )


def prepare(data_dir="data", task="binary", verbose=True):
    """
    One call that returns everything the training script needs:
    X_train, X_test, y_train, y_test, the clean DataFrames and a report dict.
    """
    train_raw, test_raw = load_raw(data_dir)
    train_df, rep_train = clean(train_raw)
    test_df, rep_test = clean(test_raw)

    train_df = add_labels(train_df, task)
    test_df = add_labels(test_df, task)

    X_train = train_df[CATEGORICAL + NUMERIC]
    y_train = train_df["target"]
    X_test = test_df[CATEGORICAL + NUMERIC]
    y_test = test_df["target"]

    report = {
        "train_rows_raw": len(train_raw),
        "test_rows_raw": len(test_raw),
        "train_rows_clean": len(train_df),
        "test_rows_clean": len(test_df),
        "train_duplicates_removed": rep_train["duplicates_removed"],
        "test_duplicates_removed": rep_test["duplicates_removed"],
        "missing_values": rep_train["missing_values"] + rep_test["missing_values"],
        "train_attack_ratio": float((y_train != 0).mean()),
    }

    if verbose:
        print("Train rows: %d (raw %d) | Test rows: %d (raw %d)"
              % (len(train_df), len(train_raw), len(test_df), len(test_raw)))
        print("Duplicates removed: %d train / %d test"
              % (rep_train["duplicates_removed"], rep_test["duplicates_removed"]))
        print("Missing values found: %d" % report["missing_values"])
        print("Attack share in train: %.1f%%" % (100 * report["train_attack_ratio"]))

    return X_train, y_train, X_test, y_test, train_df, test_df, report


def make_pipeline(model):
    """Wrap a model with the shared preprocessing."""
    return Pipeline(steps=[("prep", build_preprocessor()), ("model", model)])


# ==================== FILE: train_model.py ====================

"""
Train and compare three machine-learning models for network intrusion
detection, then save the best one plus everything the dashboard needs.

Dataset : NSL-KDD (public, downloaded by download_data.py)
Models  : Logistic Regression, Random Forest, Histogram Gradient Boosting
Task    : binary (normal vs attack) or multiclass (Normal/DoS/Probe/R2L/U2R)

Usage:
    python train_model.py
    python train_model.py --task multiclass
    python train_model.py --sample 40000        (faster run on a weak laptop)

Outputs (all created automatically):
    artifacts/best_model.joblib      the winning model, ready to load
    artifacts/metrics.json           every score, for the README / dashboard
    artifacts/data_report.json       cleaning statistics
    artifacts/stream_sample.csv      2,000 test flows for the live demo
    artifacts/feature_importance.csv top features of the best tree model
    figures/*.png                    charts used in the README
"""

import argparse
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # no window, save files only
import matplotlib.pyplot as plt

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)

import preprocess as pp

ART = "artifacts"
FIG = "figures"


def get_models(task):
    """The three models we compare. Same data, same preprocessing, fair fight."""
    if task == "binary":
        return {
            "Logistic Regression": LogisticRegression(max_iter=1000, n_jobs=-1),
            "Random Forest": RandomForestClassifier(
                n_estimators=150, max_depth=None, min_samples_leaf=1,
                n_jobs=-1, random_state=42),
            "Gradient Boosting": HistGradientBoostingClassifier(
                max_iter=200, learning_rate=0.1, random_state=42),
        }
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, n_jobs=-1),
        "Random Forest": RandomForestClassifier(
            n_estimators=150, n_jobs=-1, random_state=42),
        "Gradient Boosting": HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.1, random_state=42),
    }


def evaluate(model, X_test, y_test, task):
    y_pred = model.predict(X_test)
    out = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, average="weighted", zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, average="weighted", zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }
    if task == "binary":
        proba = model.predict_proba(X_test)[:, 1]
        out["roc_auc"] = float(roc_auc_score(y_test, proba))
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        out["false_alarm_rate"] = float(fp / (fp + tn))   # benign flagged as attack
        out["missed_attack_rate"] = float(fn / (fn + tp))  # attack let through
    return out, y_pred


def save_figures(results, best_name, y_test, best_pred, feature_names, importances,
                 imp_model_name, task):
    os.makedirs(FIG, exist_ok=True)

    # 1) model comparison
    names = list(results.keys())
    acc = [results[n]["accuracy"] for n in names]
    f1 = [results[n]["f1"] for n in names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - 0.2, acc, 0.4, label="Accuracy", color="#2f6feb")
    ax.bar(x + 0.2, f1, 0.4, label="F1 (weighted)", color="#8b5cf6")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Model comparison on the NSL-KDD test set")
    ax.legend()
    for i, (a, f) in enumerate(zip(acc, f1)):
        ax.text(i - 0.2, a + 0.02, "%.3f" % a, ha="center", fontsize=8)
        ax.text(i + 0.2, f + 0.02, "%.3f" % f, ha="center", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "model_comparison.png"), dpi=140)
    plt.close(fig)

    # 2) confusion matrix of the best model
    cm = np.array(results[best_name]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(cm, cmap="Blues")
    labels = ["Normal", "Attack"] if task == "binary" else sorted(set(y_test))
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix - %s" % best_name)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, "{:,}".format(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "confusion_matrix.png"), dpi=140)
    plt.close(fig)

    # 3) feature importance (only tree models give this)
    if importances is not None:
        order = np.argsort(importances)[-15:]
        fig, ax = plt.subplots(figsize=(8, 5.2))
        ax.barh(np.array(feature_names)[order], importances[order], color="#16a34a")
        ax.set_title("Top 15 features - %s" % imp_model_name)
        ax.set_xlabel("Importance")
        ax.tick_params(axis="y", labelsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "feature_importance.png"), dpi=140)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["binary", "multiclass"], default="binary")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--sample", type=int, default=0,
                    help="use only N training rows (0 = all). Good on a slow laptop.")
    args = ap.parse_args()

    os.makedirs(ART, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)

    print("=" * 70)
    print("Network Intrusion Detection - model training")
    print("Task: %s" % args.task)
    print("=" * 70)

    X_train, y_train, X_test, y_test, train_df, test_df, data_report = pp.prepare(
        args.data_dir, args.task)

    if args.sample and args.sample < len(X_train):
        idx = np.random.RandomState(42).choice(len(X_train), args.sample, replace=False)
        X_train, y_train = X_train.iloc[idx], y_train.iloc[idx]
        print("Using a random sample of %d training rows." % args.sample)

    results, preds, models, times = {}, {}, {}, {}

    for name, model in get_models(args.task).items():
        print("\n" + "-" * 70)
        print("Training:", name)
        pipe = pp.make_pipeline(model)
        t0 = time.time()
        pipe.fit(X_train, y_train)
        times[name] = time.time() - t0
        metrics, y_pred = evaluate(pipe, X_test, y_test, args.task)
        metrics["train_seconds"] = round(times[name], 1)
        results[name] = metrics
        preds[name] = y_pred
        models[name] = pipe
        print("  done in %.1fs | accuracy %.4f | f1 %.4f"
              % (times[name], metrics["accuracy"], metrics["f1"]))

    # ---------------------------------------------------------- the winner
    best_name = max(results, key=lambda n: results[n]["f1"])
    best = models[best_name]

    print("\n" + "=" * 70)
    print("RESULT - %s classification" % args.task)
    print("=" * 70)
    print("%-22s %10s %10s %10s %10s %8s" %
          ("Model", "Accuracy", "Precision", "Recall", "F1", "Time(s)"))
    print("-" * 70)
    for name in results:
        r = results[name]
        print("%-22s %10.4f %10.4f %10.4f %10.4f %8.1f" %
              (name, r["accuracy"], r["precision"], r["recall"], r["f1"],
               r["train_seconds"]))
    print("-" * 70)
    print("BEST MODEL: %s  (accuracy %.4f, f1 %.4f)"
          % (best_name, results[best_name]["accuracy"], results[best_name]["f1"]))
    if args.task == "binary":
        b = results[best_name]
        print("False alarm rate : %.4f  (benign traffic flagged as attack)" % b["false_alarm_rate"])
        print("Missed attacks   : %.4f  (attacks that got through)" % b["missed_attack_rate"])
        print("ROC-AUC          : %.4f" % b["roc_auc"])
    print("=" * 70)

    # detailed report of the winner
    labels = None
    if args.task == "multiclass":
        labels = sorted(set(y_test))
    print("\nClassification report - %s\n" % best_name)
    print(classification_report(y_test, preds[best_name], labels=labels, zero_division=0))

    # ---------------------------------------------------------- save things
    joblib.dump(best, os.path.join(ART, "best_model.joblib"))

    # feature names as seen by the model (after one-hot encoding)
    prep = best.named_steps["prep"]
    feat_names = list(prep.get_feature_names_out())

    # Not every model exposes feature_importances_ (HistGradientBoosting does
    # not), so we take them from the first tree model that has them and say so
    # in the chart title. Honest and still useful for the report.
    importances, imp_model_name = None, None
    for name in [best_name] + list(models):
        inner = models[name].named_steps["model"]
        if hasattr(inner, "feature_importances_"):
            importances = np.asarray(inner.feature_importances_, dtype=float)
            imp_model_name = name
            break
    if importances is not None:
        pd.DataFrame({"feature": feat_names, "importance": importances}) \
            .sort_values("importance", ascending=False) \
            .to_csv(os.path.join(ART, "feature_importance.csv"), index=False)
        print("\nFeature importance taken from: %s" % imp_model_name)

    save_figures(results, best_name, y_test, preds[best_name], feat_names,
                 importances, imp_model_name, args.task)

    # 2,000 test flows for the live dashboard demo
    rng = np.random.RandomState(0)
    n = min(2000, len(X_test))
    idx = rng.choice(len(X_test), n, replace=False)
    demo = X_test.iloc[idx].copy()
    demo["actual"] = np.asarray(y_test)[idx]
    demo["predicted"] = np.asarray(preds[best_name])[idx]
    if args.task == "binary":
        demo["attack_probability"] = best.predict_proba(X_test.iloc[idx])[:, 1]
    demo.to_csv(os.path.join(ART, "stream_sample.csv"), index=False)

    summary = {
        "task": args.task,
        "best_model": best_name,
        "results": results,
        "data": data_report,
        "n_features_after_encoding": len(feat_names),
        "importance_model": imp_model_name,
        "trained_at": time.strftime("%Y-%m-%d %H:%M"),
        "train_rows_used": int(len(X_train)),
    }
    with open(os.path.join(ART, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(ART, "data_report.json"), "w") as f:
        json.dump(data_report, f, indent=2)

    print("\nSaved:")
    print("  %s/best_model.joblib" % ART)
    print("  %s/metrics.json" % ART)
    print("  %s/stream_sample.csv" % ART)
    print("  %s/*.png" % FIG)
    print("\nNow run the dashboard:  streamlit run app.py")


if __name__ == "__main__":
    main()


# ==================== FILE: app.py ====================

"""
Network Intrusion Detection Dashboard
=====================================
Entry point: builds the navigation and the shared style, then runs the chosen
page. Start it with:

    streamlit run app.py

Pages:
    pages/overview.py        key numbers, model comparison, confusion matrix
    pages/live_simulation.py replays test flows like a live SOC feed
    pages/try_a_flow.py      score one flow you describe yourself
"""

import streamlit as st

st.set_page_config(
    page_title="كشف التسلل بالتعلم الآلي",
    page_icon=":material/shield:",
    layout="wide",
)

# Arabic interface: text runs right-to-left, but code blocks, tables and
# charts stay left-to-right so numbers and English names keep their order.
st.markdown(
    """
    <style>
    [data-testid="stMarkdownContainer"], [data-testid="stMetricLabel"],
    [data-testid="stMetricValue"], .stSelectbox, .stNumberInput, .stSlider
    { direction: rtl; text-align: right; }
    [data-testid="stMarkdownContainer"] pre,
    [data-testid="stMarkdownContainer"] code,
    [data-testid="stDataFrame"] { direction: ltr; text-align: left; }
    h1, h2, h3, h4 { text-align: right; }
    </style>
    """,
    unsafe_allow_html=True,
)

pages = [
    st.Page("pages/overview.py", title="نظرة عامة", icon=":material/dashboard:", default=True),
    st.Page("pages/live_simulation.py", title="محاكاة مباشرة", icon=":material/sensors:"),
    st.Page("pages/try_a_flow.py", title="جرّب فلو", icon=":material/science:"),
]

st.navigation(pages).run()


# ==================== FILE: pages/overview.py ====================

"""
Overview page: the numbers, the comparison between models and the charts.
"""

import json
import os

import joblib
import pandas as pd
import streamlit as st

ART = "artifacts"
FIG = "figures"


@st.cache_data
def load_metrics():
    with open(os.path.join(ART, "metrics.json")) as f:
        return json.load(f)


def main():
    if not os.path.exists(os.path.join(ART, "metrics.json")):
        st.error("مفيش موديل متدرب. شغّل الأول:  python train_model.py")
        st.stop()

    metrics = load_metrics()
    best = metrics["best_model"]
    res = metrics["results"][best]
    data = metrics["data"]

    st.title("نظام كشف التسلل بالتعلم الآلي")
    st.caption(
        "داتا سيت NSL-KDD  •  اتدرب في %s  •  على %s فلو شبكة"
        % (metrics["trained_at"], "{:,}".format(metrics["train_rows_used"]))
    )

    # ---------------------------------------------------------- key numbers
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("الدقة (Accuracy)", "%.2f%%" % (res["accuracy"] * 100))
    c2.metric("الـ F1", "%.2f%%" % (res["f1"] * 100))
    c3.metric("إنذارات كاذبة", "%.2f%%" % (res["false_alarm_rate"] * 100),
              help="ترافيك سليم اتصنف غلط إنه هجوم")
    c4.metric("هجمات عدّت", "%.2f%%" % (res["missed_attack_rate"] * 100),
              help="هجمات الموديل ما شفهاش")

    st.markdown("---")

    left, right = st.columns([1.1, 1])

    with left:
        st.subheader("مقارنة الموديلات")
        rows = []
        for name, r in metrics["results"].items():
            rows.append({
                "الموديل": name,
                "Accuracy": round(r["accuracy"], 4),
                "Precision": round(r["precision"], 4),
                "Recall": round(r["recall"], 4),
                "F1": round(r["f1"], 4),
                "وقت التدريب (ث)": r["train_seconds"],
            })
        table = pd.DataFrame(rows).sort_values("F1", ascending=False)
        st.dataframe(table, hide_index=True)
        st.success("الموديل الأفضل: %s بدقة %.2f%%" % (best, res["accuracy"] * 100))
        if os.path.exists(os.path.join(FIG, "model_comparison.png")):
            st.image(os.path.join(FIG, "model_comparison.png"),
                     caption="مقارنة الدقة والـ F1 بين الموديلات التلاتة")

    with right:
        st.subheader("مصفوفة الالتباس (Confusion Matrix)")
        if os.path.exists(os.path.join(FIG, "confusion_matrix.png")):
            st.image(os.path.join(FIG, "confusion_matrix.png"),
                     caption="الصف = الحقيقة، العمود = توقع الموديل")

    st.markdown("---")
    left2, right2 = st.columns([1, 1.1])

    with left2:
        st.subheader("أهم الـ features")
        if os.path.exists(os.path.join(FIG, "feature_importance.png")):
            st.image(os.path.join(FIG, "feature_importance.png"),
                     caption="أهم 15 feature حسب موديل %s"
                             % (metrics.get("importance_model") or best))

    with right2:
        st.subheader("الداتا بعد التنضيف")
        st.markdown(
            """
- **Train:** {train:,} فلو (الخام {train_raw:,})
- **Test:** {test:,} فلو (الخام {test_raw:,})
- **صفوف مكررة اتشالت:** {dup:,}
- **قيم ناقصة:** {miss:,}
- **نسبة الهجمات في التدريب:** {atk:.1f}%
- **عدد الـ features بعد الـ encoding:** {feat}
            """.format(
                train=data["train_rows_clean"], train_raw=data["train_rows_raw"],
                test=data["test_rows_clean"], test_raw=data["test_rows_raw"],
                dup=data["train_duplicates_removed"] + data["test_duplicates_removed"],
                miss=data["missing_values"], atk=data["train_attack_ratio"] * 100,
                feat=metrics["n_features_after_encoding"],
            )
        )
        st.info(
            "الدقة حوالي 80% على الـ test الرسمي مش ضعف: مجموعة الاختبار فيها أنواع هجوم "
            "الموديل ما شفهاش في التدريب. لو قسمنا الداتا عشوائي هتطلع 99%، بس الرقم ده "
            "مضلل والرقم الرسمي هو اللي يتكتب في البحث."
        )

    st.markdown("---")
    st.subheader("إزاي تقرأ الأرقام دي")
    st.markdown(
        """
- **Accuracy**: نسبة التوقعات الصح من الإجمالي. لوحدها مش كفاية لما الداتا غير متوازنة.
- **Precision**: من كل اللي الموديل قال عليه هجوم، كام واحد فعلاً هجوم.
- **Recall**: من كل الهجمات الحقيقية، الموديل لقط كام منها. ده الأهم في الأمن.
- **F1**: متوسط بين Precision و Recall.
- **False alarm rate**: ترافيك سليم بيتصنف هجوم، وبيملّي المحلل بإنذارات كاذبة.
- **Missed attacks**: هجمات عدّت من غير ما تبان، ودي أخطر حاجة.
        """
    )
    st.caption("من القائمة على الشمال: محاكاة مباشرة، أو جرّب فلو بنفسك.")


main()


# ==================== FILE: pages/live_simulation.py ====================

"""
Live traffic simulation: the dashboard replays real test flows one batch at a
time and flags the attacks, like a SOC screen.
"""

import json
import os
import time

import numpy as np
import pandas as pd
import streamlit as st

ART = "artifacts"


@st.cache_data
def load_stream():
    df = pd.read_csv(os.path.join(ART, "stream_sample.csv"))
    with open(os.path.join(ART, "metrics.json")) as f:
        m = json.load(f)
    return df, m


def draw(ph, df, cursor):
    """Render the dashboard for the first `cursor` flows."""
    seen = df.iloc[:cursor]
    alerts = seen[seen["predicted"] == 1]
    real_attacks = int((seen["actual"] == 1).sum())
    caught = int(((seen["actual"] == 1) & (seen["predicted"] == 1)).sum())
    false_alarms = int(((seen["actual"] == 0) & (seen["predicted"] == 1)).sum())

    c1, c2, c3, c4 = ph["metrics"]
    c1.metric("فلوهات اتحللت", "{:,}".format(len(seen)))
    c2.metric("هجمات اتكشفت", "{:,}".format(len(alerts)))
    c3.metric("نسبة الكشف", ("%.1f%%" % (100 * caught / real_attacks)) if real_attacks else "-")
    c4.metric("إنذارات كاذبة", "{:,}".format(false_alarms))

    # share of attacks in every window of 50 flows
    win = 50
    s = seen.copy()
    s["window"] = np.arange(len(s)) // win
    rate = s.groupby("window")["predicted"].mean() * 100
    chart_df = pd.DataFrame({"نسبة الهجمات %": rate.values},
                            index=["#%d" % (i + 1) for i in rate.index])
    ph["chart"].line_chart(chart_df, height=260)

    if len(alerts):
        show = alerts.tail(12).iloc[::-1].copy()
        show["الاحتمال %"] = (show["attack_probability"] * 100).round(1)
        show["الحقيقة"] = np.where(show["actual"] == 1, "هجوم", "سليم")
        cols = ["service", "protocol_type", "src_bytes", "dst_bytes",
                "dst_host_count", "الاحتمال %", "الحقيقة"]
        ph["table"].dataframe(
            show[cols].rename(columns={
                "service": "الخدمة", "protocol_type": "البروتوكول",
                "src_bytes": "بايتات مرسلة", "dst_bytes": "بايتات مستلمة",
                "dst_host_count": "عدد الاتصالات"}),
            hide_index=True)
    else:
        ph["table"].info("مفيش هجمات في الفلوهات دي لحد دلوقتي.")

    ph["progress"].progress(min(cursor / len(df), 1.0),
                            text="اتحلل %d من %d فلو" % (cursor, len(df)))


def main():
    if not os.path.exists(os.path.join(ART, "stream_sample.csv")):
        st.error("مفيش داتا. شغّل الأول:  python train_model.py")
        st.stop()

    df, metrics = load_stream()

    st.title("محاكاة ترافيك مباشر")
    st.caption(
        "اللوحة بتعيد تشغيل %d فلو حقيقي من الـ test set كأنهم ترافيك داخل على الشبكة، "
        "والموديل (%s) بيحكم على كل واحد." % (len(df), metrics["best_model"])
    )

    if "cursor" not in st.session_state:
        st.session_state.cursor = min(400, len(df))

    b1, b2, b3, _ = st.columns([1, 1, 1, 2])
    step = b1.button("+ 100 فلو", type="secondary")
    auto = b2.button("تشغيل تلقائي", type="primary")
    reset = b3.button("من الأول")

    if reset:
        st.session_state.cursor = 0
        st.rerun()
    if step:
        st.session_state.cursor = min(st.session_state.cursor + 100, len(df))

    ph = {"metrics": [c.empty() for c in st.columns(4)]}
    st.markdown("#### نسبة الهجمات على مدى البث")
    ph["chart"] = st.empty()
    st.markdown("#### آخر الإنذارات")
    ph["table"] = st.empty()
    ph["progress"] = st.empty()

    draw(ph, df, st.session_state.cursor)

    if auto:
        bar = st.progress(0.0, text="جاري البث...")
        for i in range(20):
            if st.session_state.cursor >= len(df):
                break
            st.session_state.cursor = min(st.session_state.cursor + 50, len(df))
            draw(ph, df, st.session_state.cursor)
            pct = (i + 1) / 20
            bar.progress(pct, text="جاري البث... %d فلو" % st.session_state.cursor)
            time.sleep(0.35)
        bar.empty()

    st.markdown("---")
    st.caption(
        "ملحوظة: دي محاكاة من الـ test set. التشغيل على شبكة لايف محتاج التقاط الباكتات "
        "بـ scapy أو CICFlowMeter وتحويلها لنفس الـ 41 feature."
    )


main()


# ==================== FILE: pages/try_a_flow.py ====================

"""
Try a single network flow: describe its features and the model says whether
it looks like an attack or normal traffic.
"""

import os

import joblib
import pandas as pd
import streamlit as st

import preprocess as pp

ART = "artifacts"


@st.cache_resource
def load_model():
    return joblib.load(os.path.join(ART, "best_model.joblib"))


@st.cache_data
def load_sample():
    return pd.read_csv(os.path.join(ART, "stream_sample.csv"))


def main():
    if not os.path.exists(os.path.join(ART, "best_model.joblib")):
        st.error("مفيش موديل. شغّل الأول:  python train_model.py")
        st.stop()

    model = load_model()
    sample = load_sample()
    benign = sample[sample["actual"] == 0].iloc[0]
    # a clearly detected attack, so the demo shows a real detection
    attack = sample[sample["actual"] == 1].sort_values(
        "attack_probability", ascending=False).iloc[0]

    st.title("جرّب فلو بنفسك")
    st.caption("عدّل خصائص فلو شبكة وشوف الموديل هيقول عليه إيه. "
               "القيم الافتراضية من فلو سليم حقيقي.")

    example = st.radio("اختار مثال جاهز من الـ test set",
                       ["فلو سليم", "فلو هجوم"], horizontal=True)
    row = benign if example == "فلو سليم" else attack

    with st.form("flow"):
        st.markdown("##### خصائص الفلو")
        c1, c2, c3 = st.columns(3)
        protos = ["tcp", "udp", "icmp"]
        protocol = c1.selectbox("البروتوكول (protocol_type)", protos,
                                index=protos.index(row["protocol_type"]))
        service = c2.text_input("الخدمة (service)", value=str(row["service"]),
                                help="مثال: http, ftp, private, domain")
        flags = ["SF", "S0", "REJ", "RSTO", "RSTR", "SH"]
        flag = c3.selectbox("حالة الاتصال (flag)", flags,
                            index=flags.index(row["flag"]) if row["flag"] in flags else 0)

        c4, c5, c6 = st.columns(3)
        src_bytes = c4.number_input("بايتات مرسلة (src_bytes)", 0, 10_000_000,
                                    int(row["src_bytes"]))
        dst_bytes = c5.number_input("بايتات مستلمة (dst_bytes)", 0, 10_000_000,
                                    int(row["dst_bytes"]))
        count = c6.number_input("عدد الاتصالات لنفس الـ host (count)", 0, 10000,
                                int(row["count"]))

        c7, c8, c9 = st.columns(3)
        srv_count = c7.number_input("srv_count", 0, 10000, int(row["srv_count"]))
        serror = c8.slider("نسبة أخطاء SYN (serror_rate)", 0.0, 1.0,
                           float(row["serror_rate"]), 0.01)
        dst_host_count = c9.number_input("dst_host_count", 0, 255,
                                         int(row["dst_host_count"]))

        go = st.form_submit_button("حلّل الفلو", type="primary")

    if go:
        flow = {c: row[c] for c in pp.NUMERIC}
        flow.update({"protocol_type": protocol, "service": service, "flag": flag,
                     "src_bytes": src_bytes, "dst_bytes": dst_bytes, "count": count,
                     "srv_count": srv_count, "serror_rate": serror,
                     "dst_host_count": dst_host_count})

        X = pd.DataFrame([flow])[pp.CATEGORICAL + pp.NUMERIC]
        pred = model.predict(X)[0]
        classes = list(model.classes_)
        p_attack = float(model.predict_proba(X)[0][classes.index(1)]) if 1 in classes else 0.0

        st.markdown("---")
        a, b = st.columns([1, 2])
        a.metric("احتمال إنه هجوم", "%.1f%%" % (p_attack * 100))
        if pred == 1:
            b.error("**الموديل بيقول: هجوم.** الفلو ده شبه الهجمات اللي اتدرب عليها.")
        else:
            b.success("**الموديل بيقول: ترافيك سليم.** مفيش مؤشرات هجوم في الفلو ده.")
        st.progress(min(max(p_attack, 0.0), 1.0))

    st.markdown("---")
    with st.expander("تحليل بالجملة: ارفع ملف CSV فيه فلوهات كتير"):
        st.write("الملف لازم يكون فيه نفس الأعمدة: "
                 + ", ".join(pp.CATEGORICAL + pp.NUMERIC[:5]) + " ...")
        up = st.file_uploader("CSV", type=["csv"])
        if up is not None:
            df = pd.read_csv(up)
            missing = [c for c in pp.CATEGORICAL + pp.NUMERIC if c not in df.columns]
            if missing:
                st.error("ناقص أعمدة: %s" % ", ".join(missing[:8]))
            else:
                preds = model.predict(df[pp.CATEGORICAL + pp.NUMERIC])
                df["prediction"] = ["هجوم" if p == 1 else "سليم" for p in preds]
                st.success("اتحلل %d فلو، منهم %d هجوم" % (len(df), int((preds == 1).sum())))
                st.dataframe(df[["prediction"] + pp.CATEGORICAL + pp.NUMERIC[:4]].head(50),
                             hide_index=True)

    st.caption("الصفحة دي بتستخدم نفس preprocess.py اللي اتدرب عليه الموديل، "
               "فأي فلو جديد بيمر بنفس التنضيف والـ encoding.")


main()
