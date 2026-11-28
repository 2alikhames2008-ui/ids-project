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


