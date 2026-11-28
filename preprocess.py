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


