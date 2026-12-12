"""Downstream ML utility & fairness metrics (LogisticRegression, XGBoost, Fairlearn)."""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from typing import Mapping, Sequence

os.environ.setdefault("OMP_NUM_THREADS", "1")

from fairlearn.metrics import demographic_parity_difference
from mbi import Dataset, Domain
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

from privci_j.constraints import DatasetSpec
from privci_j.models import _normalize_domain


@dataclass(frozen=True)
class DownstreamResult:
    """Classification accuracy, AUC, and fairness gap metrics on real test fold."""

    classifier: str
    auc: float
    acc: float
    dp_gap: float
    eo_gap: float
    degenerate_train_label: bool = False

    def to_dict(self) -> dict[str, float | str | bool]:
        return {
            "classifier": self.classifier,
            "auc": float(self.auc),
            "acc": float(self.acc),
            "dp_gap": float(self.dp_gap),
            "eo_gap": float(self.eo_gap),
            "degenerate_train_label": bool(self.degenerate_train_label),
        }


def _make_classifier(name: str, seed: int):
    key = name.strip().lower()
    if key == "lr":
        return LogisticRegression(max_iter=1000, random_state=int(seed))
    if key == "xgb":
        return XGBClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.1,
            subsample=1.0,
            eval_metric="logloss",
            random_state=int(seed),
            n_jobs=1,
            nthread=1,
        )
    raise ValueError(f"Unsupported classifier {name!r}; expected 'lr' or 'xgb'.")


def _safe_equalized_odds_difference(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    s_vals: np.ndarray,
) -> float:
    """Compute EO gap over non-empty (Y, S) subgroups without NaN or phantom-zero rates."""
    s_groups = np.unique(s_vals)
    if s_groups.size < 2:
        return 0.0
    gaps: list[float] = []
    for y_val in (0, 1):
        y_mask = y_true == y_val
        if not np.any(y_mask):
            continue
        rates: list[float] = []
        for s in s_groups:
            mask_ys = y_mask & (s_vals == s)
            if np.any(mask_ys):
                rates.append(float(np.mean(y_pred[mask_ys] == 1)))
        if len(rates) >= 2:
            gaps.append(max(rates) - min(rates))
    return float(max(gaps)) if gaps else 0.0


def evaluate_downstream(
    train_df: pd.DataFrame | Dataset,
    test_df: pd.DataFrame | Dataset,
    domain: Domain | Mapping[str, int],
    spec: DatasetSpec,
    *,
    classifiers: Sequence[str] = ("lr", "xgb"),
    seed: int = 0,
) -> dict[str, DownstreamResult]:
    """Train classifiers on synthetic train_df and evaluate utility/fairness on real test_df."""
    dom = _normalize_domain(domain)
    tr = train_df.df if isinstance(train_df, Dataset) else train_df
    te = test_df.df if isinstance(test_df, Dataset) else test_df
    if len(tr) == 0 or len(te) == 0:
        raise ValueError("train_df and test_df must both be non-empty.")

    if not spec.ml:
        raise ValueError(f"DatasetSpec '{spec.name}' has no 'ml' metadata.")
    inputs = [str(c) for c in spec.ml.get("inputs", [])]
    label = str(spec.ml["label"])
    protected = str(spec.ml["protected"])
    if not inputs:
        raise ValueError(f"DatasetSpec '{spec.name}' ml.inputs is empty.")

    for col in inputs + [label, protected]:
        if col not in dom:
            raise ValueError(f"Column '{col}' missing from domain {dom.attrs}.")
        if col not in tr.columns or col not in te.columns:
            raise ValueError(f"Column '{col}' missing from train/test DataFrames.")

    y_train = tr[label].to_numpy(dtype=np.int64, copy=False)
    y_test = te[label].to_numpy(dtype=np.int64, copy=False)
    s_test = te[protected].to_numpy(dtype=np.int64, copy=False)

    unique_train = np.unique(y_train)
    if unique_train.size < 2:
        maj = int(unique_train[0])
        y_pred = np.full(len(te), maj, dtype=np.int64)
        acc = float(accuracy_score(y_test, y_pred))
        return {
            str(clf_name).strip().lower(): DownstreamResult(
                classifier=str(clf_name).strip().lower(),
                auc=0.5,
                acc=acc,
                dp_gap=0.0,
                eo_gap=0.0,
                degenerate_train_label=True,
            )
            for clf_name in classifiers
        }

    categories = [list(range(int(dom[c]))) for c in inputs]
    encoder = OneHotEncoder(
        categories=categories,
        sparse_output=False,
        handle_unknown="ignore",
        dtype=np.float64,
    )
    x_train = encoder.fit_transform(tr[inputs].to_numpy(dtype=np.int64, copy=False))
    x_test = encoder.transform(te[inputs].to_numpy(dtype=np.int64, copy=False))

    results: dict[str, DownstreamResult] = {}
    has_two_test_classes = np.unique(y_test).size >= 2

    for raw_name in classifiers:
        clf_key = str(raw_name).strip().lower()
        clf = _make_classifier(clf_key, int(seed))
        clf.fit(x_train, y_train)
        y_pred = np.asarray(clf.predict(x_test), dtype=np.int64)
        y_prob = np.asarray(clf.predict_proba(x_test), dtype=np.float64)[:, 1]

        auc = float(roc_auc_score(y_test, y_prob)) if has_two_test_classes else 0.5
        acc = float(accuracy_score(y_test, y_pred))
        if np.unique(s_test).size < 2:
            dp_gap = 0.0
        else:
            dp_gap = float(
                demographic_parity_difference(y_test, y_pred, sensitive_features=s_test)
            )
            if not math.isfinite(dp_gap):
                dp_gap = 0.0
        eo_gap = _safe_equalized_odds_difference(y_test, y_pred, s_test)
        results[clf_key] = DownstreamResult(
            classifier=clf_key,
            auc=auc,
            acc=acc,
            dp_gap=dp_gap,
            eo_gap=eo_gap,
            degenerate_train_label=False,
        )

    return results
