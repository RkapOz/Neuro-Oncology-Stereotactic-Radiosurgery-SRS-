from pathlib import Path
from typing import Dict, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    brier_score_loss,
    classification_report,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier

from core.synthetic_srs_cohort import (
    CLASS_NAMES,
    FEATURE_COLUMNS,
    generate_synthetic_srs_cohort,
)

MODEL_PATH = Path("artifacts/xgb_post_srs_model.joblib")


def build_xgb_classifier(seed: int = 42) -> XGBClassifier:
    """Konfigurasi XGBoost ringan dan terregularisasi untuk data klinis-dosimetrik."""
    return XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        n_estimators=260,
        max_depth=4,
        learning_rate=0.045,
        subsample=0.82,
        colsample_bytree=0.82,
        min_child_weight=3,
        reg_alpha=0.5,
        reg_lambda=1.5,
        eval_metric="mlogloss",
        random_state=seed,
        n_jobs=2,
    )


def train_and_evaluate_pipeline(
    n_samples: int = 3000, seed: int = 42, save_artifact: bool = True
) -> Tuple[XGBClassifier, Dict, pd.DataFrame, pd.Series]:
    """Menjalankan pembangkitan data, Stratified CV, pelatihan final, dan evaluasi metrik."""
    X, y = generate_synthetic_srs_cohort(n_samples=n_samples, seed=seed)

    X_train, X_test, y_train, y_test = train_test_split(
        X[FEATURE_COLUMNS], y, test_size=0.20, stratify=y, random_state=seed
    )

    # 1. Stratified 5-Fold Cross-Validation
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cv_aucs = []
    for train_idx, val_idx in skf.split(X_train, y_train):
        clf_fold = build_xgb_classifier(seed=seed)
        clf_fold.fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
        val_probs = clf_fold.predict_proba(X_train.iloc[val_idx])
        cv_aucs.append(
            roc_auc_score(y_train.iloc[val_idx], val_probs, multi_class="ovr", average="macro")
        )

    # 2. Pelatihan Model Final pada seluruh X_train
    model = build_xgb_classifier(seed=seed)
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_test, y_test)],
        verbose=False,
    )

    # 3. Evaluasi pada Hold-out Test Set
    test_probs = model.predict_proba(X_test)
    test_preds = np.argmax(test_probs, axis=1)

    macro_auc = roc_auc_score(y_test, test_probs, multi_class="ovr", average="macro")
    rn_auc = roc_auc_score((y_test == 1).astype(int), test_probs[:, 1])
    tr_auc = roc_auc_score((y_test == 2).astype(int), test_probs[:, 2])

    brier_rn = brier_score_loss((y_test == 1).astype(int), test_probs[:, 1])
    brier_tr = brier_score_loss((y_test == 2).astype(int), test_probs[:, 2])

    metrics = {
        "cv_macro_auc_mean": round(float(np.mean(cv_aucs)), 4),
        "cv_macro_auc_std": round(float(np.std(cv_aucs)), 4),
        "test_macro_auc": round(float(macro_auc), 4),
        "test_auc_radionecrosis": round(float(rn_auc), 4),
        "test_auc_recurrence": round(float(tr_auc), 4),
        "brier_radionecrosis": round(float(brier_rn), 4),
        "brier_recurrence": round(float(brier_tr), 4),
        "test_log_loss": round(float(log_loss(y_test, test_probs)), 4),
        "classification_report": classification_report(
            y_test, test_preds, target_names=CLASS_NAMES, output_dict=True
        ),
    }

    if save_artifact:
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": model, "metrics": metrics}, MODEL_PATH)

    return model, metrics, X_test, y_test
