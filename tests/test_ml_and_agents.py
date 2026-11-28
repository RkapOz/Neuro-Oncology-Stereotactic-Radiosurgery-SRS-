import numpy as np
import pytest
import shap

from agents.tumor_board_agent import TumorBoardSynthesizerAgent, extract_top_k_shap
from agents.tumor_board_schema import TumorBoardPayload
from core.clinical_evaluation import compute_calibration_metrics, compute_decision_curve
from core.synthetic_srs_cohort import FEATURE_COLUMNS, generate_synthetic_srs_cohort


def test_synthetic_cohort_schema_and_class_balance():
    """Memastikan dataset sintetis bebas NaN dan memiliki ketiga kelas klinis."""
    X, y = generate_synthetic_srs_cohort(n_samples=500, seed=7)

    assert list(X.columns) == FEATURE_COLUMNS
    assert not X.isna().any().any()
    assert set(y.unique()) == {0, 1, 2}


def test_xgb_probability_simplex_and_discrimination(trained_xgb_bundle):
    """Probabilitas prediksi 3 kelas harus berjumlah 1.0 dan Macro ROC-AUC > 0.80."""
    model = trained_xgb_bundle["model"]
    metrics = trained_xgb_bundle["metrics"]
    X_test = trained_xgb_bundle["X_test"]

    probs = model.predict_proba(X_test)
    assert probs.shape == (len(X_test), 3)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    assert metrics["test_macro_auc"] > 0.80
    assert 0.0 <= metrics["brier_radionecrosis"] < 0.25


def test_shap_local_additivity_and_top_k_extraction(trained_xgb_bundle):
    """Jumlah base_value + SHAP harus sama dengan margin mentah model XGBoost."""
    model = trained_xgb_bundle["model"]
    patient_df = trained_xgb_bundle["X_test"].iloc[[0]]

    explainer = shap.TreeExplainer(model)
    shap_exp = explainer(patient_df)
    raw_margins = model.predict(patient_df, output_margin=True)[0]

    for class_idx in range(3):
        reconstructed_margin = float(shap_exp.base_values[0, class_idx]) + float(
            np.sum(shap_exp.values[0, :, class_idx])
        )
        assert reconstructed_margin == pytest.approx(float(raw_margins[class_idx]), abs=1e-4)

    top5_rn = extract_top_k_shap(shap_exp, patient_df, class_idx=1, top_k=5)
    assert len(top5_rn) == 5
    # Pastikan terurut berdasarkan magnitudo absolut SHAP terbesar
    magnitudes = [abs(item.shap_value) for item in top5_rn]
    assert magnitudes == sorted(magnitudes, reverse=True)


def test_calibration_and_decision_curve_properties(trained_xgb_bundle):
    """Memverifikasi metrik kalibrasi dan Net Benefit pada Decision Curve Analysis."""
    model = trained_xgb_bundle["model"]
    X_test = trained_xgb_bundle["X_test"]
    y_test = trained_xgb_bundle["y_test"]

    probs = model.predict_proba(X_test)
    y_tr = (np.asarray(y_test) == 2).astype(int)

    cal = compute_calibration_metrics(y_tr, probs[:, 2], n_bins=8)
    assert 0.0 <= cal["ece"] <= 1.0
    assert cal["calibration_slope"] > 0.5

    dca_df = compute_decision_curve(y_tr, probs[:, 2])
    assert (dca_df["nb_none"] == 0.0).all()
    # Pada ambang moderat (pt = 0.35), model harus mengungguli strategi Treat None
    row_35 = dca_df.loc[np.isclose(dca_df["threshold"], 0.35)].iloc[0]
    assert row_35["nb_model"] > 0.0


def test_tumor_board_agent_offline_fallback(trained_xgb_bundle):
    """Agen Tumor Board harus menghasilkan laporan Pydantic valid tanpa API key."""
    model = trained_xgb_bundle["model"]
    patient_df = trained_xgb_bundle["X_test"].iloc[[0]]
    shap_exp = shap.TreeExplainer(model)(patient_df)

    payload = TumorBoardPayload(
        histology_label="Brain Metastasis (Standard)",
        gtv_volume_cc=5.2,
        fractions=1,
        dose_per_fx_gy=20.0,
        bed_tumor_gy=45.2,
        eqd2_tumor_gy=37.7,
        v12_equiv_cc=12.4,
        months_post_srs=11.0,
        prob_controlled_pct=15.0,
        prob_radionecrosis_pct=68.0,
        prob_recurrence_pct=17.0,
        top5_shap_radionecrosis=extract_top_k_shap(shap_exp, patient_df, class_idx=1, top_k=5),
        top5_shap_recurrence=extract_top_k_shap(shap_exp, patient_df, class_idx=2, top_k=5),
    )

    agent = TumorBoardSynthesizerAgent(api_key=None)
    report = agent.generate_report(payload)

    assert "Radionekrosis" in report.primary_impression
    assert len(report.neurosurgery_considerations) >= 1
    assert "DPJP" in report.human_in_the_loop_notice
