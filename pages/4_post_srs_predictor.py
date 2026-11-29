from datetime import datetime

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

from agents.tumor_board_agent import (
    TumorBoardSynthesizerAgent,
    extract_top_k_shap,
)
from agents.tumor_board_schema import TumorBoardPayload
from core.clinical_evaluation import build_calibration_and_dca_figures
from core.ml_trainer import MODEL_PATH, train_and_evaluate_pipeline
from core.pdf_report_exporter import generate_tumor_board_pdf
from core.synthetic_srs_cohort import CLASS_NAMES, FEATURE_COLUMNS, _compute_bed_lqc

st.title("Post-SRS Surveillance Predictor: Radionekrosis vs. Rekurensi Tumor")
st.caption(
    "Explainable Machine Learning (XGBoost + SHAP) — Decision-Support & Educational Simulator"
)


@st.cache_resource
def load_or_train_model():
    if MODEL_PATH.exists():
        bundle = joblib.load(MODEL_PATH)
        _, _, X_test, y_test = train_and_evaluate_pipeline(
            n_samples=3000, seed=42, save_artifact=False
        )
        return bundle["model"], bundle["metrics"], X_test, y_test
    return train_and_evaluate_pipeline(n_samples=3000, seed=42, save_artifact=True)


model, metrics, X_test, y_test = load_or_train_model()

default_gtv = float(np.clip(st.session_state.get("shared_gtv_volume_cc", 6.2), 0.5, 25.0))
default_v12 = float(np.clip(st.session_state.get("shared_v12_equiv_cc", 11.5), 0.5, 35.0))
default_rcbv = float(np.clip(st.session_state.get("shared_rcbv_ratio", 1.25), 0.5, 4.5))
default_adc = float(np.clip(st.session_state.get("shared_adc_ratio", 1.42), 0.5, 2.2))

# --- SIDEBAR: INPUT PASIEN EVALUASI PASCA-SRS & GEMINI ---
with st.sidebar:
    st.header("Parameter Pasien Follow-Up")
    hist_label = st.selectbox(
        "Histopatologi Primer",
        [
            "Brain Metastasis (Standard)",
            "Brain Metastasis (Melanoma / RCC)",
            "Glioblastoma (GBM)",
            "Meningioma Grade I",
        ],
    )
    hist_map_rev = {
        "Brain Metastasis (Standard)": (0, 10.0),
        "Brain Metastasis (Melanoma / RCC)": (1, 3.5),
        "Glioblastoma (GBM)": (2, 9.0),
        "Meningioma Grade I": (3, 3.0),
    }
    hist_code, ab_val = hist_map_rev[hist_label]

    gtv_vol = st.slider("Volume GTV Awal (cm³)", 0.5, 25.0, default_gtv, 0.2)
    fractions = st.selectbox("Jumlah Fraksi SRS", [1, 3, 5], index=0)
    dose_fx = st.slider("Dosis per Fraksi (Gy)", 5.0, 24.0, 20.0 if fractions == 1 else 8.0, 0.5)
    v12_cc = st.slider("V12Gy Otak Normal (cm³)", 0.5, 35.0, default_v12, 0.5)
    prior_wbrt = st.checkbox("Riwayat Whole Brain RT (WBRT) Sebelumnya", value=False)
    concurrent_ici = st.checkbox("Terapi Imunoterapi / Targeted Konkuren", value=True)
    months_post = st.slider("Waktu Evaluasi Pasca-SRS (bulan)", 2.0, 30.0, 10.0, 0.5)

    st.subheader("Biomarker MRI Multiparametrik & PET")
    rcbv = st.slider("DSC-MRI rCBV Ratio", 0.5, 4.5, default_rcbv, 0.05)
    pet_tbr = st.slider("FET / FDOPA-PET TBR Ratio", 0.8, 4.5, 1.50, 0.05)
    adc = st.slider("DWI ADC Ratio", 0.5, 2.2, default_adc, 0.02)

    st.divider()
    st.header("Konfigurasi Gemini Tumor Board")
    gemini_key = st.text_input(
        "Google Gemini API Key",
        type="password",
        help="Kosongkan untuk menjalankan mode simulasi offline deterministik.",
    )
    gemini_model = st.selectbox(
        "Model Gemini",
        ["gemini-3.8-flash", "gemini-3.8-flash-lite", "gemini-3.1-pro-preview"],
        index=0,
    )
    if gemini_key and st.button("Cek Daftar Model Aktif API Key"):
        probe_agent = TumorBoardSynthesizerAgent(api_key=gemini_key.strip())
        active_list = probe_agent.discover_active_models()
        if active_list:
            st.success("Model aktif: " + ", ".join(active_list))
        else:
            st.warning("Tidak dapat mengambil daftar model (periksa API key).")

# --- 1. KALKULASI TURUNAN BIOFISIKA & PREDIKSI XGBOOST ---
bed_val = float(_compute_bed_lqc(np.array([fractions]), np.array([dose_fx]), np.array([ab_val]))[0])
eqd2_val = bed_val / (1.0 + (2.0 / ab_val))

patient_df = pd.DataFrame(
    [
        {
            "histology_code": hist_code,
            "gtv_volume_cc": gtv_vol,
            "fractions": fractions,
            "dose_per_fx_gy": dose_fx,
            "bed_tumor_gy": round(bed_val, 2),
            "eqd2_tumor_gy": round(eqd2_val, 2),
            "v12_equiv_cc": v12_cc,
            "prior_wbrt": int(prior_wbrt),
            "concurrent_ici": int(concurrent_ici),
            "months_post_srs": months_post,
            "rcbv_ratio": rcbv,
            "pet_tbr_ratio": pet_tbr,
            "adc_ratio": adc,
        }
    ]
)[FEATURE_COLUMNS]

probs = model.predict_proba(patient_df)[0]
p_ctrl, p_rn, p_tr = probs[0] * 100.0, probs[1] * 100.0, probs[2] * 100.0

col1, col2, col3, col4 = st.columns(4)
col1.metric("Probabilitas Controlled", f"{p_ctrl:.1f}%")
col2.metric("Risiko Radionekrosis (RN)", f"{p_rn:.1f}%")
col3.metric("Risiko Rekurensi Tumor (TR)", f"{p_tr:.1f}%")
col4.metric("Test Macro ROC-AUC", f"{metrics['test_macro_auc']:.3f}")

if p_rn >= 55.0 and p_rn > p_tr:
    st.warning(
        "**Profil Dominan Radionekrosis:** Pertimbangkan tata laksana konservatif "
        "(kortikosteroid tapering atau bevacizumab) dan evaluasi MRI perfusi serial sebelum biopsi/reseksi."
    )
elif p_tr >= 55.0 and p_tr > p_rn:
    st.error(
        "**Profil Dominan Rekurensi Tumor Sejati:** Tingginya rCBV/PET-TBR atau rendahnya BED "
        "mengarahkan pada progresivitas neoplastik. Diskusikan reseksi bedah, LITT, atau re-SRS."
    )
else:
    st.info(
        "**Zona Transisi / Mixed Pathology:** Lesi menunjukkan karakteristik tumpang tindih "
        "antara perubahan pasca-radiasi dan aktivitas tumor residu. Disarankan diskusi Tumor Board."
    )

st.divider()

# --- 2. VISUALISASI SHAP LOKAL & GLOBAL ---
st.subheader("Interpretasi SHAP Tingkat Pasien (Waterfall Plot)")
explainer = shap.TreeExplainer(model)
shap_patient = explainer(patient_df)

top5_rn = extract_top_k_shap(shap_patient, patient_df, class_idx=1, top_k=5)
top5_tr = extract_top_k_shap(shap_patient, patient_df, class_idx=2, top_k=5)

tab_rn, tab_tr = st.tabs(
    ["Penjelasan Risiko Radionekrosis (Kelas 1)", "Penjelasan Risiko Rekurensi Tumor (Kelas 2)"]
)

with tab_rn:
    fig_rn, ax_rn = plt.subplots(figsize=(8, 4.5))
    shap.plots.waterfall(shap_patient[0, :, 1], max_display=10, show=False)
    st.pyplot(plt.gcf(), clear_figure=True)

with tab_tr:
    fig_tr, ax_
