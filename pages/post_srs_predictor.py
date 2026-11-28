import math
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

from core.ml_trainer import MODEL_PATH, train_and_evaluate_pipeline
from core.synthetic_srs_cohort import CLASS_NAMES, FEATURE_COLUMNS, _compute_bed_lqc

st.set_page_config(page_title="Post-SRS Radionecrosis vs Recurrence", layout="wide")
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

# --- SIDEBAR: INPUT PASIEN EVALUASI PASCA-SRS ---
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

    gtv_vol = st.slider("Volume GTV Awal (cm³)", 0.5, 25.0, 6.2, 0.2)
    fractions = st.selectbox("Jumlah Fraksi SRS", [1, 3, 5], index=0)
    dose_fx = st.slider("Dosis per Fraksi (Gy)", 5.0, 24.0, 20.0 if fractions == 1 else 8.0, 0.5)
    v12_cc = st.slider("V12Gy Otak Normal (cm³)", 0.5, 35.0, 11.5, 0.5)
    prior_wbrt = st.checkbox("Riwayat Whole Brain RT (WBRT) Sebelumnya", value=False)
    concurrent_ici = st.checkbox("Terapi Imunoterapi / Targeted Konkuren", value=True)
    months_post = st.slider("Waktu Evaluasi Pasca-SRS (bulan)", 2.0, 30.0, 10.0, 0.5)

    st.subheader("Biomarker MRI Multiparametrik & PET")
    rcbv = st.slider("DSC-MRI rCBV Ratio", 0.5, 4.5, 1.25, 0.05)
    pet_tbr = st.slider("FET / FDOPA-PET TBR Ratio", 0.8, 4.5, 1.50, 0.05)
    adc = st.slider("DWI ADC Ratio", 0.5, 2.2, 1.42, 0.02)

# Kalkulasi turunan biofisika pasien saat ini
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

# --- PREDIKSI PROBABILITAS ---
probs = model.predict_proba(patient_df)[0]
p_ctrl, p_rn, p_tr = probs[0] * 100.0, probs[1] * 100.0, probs[2] * 100.0

col1, col2, col3, col4 = st.columns(4)
col1.metric("Probabilitas Controlled", f"{p_ctrl:.1f}%")
col2.metric("Risiko Radionekrosis (RN)", f"{p_rn:.1f}%")
col3.metric("Risiko Rekurensi Tumor (TR)", f"{p_tr:.1f}%")
col4.metric("Test Macro ROC-AUC", f"{metrics['test_macro_auc']:.3f}")

# Guardrail Interpretasi Klinis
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

# --- VISUALISASI SHAP LOKAL (PASIEN INDIVIDUAL) ---
st.subheader("Interpretasi SHAP Tingkat Pasien (Waterfall Plot)")
explainer = shap.TreeExplainer(model)
shap_patient = explainer(patient_df)

tab_rn, tab_tr = st.tabs(
    ["Penjelasan Risiko Radionekrosis (Kelas 1)", "Penjelasan Risiko Rekurensi Tumor (Kelas 2)"]
)

with tab_rn:
    fig_rn, ax_rn = plt.subplots(figsize=(8, 4.5))
    shap.plots.waterfall(shap_patient[0, :, 1], max_display=10, show=False)
    st.pyplot(plt.gcf(), clear_figure=True)

with tab_tr:
    fig_tr, ax_tr = plt.subplots(figsize=(8, 4.5))
    shap.plots.waterfall(shap_patient[0, :, 2], max_display=10, show=False)
    st.pyplot(plt.gcf(), clear_figure=True)

st.divider()

# --- VISUALISASI SHAP GLOBAL (KOHORT VALIDASI) ---
st.subheader("Pentingnya Fitur Global Kohort (SHAP Beeswarm)")
sample_cohort = X_test.iloc[:300]
shap_cohort = explainer(sample_cohort)

global_class = st.radio(
    "Pilih Target Kelas untuk Analisis Global:",
    options=[1, 2],
    format_func=lambda idx: f"Kelas {idx}: {CLASS_NAMES[idx]}",
    horizontal=True,
)

fig_glob, ax_glob = plt.subplots(figsize=(9, 5))
shap.plots.beeswarm(shap_cohort[:, :, global_class], max_display=12, show=False)
st.pyplot(plt.gcf(), clear_figure=True)
