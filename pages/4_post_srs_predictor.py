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
    fig_tr, ax_tr = plt.subplots(figsize=(8, 4.5))
    shap.plots.waterfall(shap_patient[0, :, 2], max_display=10, show=False)
    st.pyplot(plt.gcf(), clear_figure=True)

st.divider()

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

st.divider()

# --- 3. VALIDASI KALIBRASI & DECISION CURVE ANALYSIS ---
st.subheader("Validasi Kalibrasi Model & Decision Curve Analysis (DCA)")
test_probs_cohort = model.predict_proba(X_test)
fig_cal, fig_dca, eval_summary = build_calibration_and_dca_figures(
    y_test=y_test, test_probs=test_probs_cohort
)

c1, c2, c3, c4 = st.columns(4)
c1.metric(
    "Radionekrosis Brier / ECE",
    f"{eval_summary['cal_rn']['brier_score']} / {eval_summary['cal_rn']['ece']}",
)
c2.metric(
    "Radionekrosis Cal. Slope",
    f"{eval_summary['cal_rn']['calibration_slope']}",
    help="Nilai mendekati 1.0 menunjukkan kalibrasi tanpa overfitting.",
)
c3.metric(
    "Rekurensi Brier / ECE",
    f"{eval_summary['cal_tr']['brier_score']} / {eval_summary['cal_tr']['ece']}",
)
c4.metric(
    "Rekurensi Cal. Slope",
    f"{eval_summary['cal_tr']['calibration_slope']}",
    help="Nilai mendekati 1.0 menunjukkan kalibrasi tanpa overfitting.",
)

tab_cal, tab_dca = st.tabs(
    ["1. Reliability Diagram (Kalibrasi)", "2. Decision Curve Analysis (Net Benefit)"]
)

with tab_cal:
    st.plotly_chart(fig_cal, use_container_width=True)
    st.caption(
        "Garis yang berimpit dengan diagonal putus-putus menandakan bahwa prediksi risiko model "
        "sesuai secara proporsional dengan kejadian patologis sebenarnya."
    )

with tab_dca:
    st.plotly_chart(fig_dca, use_container_width=True)
    selected_pt = st.slider(
        "Simulasi Ambang Probabilitas Keputusan Bedah / Intervensi (pt):",
        min_value=0.10,
        max_value=0.75,
        value=0.35,
        step=0.05,
        help="Contoh: pt = 0.35 berarti dokter bersedia melakukan reseksi/biopsi jika risiko rekurensi >= 35%.",
    )
    dca_tr_df = eval_summary["dca_tr"]
    closest_row = dca_tr_df.iloc[(dca_tr_df["threshold"] - selected_pt).abs().argsort()[:1]].iloc[0]

    col_nb1, col_nb2, col_nb3 = st.columns(3)
    col_nb1.metric("Net Benefit Model (TR)", f"{closest_row['nb_model']:.3f}")
    col_nb2.metric("Net Benefit Treat All", f"{closest_row['nb_all']:.3f}")
    col_nb3.metric(
        "Kraniotomi / Biopsi Tidak Perlu Dihindari",
        f"{max(0.0, closest_row['interventions_avoided_per_100']):.1f} per 100 pasien",
    )

st.divider()

# --- 4. SINTESIS TUMOR BOARD (GEMINI AI / FALLBACK) & EKSPOR PDF/MD ---
st.subheader("Sintesis Rekomendasi Klinis: Neuro-Oncology Tumor Board")

tb_payload = TumorBoardPayload(
    histology_label=hist_label,
    gtv_volume_cc=gtv_vol,
    fractions=fractions,
    dose_per_fx_gy=dose_fx,
    bed_tumor_gy=round(bed_val, 2),
    eqd2_tumor_gy=round(eqd2_val, 2),
    v12_equiv_cc=v12_cc,
    months_post_srs=months_post,
    prob_controlled_pct=round(float(p_ctrl), 1),
    prob_radionecrosis_pct=round(float(p_rn), 1),
    prob_recurrence_pct=round(float(p_tr), 1),
    top5_shap_radionecrosis=top5_rn,
    top5_shap_recurrence=top5_tr,
)

# Selalu siapkan laporan deterministik dasar agar ekspor PDF/MD siap setiap saat
if st.button("Susun Rekomendasi Tumor Board (Gemini AI)", type="primary"):
    with st.spinner("Mensintesis probabilitas XGBoost dan kontribusi SHAP..."):
        agent = TumorBoardSynthesizerAgent(
            api_key=gemini_key.strip() or None,
            model_name=gemini_model,
        )
        st.session_state["latest_tb_report"] = agent.generate_report(tb_payload)

report = st.session_state.get("latest_tb_report")
if report is None:
    report = TumorBoardSynthesizerAgent(api_key=None).generate_report(tb_payload)

st.markdown(f"#### Kesan Utama: `{report.primary_impression}`")
st.caption(f"Tingkat Kepastian Diagnostik: **{report.diagnostic_certainty_tier}**")
st.info(report.executive_summary)

with st.expander("Analisis Mekanistik Top-5 Fitur SHAP", expanded=True):
    st.write(report.shap_mechanistic_synthesis)
    c_shap1, c_shap2 = st.columns(2)
    with c_shap1:
        st.markdown("**Top-5 Pendorong Radionekrosis (Kelas 1):**")
        for item in top5_rn:
            st.write(
                f"- **{item.clinical_label}** (`{item.patient_value}`): "
                f"SHAP `{item.shap_value:+.4f}` ({item.impact_direction})"
            )
    with c_shap2:
        st.markdown("**Top-5 Pendorong Rekurensi Tumor (Kelas 2):**")
        for item in top5_tr:
            st.write(
                f"- **{item.clinical_label}** (`{item.patient_value}`): "
                f"SHAP `{item.shap_value:+.4f}` ({item.impact_direction})"
            )

col_ns, col_ro, col_mo = st.columns(3)
with col_ns:
    st.markdown("**Pertimbangan Bedah Saraf**")
    for point in report.neurosurgery_considerations:
        st.write(f"- {point}")
with col_ro:
    st.markdown("**Pertimbangan Onkologi Radiasi**")
    for point in report.radiation_oncology_considerations:
        st.write(f"- {point}")
with col_mo:
    st.markdown("**Tata Laksana Neuro-Onkologi**")
    for point in report.medical_neurooncology_plan:
        st.write(f"- {point}")

st.markdown("**Rekomendasi Pemeriksaan Penunjang Lanjutan:**")
for w in report.recommended_next_workup:
    st.write(f"- {w}")

st.warning(report.human_in_the_loop_notice)

# Ekspor Markdown & PDF
md_export = f"""# Resume Simulasi Neuro-Oncology Tumor Board
**Kesan Utama:** {report.primary_impression} ({report.diagnostic_certainty_tier})

## Ringkasan Eksekutif
{report.executive_summary}

## Sintesis Mekanistik SHAP
{report.shap_mechanistic_synthesis}

## Rencana Multidisiplin
### Bedah Saraf
{chr(10).join(f"- {x}" for x in report.neurosurgery_considerations)}

### Onkologi Radiasi
{chr(10).join(f"- {x}" for x in report.radiation_oncology_considerations)}

### Neuro-Onkologi Medik
{chr(10).join(f"- {x}" for x in report.medical_neurooncology_plan)}

### Pemeriksaan Lanjutan
{chr(10).join(f"- {x}" for x in report.recommended_next_workup)}

---
> *{report.human_in_the_loop_notice}*
"""

combined_shap_drivers = [
    {
        "clinical_label": item.clinical_label,
        "patient_value": item.patient_value,
        "target_class": "Radionekrosis",
        "shap_value": item.shap_value,
        "impact_direction": item.impact_direction,
    }
    for item in top5_rn[:3]
] + [
    {
        "clinical_label": item.clinical_label,
        "patient_value": item.patient_value,
        "target_class": "Rekurensi Tumor",
        "shap_value": item.shap_value,
        "impact_direction": item.impact_direction,
    }
    for item in top5_tr[:3]
]

pdf_bytes = generate_tumor_board_pdf(
    case_id=f"SRS-{datetime.now().strftime('%Y%m%d-%H%M')}",
    dosimetry_summary={
        "histology_label": hist_label,
        "regimen": f"{fractions} fx x {dose_fx:.1f} Gy",
        "gtv_volume_cc": gtv_vol,
        "bed_tumor_gy": round(bed_val, 2),
        "eqd2_tumor_gy": round(eqd2_val, 2),
        "v12_equiv_cc": v12_cc,
        "months_post_srs": months_post,
        "rcbv_ratio": rcbv,
        "pet_tbr_ratio": pet_tbr,
        "adc_ratio": adc,
    },
    oar_rows=st.session_state.get("latest_oar_rows", []),
    dvh_series=st.session_state.get("latest_dvh_series", []),
    xgb_probabilities={
        "controlled_pct": float(p_ctrl),
        "radionecrosis_pct": float(p_rn),
        "recurrence_pct": float(p_tr),
    },
    top_shap_drivers=combined_shap_drivers,
    tumor_board_report=report,
)

btn_col1, btn_col2 = st.columns(2)
with btn_col1:
    st.download_button(
        label="Unduh Resume Tumor Board (.md)",
        data=md_export,
        file_name="tumor_board_post_srs_note.md",
        mime="text/markdown",
        use_container_width=True,
    )
with btn_col2:
    st.download_button(
        label="Unduh Laporan PDF Siap Cetak (.pdf)",
        data=pdf_bytes,
        file_name="neuro_srs_tumor_board_report.pdf",
        mime="application/pdf",
        use_container_width=True,
    )
