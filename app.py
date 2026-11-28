import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from agents.orchestrator import run_tumor_board_pipeline
from core.radiobiology import LesionInput

st.set_page_config(page_title="NeuroSRS Biophysical Planner", layout="wide")
st.title("Neuro-Oncology & SRS Biophysical Planner")
st.caption(
    "Educational & Clinical Decision-Support Simulator (Human-in-the-Loop Required)"
)

with st.sidebar:
    st.header("1. Parameter Klinis & Anatomis")
    histology = st.selectbox(
        "Histopatologi Lesi",
        [
            "brain_met_standard",
            "brain_met_radioresistant",
            "glioblastoma",
            "meningioma_grade1",
            "vestibular_schwannoma",
        ],
    )
    gtv_vol = st.slider("Volume GTV (cm³)", 0.5, 25.0, 4.5, 0.5)
    mls = st.slider("Midline Shift (mm)", 0.0, 12.0, 1.5, 0.5)

    st.header("2. Jarak ke Organ Kritis (OAR)")
    d_optic = st.slider("Jarak ke Kiasma / N. Optikus (mm)", 0.0, 25.0, 3.5, 0.5)
    d_stem = st.slider("Jarak ke Batang Otak (mm)", 0.0, 25.0, 6.0, 0.5)
    d_cochlea = st.slider("Jarak ke Koklea (mm)", 0.0, 30.0, 12.0, 0.5)

    st.header("3. Riwayat Radiasi & PET Teranostik")
    prior_eqd2 = st.number_input("EQD2 Radiasi Sebelumnya (Gy)", 0.0, 80.0, 0.0, 2.0)
    months_rt = st.number_input("Interval Sejak RT Sebelumnya (bulan)", 0, 120, 12)
    pet_ratio = st.number_input("Rasio SUVmax PET (0 = tidak ada)", 0.0, 10.0, 2.4, 0.1)

lesion = LesionInput(
    histology=histology,
    gtv_volume_cc=gtv_vol,
    midline_shift_mm=mls,
    dist_optic_mm=d_optic,
    dist_brainstem_mm=d_stem,
    dist_cochlea_mm=d_cochlea,
    prior_eqd2_gy=prior_eqd2,
    months_since_prior_rt=months_rt if prior_eqd2 > 0 else None,
    pet_suv_ratio=pet_ratio if pet_ratio > 0 else None,
)

plans = run_tumor_board_pipeline(lesion)

# Tabel Perbandingan Regimen
rows = []
for p in plans:
    rows.append(
        {
            "Regimen": p["regimen"],
            "BED Tumor (Gy)": p["bed_tumor_gy"],
            "EQD2 Tumor (Gy)": p["eqd2_tumor_gy"],
            "TCP Mean (%)": f"{p['tcp_mean_pct']}% {p['tcp_ci95']}",
            "Optic Dmax (Gy)": p["oars"]["optic_pathway"]["d_max_gy"],
            "Brainstem Dmax (Gy)": p["oars"]["brainstem"]["d_max_gy"],
            "V12Gy Otak (cc)": p["v12_equiv_cc"],
            "Status Guardrail": p["guardrail"]["status"],
        }
    )

st.subheader("Komparasi Skema Fraksinasi & Audit Keselamatan")
st.dataframe(pd.DataFrame(rows), use_container_width=True)

# Visualisasi Plotly: TCP vs Risiko NTCP OAR
fig = go.Figure()
regimen_names = [p["regimen"] for p in plans]
fig.add_trace(
    go.Bar(
        name="Tumor Control Probability (TCP %)",
        x=regimen_names,
        y=[p["tcp_mean_pct"] for p in plans],
    )
)
fig.add_trace(
    go.Bar(
        name="NTCP Optic Pathway (%)",
        x=regimen_names,
        y=[p["oars"]["optic_pathway"]["ntcp_pct"] for p in plans],
    )
)
fig.add_trace(
    go.Bar(
        name="NTCP Brainstem (%)",
        x=regimen_names,
        y=[p["oars"]["brainstem"]["ntcp_pct"] for p in plans],
    )
)
fig.update_layout(
    barmode="group",
    title="Trade-Off Kontrol Tumor vs Toksisitas Saraf Kritis (Simulasi Monte Carlo)",
    yaxis_title="Probabilitas (%)",
)
st.plotly_chart(fig, use_container_width=True)

# Output Audit Multi-Agent
st.subheader("Catatan Audit Multi-Agent (Neuro-Oncology Tumor Board)")
for p in plans:
    with st.expander(f"{p['regimen']} — Status: {p['guardrail']['status']}", expanded=True):
        if not p["guardrail"]["flags"]:
            st.success("Memenuhi seluruh batas toleransi TG-101 dan volume V12Gy.")
        else:
            for flag in p["guardrail"]["flags"]:
                st.warning(flag)
st.set_page_config(
    page_title="NeuroSRS Biophysical Planner",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


def init_shared_session_state() -> None:
    """Inisialisasi state bersama agar data lintas halaman NIfTI/DICOM/XGBoost tersinkronisasi."""
    defaults = {
        "shared_gtv_volume_cc": 5.4,
        "shared_v12_equiv_cc": 11.5,
        "shared_rcbv_ratio": 1.25,
        "shared_adc_ratio": 1.42,
        "latest_dvh_series": [],
        "latest_oar_rows": [],
        "imaging_source_label": "Input Manual / Default",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


init_shared_session_state()

# Definisi navigasi 4 modul utama
page_planner = st.Page(
    "pages/1_srs_planner.py",
    title="1. SRS Fractionation & OAR Planner",
    icon="🎯",
    default=True,
)
page_nifti = st.Page(
    "pages/2_nifti_extractor.py",
    title="2. 3D NIfTI MRI Radiomics Extractor",
    icon="🧲",
)
page_dicom = st.Page(
    "pages/3_dicom_rt_viewer.py",
    title="3. DICOM RT-Struct & RT-Dose DVH",
    icon="📐",
)
page_predictor = st.Page(
    "pages/4_post_srs_predictor.py",
    title="4. Post-SRS Surveillance & Tumor Board",
    icon="🩺",
)

pg = st.navigation(
    {
        "Perencanaan & Simulasi Biofisika": [page_planner],
        "Ekstraksi Pencitraan 3D (NIfTI / DICOM)": [page_nifti, page_dicom],
        "Evaluasi Pasca-SRS & Laporan Klinis": [page_predictor],
    }
)

# Panel status sinkronisasi & guardrail etik di sidebar global
with st.sidebar:
    st.markdown("### Status Konteks Pasien")
    st.caption(f"Sumber Geometri: **{st.session_state['imaging_source_label']}**")
    c1, c2 = st.columns(2)
    c1.metric("GTV", f"{st.session_state['shared_gtv_volume_cc']:.2f} cm³")
    c2.metric("V12Gy", f"{st.session_state['shared_v12_equiv_cc']:.2f} cm³")

    if st.button("Reset Parameter Default", use_container_width=True):
        st.session_state["shared_gtv_volume_cc"] = 5.4
        st.session_state["shared_v12_equiv_cc"] = 11.5
        st.session_state["shared_rcbv_ratio"] = 1.25
        st.session_state["shared_adc_ratio"] = 1.42
        st.session_state["latest_dvh_series"] = []
        st.session_state["latest_oar_rows"] = []
        st.session_state["imaging_source_label"] = "Input Manual / Default"
        st.rerun()

    st.divider()
    st.caption(
        "**Human-in-the-Loop Notice:** Perangkat lunak ini merupakan simulator biofisika "
        "dan pendukung keputusan edukatif. Keputusan terapi wajib ditetapkan oleh DPJP Bedah Saraf "
        "& Onkologi Radiasi."
    )

pg.run()
