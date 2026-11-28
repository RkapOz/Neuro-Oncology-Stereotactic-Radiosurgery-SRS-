import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from agents.orchestrator import run_tumor_board_pipeline
from core.radiobiology import LesionInput

import streamlit as st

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
