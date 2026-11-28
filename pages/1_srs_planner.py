import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from agents.orchestrator import run_tumor_board_pipeline
from core.radiobiology import LesionInput

st.title("Neuro-Oncology & SRS Biophysical Planner")
st.caption(
    "Educational & Clinical Decision-Support Simulator (Human-in-the-Loop Required)"
)

default_gtv = float(np.clip(st.session_state.get("shared_gtv_volume_cc", 4.5), 0.5, 25.0))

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
    gtv_vol = st.slider("Volume GTV (cm³)", 0.5, 25.0, default_gtv, 0.5)
    mls = st.slider("Midline Shift (mm)", 0.0, 12.0, 1.5, 0.5)

    st.header("2. Jarak ke Organ Kritis (OAR)")
    d_optic = st.slider("Jarak ke Kiasma / N. Optikus (mm)", 0.0, 25.0, 3.5, 0.5)
    d_stem = st.slider("Jarak ke Batang Otak (mm)", 0.0, 25.0, 6.0, 0.5)
    d_cochlea = st.slider("Jarak ke Koklea (mm)", 0.0, 30.0, 12.0, 0.5)

    st.header("3. Riwayat Radiasi & PET Teranostik")
    prior_eqd2 = st.number_input("EQD2 Radiasi Sebelumnya (Gy)", 0.0, 80.0, 0.0, 2.0)
    months_rt = st.number_input("Interval Sejak RT Sebelumnya (bulan)", 0, 120, 12)
    pet_ratio = st.number_input("Rasio SUVmax PET (0 = tidak ada)", 0.0, 10.0, 2.4, 0.1)

st.session_state["shared_gtv_volume_cc"] = gtv_vol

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

# Simpan ringkasan OAR regimen 1-fx ke session_state untuk kebutuhan ekspor PDF
if plans:
    st.session_state["latest_oar_rows"] = [
        {
            "oar_name": oar_k.replace("_", " ").title(),
            "d_max_gy": oar_v["d_max_gy"],
            "limit_gy": oar_v["limit_gy"],
            "eqd2_cum_gy": oar_v["eqd2_cum_gy"],
            "status": "VETOED" if oar_v["violation"] else "AMAN",
        }
        for oar_k, oar_v in plans[0]["oars"].items()
    ]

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

st.subheader("Catatan Audit Multi-Agent (Neuro-Oncology Tumor Board)")
for p in plans:
    with st.expander(f"{p['regimen']} — Status: {p['guardrail']['status']}", expanded=True):
        if not p["guardrail"]["flags"]:
            st.success("Memenuhi seluruh batas toleransi TG-101 dan volume V12Gy.")
        else:
            for flag in p["guardrail"]["flags"]:
                st.warning(flag)
