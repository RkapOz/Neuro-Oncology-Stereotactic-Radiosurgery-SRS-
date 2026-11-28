import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from core.nifti_extractor import (
    create_synthetic_nifti_phantom,
    extract_nifti_srs_metrics,
)

st.set_page_config(page_title="3D NIfTI SRS Extractor", layout="wide")
st.title("Ekstraksi Volumetrik 3D & Multiparametric MRI (NIfTI)")

mode = st.radio(
    "Sumber Citra MRI:",
    ["Phantom Sintetis 3D (Uji Cepat)", "Unggah File NIfTI (.nii / .nii.gz)"],
    horizontal=True,
)

with st.sidebar:
    st.header("Parameter Regimen SRS")
    fractions = st.selectbox("Jumlah Fraksi", [1, 3, 5], index=0)
    dose_fx = st.slider("Dosis per Fraksi (Gy)", 5.0, 24.0, 20.0 if fractions == 1 else 8.0, 0.5)
    grad_decay = st.slider(
        "Koefisien Gradien Dosis (mm⁻¹)",
        min_value=0.10,
        max_value=0.25,
        value=0.16,
        step=0.01,
        help="0.16 mm⁻¹ setara dengan penajaman dosis khas Gamma Knife / LINAC SRS.",
    )

seg_src, cbv_src, adc_src = None, None, None

if mode == "Phantom Sintetis 3D (Uji Cepat)":
    phantom_type = st.selectbox(
        "Skenario Phantom:",
        ["recurrence", "radionecrosis"],
        format_func=lambda x: "Rekurensi Tumor (Hiperperfusi + Restriksi Difusi)"
        if x == "recurrence"
        else "Radionekrosis (Hipoperfusi + Difusi Meningkat)",
    )
    seg_src, cbv_src, adc_src = create_synthetic_nifti_phantom(scenario=phantom_type)
else:
    col_u1, col_u2, col_u3 = st.columns(3)
    up_seg = col_u1.file_uploader("Segmentasi Tumor (Wajib)", type=["nii", "gz"])
    up_cbv = col_u2.file_uploader("Peta DSC-MRI CBV (Opsional)", type=["nii", "gz"])
    up_adc = col_u3.file_uploader("Peta DWI ADC (Opsional)", type=["nii", "gz"])

    def _save_upload(uploaded_file) -> Path:
        suffix = ".nii.gz" if uploaded_file.name.endswith(".gz") else ".nii"
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        tmp.write(uploaded_file.getvalue())
        tmp.close()
        return Path(tmp.name)

    if up_seg is not None:
        seg_src = _save_upload(up_seg)
    if up_cbv is not None:
        cbv_src = _save_upload(up_cbv)
    if up_adc is not None:
        adc_src = _save_upload(up_adc)

if seg_src is not None:
    metrics = extract_nifti_srs_metrics(
        seg_nifti=seg_src,
        cbv_nifti=cbv_src,
        adc_nifti=adc_src,
        fractions=fractions,
        dose_per_fx_gy=dose_fx,
        gradient_decay_per_mm=grad_decay,
    )

    # Ringkasan Metrik Utama
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Volume GTV", f"{metrics.gtv_volume_cc:.2f} cm³")
    m2.metric("V12Gy Otak Normal", f"{metrics.v12_equiv_cc:.2f} cm³")
    m3.metric("Edema Peritumoral", f"{metrics.edema_volume_cc:.2f} cm³")
    m4.metric(
        "rCBV Ratio (Mean / P90)",
        f"{metrics.rcbv_mean_ratio} / {metrics.rcbv_p90_ratio}"
        if metrics.rcbv_mean_ratio is not None
        else "N/A",
    )
    m5.metric(
        "ADC Ratio (Mean / P10)",
        f"{metrics.adc_mean_ratio} / {metrics.adc_p10_ratio}"
        if metrics.adc_mean_ratio is not None
        else "N/A",
    )

    st.caption(
        f"Resolusi Voksel NIfTI: {metrics.voxel_spacing_mm[0]:.2f} × "
        f"{metrics.voxel_spacing_mm[1]:.2f} × {metrics.voxel_spacing_mm[2]:.2f} mm "
        f"({metrics.voxel_volume_cc:.5f} cm³/voksel)"
    )

    col_vis1, col_vis2 = st.columns(2)

    # Panel Kiri: Kurva Cumulative DVH (cDVH) Otak Normal
    with col_vis1:
        fig_dvh = go.Figure()
        fig_dvh.add_trace(
            go.Scatter(
                x=metrics.dvh_doses_gy,
                y=metrics.dvh_brain_cc,
                mode="lines+markers",
                name="Parenkim Otak Normal",
                line=dict(color="#2980B9", width=3),
            )
        )
        fig_dvh.add_vline(
            x=12.0,
            line_dash="dash",
            line_color="#E74C3C",
            annotation_text=f"V12Gy = {metrics.v12_equiv_cc:.2f} cm³",
        )
        fig_dvh.update_layout(
            title="Cumulative Dose-Volume Histogram (cDVH) Otak Normal",
            xaxis_title="Dosis Ekuivalen Fraksi Tunggal (Gy)",
            yaxis_title="Volume Otak Normal (cm³)",
            height=400,
        )
        st.plotly_chart(fig_dvh, use_container_width=True)

    # Panel Kanan: Inspeksi Irisan Aksial Masker Tumor
    with col_vis2:
        seg_img_obj = seg_src if isinstance(seg_src, nib.Nifti1Image) else nib.load(str(seg_src))
        seg_vol = seg_img_obj.get_fdata()
        max_z = seg_vol.shape[2] - 1
        # Pilih irisan dengan luas tumor terbesar sebagai default
        tumor_slices = np.sum(seg_vol > 0, axis=(0, 1))
        default_z = int(np.argmax(tumor_slices)) if np.any(tumor_slices > 0) else max_z // 2

        slice_z = st.slider("Irisan Aksial (Slice Z)", 0, max_z, default_z)
        fig_slice = go.Figure(
            data=go.Heatmap(
                z=np.rot90(seg_vol[:, :, slice_z]),
                colorscale="Viridis",
                colorbar=dict(title="Label"),
            )
        )
        fig_slice.update_layout(
            title=f"Segmentasi Tumor Aksial (Z = {slice_z})",
            xaxis=dict(showticklabels=False),
            yaxis=dict(showticklabels=False, scaleanchor="x"),
            height=360,
        )
        st.plotly_chart(fig_slice, use_container_width=True)
else:
    st.info("Unggah file segmentasi NIfTI atau pilih mode Phantom Sintetis untuk memulai ekstraksi.")
