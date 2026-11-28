import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.dicom_rt_parser import (
    compute_rt_dvh,
    create_synthetic_rt_dicom_pair,
    list_rt_struct_rois,
    load_rt_dose,
    rasterize_rt_struct_to_dose_grid,
)

st.set_page_config(page_title="DICOM RT-Struct & RT-Dose Viewer", layout="wide")
st.title("Evaluasi Matriks Dosis Nyata (DICOM RT-Dose & RT-Struct)")

src_mode = st.radio(
    "Sumber Berkas DICOM:",
    ["Pasangan DICOM Sintetis (Uji Cepat)", "Unggah RT-Dose & RT-Struct (.dcm)"],
    horizontal=True,
)

dose_path, struct_path = None, None

if src_mode == "Pasangan DICOM Sintetis (Uji Cepat)":
    dose_path, struct_path = create_synthetic_rt_dicom_pair()
else:
    c_up1, c_up2 = st.columns(2)
    up_dose = c_up1.file_uploader("Unggah DICOM RT-Dose (.dcm)", type=["dcm"])
    up_struct = c_up2.file_uploader("Unggah DICOM RT-Struct (.dcm)", type=["dcm"])

    def _write_tmp_dcm(uploaded) -> Path:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".dcm")
        tmp.write(uploaded.getvalue())
        tmp.close()
        return Path(tmp.name)

    if up_dose is not None and up_struct is not None:
        dose_path = _write_tmp_dcm(up_dose)
        struct_path = _write_tmp_dcm(up_struct)

if dose_path is not None and struct_path is not None:
    dose_vol = load_rt_dose(dose_path)
    rois_dict = list_rt_struct_rois(struct_path)

    selected_rois = st.multiselect(
        "Pilih Struktur ROI untuk Evaluasi DVH:",
        options=list(rois_dict.values()),
        default=list(rois_dict.values()),
    )

    if selected_rois:
        dvh_records = []
        masks_cache = {}
        fig_dvh = go.Figure()

        for rname in selected_rois:
            _, mask_3d = rasterize_rt_struct_to_dose_grid(struct_path, dose_vol, rname)
            masks_cache[rname] = mask_3d
            metrics = compute_rt_dvh(dose_vol, mask_3d, rname)
            dvh_records.append(
                {
                    "Struktur ROI": metrics.roi_name,
                    "Volume (cm³)": metrics.volume_cc,
                    "Dmin (Gy)": metrics.d_min_gy,
                    "Dmean (Gy)": metrics.d_mean_gy,
                    "Dmax (Gy)": metrics.d_max_gy,
                    "D95% (Gy)": metrics.d95_gy,
                    "V10Gy (cm³)": metrics.v10_gy_cc,
                    "V12Gy (cm³)": metrics.v12_gy_cc,
                }
            )
            fig_dvh.add_trace(
                go.Scatter(
                    x=metrics.dvh_doses_gy,
                    y=metrics.dvh_vol_pct,
                    mode="lines",
                    name=f"{rname} ({metrics.volume_cc:.2f} cm³)",
                    line=dict(width=2.5),
                )
            )

        st.subheader("Tabel Metrik Dosimetrik Nyata")
        st.dataframe(pd.DataFrame(dvh_records), use_container_width=True)

        col_left, col_right = st.columns(2)

        with col_left:
            fig_dvh.update_layout(
                title="Cumulative Dose-Volume Histogram (cDVH)",
                xaxis_title="Dosis Fisik (Gy)",
                yaxis_title="Volume Struktur (%)",
                yaxis=dict(range=[0, 105]),
                height=420,
            )
            st.plotly_chart(fig_dvh, use_container_width=True)

        with col_right:
            nz = dose_vol.dose_gy.shape[0]
            slice_idx = st.slider("Irisan Aksial Matriks Dosis (Frame Z)", 0, nz - 1, nz // 2)
            fig_map = go.Figure()
            fig_map.add_trace(
                go.Heatmap(
                    z=dose_vol.dose_gy[slice_idx],
                    colorscale="Jet",
                    colorbar=dict(title="Dosis (Gy)"),
                )
            )
            # Overlay kontur dari tiap ROI terpilih pada irisan Z yang sama
            for rname, m3d in masks_cache.items():
                if np.any(m3d[slice_idx]):
                    fig_map.add_trace(
                        go.Contour(
                            z=m3d[slice_idx].astype(int),
                            contours=dict(start=0.5, end=0.5, size=1, coloring="none"),
                            line=dict(width=2.5),
                            showscale=False,
                            name=rname,
                        )
                    )
            fig_map.update_layout(
                title=f"Distribusi Dosis & Kontur RT-Struct (Z = {slice_idx})",
                xaxis=dict(showticklabels=False),
                yaxis=dict(showticklabels=False, scaleanchor="x"),
                height=380,
            )
            st.plotly_chart(fig_map, use_container_width=True)
