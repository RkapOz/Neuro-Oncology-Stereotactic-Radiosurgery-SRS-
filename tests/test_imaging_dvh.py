import math
import nibabel as nib
import numpy as np
import pytest

from core.dicom_rt_parser import (
    compute_rt_dvh,
    list_rt_struct_rois,
    rasterize_rt_struct_to_dose_grid,
)
from core.nifti_extractor import extract_nifti_srs_metrics


def test_nifti_gtv_volume_and_biomarker_differentiation(nifti_phantoms):
    """Memverifikasi akurasi volume GTV NIfTI dan perbedaan rCBV/ADC antara RN vs TR."""
    seg_rec, cbv_rec, adc_rec = nifti_phantoms["recurrence"]
    seg_rn, cbv_rn, adc_rn = nifti_phantoms["radionecrosis"]

    res_rec = extract_nifti_srs_metrics(
        seg_nifti=seg_rec, cbv_nifti=cbv_rec, adc_nifti=adc_rec, fractions=1, dose_per_fx_gy=20.0
    )
    res_rn = extract_nifti_srs_metrics(
        seg_nifti=seg_rn, cbv_nifti=cbv_rn, adc_nifti=adc_rn, fractions=1, dose_per_fx_gy=20.0
    )

    # Phantom memakai bola radius 11 mm -> volume teoritis = 4/3 * pi * 1.1^3 = 5.575 cm3
    theoretical_vol = (4.0 / 3.0) * math.pi * (1.1**3)
    assert res_rec.gtv_volume_cc == pytest.approx(theoretical_vol, rel=0.08)
    assert res_rec.v12_equiv_cc > 0.0
    assert res_rec.v10_equiv_cc >= res_rec.v12_equiv_cc

    # Rekurensi harus memiliki rCBV lebih tinggi dan ADC lebih rendah dibanding radionekrosis
    assert res_rec.rcbv_mean_ratio > 2.0
    assert res_rn.rcbv_mean_ratio < 1.5
    assert res_rec.adc_mean_ratio < res_rn.adc_mean_ratio


def test_nifti_anisotropic_voxel_scaling():
    """Menggandakan ketebalan irisan Z harus menggandakan volume fisik GTV secara eksak."""
    mask = np.zeros((20, 20, 20), dtype=np.int16)
    mask[8:12, 8:12, 8:12] = 1  # 4 x 4 x 4 = 64 voksel

    img_iso = nib.Nifti1Image(mask, np.diag([1.0, 1.0, 1.0, 1.0]))
    img_aniso = nib.Nifti1Image(mask, np.diag([1.0, 1.0, 2.5, 1.0]))

    res_iso = extract_nifti_srs_metrics(img_iso, brats_mode=False)
    res_aniso = extract_nifti_srs_metrics(img_aniso, brats_mode=False)

    assert res_iso.gtv_volume_cc == pytest.approx(0.064, rel=1e-5)
    assert res_aniso.gtv_volume_cc == pytest.approx(0.160, rel=1e-5)


def test_dicom_rt_struct_xor_hole_and_dvh_invariants(dicom_rt_pair):
    """Memverifikasi rasterisasi struktur berlubang (Brain_Normal) dan invarian kurva DVH."""
    dose_vol = dicom_rt_pair["dose_vol"]
    struct_path = dicom_rt_pair["struct_path"]

    rois = list_rt_struct_rois(struct_path)
    assert set(rois.values()) == {"GTV", "Brain_Normal"}

    _, mask_gtv = rasterize_rt_struct_to_dose_grid(struct_path, dose_vol, "GTV")
    _, mask_brain = rasterize_rt_struct_to_dose_grid(struct_path, dose_vol, "Brain_Normal")

    # Operasi XOR harus memastikan GTV tidak tumpang tindih dengan cincin Brain_Normal
    assert np.any(mask_gtv)
    assert np.any(mask_brain)
    assert np.sum(mask_gtv & mask_brain) == 0

    dvh_gtv = compute_rt_dvh(dose_vol, mask_gtv, "GTV")
    dvh_brain = compute_rt_dvh(dose_vol, mask_brain, "Brain_Normal")

    # Invarian dosimetrik fisik: Dmin <= D95 <= D50 <= Dmax
    assert dvh_gtv.d_min_gy <= dvh_gtv.d95_gy <= dvh_gtv.d50_gy <= dvh_gtv.d_max_gy
    assert dvh_gtv.d_max_gy <= 25.0
    assert dvh_brain.v10_gy_cc >= dvh_brain.v12_gy_cc > 0.0

    # Kurva cDVH harus monoton turun dari 100% ke 0%
    assert dvh_gtv.dvh_vol_pct[0] == pytest.approx(100.0)
    assert dvh_gtv.dvh_vol_pct[-1] == pytest.approx(0.0)
    assert all(
        dvh_gtv.dvh_vol_pct[i] >= dvh_gtv.dvh_vol_pct[i + 1]
        for i in range(len(dvh_gtv.dvh_vol_pct) - 1)
    )
