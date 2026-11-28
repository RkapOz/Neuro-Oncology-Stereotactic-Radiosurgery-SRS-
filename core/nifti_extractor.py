import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import nibabel as nib
import numpy as np
from scipy.ndimage import distance_transform_edt


@dataclass
class NiftiRadiomicsResult:
    voxel_spacing_mm: Tuple[float, float, float]
    voxel_volume_cc: float
    gtv_volume_cc: float
    enhancing_volume_cc: float
    edema_volume_cc: float
    v12_equiv_cc: float
    v10_equiv_cc: float
    rcbv_mean_ratio: Optional[float]
    rcbv_p90_ratio: Optional[float]
    adc_mean_ratio: Optional[float]
    adc_p10_ratio: Optional[float]
    dvh_doses_gy: list
    dvh_brain_cc: list


def _load_nifti_array(
    source: Union[str, Path, nib.Nifti1Image]
) -> Tuple[np.ndarray, Tuple[float, float, float]]:
    """Memuat array 3D float64 dan ukuran voksel (mm) dari path atau objek NIfTI."""
    img = source if isinstance(source, nib.Nifti1Image) else nib.load(str(source))
    data = np.asarray(img.get_fdata(), dtype=np.float64)
    if data.ndim == 4:
        data = data[..., 0]
    zooms = img.header.get_zooms()[:3]
    spacing_mm = (float(zooms[0]), float(zooms[1]), float(zooms[2]))
    return data, spacing_mm


def _compute_single_fraction_equiv(
    fractions: int, dose_per_fx_gy: float, alpha_beta_brain: float = 2.0
) -> float:
    """Mengonversi skema fraksinasi SRS menjadi dosis tunggal ekuivalen pada jaringan otak."""
    bed_brain = (fractions * dose_per_fx_gy) * (1.0 + (dose_per_fx_gy / alpha_beta_brain))
    eqd2_brain = bed_brain / (1.0 + (2.0 / alpha_beta_brain))
    return -1.0 + math.sqrt(1.0 + 4.0 * eqd2_brain)


def extract_nifti_srs_metrics(
    seg_nifti: Union[str, Path, nib.Nifti1Image],
    cbv_nifti: Optional[Union[str, Path, nib.Nifti1Image]] = None,
    adc_nifti: Optional[Union[str, Path, nib.Nifti1Image]] = None,
    brain_mask_nifti: Optional[Union[str, Path, nib.Nifti1Image]] = None,
    nawm_mask_nifti: Optional[Union[str, Path, nib.Nifti1Image]] = None,
    fractions: int = 1,
    dose_per_fx_gy: float = 20.0,
    gradient_decay_per_mm: float = 0.16,
    brats_mode: bool = True,
) -> NiftiRadiomicsResult:
    """
    Menghitung volume GTV, V12Gy spasial 3D, kurva DVH otak normal, serta rasio rCBV dan ADC.

    Konvensi label BraTS (jika brats_mode=True):
      - Label 1: Necrotic / Non-enhancing tumor core (NCR/NET)
      - Label 2: Peritumoral edema (ED)
      - Label 3 atau 4: Enhancing tumor (ET)
      -> GTV = gabungan core + enhancing (label 1, 3, 4).
    """
    seg_data, spacing_mm = _load_nifti_array(seg_nifti)
    seg_int = np.rint(seg_data).astype(np.int32)
    voxel_vol_cc = (spacing_mm[0] * spacing_mm[1] * spacing_mm[2]) / 1000.0

    # 1. Ekstraksi Masker Kompartemen Tumor
    if brats_mode and np.max(seg_int) > 1:
        enhancing_mask = (seg_int == 3) | (seg_int == 4)
        core_necrotic_mask = seg_int == 1
        edema_mask = seg_int == 2
        gtv_mask = enhancing_mask | core_necrotic_mask
        # Jika segmen hanya berisi label 2 (edema), fallback ke seluruh label > 0
        if not np.any(gtv_mask):
            gtv_mask = seg_int > 0
    else:
        gtv_mask = seg_int > 0
        enhancing_mask = gtv_mask
        edema_mask = np.zeros_like(gtv_mask, dtype=bool)

    gtv_volume_cc = float(np.sum(gtv_mask) * voxel_vol_cc)
    enhancing_volume_cc = float(np.sum(enhancing_mask) * voxel_vol_cc)
    edema_volume_cc = float(np.sum(edema_mask) * voxel_vol_cc)

    # 2. Masker Parenkim Otak Sehat (di luar GTV)
    if brain_mask_nifti is not None:
        brain_data, _ = _load_nifti_array(brain_mask_nifti)
        if brain_data.shape != seg_int.shape:
            raise ValueError(f"Dimensi brain_mask {brain_data.shape} tidak cocok dengan seg {seg_int.shape}")
        whole_brain_mask = brain_data > 0
    elif cbv_nifti is not None:
        cbv_tmp, _ = _load_nifti_array(cbv_nifti)
        whole_brain_mask = cbv_tmp > 0
    elif adc_nifti is not None:
        adc_tmp, _ = _load_nifti_array(adc_nifti)
        whole_brain_mask = adc_tmp > 0
    else:
        # Buat ellipsoid otak aproksimasi di sekitar pusat massa volume jika citra anatomis tidak disertakan
        zz, yy, xx = np.indices(seg_int.shape)
        c = np.array(seg_int.shape) / 2.0
        r = np.array(seg_int.shape) * 0.42
        whole_brain_mask = (
            ((zz - c[0]) / r[0]) ** 2 + ((yy - c[1]) / r[1]) ** 2 + ((xx - c[2]) / r[2]) ** 2
        ) <= 1.0

    normal_brain_mask = whole_brain_mask & (~gtv_mask)

    # 3. Simulasi Distribusi Dosis Spasial 3D & V12Gy
    if np.any(gtv_mask):
        # Jarak fisis (mm) dari setiap voksel di luar GTV menuju tepi GTV terdekat
        dist_from_gtv_mm = distance_transform_edt(~gtv_mask, sampling=spacing_mm)
        d_single_equiv = _compute_single_fraction_equiv(fractions, dose_per_fx_gy)
        dose_grid_3d = d_single_equiv * np.exp(-gradient_decay_per_mm * dist_from_gtv_mm)

        normal_brain_doses = dose_grid_3d[normal_brain_mask]
        v12_equiv_cc = float(np.sum(normal_brain_doses >= 12.0) * voxel_vol_cc)
        v10_equiv_cc = float(np.sum(normal_brain_doses >= 10.0) * voxel_vol_cc)

        # Kurva Cumulative DVH (cDVH) untuk parenkim otak sehat (2 Gy - 24 Gy)
        dvh_doses = np.linspace(2.0, 24.0, 23)
        dvh_vols = [
            round(float(np.sum(normal_brain_doses >= d_thresh) * voxel_vol_cc), 3)
            for d_thresh in dvh_doses
        ]
    else:
        v12_equiv_cc = 0.0
        v10_equiv_cc = 0.0
        dvh_doses = np.linspace(2.0, 24.0, 23)
        dvh_vols = [0.0 for _ in dvh_doses]

    # 4. Penentuan ROI Referensi Kontralateral (NAWM)
    if nawm_mask_nifti is not None:
        nawm_data, _ = _load_nifti_array(nawm_mask_nifti)
        if nawm_data.shape != seg_int.shape:
            raise ValueError(f"Dimensi nawm_mask {nawm_data.shape} tidak cocok dengan seg {seg_int.shape}")
        ref_nawm_mask = (nawm_data > 0) & (~gtv_mask) & (~edema_mask)
    else:
        # Otomatis cerminkan ROI tumor pada aksis X (kiri-kanan) sebagai kontrol kontralateral
        mirrored_roi = np.flip(gtv_mask, axis=0)
        ref_nawm_mask = mirrored_roi & whole_brain_mask & (~gtv_mask) & (~edema_mask)
        if not np.any(ref_nawm_mask):
            ref_nawm_mask = normal_brain_mask & (~edema_mask)

    # Fokus evaluasi fungsional pada komponen menyangat kontras (enhancing) bila tersedia
    eval_lesion_mask = enhancing_mask if np.any(enhancing_mask) else gtv_mask

    # 5. Kalkulasi Rasio DSC-MRI rCBV
    rcbv_mean_ratio = None
    rcbv_p90_ratio = None
    if cbv_nifti is not None and np.any(eval_lesion_mask) and np.any(ref_nawm_mask):
        cbv_data, _ = _load_nifti_array(cbv_nifti)
        if cbv_data.shape != seg_int.shape:
            raise ValueError(f"Dimensi CBV {cbv_data.shape} tidak cocok dengan seg {seg_int.shape}")
        nawm_cbv_vals = cbv_data[ref_nawm_mask]
        nawm_cbv_vals = nawm_cbv_vals[nawm_cbv_vals > 0]
        lesion_cbv_vals = cbv_data[eval_lesion_mask]

        if len(nawm_cbv_vals) > 0 and len(lesion_cbv_vals) > 0:
            baseline_cbv = max(float(np.mean(nawm_cbv_vals)), 1e-6)
            rcbv_mean_ratio = round(float(np.mean(lesion_cbv_vals) / baseline_cbv), 3)
            rcbv_p90_ratio = round(float(np.percentile(lesion_cbv_vals, 90) / baseline_cbv), 3)

    # 6. Kalkulasi Rasio DWI ADC
    adc_mean_ratio = None
    adc_p10_ratio = None
    if adc_nifti is not None and np.any(eval_lesion_mask) and np.any(ref_nawm_mask):
        adc_data, _ = _load_nifti_array(adc_nifti)
        if adc_data.shape != seg_int.shape:
            raise ValueError(f"Dimensi ADC {adc_data.shape} tidak cocok dengan seg {seg_int.shape}")
        nawm_adc_vals = adc_data[ref_nawm_mask]
        nawm_adc_vals = nawm_adc_vals[nawm_adc_vals > 0]
        lesion_adc_vals = adc_data[eval_lesion_mask]
        lesion_adc_vals = lesion_adc_vals[lesion_adc_vals > 0]

        if len(nawm_adc_vals) > 0 and len(lesion_adc_vals) > 0:
            baseline_adc = max(float(np.mean(nawm_adc_vals)), 1e-6)
            adc_mean_ratio = round(float(np.mean(lesion_adc_vals) / baseline_adc), 3)
            # Persentil ke-10 menangkap fokus hiposelularitas / restriksi difusi terpadat
            adc_p10_ratio = round(float(np.percentile(lesion_adc_vals, 10) / baseline_adc), 3)

    return NiftiRadiomicsResult(
        voxel_spacing_mm=spacing_mm,
        voxel_volume_cc=round(voxel_vol_cc, 6),
        gtv_volume_cc=round(gtv_volume_cc, 3),
        enhancing_volume_cc=round(enhancing_volume_cc, 3),
        edema_volume_cc=round(edema_volume_cc, 3),
        v12_equiv_cc=round(v12_equiv_cc, 3),
        v10_equiv_cc=round(v10_equiv_cc, 3),
        rcbv_mean_ratio=rcbv_mean_ratio,
        rcbv_p90_ratio=rcbv_p90_ratio,
        adc_mean_ratio=adc_mean_ratio,
        adc_p10_ratio=adc_p10_ratio,
        dvh_doses_gy=[round(float(d), 1) for d in dvh_doses],
        dvh_brain_cc=dvh_vols,
    )


def create_synthetic_nifti_phantom(
    scenario: str = "recurrence",
    shape: Tuple[int, int, int] = (96, 96, 64),
    spacing_mm: Tuple[float, float, float] = (1.0, 1.0, 2.0),
    seed: int = 42,
) -> Tuple[nib.Nifti1Image, nib.Nifti1Image, nib.Nifti1Image]:
    """
    Membangkitkan phantom MRI 3D NIfTI (Segmentasi BraTS, peta CBV, dan peta ADC)
    untuk pengujian langsung tanpa file eksternal.
    """
    rng = np.random.default_rng(seed)
    affine = np.diag([spacing_mm[0], spacing_mm[1], spacing_mm[2], 1.0])

    xx, yy, zz = np.indices(shape)
    # Ellipsoid otak utuh
    brain_mask = (
        ((xx - 48) / 38) ** 2 + ((yy - 48) / 42) ** 2 + ((zz - 32) / 26) ** 2
    ) <= 1.0

    # Lesi di hemisfer kanan (x = 30), radius ~11 mm -> volume ~5.5 cm³
    dist_lesion_mm = np.sqrt(
        ((xx - 30) * spacing_mm[0]) ** 2
        + ((yy - 48) * spacing_mm[1]) ** 2
        + ((zz - 32) * spacing_mm[2]) ** 2
    )

    seg = np.zeros(shape, dtype=np.int16)
    seg[(dist_lesion_mm <= 16.0) & brain_mask] = 2  # Edema peritumoral (label 2)
    seg[(dist_lesion_mm <= 11.0) & brain_mask] = 4  # Enhancing tumor (label 4)
    seg[(dist_lesion_mm <= 5.0) & brain_mask] = 1   # Core nekrotik sentral (label 1)

    # Peta perfusi CBV (unit arbitrer, baseline NAWM ~ 2.0)
    cbv = np.where(brain_mask, rng.normal(2.0, 0.25, size=shape), 0.0)
    # Peta difusi ADC (10^-3 mm^2/s, baseline NAWM ~ 0.80)
    adc = np.where(brain_mask, rng.normal(0.80, 0.06, size=shape), 0.0)

    if scenario == "recurrence":
        # Rekurensi: hiperperfusi (rCBV ~2.8x) & restriksi difusi (ADC ~0.88x)
        cbv[seg == 4] = rng.normal(5.6, 0.7, size=np.sum(seg == 4))
        adc[seg == 4] = rng.normal(0.70, 0.08, size=np.sum(seg == 4))
    else:
        # Radionekrosis: hipoperfusi (rCBV ~1.1x) & difusi meningkat (ADC ~1.45x)
        cbv[seg == 4] = rng.normal(2.2, 0.4, size=np.sum(seg == 4))
        adc[seg == 4] = rng.normal(1.16, 0.12, size=np.sum(seg == 4))

    cbv = np.clip(cbv, 0.0, None)
    adc = np.clip(adc, 0.0, None)

    return (
        nib.Nifti1Image(seg, affine),
        nib.Nifti1Image(cbv, affine),
        nib.Nifti1Image(adc, affine),
    )


if __name__ == "__main__":
    seg_img, cbv_img, adc_img = create_synthetic_nifti_phantom(scenario="recurrence")
    res = extract_nifti_srs_metrics(
        seg_nifti=seg_img,
        cbv_nifti=cbv_img,
        adc_nifti=adc_img,
        fractions=1,
        dose_per_fx_gy=20.0,
    )
    print(asdict(res))
