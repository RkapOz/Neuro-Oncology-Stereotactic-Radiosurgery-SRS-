import math
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional
import numpy as np
from scipy.stats import norm

HistologyType = Literal[
    "glioblastoma",
    "brain_met_standard",
    "brain_met_radioresistant",
    "meningioma_grade1",
    "vestibular_schwannoma",
]

HISTOLOGY_PARAMS: Dict[HistologyType, Dict[str, float]] = {
    "glioblastoma": {"alpha_beta": 9.0, "tcd50": 68.0, "gamma50": 1.8},
    "brain_met_standard": {"alpha_beta": 10.0, "tcd50": 42.0, "gamma50": 2.0},
    "brain_met_radioresistant": {"alpha_beta": 3.5, "tcd50": 48.0, "gamma50": 1.7},
    "meningioma_grade1": {"alpha_beta": 3.0, "tcd50": 46.0, "gamma50": 2.2},
    "vestibular_schwannoma": {"alpha_beta": 2.8, "tcd50": 44.0, "gamma50": 2.3},
}

# Batas dosis OAR (Gy) per jumlah fraksi berdasarkan AAPM TG-101 / HyTEC
OAR_LIMITS_GY = {
    "optic_pathway": {1: 8.0, 3: 17.4, 5: 25.0, "td50_eqd2": 65.0, "m": 0.14},
    "brainstem": {1: 10.0, 3: 23.1, 5: 31.0, "td50_eqd2": 65.0, "m": 0.14},
    "cochlea": {1: 4.0, 3: 17.1, 5: 25.0, "td50_eqd2": 55.0, "m": 0.18},
}


@dataclass
class LesionInput:
    histology: HistologyType
    gtv_volume_cc: float
    midline_shift_mm: float
    dist_optic_mm: float
    dist_brainstem_mm: float
    dist_cochlea_mm: float
    prior_eqd2_gy: float = 0.0
    months_since_prior_rt: Optional[float] = None
    pet_suv_ratio: Optional[float] = None  # Rasio SUVmax lesi vs parenkim sehat


def compute_bed(
    fractions: int,
    dose_per_fraction: float,
    alpha_beta: float,
    use_lqc: bool = True,
    d_transition: float = 18.0,
) -> float:
    """Menghitung Biologically Effective Dose (BED) dengan opsi koreksi LQC untuk SRS."""
    total_dose = fractions * dose_per_fraction
    if use_lqc and dose_per_fraction >= 10.0:
        # Koreksi Linear-Quadratic-Cubic pada dosis fraksi sangat tinggi
        effective_d = dose_per_fraction * (
            1.0 - (dose_per_fraction / (3.0 * d_transition))
        )
        return total_dose * (1.0 + (effective_d / alpha_beta))
    return total_dose * (1.0 + (dose_per_fraction / alpha_beta))


def compute_eqd2(bed: float, alpha_beta: float) -> float:
    """Mengonversi BED menjadi Equivalent Dose in 2 Gy fractions (EQD2)."""
    return bed / (1.0 + (2.0 / alpha_beta))


def compute_recovery_factor(months: Optional[float]) -> float:
    """Faktor pemulihan jaringan SSP pada kasus re-iradiasi."""
    if months is None or months < 6.0:
        return 0.0
    if months <= 12.0:
        return 0.25
    return 0.50


def estimate_oar_max_dose(
    prescription_dose: float, distance_mm: float, gradient_decay_per_mm: float = 0.16
) -> float:
    """Estimasi dosis maksimum pada OAR berdasarkan jarak radial dari batas PTV."""
    return prescription_dose * math.exp(-gradient_decay_per_mm * max(0.0, distance_mm))


def estimate_v12_brain_cc(gtv_volume_cc: float, prescription_dose: float) -> float:
    """Aproksimasi volume otak sehat yang menerima >= 12 Gy (prediktor radionekrosis)."""
    if prescription_dose <= 12.0:
        return 0.0
    r_gtv_cm = ((3.0 * gtv_volume_cc) / (4.0 * math.pi)) ** (1.0 / 3.0)
    # Asumsi gradien peluruhan dosis 1.6 cm^-1 (0.16 mm^-1) di luar margin PTV
    r_12gy_cm = r_gtv_cm + (math.log(prescription_dose / 12.0) / 1.6)
    v_total_12gy = (4.0 / 3.0) * math.pi * (r_12gy_cm**3)
    return max(0.0, v_total_12gy - gtv_volume_cc)


def run_monte_carlo_regimen(
    lesion: LesionInput,
    fractions: int,
    dose_per_fraction: float,
    n_iter: int = 1000,
    seed: int = 42,
) -> Dict:
    """Simulasi deterministik + stokastik Monte Carlo untuk satu skema fraksinasi."""
    rng = np.random.default_rng(seed)
    params = HISTOLOGY_PARAMS[lesion.histology]
    ab_tumor = params["alpha_beta"]
    ab_normal = 2.0

    # 1. Nilai Deterministik Inti
    total_dose = fractions * dose_per_fraction
    bed_tumor = compute_bed(fractions, dose_per_fraction, ab_tumor)
    eqd2_tumor = compute_eqd2(bed_tumor, ab_tumor)

    # 2. Simulasi Monte Carlo (ketidakpastian alpha/beta +-15% & setup margin +-0.5 mm)
    ab_samples = rng.normal(loc=ab_tumor, scale=0.15 * ab_tumor, size=n_iter)
    ab_samples = np.clip(ab_samples, 1.5, 20.0)

    bed_samples = np.array(
        [compute_bed(fractions, dose_per_fraction, ab) for ab in ab_samples]
    )
    eqd2_samples = bed_samples / (1.0 + (2.0 / ab_samples))
    tcp_samples = 1.0 / (
        1.0 + (params["tcd50"] / np.maximum(eqd2_samples, 1e-3)) ** (4.0 * params["gamma50"])
    )

    # 3. Kalkulasi Dosis & NTCP Organ Kritis (Optic, Brainstem, Cochlea)
    rec_factor = compute_recovery_factor(lesion.months_since_prior_rt)
    prior_retained = lesion.prior_eqd2_gy * (1.0 - rec_factor)

    oar_distances = {
        "optic_pathway": lesion.dist_optic_mm,
        "brainstem": lesion.dist_brainstem_mm,
        "cochlea": lesion.dist_cochlea_mm,
    }

    oar_report = {}
    for oar_name, dist_mm in oar_distances.items():
        d_phys_oar = estimate_oar_max_dose(total_dose, dist_mm)
        d_per_fx_oar = d_phys_oar / fractions
        bed_oar = compute_bed(fractions, d_per_fx_oar, ab_normal, use_lqc=False)
        eqd2_oar = compute_eqd2(bed_oar, ab_normal) + prior_retained

        # Monte Carlo uncertainty pada posisi OAR (+-0.5 mm)
        dist_samples = np.maximum(0.0, rng.normal(dist_mm, 0.5, size=n_iter))
        d_oar_samples = total_dose * np.exp(-0.16 * dist_samples)
        eqd2_oar_samples = (
            d_oar_samples * ((d_oar_samples / fractions) + ab_normal) / (2.0 + ab_normal)
        ) + prior_retained

        td50 = OAR_LIMITS_GY[oar_name]["td50_eqd2"]
        m_val = OAR_LIMITS_GY[oar_name]["m"]
        t_stat = (eqd2_oar_samples - td50) / (m_val * td50)
        ntcp_samples = norm.cdf(t_stat)

        limit_fx = OAR_LIMITS_GY[oar_name].get(fractions, 999.0)
        oar_report[oar_name] = {
            "d_max_gy": round(d_phys_oar, 2),
            "limit_gy": limit_fx,
            "eqd2_cum_gy": round(eqd2_oar, 2),
            "ntcp_pct": round(float(np.mean(ntcp_samples) * 100.0), 2),
            "violation": d_phys_oar > limit_fx or eqd2_oar > 54.0,
        }

    # 4. Risiko Radionekrosis Parenkim Otak (V12Gy ekuivalen 1-fx)
    eqd2_brain_target = compute_eqd2(
        compute_bed(fractions, dose_per_fraction, ab_normal, use_lqc=False), ab_normal
    )
    # Konversi ke dosis tunggal ekuivalen untuk estimasi V12Gy
    d_single_equiv = -1.0 + math.sqrt(1.0 + 4.0 * eqd2_brain_target)
    v12_cc = estimate_v12_brain_cc(lesion.gtv_volume_cc, d_single_equiv)

    return {
        "regimen": f"{fractions} fx x {dose_per_fraction:.1f} Gy",
        "fractions": fractions,
        "dose_per_fx": dose_per_fraction,
        "total_dose_gy": round(total_dose, 1),
        "bed_tumor_gy": round(bed_tumor, 1),
        "eqd2_tumor_gy": round(eqd2_tumor, 1),
        "tcp_mean_pct": round(float(np.mean(tcp_samples) * 100.0), 1),
        "tcp_ci95": (
            round(float(np.percentile(tcp_samples, 2.5) * 100.0), 1),
            round(float(np.percentile(tcp_samples, 97.5) * 100.0), 1),
        ),
        "v12_equiv_cc": round(v12_cc, 2),
        "oars": oar_report,
    }
