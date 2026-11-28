import math
from typing import Tuple
import numpy as np
import pandas as pd

HISTOLOGY_MAP = {
    0: {"name": "brain_met_standard", "alpha_beta": 10.0, "radioresistance": 0.0},
    1: {"name": "brain_met_radioresistant", "alpha_beta": 3.5, "radioresistance": 0.65},
    2: {"name": "glioblastoma", "alpha_beta": 9.0, "radioresistance": 1.15},
    3: {"name": "meningioma_grade1", "alpha_beta": 3.0, "radioresistance": -0.75},
}

FEATURE_COLUMNS = [
    "histology_code",
    "gtv_volume_cc",
    "fractions",
    "dose_per_fx_gy",
    "bed_tumor_gy",
    "eqd2_tumor_gy",
    "v12_equiv_cc",
    "prior_wbrt",
    "concurrent_ici",
    "months_post_srs",
    "rcbv_ratio",
    "pet_tbr_ratio",
    "adc_ratio",
]

CLASS_NAMES = ["Controlled", "Radionecrosis", "Tumor Recurrence"]


def _compute_bed_lqc(fractions: np.ndarray, d_fx: np.ndarray, alpha_beta: np.ndarray) -> np.ndarray:
    """Menghitung BED dengan koreksi Linear-Quadratic-Cubic (LQC) untuk fraksi dosis tinggi."""
    d_transition = 18.0
    eff_d = np.where(
        d_fx >= 10.0,
        d_fx * (1.0 - (d_fx / (3.0 * d_transition))),
        d_fx,
    )
    return (fractions * d_fx) * (1.0 + (eff_d / alpha_beta))


def generate_synthetic_srs_cohort(
    n_samples: int = 3000, seed: int = 42
) -> Tuple[pd.DataFrame, pd.Series]:
    """Membangkitkan dataset sintetis klinis-dosimetrik-pencitraan pasca-SRS."""
    rng = np.random.default_rng(seed)

    # 1. Parameter Klinis & Anatomis
    histology_code = rng.choice([0, 1, 2, 3], size=n_samples, p=[0.45, 0.20, 0.20, 0.15])
    alpha_beta = np.array([HISTOLOGY_MAP[h]["alpha_beta"] for h in histology_code])
    radioresistance = np.array([HISTOLOGY_MAP[h]["radioresistance"] for h in histology_code])

    gtv_volume_cc = np.clip(rng.lognormal(mean=1.4, sigma=0.75, size=n_samples), 0.4, 28.0)

    # Penentuan skema fraksinasi realistis (lesi lebih besar cenderung difraksinasi 3 atau 5 fx)
    fractions = np.where(
        gtv_volume_cc < 4.0,
        rng.choice([1, 3], size=n_samples, p=[0.80, 0.20]),
        np.where(
            gtv_volume_cc < 12.0,
            rng.choice([1, 3, 5], size=n_samples, p=[0.25, 0.55, 0.20]),
            rng.choice([3, 5], size=n_samples, p=[0.35, 0.65]),
        ),
    )

    dose_per_fx_gy = np.where(
        fractions == 1,
        rng.uniform(16.0, 24.0, size=n_samples),
        np.where(
            fractions == 3,
            rng.uniform(7.5, 10.0, size=n_samples),
            rng.uniform(5.0, 7.0, size=n_samples),
        ),
    )

    # 2. Kalkulasi Dosimetrik Deterministik + Noise Klinis
    bed_tumor_gy = _compute_bed_lqc(fractions, dose_per_fx_gy, alpha_beta)
    eqd2_tumor_gy = bed_tumor_gy / (1.0 + (2.0 / alpha_beta))

    # Estimasi V12Gy ekuivalen pada parenkim otak normal (alpha/beta = 2.0 Gy)
    bed_brain = (fractions * dose_per_fx_gy) * (1.0 + (dose_per_fx_gy / 2.0))
    eqd2_brain = bed_brain / 2.0
    d_single_equiv = -1.0 + np.sqrt(1.0 + 4.0 * eqd2_brain)

    r_gtv_cm = ((3.0 * gtv_volume_cc) / (4.0 * math.pi)) ** (1.0 / 3.0)
    r_12gy_cm = r_gtv_cm + np.maximum(0.0, np.log(np.maximum(d_single_equiv, 12.01) / 12.0) / 1.6)
    v12_equiv_cc = np.maximum(0.0, (4.0 / 3.0) * math.pi * (r_12gy_cm**3) - gtv_volume_cc)
    v12_equiv_cc *= rng.normal(1.0, 0.12, size=n_samples)  # Variasi konformitas rencana
    v12_equiv_cc = np.clip(v12_equiv_cc, 0.1, 45.0)

    prior_wbrt = rng.binomial(1, 0.22, size=n_samples)
    concurrent_ici = rng.binomial(1, 0.30, size=n_samples)
    months_post_srs = np.clip(rng.gamma(shape=3.2, scale=3.5, size=n_samples), 1.5, 36.0)

    # 3. Model Risiko Laten Biofisika (Log-Odds) untuk menentukan status klinis
    # Faktor waktu puncak radionekrosis (sekitar bulan ke-9 hingga ke-15)
    rn_time_window = np.exp(-0.5 * ((months_post_srs - 11.0) / 5.5) ** 2)

    logit_rn = (
        -3.4
        + 0.22 * v12_equiv_cc
        + 0.03 * (v12_equiv_cc * prior_wbrt * 15.0)
        + 1.35 * prior_wbrt
        + 0.85 * concurrent_ici
        + 1.10 * rn_time_window
        - 0.35 * (fractions >= 3).astype(float)
        + rng.normal(0.0, 0.35, size=n_samples)
    )

    logit_tr = (
        1.85
        - 0.055 * bed_tumor_gy
        + 0.08 * gtv_volume_cc
        + 1.25 * radioresistance
        + 0.03 * months_post_srs
        + rng.normal(0.0, 0.35, size=n_samples)
    )

    # Softmax 3 kelas: [0: Controlled, 1: Radionecrosis, 2: Tumor Recurrence]
    logits = np.vstack([np.zeros(n_samples), logit_rn, logit_tr]).T
    exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

    outcome = np.array([rng.choice([0, 1, 2], p=p) for p in probs])

    # 4. Biomarker Pencitraan Evaluasi (DSC-MRI rCBV, FET/FDOPA-PET TBR, DWI ADC)
    # Dikondisikan secara fisiologis terhadap status patologis aktual dengan overlap realistis
    rcbv_ratio = np.where(
        outcome == 2,
        rng.normal(2.75, 0.55, size=n_samples),  # Hiperperfusi pada rekurensi tumor
        np.where(
            outcome == 1,
            rng.normal(1.15, 0.35, size=n_samples),  # Hipoperfusi pada radionekrosis
            rng.normal(1.35, 0.30, size=n_samples),
        ),
    )
    pet_tbr_ratio = np.where(
        outcome == 2,
        rng.normal(2.55, 0.48, size=n_samples),  # Ambilan tracer asam amino/reseptor tinggi
        np.where(
            outcome == 1,
            rng.normal(1.45, 0.32, size=n_samples),
            rng.normal(1.25, 0.25, size=n_samples),
        ),
    )
    adc_ratio = np.where(
        outcome == 2,
        rng.normal(0.92, 0.16, size=n_samples),  # Restriksi difusi akibat selularitas padat
        np.where(
            outcome == 1,
            rng.normal(1.48, 0.22, size=n_samples),  # Difusi meningkat pada nekrosis/edema
            rng.normal(1.20, 0.18, size=n_samples),
        ),
    )

    df = pd.DataFrame(
        {
            "histology_code": histology_code,
            "gtv_volume_cc": np.round(gtv_volume_cc, 2),
            "fractions": fractions,
            "dose_per_fx_gy": np.round(dose_per_fx_gy, 2),
            "bed_tumor_gy": np.round(bed_tumor_gy, 2),
            "eqd2_tumor_gy": np.round(eqd2_tumor_gy, 2),
            "v12_equiv_cc": np.round(v12_equiv_cc, 2),
            "prior_wbrt": prior_wbrt,
            "concurrent_ici": concurrent_ici,
            "months_post_srs": np.round(months_post_srs, 1),
            "rcbv_ratio": np.round(np.clip(rcbv_ratio, 0.4, 5.5), 2),
            "pet_tbr_ratio": np.round(np.clip(pet_tbr_ratio, 0.5, 5.0), 2),
            "adc_ratio": np.round(np.clip(adc_ratio, 0.4, 2.5), 2),
        }
    )

    return df, pd.Series(outcome, name="outcome")
