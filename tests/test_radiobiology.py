import pytest

from agents.orchestrator import NeuroSafetyGuardrailAgent, run_tumor_board_pipeline
from core.radiobiology import (
    compute_bed,
    compute_eqd2,
    compute_recovery_factor,
    estimate_v12_brain_cc,
    run_monte_carlo_regimen,
)


def test_conventional_lq_bed_and_eqd2_identity():
    """Pada fraksinasi standar 2 Gy/fx, nilai EQD2 harus identik dengan dosis total fisik."""
    fractions = 30
    dose_per_fx = 2.0
    alpha_beta = 10.0

    bed = compute_bed(fractions, dose_per_fx, alpha_beta, use_lqc=True)
    eqd2 = compute_eqd2(bed, alpha_beta)

    assert bed == pytest.approx(72.0, rel=1e-6)
    assert eqd2 == pytest.approx(60.0, rel=1e-6)


def test_high_dose_srs_lqc_attenuation():
    """Pada dosis SRS tinggi (>=10 Gy), koreksi LQC harus menurunkan BED dibanding LQ murni."""
    bed_lq = compute_bed(fractions=1, dose_per_fraction=20.0, alpha_beta=10.0, use_lqc=False)
    bed_lqc = compute_bed(fractions=1, dose_per_fraction=20.0, alpha_beta=10.0, use_lqc=True)

    # Analitik: d_eff = 20 * (1 - 20 / 54) = 12.59259 Gy -> BED_LQC = 20 * (1 + 1.259259) = 45.1852 Gy
    assert bed_lq == pytest.approx(60.0, rel=1e-6)
    assert bed_lqc == pytest.approx(45.185185, rel=1e-5)
    assert bed_lqc < bed_lq


@pytest.mark.parametrize(
    "months,expected_factor",
    [
        (None, 0.0),
        (3.0, 0.0),
        (6.0, 0.25),
        (12.0, 0.25),
        (18.0, 0.50),
    ],
)
def test_reirradiation_cns_recovery_factor(months, expected_factor):
    """Memverifikasi faktor pemulihan jaringan SSP berdasarkan interval re-iradiasi."""
    assert compute_recovery_factor(months) == pytest.approx(expected_factor)


def test_v12_brain_monotonicity_with_gtv_volume():
    """Volume otak V12Gy harus membesar secara monoton seiring bertambahnya volume GTV."""
    v12_small = estimate_v12_brain_cc(gtv_volume_cc=2.0, prescription_dose=20.0)
    v12_large = estimate_v12_brain_cc(gtv_volume_cc=10.0, prescription_dose=20.0)
    v12_below_threshold = estimate_v12_brain_cc(gtv_volume_cc=5.0, prescription_dose=10.0)

    assert v12_small > 0.0
    assert v12_large > v12_small
    assert v12_below_threshold == 0.0


def test_monte_carlo_confidence_interval_bounds(standard_metastasis_lesion):
    """Interval kepercayaan 95% TCP Monte Carlo harus mengapit nilai rata-rata TCP."""
    res = run_monte_carlo_regimen(
        standard_metastasis_lesion, fractions=1, dose_per_fraction=20.0, n_iter=500, seed=123
    )
    ci_low, ci_high = res["tcp_ci95"]

    assert 0.0 <= ci_low <= res["tcp_mean_pct"] <= ci_high <= 100.0
    assert res["oars"]["optic_pathway"]["violation"] is False
    assert res["oars"]["brainstem"]["violation"] is False


def test_guardrail_vetoes_unsafe_single_fraction_and_large_mass(eloquent_large_lesion):
    """Guardrail wajib memblokir 1-fx SRS pada lesi besar dengan ancaman herniasi & OAR dekat."""
    sim_1fx = run_monte_carlo_regimen(
        eloquent_large_lesion, fractions=1, dose_per_fraction=20.0, n_iter=300
    )
    audit = NeuroSafetyGuardrailAgent().audit(eloquent_large_lesion, sim_1fx)

    assert audit["status"] == "VETOED_OAR_TOXICITY"
    assert any("SURGICAL PRIORITY" in flag for flag in audit["flags"])
    assert any("OAR VETO (OPTIC_PATHWAY)" in flag for flag in audit["flags"])


def test_tumor_board_pipeline_evaluates_all_three_schedules(standard_metastasis_lesion):
    """Pipeline harus membandingkan jadwal 1 fx, 3 fx, dan 5 fx secara lengkap."""
    plans = run_tumor_board_pipeline(standard_metastasis_lesion)
    assert len(plans) == 3
    assert [p["fractions"] for p in plans] == [1, 3, 5]
    assert plans[0]["guardrail"]["status"] == "APPROVED"
