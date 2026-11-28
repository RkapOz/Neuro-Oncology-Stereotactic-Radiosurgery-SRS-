from typing import Dict, List
from core.radiobiology import LesionInput, run_monte_carlo_regimen


class NeuroSafetyGuardrailAgent:
    """Agen auditor deterministik untuk memvalidasi kelayakan bedah vs SRS."""

    def audit(self, lesion: LesionInput, sim_result: Dict) -> Dict:
        flags: List[str] = []
        status = "APPROVED"

        # 1. Cek indikasi dekompresi bedah (kraniotomi) terlebih dahulu
        if lesion.gtv_volume_cc > 15.0 or lesion.midline_shift_mm >= 5.0:
            flags.append(
                "SURGICAL PRIORITY: Volume lesi besar (>15 cc) atau midline shift >= 5 mm. "
                "Pertimbangkan reseksi bedah / debulking sebelum SRS untuk mencegah herniasi."
            )
            status = "SURGICAL_REVIEW_REQUIRED"

        # 2. Cek pelanggaran batas dosis OAR (TG-101 & EQD2 kumulatif)
        for oar_name, data in sim_result["oars"].items():
            if data["violation"]:
                flags.append(
                    f"OAR VETO ({oar_name.upper()}): Dmax {data['d_max_gy']} Gy "
                    f"(batas {data['limit_gy']} Gy) | EQD2 kumulatif {data['eqd2_cum_gy']} Gy."
                )
                status = "VETOED_OAR_TOXICITY"

        # 3. Cek batas V12Gy radionekrosis otak normal
        if sim_result["v12_equiv_cc"] > 10.0:
            flags.append(
                f"RADIONECROSIS WARNING: V12Gy ekuivalen mencapai {sim_result['v12_equiv_cc']} cc "
                "(>10 cc). Disarankan fraksinasi 3-5 fx untuk menurunkan risiko nekrosis."
            )
            if status == "APPROVED":
                status = "CAUTION_HIGH_V12"

        # 4. Integrasi insight Teranostik / PET Metabolik
        if lesion.pet_suv_ratio and lesion.pet_suv_ratio >= 2.0:
            flags.append(
                f"THERANOSTIC / PET INSIGHT: Rasio uptake metabolik tinggi ({lesion.pet_suv_ratio:.1f}x). "
                "Mendukung fokus tumor aktif (BTV) dibandingkan radionekrosis; pertimbangkan dose-painting."
            )

        return {"status": status, "flags": flags}


def run_tumor_board_pipeline(lesion: LesionInput) -> List[Dict]:
    """Orkestrasi Agen Optimizer + Guardrail untuk membandingkan 3 skema fraksinasi."""
    candidate_schedules = [
        (1, 20.0),  # Single-fraction SRS klasik
        (3, 9.0),   # Hypofractionated SRS (3 fraksi)
        (5, 6.0),   # Fractionated SRS (5 fraksi)
    ]
    guardrail = NeuroSafetyGuardrailAgent()
    evaluated_plans = []

    for fx, d_fx in candidate_schedules:
        sim = run_monte_carlo_regimen(lesion, fractions=fx, dose_per_fraction=d_fx)
        audit = guardrail.audit(lesion, sim)
        sim["guardrail"] = audit
        evaluated_plans.append(sim)

    return evaluated_plans
