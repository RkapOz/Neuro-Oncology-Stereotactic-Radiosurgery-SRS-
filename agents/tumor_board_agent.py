import os
import time
from typing import List, Optional

import numpy as np
import pandas as pd
from google import genai
from google.genai import types

from agents.tumor_board_schema import (
    ShapFeatureContribution,
    TumorBoardPayload,
    TumorBoardReport,
)

CLINICAL_FEATURE_LABELS = {
    "histology_code": "Kode Histopatologi Primer",
    "gtv_volume_cc": "Volume GTV Awal (cm³)",
    "fractions": "Jumlah Fraksi SRS",
    "dose_per_fx_gy": "Dosis per Fraksi (Gy)",
    "bed_tumor_gy": "BED Tumor LQC (Gy)",
    "eqd2_tumor_gy": "EQD2 Tumor (Gy)",
    "v12_equiv_cc": "Volume Otak V12Gy (cm³)",
    "prior_wbrt": "Riwayat WBRT Sebelumnya (1=Ya)",
    "concurrent_ici": "Imunoterapi / Targeted Konkuren (1=Ya)",
    "months_post_srs": "Interval Evaluasi Pasca-SRS (bulan)",
    "rcbv_ratio": "DSC-MRI rCBV Ratio",
    "pet_tbr_ratio": "FET/FDOPA-PET TBR Ratio",
    "adc_ratio": "DWI ADC Ratio",
}

TUMOR_BOARD_SYSTEM_INSTRUCTION = """
Anda adalah konsultan pendukung keputusan klinis multidisiplin untuk Neuro-Oncology Tumor Board
(kolaborasi Bedah Saraf, Onkologi Radiasi, dan Neuro-Onkologi).

ATURAN KETAT:
1. Gunakan HANYA angka probabilitas XGBoost, parameter dosimetrik (BED, EQD2, V12Gy), dan nilai SHAP yang diberikan. Dilarang mengarang atau mengubah angka.
2. Jelaskan mekanisme biologis di balik top-5 fitur SHAP secara tajam:
   - Radionekrosis (RN): didorong oleh V12Gy tinggi (>10 cm³), riwayat WBRT, imunoterapi konkuren, jendela waktu 6-18 bulan, serta hipoperfusi (rCBV rendah) dan peningkatan difusi (ADC tinggi).
   - Rekurensi Tumor (TR): didorong oleh BED tumor suboptimal, histologi radioresisten, hiperperfusi neoangiogenik (rCBV tinggi), ambilan tracer asam amino/reseptor tinggi (PET TBR tinggi), dan restriksi difusi (ADC rendah).
3. Pada pertimbangan Bedah Saraf, bedakan dengan jelas kapan pasien memerlukan dekompresi/reseksi kraniotomi (efek massa progresif/herniasi), LITT (lesi dalam/sulit diakses), biopsi stereotaktik (zona ekuivokal), atau observasi konservatif.
4. Gunakan bahasa Indonesia medis baku yang ringkas, objektif, dan siap dicantumkan dalam resume rapat klinis.
"""


def extract_top_k_shap(
    shap_explanation,
    patient_df: pd.DataFrame,
    class_idx: int,
    top_k: int = 5,
) -> List[ShapFeatureContribution]:
    """Mengambil top-k fitur dengan magnitudo kontribusi SHAP terbesar untuk kelas target."""
    raw_vals = shap_explanation.values
    class_shap_vals = raw_vals[0, :, class_idx] if raw_vals.ndim == 3 else raw_vals[0]

    feature_names = list(patient_df.columns)
    sorted_indices = np.argsort(np.abs(class_shap_vals))[::-1][:top_k]

    contributors: List[ShapFeatureContribution] = []
    for idx in sorted_indices:
        fkey = feature_names[idx]
        sval = float(class_shap_vals[idx])
        pval = float(patient_df.iloc[0][fkey])
        contributors.append(
            ShapFeatureContribution(
                feature_key=fkey,
                clinical_label=CLINICAL_FEATURE_LABELS.get(fkey, fkey),
                patient_value=round(pval, 3),
                shap_value=round(sval, 4),
                impact_direction=(
                    "Meningkatkan Risiko" if sval >= 0 else "Menurunkan Risiko"
                ),
            )
        )
    return contributors


class TumorBoardSynthesizerAgent:
    """Agen penghasil narasi rekomendasi klinis menggunakan Google Gemini API."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = "gemini-3.8-flash",
    ):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "")
        self.model_name = model_name
        # Gunakan v1beta agar model terbaru maupun preview dikenali oleh SDK
        self.client = (
            genai.Client(
                api_key=self.api_key,
                http_options=types.HttpOptions(api_version="v1beta"),
            )
            if self.api_key
            else None
        )

    def discover_active_models(self) -> List[str]:
        """Mengambil daftar model Gemini aktif pada API key yang mendukung generateContent."""
        if not self.client:
            return []
        found: List[str] = []
        skip = ("embedding", "imagen", "veo", "tts", "audio", "robotics", "gemma", "deep-research")
        try:
            for m in self.client.models.list():
                name = (getattr(m, "name", "") or "").replace("models/", "")
                actions = (
                    getattr(m, "supported_actions", None)
                    or getattr(m, "supported_generation_methods", None)
                    or []
                )
                supports_gen = (not actions) or ("generateContent" in actions)
                if (
                    "gemini" in name.lower()
                    and supports_gen
                    and not any(k in name.lower() for k in skip)
                ):
                    found.append(name)
        except Exception:
            pass
        return found

    def _call_with_retry(self, model_id: str, prompt: str, max_retries: int = 2) -> str:
        """Memanggil generate_content dengan exponential backoff untuk eror sementara (503/429)."""
        delay = 1.5
        for attempt in range(max_retries + 1):
            try:
                response = self.client.models.generate_content(
                    model=model_id,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=TUMOR_BOARD_SYSTEM_INSTRUCTION,
                        temperature=0.2,
                        response_mime_type="application/json",
                        response_schema=TumorBoardReport,
                    ),
                )
                return response.text
            except Exception as exc:
                err_upper = str(exc).upper()
                is_transient = any(
                    code in err_upper
                    for code in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED")
                )
                if is_transient and attempt < max_retries:
                    time.sleep(delay)
                    delay *= 2.0
                    continue
                raise

    def generate_report(self, payload: TumorBoardPayload) -> TumorBoardReport:
        if not self.client:
            return self._offline_fallback_report(payload)

        prompt = (
            "Susun rekomendasi klinis Neuro-Oncology Tumor Board berdasarkan data "
            "probabilitas XGBoost dan kontribusi top-5 fitur SHAP pasien berikut:\n\n"
            f"{payload.model_dump_json(indent=2)}"
        )

        # Prioritaskan model pilihan user, lalu model stabil, diikuti model hasil discovery API key
        discovered = self.discover_active_models()
        candidates = list(
            dict.fromkeys(
                [
                    self.model_name,
                    "gemini-3.8-flash",
                    "gemini-3.8-flash-lite",
                    "gemini-3.1-pro-preview",
                    *discovered,
                ]
            )
        )

        errors: List[str] = []
        for model_id in candidates:
            try:
                raw_json = self._call_with_retry(model_id, prompt, max_retries=2)
                return TumorBoardReport.model_validate_json(raw_json)
            except Exception as exc:
                err_msg = str(exc)
                errors.append(f"{model_id}: {err_msg}")
                err_upper = err_msg.upper()
                # Hentikan segera jika API key tidak valid atau izin ditolak
                if any(
                    auth_err in err_upper
                    for auth_err in ("API_KEY_INVALID", "PERMISSION_DENIED", "401", "403")
                ):
                    break
                # Untuk 404 atau 503/429 yang masih gagal setelah retry, lanjut coba model berikutnya
                continue

        fallback = self._offline_fallback_report(payload)
        fallback.executive_summary += (
            f" [Catatan: Fallback lokal aktif karena gangguan API: {' | '.join(errors[:2])}]"
        )
        return fallback

    def _offline_fallback_report(self, payload: TumorBoardPayload) -> TumorBoardReport:
        """Generator deterministik jika GEMINI_API_KEY belum diisi atau sedang offline."""
        if (
            payload.prob_radionecrosis_pct >= 55.0
            and payload.prob_radionecrosis_pct > payload.prob_recurrence_pct
        ):
            impression = "Dominan Radionekrosis Pasca-SRS"
            certainty = "Tinggi (Profil Konsisten)"
        elif (
            payload.prob_recurrence_pct >= 55.0
            and payload.prob_recurrence_pct > payload.prob_radionecrosis_pct
        ):
            impression = "Suspek Rekurensi Tumor Sejati"
            certainty = "Tinggi (Profil Konsisten)"
        else:
            impression = "Zona Transisi / Mixed Pathology (Ekuivokal)"
            certainty = "Zona Abu-Abu (Mixed Pathology / Ekuivokal)"

        top_rn_str = ", ".join(
            f"{f.clinical_label}={f.patient_value} (SHAP {f.shap_value:+.3f})"
            for f in payload.top5_shap_radionecrosis[:3]
        )
        top_tr_str = ", ".join(
            f"{f.clinical_label}={f.patient_value} (SHAP {f.shap_value:+.3f})"
            for f in payload.top5_shap_recurrence[:3]
        )

        return TumorBoardReport(
            primary_impression=impression,
            diagnostic_certainty_tier=certainty,
            executive_summary=(
                f"Evaluasi lesi {payload.histology_label} ({payload.gtv_volume_cc} cm³) pada bulan ke-{payload.months_post_srs} "
                f"pasca-SRS ({payload.fractions}x{payload.dose_per_fx_gy} Gy, BED {payload.bed_tumor_gy} Gy) menunjukkan "
                f"probabilitas Controlled {payload.prob_controlled_pct:.1f}%, Radionekrosis {payload.prob_radionecrosis_pct:.1f}%, "
                f"dan Rekurensi Tumor {payload.prob_recurrence_pct:.1f}%."
            ),
            shap_mechanistic_synthesis=(
                f"Pendorong utama Radionekrosis: {top_rn_str}. "
                f"Pendorong utama Rekurensi Tumor: {top_tr_str}."
            ),
            neurosurgery_considerations=[
                "Evaluasi tanda efek massa klinis atau pergeseran garis tengah sebelum mempertimbangkan kraniotomi dekompresi.",
                "Pertimbangkan Laser Interstitial Thermal Therapy (LITT) atau biopsi stereotaktik bila lesi terletak di area eloquent/dalam.",
            ],
            radiation_oncology_considerations=[
                f"Tinjau ulang distribusi V12Gy ({payload.v12_equiv_cc} cm³) dan dosis kumulatif EQD2 ({payload.eqd2_tumor_gy} Gy).",
                "Hindari re-iradiasi dosis tinggi apabila profil lebih condong ke radionekrosis.",
            ],
            medical_neurooncology_plan=[
                "Bila dominan radionekrosis bergejala: pertimbangkan kortikosteroid (deksametason) tapering atau protokol bevacizumab.",
                "Bila dominan rekurensi tumor: diskusikan penyesuaian terapi sistemik berbasis profil molekuler.",
            ],
            recommended_next_workup=[
                "MRI otak multiparametrik serial (DSC-MRI perfusi dan DWI/ADC) dalam 4-6 minggu.",
                "Pertimbangkan PET asam amino (FET/FDOPA) bila hasil perfusi masih ekuivokal.",
            ],
            human_in_the_loop_notice=(
                "SIMULASI PENDUKUNG KEPUTUSAN KLINIS: Laporan ini dihasilkan untuk diskusi edukatif "
                "Tumor Board dan wajib divalidasi oleh DPJP Bedah Saraf & Onkologi Radiasi."
            ),
        )
