from typing import List, Literal
from pydantic import BaseModel, Field


class ShapFeatureContribution(BaseModel):
    feature_key: str
    clinical_label: str
    patient_value: float
    shap_value: float
    impact_direction: Literal["Meningkatkan Risiko", "Menurunkan Risiko"]


class TumorBoardPayload(BaseModel):
    histology_label: str
    gtv_volume_cc: float
    fractions: int
    dose_per_fx_gy: float
    bed_tumor_gy: float
    eqd2_tumor_gy: float
    v12_equiv_cc: float
    months_post_srs: float
    prob_controlled_pct: float
    prob_radionecrosis_pct: float
    prob_recurrence_pct: float
    top5_shap_radionecrosis: List[ShapFeatureContribution]
    top5_shap_recurrence: List[ShapFeatureContribution]


class TumorBoardReport(BaseModel):
    primary_impression: str = Field(
        description="Kesan utama status lesi pasca-SRS (mis. Dominan Radionekrosis, Suspek Rekurensi Tumor, atau Zona Transisi)."
    )
    diagnostic_certainty_tier: Literal[
        "Tinggi (Profil Konsisten)",
        "Moderat (Perlu Korelasi Serial)",
        "Zona Abu-Abu (Mixed Pathology / Ekuivokal)",
    ]
    executive_summary: str = Field(
        description="Ringkasan klinis-dosimetrik 2-3 kalimat untuk pembuka diskusi Tumor Board."
    )
    shap_mechanistic_synthesis: str = Field(
        description="Interpretasi patofisiologis dari top-5 fitur SHAP pasien (mengaitkan V12Gy, BED, perfusi rCBV, PET TBR, dan difusi ADC)."
    )
    neurosurgery_considerations: List[str] = Field(
        description="Pertimbangan intervensi bedah saraf: indikasi kraniotomi reseksi, biopsi stereotaktik, atau Laser Interstitial Thermal Therapy (LITT)."
    )
    radiation_oncology_considerations: List[str] = Field(
        description="Pertimbangan onkologi radiasi: evaluasi BED/EQD2 kumulatif, kelayakan re-SRS, atau batas toleransi OAR."
    )
    medical_neurooncology_plan: List[str] = Field(
        description="Opsi tata laksana medikamentosa: tapering deksametason, protokol anti-VEGF (bevacizumab) untuk radionekrosis, atau penyesuaian terapi sistemik."
    )
    recommended_next_workup: List[str] = Field(
        description="Pemeriksaan penunjang lanjutan yang disarankan sebelum tindakan invasif."
    )
    human_in_the_loop_notice: str = Field(
        description="Pernyataan wajib bahwa rekomendasi bersifat edukatif/pendukung keputusan dan memerlukan verifikasi DPJP."
    )
