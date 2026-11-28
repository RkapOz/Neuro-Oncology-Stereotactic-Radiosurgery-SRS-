from core.pdf_report_exporter import _sanitize_pdf_text, generate_tumor_board_pdf


def test_unicode_sanitization_prevents_latin1_crash():
    """Karakter matematika Unicode dan em-dash harus terkonversi aman tanpa error."""
    raw = "V12Gy ≥ 10 cm³ — α/β = 2.0 Gy ≤ batas toleransi"
    cleaned = _sanitize_pdf_text(raw)

    assert ">=" in cleaned
    assert "<=" in cleaned
    cleaned.encode("latin-1")  # Tidak boleh memicu UnicodeEncodeError


def test_generate_tumor_board_pdf_produces_valid_multipage_binary():
    """Output PDF harus memiliki header %PDF- valid dan menangani konten panjang lintas halaman."""
    long_bullets = [
        f"Rekomendasi klinis multidisiplin butir ke-{i}: evaluasi rasio α/β dan batas V12Gy ≥ 10 cm³."
        for i in range(1, 18)
    ]

    pdf_bytes = generate_tumor_board_pdf(
        case_id="TEST-SRS-999",
        dosimetry_summary={
            "histology_label": "Glioblastoma (GBM)",
            "regimen": "3 fx x 9.0 Gy",
            "gtv_volume_cc": 8.4,
            "bed_tumor_gy": 51.3,
            "eqd2_tumor_gy": 42.0,
            "v12_equiv_cc": 13.2,
            "months_post_srs": 9.0,
            "rcbv_ratio": 2.65,
            "pet_tbr_ratio": 2.40,
            "adc_ratio": 0.89,
        },
        oar_rows=[
            {
                "oar_name": "Optic Pathway",
                "d_max_gy": 18.2,
                "limit_gy": 17.4,
                "eqd2_cum_gy": 36.7,
                "status": "VETOED_OAR_TOXICITY",
            }
        ],
        dvh_series=[
            {
                "name": "GTV (8.40 cm3)",
                "doses_gy": [0, 10, 20, 27, 30],
                "volumes": [100, 100, 98, 95, 0],
                "unit": "%",
            }
        ],
        xgb_probabilities={
            "controlled_pct": 12.5,
            "radionecrosis_pct": 24.5,
            "recurrence_pct": 63.0,
        },
        top_shap_drivers=[
            {
                "clinical_label": "DSC-MRI rCBV Ratio",
                "patient_value": 2.65,
                "target_class": "Rekurensi Tumor",
                "shap_value": 0.8123,
                "impact_direction": "Meningkatkan Risiko",
            }
        ],
        tumor_board_report={
            "primary_impression": "Suspek Rekurensi Tumor Sejati — Evaluasi Bedah",
            "diagnostic_certainty_tier": "Tinggi (Profil Konsisten)",
            "executive_summary": "Ringkasan uji otomatis dengan simbol ≥, ≤, dan em-dash — aman.",
            "shap_mechanistic_synthesis": "Hiperperfusi rCBV = 2.65 dan restriksi difusi ADC = 0.89.",
            "neurosurgery_considerations": long_bullets,
            "radiation_oncology_considerations": ["Evaluasi ulang batas dosis kiasma optikum."],
            "medical_neurooncology_plan": ["Diskusikan terapi sistemik lini kedua."],
            "recommended_next_workup": ["MRI perfusi ulang dan spektroskopi MR."],
        },
    )

    assert isinstance(pdf_bytes, bytes)
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 8000
