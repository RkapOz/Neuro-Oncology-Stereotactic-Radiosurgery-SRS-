import io
from datetime import datetime
from typing import Any, Dict, List, Optional, Union

import matplotlib.pyplot as plt
from fpdf import FPDF


def _sanitize_pdf_text(value: Any) -> str:
    """Mengonversi karakter Unicode non-Latin1 agar aman dirender font standar PDF."""
    if value is None:
        return "-"
    text = str(value)
    replacements = {
        "\u2265": ">=",   # >=
        "\u2264": "<=",   # <=
        "\u2014": "-",    # em-dash
        "\u2013": "-",    # en-dash
        "\u2018": "'",    # left single quote
        "\u2019": "'",    # right single quote
        "\u201c": '"',    # left double quote
        "\u201d": '"',    # right double quote
        "\u2022": "-",    # bullet
        "\u03b1": "alpha",
        "\u03b2": "beta",
        "\u03b3": "gamma",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text.encode("latin-1", errors="replace").decode("latin-1")


def render_dvh_chart_buffer(
    dvh_series: List[Dict[str, Any]],
    v12_highlight_cc: Optional[float] = None,
) -> io.BytesIO:
    """
    Merender grafik Cumulative Dose-Volume Histogram (cDVH) menjadi PNG 300 DPI di memori.
    Setiap elemen dvh_series memuat: {'name': str, 'doses_gy': list, 'volumes': list, 'unit': str}
    """
    fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=300)
    palette = ["#1F618D", "#D35400", "#117A65", "#7D3C98", "#C0392B"]

    y_unit = "%"
    for idx, series in enumerate(dvh_series):
        color = palette[idx % len(palette)]
        y_unit = series.get("unit", "%")
        ax.plot(
            series["doses_gy"],
            series["volumes"],
            label=series["name"],
            color=color,
            linewidth=2.0,
        )

    # Garis referensi 12 Gy (ambang prediktor utama radionekrosis parenkim otak)
    ax.axvline(x=12.0, color="#C0392B", linestyle="--", linewidth=1.2)
    label_v12 = (
        f"Ambang 12 Gy (V12Gy = {v12_highlight_cc:.2f} cm3)"
        if v12_highlight_cc is not None
        else "Ambang 12 Gy"
    )
    ylim = ax.get_ylim()
    ax.text(
        12.3,
        ylim[1] * 0.86,
        label_v12,
        color="#C0392B",
        fontsize=8,
        fontweight="bold",
    )

    ax.set_title("Cumulative Dose-Volume Histogram (cDVH)", fontsize=10, fontweight="bold")
    ax.set_xlabel("Dosis Fisik / Ekuivalen (Gy)", fontsize=8.5)
    ax.set_ylabel(f"Volume Struktur ({y_unit})", fontsize=8.5)
    ax.tick_params(labelsize=8)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", fontsize=7.5, frameon=True)
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=300)
    plt.close(fig)
    buf.seek(0)
    return buf


class NeuroSRSPDFReport(FPDF):
    """Template PDF A4 dengan header klinis dan footer Human-in-the-Loop otomatis."""

    def __init__(self, case_id: str = "SRS-SIM-001"):
        super().__init__(orientation="P", unit="mm", format="A4")
        self.case_id = _sanitize_pdf_text(case_id)
        self.set_auto_page_break(auto=True, margin=18)

    def header(self):
        # Banner atas biru gelap klinis
        self.set_fill_color(23, 42, 69)
        self.rect(0, 0, 210, 22, style="F")

        self.set_xy(12, 5)
        self.set_text_color(255, 255, 255)
        self.set_font("Helvetica", "B", 12)
        self.cell(
            0,
            6,
            "NEURO-ONCOLOGY & SRS BIOPHYSICAL PLANNER REPORT",
            new_x="LMARGIN",
            new_y="NEXT",
        )

        self.set_x(12)
        self.set_font("Helvetica", "", 8.5)
        timestamp = datetime.now().strftime("%d %b %Y %H:%M WIB")
        self.cell(
            0,
            5,
            f"ID Simulasi: {self.case_id}   |   Tanggal Cetak: {timestamp}   |   Decision-Support Summary",
            new_x="LMARGIN",
            new_y="NEXT",
        )
        self.set_text_color(20, 20, 20)
        self.set_y(27)

    def footer(self):
        self.set_y(-14)
        self.set_draw_color(180, 180, 180)
        self.line(12, self.get_y(), 198, self.get_y())
        self.set_font("Helvetica", "I", 7.5)
        self.set_text_color(95, 95, 95)
        self.cell(
            145,
            6,
            "SIMULASI EDUKATIF & PENDUKUNG KEPUTUSAN KLINIS - Wajib verifikasi DPJP Bedah Saraf & Onkologi Radiasi.",
            align="L",
        )
        self.cell(0, 6, f"Halaman {self.page_no()}/{{nb}}", align="R")

    def section_heading(self, title: str):
        if self.get_y() > 255:
            self.add_page()
        self.ln(2)
        self.set_fill_color(235, 241, 248)
        self.set_text_color(23, 42, 69)
        self.set_font("Helvetica", "B", 10)
        self.cell(
            0,
            7,
            f"  {_sanitize_pdf_text(title)}",
            fill=True,
            new_x="LMARGIN",
            new_y="NEXT",
        )
        self.set_text_color(25, 25, 25)
        self.ln(2)


def generate_tumor_board_pdf(
    case_id: str,
    dosimetry_summary: Dict[str, Any],
    oar_rows: List[Dict[str, Any]],
    dvh_series: List[Dict[str, Any]],
    xgb_probabilities: Dict[str, float],
    top_shap_drivers: List[Dict[str, Any]],
    tumor_board_report: Any,
) -> bytes:
    """
    Menghasilkan byte dokumen PDF siap cetak berisi:
      1. Ringkasan Dosimetrik & Audit OAR
      2. Grafik Cumulative DVH
      3. Prediksi Probabilitas XGBoost & Top Kontributor SHAP
      4. Rekomendasi Klinis Multidisiplin Tumor Board
    """
    # Konversi objek Pydantic TumorBoardReport ke dict jika diperlukan
    if hasattr(tumor_board_report, "model_dump"):
        tb_data = tumor_board_report.model_dump()
    elif isinstance(tumor_board_report, dict):
        tb_data = tumor_board_report
    else:
        raise TypeError("tumor_board_report harus berupa dict atau model Pydantic.")

    pdf = NeuroSRSPDFReport(case_id=case_id)
    pdf.alias_nb_pages()
    pdf.set_left_margin(12)
    pdf.set_right_margin(12)
    pdf.add_page()

    # =========================================================================
    # BAGIAN 1: RINGKASAN KLINIS & DOSIMETRIK BIOFISIKA
    # =========================================================================
    pdf.section_heading("1. Ringkasan Klinis, Geometri Lesi, & Parameter Dosimetrik SRS")

    grid_items = [
        ("Histopatologi Lesi", dosimetry_summary.get("histology_label", "-")),
        ("Regimen Fraksinasi", dosimetry_summary.get("regimen", "-")),
        ("Volume GTV", f"{dosimetry_summary.get('gtv_volume_cc', 0):.2f} cm3"),
        ("BED / EQD2 Tumor", f"{dosimetry_summary.get('bed_tumor_gy', 0):.1f} Gy / {dosimetry_summary.get('eqd2_tumor_gy', 0):.1f} Gy"),
        ("V12Gy Parenkim Otak", f"{dosimetry_summary.get('v12_equiv_cc', 0):.2f} cm3"),
        ("Interval Pasca-SRS", f"{dosimetry_summary.get('months_post_srs', 0):.1f} bulan"),
        ("DSC-MRI rCBV Ratio", f"{dosimetry_summary.get('rcbv_ratio', '-')}"),
        ("PET TBR / DWI ADC", f"TBR: {dosimetry_summary.get('pet_tbr_ratio', '-')} | ADC: {dosimetry_summary.get('adc_ratio', '-')}"),
    ]

    col_w = 46.5
    pdf.set_font("Helvetica", "", 8.5)
    for i in range(0, len(grid_items), 2):
        lbl1, val1 = grid_items[i]
        lbl2, val2 = grid_items[i + 1]

        pdf.set_fill_color(248, 249, 250)
        pdf.set_font("Helvetica", "B", 8.5)
        pdf.cell(col_w, 6.5, _sanitize_pdf_text(lbl1), border=1, fill=True)
        pdf.set_font("Helvetica", "", 8.5)
        pdf.cell(col_w, 6.5, _sanitize_pdf_text(val1), border=1)

        pdf.set_font("Helvetica", "B", 8.5)
        pdf.cell(col_w, 6.5, _sanitize_pdf_text(lbl2), border=1, fill=True)
        pdf.set_font("Helvetica", "", 8.5)
        pdf.cell(col_w, 6.5, _sanitize_pdf_text(val2), border=1, new_x="LMARGIN", new_y="NEXT")

    # Tabel Batas Organ Kritis (OAR)
    if oar_rows:
        pdf.ln(3)
        pdf.set_font("Helvetica", "B", 8.5)
        headers = ["Organ Kritis (OAR)", "Dmax / Dmean (Gy)", "Batas TG-101 (Gy)", "EQD2 Kumulatif", "Status Audit"]
        widths = [48, 34, 34, 34, 36]
        pdf.set_fill_color(225, 232, 240)
        for h_text, w in zip(headers, widths):
            pdf.cell(w, 6.5, _sanitize_pdf_text(h_text), border=1, fill=True, align="C")
        pdf.ln()

        pdf.set_font("Helvetica", "", 8.5)
        for row in oar_rows:
            vals = [
                row.get("oar_name", "-"),
                f"{row.get('d_max_gy', '-')} Gy",
                f"{row.get('limit_gy', '-')} Gy",
                f"{row.get('eqd2_cum_gy', '-')} Gy",
                row.get("status", "AMAN"),
            ]
            for idx, (val, w) in enumerate(zip(vals, widths)):
                align = "L" if idx == 0 else "C"
                if idx == 4 and "VETO" in str(val).upper():
                    pdf.set_text_color(180, 25, 25)
                    pdf.set_font("Helvetica", "B", 8.5)
                else:
                    pdf.set_text_color(25, 25, 25)
                    pdf.set_font("Helvetica", "", 8.5)
                pdf.cell(w, 6, _sanitize_pdf_text(val), border=1, align=align)
            pdf.ln()
        pdf.set_text_color(25, 25, 25)

    # =========================================================================
    # BAGIAN 2: GRAFIK DOSE-VOLUME HISTOGRAM (cDVH)
    # =========================================================================
    if dvh_series:
        pdf.section_heading("2. Kurva Cumulative Dose-Volume Histogram (cDVH)")
        if pdf.get_y() > 195:
            pdf.add_page()
        dvh_buf = render_dvh_chart_buffer(
            dvh_series=dvh_series,
            v12_highlight_cc=dosimetry_summary.get("v12_equiv_cc"),
        )
        pdf.image(dvh_buf, x=15, w=180)
        pdf.ln(2)

    # =========================================================================
    # BAGIAN 3: PREDIKSI PROBABILITAS XGBOOST & KONTRIBUTOR SHAP
    # =========================================================================
    pdf.section_heading("3. Stratifikasi Risiko Pasca-SRS (XGBoost) & Penjelasan SHAP")
    if pdf.get_y() > 215:
        pdf.add_page()

    prob_specs = [
        ("Controlled (Respons Stabil)", xgb_probabilities.get("controlled_pct", 0.0), (39, 174, 96)),
        ("Radionekrosis (Radiation Necrosis)", xgb_probabilities.get("radionecrosis_pct", 0.0), (230, 126, 34)),
        ("Rekurensi Tumor Sejati (True Progression)", xgb_probabilities.get("recurrence_pct", 0.0), (192, 57, 43)),
    ]

    for label, pct, rgb in prob_specs:
        y_curr = pdf.get_y()
        pdf.set_font("Helvetica", "B", 8.5)
        pdf.cell(72, 6, _sanitize_pdf_text(label), border=0)

        # Latar bar abu-abu & bar isi berwarna proporsional
        bar_x = 86
        bar_max_w = 88
        pdf.set_fill_color(232, 236, 239)
        pdf.rect(bar_x, y_curr + 1.2, bar_max_w, 3.8, style="F")

        fill_w = max(0.5, min(bar_max_w, (float(pct) / 100.0) * bar_max_w))
        pdf.set_fill_color(*rgb)
        pdf.rect(bar_x, y_curr + 1.2, fill_w, 3.8, style="F")

        pdf.set_xy(bar_x + bar_max_w + 3, y_curr)
        pdf.cell(20, 6, f"{float(pct):.1f}%", align="R", new_x="LMARGIN", new_y="NEXT")

    if top_shap_drivers:
        pdf.ln(2)
        pdf.set_font("Helvetica", "B", 8.5)
        shap_headers = ["Fitur Klinis / Biomarker", "Nilai Pasien", "Target Kelas", "SHAP Value", "Arah Pengaruh"]
        shap_widths = [58, 28, 36, 26, 38]
        pdf.set_fill_color(225, 232, 240)
        for h_text, w in zip(shap_headers, shap_widths):
            pdf.cell(w, 6, _sanitize_pdf_text(h_text), border=1, fill=True, align="C")
        pdf.ln()

        pdf.set_font("Helvetica", "", 8)
        for item in top_shap_drivers[:6]:
            sval = float(item.get("shap_value", 0.0))
            row_vals = [
                item.get("clinical_label", item.get("feature_key", "-")),
                str(item.get("patient_value", "-")),
                item.get("target_class", "-"),
                f"{sval:+.4f}",
                item.get("impact_direction", "-"),
            ]
            for idx, (val, w) in enumerate(zip(row_vals, shap_widths)):
                align = "L" if idx == 0 else "C"
                pdf.cell(w, 5.8, _sanitize_pdf_text(val), border=1, align=align)
            pdf.ln()

    # =========================================================================
    # BAGIAN 4: REKOMENDASI MULTIDISIPLIN NEURO-ONCOLOGY TUMOR BOARD
    # =========================================================================
    pdf.section_heading("4. Sintesis & Rekomendasi Klinis Neuro-Oncology Tumor Board")

    # Kotak Kesan Utama
    pdf.set_fill_color(253, 242, 233)
    pdf.set_draw_color(211, 84, 0)
    pdf.set_font("Helvetica", "B", 9.5)
    impression = _sanitize_pdf_text(tb_data.get("primary_impression", "-"))
    certainty = _sanitize_pdf_text(tb_data.get("diagnostic_certainty_tier", "-"))
    pdf.multi_cell(
        0,
        6,
        f"KESAN UTAMA: {impression}  |  Tingkat Kepastian: {certainty}",
        border=1,
        fill=True,
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.set_draw_color(180, 180, 180)
    pdf.ln(2)

    # Ringkasan Eksekutif & Sintesis Mekanistik
    pdf.set_font("Helvetica", "B", 8.5)
    pdf.cell(0, 5.5, "Ringkasan Eksekutif:", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 8.5)
    pdf.multi_cell(0, 5, _sanitize_pdf_text(tb_data.get("executive_summary", "-")), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1.5)

    pdf.set_font("Helvetica", "B", 8.5)
    pdf.cell(0, 5.5, "Sintesis Mekanistik Biomarker & SHAP:", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 8.5)
    pdf.multi_cell(0, 5, _sanitize_pdf_text(tb_data.get("shap_mechanistic_synthesis", "-")), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)

    # Rencana Multidisiplin per Divisi
    divisions = [
        ("Pertimbangan Bedah Saraf (Neurosurgery)", tb_data.get("neurosurgery_considerations", [])),
        ("Pertimbangan Onkologi Radiasi", tb_data.get("radiation_oncology_considerations", [])),
        ("Tata Laksana Neuro-Onkologi Medik", tb_data.get("medical_neurooncology_plan", [])),
        ("Rekomendasi Pemeriksaan Penunjang Lanjutan", tb_data.get("recommended_next_workup", [])),
    ]

    for div_title, bullets in divisions:
        if pdf.get_y() > 250:
            pdf.add_page()
        pdf.set_font("Helvetica", "B", 8.5)
        pdf.set_text_color(23, 42, 69)
        pdf.cell(0, 5.5, _sanitize_pdf_text(div_title), new_x="LMARGIN", new_y="NEXT")
        pdf.set_text_color(25, 25, 25)
        pdf.set_font("Helvetica", "", 8.5)
        for item in bullets:
            pdf.multi_cell(0, 4.8, f"  - {_sanitize_pdf_text(item)}", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(1.2)

    return bytes(pdf.output())


if __name__ == "__main__":
    # Uji mandiri pembuatan laporan PDF contoh
    sample_pdf_bytes = generate_tumor_board_pdf(
        case_id="SRS-2026-089",
        dosimetry_summary={
            "histology_label": "Brain Metastasis (Standard)",
            "regimen": "1 fx x 20.0 Gy",
            "gtv_volume_cc": 5.4,
            "bed_tumor_gy": 45.2,
            "eqd2_tumor_gy": 37.7,
            "v12_equiv_cc": 11.8,
            "months_post_srs": 10.5,
            "rcbv_ratio": 1.18,
            "pet_tbr_ratio": 1.42,
            "adc_ratio": 1.48,
        },
        oar_rows=[
            {"oar_name": "Optic Pathway", "d_max_gy": 6.2, "limit_gy": 8.0, "eqd2_cum_gy": 12.7, "status": "AMAN"},
            {"oar_name": "Brainstem", "d_max_gy": 7.8, "limit_gy": 10.0, "eqd2_cum_gy": 19.1, "status": "AMAN"},
            {"oar_name": "Cochlea", "d_max_gy": 2.9, "limit_gy": 4.0, "eqd2_cum_gy": 4.2, "status": "AMAN"},
        ],
        dvh_series=[
            {
                "name": "GTV (5.40 cm3)",
                "doses_gy": [0, 5, 10, 15, 18, 20, 22, 24],
                "volumes": [100, 100, 100, 99.5, 97.2, 95.0, 42.0, 0.0],
                "unit": "%",
            },
            {
                "name": "Parenkim Otak Normal",
                "doses_gy": [0, 5, 10, 12, 15, 18, 20],
                "volumes": [100, 14.5, 4.2, 2.8, 1.1, 0.3, 0.0],
                "unit": "%",
            },
        ],
        xgb_probabilities={
            "controlled_pct": 14.2,
            "radionecrosis_pct": 68.5,
            "recurrence_pct": 17.3,
        },
        top_shap_drivers=[
            {
                "clinical_label": "Volume Otak V12Gy (cm3)",
                "patient_value": 11.8,
                "target_class": "Radionekrosis",
                "shap_value": 0.7421,
                "impact_direction": "Meningkatkan Risiko",
            },
            {
                "clinical_label": "DSC-MRI rCBV Ratio",
                "patient_value": 1.18,
                "target_class": "Radionekrosis",
                "shap_value": 0.5110,
                "impact_direction": "Meningkatkan Risiko",
            },
            {
                "clinical_label": "DWI ADC Ratio",
                "patient_value": 1.48,
                "target_class": "Radionekrosis",
                "shap_value": 0.3894,
                "impact_direction": "Meningkatkan Risiko",
            },
        ],
        tumor_board_report={
            "primary_impression": "Dominan Radionekrosis Pasca-SRS",
            "diagnostic_certainty_tier": "Tinggi (Profil Konsisten)",
            "executive_summary": (
                "Evaluasi lesi Brain Metastasis (5.4 cm3) pada bulan ke-10.5 pasca-SRS "
                "1x20 Gy menunjukkan probabilitas Radionekrosis 68.5% vs Rekurensi Tumor 17.3%."
            ),
            "shap_mechanistic_synthesis": (
                "V12Gy sebesar 11.8 cm3 disertai hipoperfusi (rCBV 1.18) dan peningkatan difusi "
                "(ADC 1.48) mendukung perubahan nekrosis vaskular-glial dibandingkan proliferasi tumor aktif."
            ),
            "neurosurgery_considerations": [
                "Belum ada indikasi kraniotomi reseksi selama tidak terdapat efek massa progresif atau ancaman herniasi.",
                "Pertimbangkan LITT apabila lesi mengalami edema refrakter steroid.",
            ],
            "radiation_oncology_considerations": [
                "Hindari re-iradiasi pada regio target yang sama karena V12Gy sudah melampaui 10 cm3.",
            ],
            "medical_neurooncology_plan": [
                "Inisiasi deksametason tapering bila pasien simtomatik; pertimbangkan bevacizumab jika edema menetap.",
            ],
            "recommended_next_workup": [
                "Evaluasi ulang MRI perfusi DSC-MRI dan DWI/ADC dalam 4-6 minggu.",
            ],
        },
    )
    with open("sample_tumor_board_report.pdf", "wb") as f:
        f.write(sample_pdf_bytes)
    print("PDF berhasil dibuat: sample_tumor_board_report.pdf")
