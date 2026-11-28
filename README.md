# NeuroSRS Biophysical Planner

**Neuro-Oncology & Stereotactic Radiosurgery (SRS) Clinical Decision-Support Simulator**

`NeuroSRS Biophysical Planner` adalah platform simulasi biofisika kuantitatif, radiomik 3D, dan orkestrasi multi-agen untuk membantu perencanaan fraksinasi *Stereotactic Radiosurgery* (SRS) serta diferensiasi evaluasi pasca-radiasi (**Radionekrosis vs. Rekurensi Tumor Sejati**) pada diskusi *Neuro-Oncology Tumor Board*.

> **Disclaimer Klinis (Human-in-the-Loop):** Aplikasi ini dirancang sebagai simulator edukatif dan alat bantu penalaran klinis (*Clinical Decision Support System*). Seluruh keluaran matematis maupun sintesis agen AI tidak menggantikan pertimbangan klinis independen DPJP Bedah Saraf dan Onkologi Radiasi.

---

## Arsitektur & Fitur Utama

1. **Mesin Radiobiologi Deterministik-Stokastik (`core/radiobiology.py`):**
   - Kalkulasi *Biologically Effective Dose* (**BED**) dengan koreksi **Linear-Quadratic-Cubic (LQC)** untuk dosis fraksi tinggi ($\ge 10\text{ Gy}$), konversi **$EQD_2$**, dan pemulihan jaringan SSP pada kasus re-iradiasi ($EQD_{2,\text{cum}}$).
   - Simulasi **Monte Carlo** (1.000 iterasi) untuk memodelkan ketidakpastian rasio $\alpha/\beta$ dan margin *setup* spasial terhadap *Tumor Control Probability* (**TCP**) serta *Normal Tissue Complication Probability* (**NTCP** model Lyman-Kutcher-Burman).
   - **NeuroSafetyGuardrailAgent (`agents/orchestrator.py`):** Aturan *hard-stop* berbasis konsensus **AAPM TG-101 / HyTEC** (kiasma optikum, batang otak, koklea), peringatan radionekrosis ($V_{12\text{Gy}} \gt 10\text{ cm}^3$), dan prioritas dekompresi bedah pada lesi bervolume besar atau *midline shift* $\ge 5\text{ mm}$.

2. **Ekstraksi Volumetrik & Biomarker MRI 3D (`core/nifti_extractor.py` & `core/dicom_rt_parser.py`):**
   - Pembacaan citra NIfTI (`.nii` / `.nii.gz`) kompatibel konvensi label **BraTS**, penghitungan $V_{12\text{Gy}}$ spasial 3D berbasis *Euclidean Distance Transform* (`scipy.ndimage.distance_transform_edt`), dan normalisasi otomatis **DSC-MRI rCBV** serta **DWI ADC** terhadap *Normal-Appearing White Matter* (NAWM) kontralateral.
   - Parser **DICOM RT-Dose** dan **RT-Struct** asli (`pydicom`) dengan proyeksi koordinat pasien (LPS), rasterisasi poligon berlubang (XOR), serta kurva *Cumulative Dose-Volume Histogram* (**cDVH**).

3. **Prediksi Pasca-SRS Explainable ML & Tumor Board AI (`core/ml_trainer.py`, `agents/tumor_board_agent.py`):**
   - Klasifikasi probabilistik 3-kelas (**Controlled**, **Radionekrosis**, **Tumor Recurrence**) menggunakan **XGBoost**, dilengkapi validasi **Calibration Curve (Reliability Diagram)**, **Decision Curve Analysis (Net Benefit)**, dan **SHAP Waterfall / Beeswarm**.
   - Integrasi **Google Gemini API (`google-genai`)** dengan *Structured Outputs* (Pydantic) untuk menyusun resume rekomendasi multidisiplin (Bedah Saraf, Onkologi Radiasi, Neuro-Onkologi Medik) yang dapat diekspor menjadi **laporan PDF A4 siap cetak** (`core/pdf_report_exporter.py`).

---

## Menjalankan Secara Lokal

### 1. Instalasi Lingkungan
```bash
git clone [https://github.com/](https://github.com/)<username>/neuro-srs-planner.git
cd neuro-srs-planner

python -m venv .venv
source .venv/bin/activate      # Linux / macOS
# .venv\Scripts\activate       # Windows

pip install -r requirements.txt
