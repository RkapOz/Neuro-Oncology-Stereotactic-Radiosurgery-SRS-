import pytest

from core.dicom_rt_parser import create_synthetic_rt_dicom_pair, load_rt_dose
from core.ml_trainer import train_and_evaluate_pipeline
from core.nifti_extractor import create_synthetic_nifti_phantom
from core.radiobiology import LesionInput


@pytest.fixture
def standard_metastasis_lesion() -> LesionInput:
    """Lesi metastasis otak kecil dengan jarak aman ke seluruh organ kritis."""
    return LesionInput(
        histology="brain_met_standard",
        gtv_volume_cc=3.5,
        midline_shift_mm=0.5,
        dist_optic_mm=15.0,
        dist_brainstem_mm=16.0,
        dist_cochlea_mm=20.0,
        prior_eqd2_gy=0.0,
        months_since_prior_rt=None,
        pet_suv_ratio=2.3,
    )


@pytest.fixture
def eloquent_large_lesion() -> LesionInput:
    """Lesi besar dengan midline shift signifikan dan dekat kiasma optikum."""
    return LesionInput(
        histology="glioblastoma",
        gtv_volume_cc=18.5,
        midline_shift_mm=6.5,
        dist_optic_mm=1.0,
        dist_brainstem_mm=2.5,
        dist_cochlea_mm=14.0,
        prior_eqd2_gy=54.0,
        months_since_prior_rt=8.0,
        pet_suv_ratio=2.8,
    )


@pytest.fixture(scope="session")
def trained_xgb_bundle():
    """Melatih model XGBoost sekali per sesi pengujian pada kohort sintetis."""
    model, metrics, X_test, y_test = train_and_evaluate_pipeline(
        n_samples=900, seed=42, save_artifact=False
    )
    return {"model": model, "metrics": metrics, "X_test": X_test, "y_test": y_test}


@pytest.fixture(scope="session")
def nifti_phantoms():
    """Menyediakan pasangan phantom NIfTI 3D untuk skenario rekurensi dan radionekrosis."""
    rec_trio = create_synthetic_nifti_phantom(scenario="recurrence", seed=42)
    rn_trio = create_synthetic_nifti_phantom(scenario="radionecrosis", seed=42)
    return {"recurrence": rec_trio, "radionecrosis": rn_trio}


@pytest.fixture(scope="session")
def dicom_rt_pair(tmp_path_factory):
    """Membangkitkan file DICOM RT-Dose dan RT-Struct sintetis di direktori temporer."""
    tmp_dir = tmp_path_factory.mktemp("dicom_rt")
    dose_path, struct_path = create_synthetic_rt_dicom_pair(output_dir=tmp_dir)
    dose_vol = load_rt_dose(dose_path)
    return {"dose_path": dose_path, "struct_path": struct_path, "dose_vol": dose_vol}
