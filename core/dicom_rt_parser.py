from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pydicom
from matplotlib.path import Path as MplPath
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.sequence import Sequence
from pydicom.uid import ExplicitVRLittleEndian, generate_uid


@dataclass
class RTDoseVolume:
    dose_gy: np.ndarray  # Array 3D bentuk (Z, Y, X) dalam Gray
    origin_mm: np.ndarray  # [x0, y0, z0]
    u_vec: np.ndarray  # Vektor satuan arah kolom (X)
    v_vec: np.ndarray  # Vektor satuan arah baris (Y)
    w_vec: np.ndarray  # Vektor satuan arah irisan (Z)
    dx_mm: float
    dy_mm: float
    frame_offsets_mm: np.ndarray  # Offset sepanjang w_vec untuk tiap frame Z
    mean_dz_mm: float
    voxel_volume_cc: float


@dataclass
class RTDVHMetrics:
    roi_name: str
    volume_cc: float
    d_min_gy: float
    d_mean_gy: float
    d_max_gy: float
    d95_gy: float  # Dosis minimum yang diterima 95% volume struktur
    d50_gy: float  # Dosis median struktur
    v12_gy_cc: float  # Volume absolut yang menerima >= 12 Gy (prediktor radionekrosis)
    v10_gy_cc: float  # Volume absolut yang menerima >= 10 Gy
    dvh_doses_gy: List[float]
    dvh_vol_cc: List[float]
    dvh_vol_pct: List[float]


def load_rt_dose(rt_dose_source: Union[str, Path, Dataset]) -> RTDoseVolume:
    """Membaca file DICOM RT-Dose dan mengonversinya ke grid dosis fisik 3D (Gy)."""
    ds = (
        rt_dose_source
        if isinstance(rt_dose_source, Dataset)
        else pydicom.dcmread(str(rt_dose_source))
    )
    if ds.Modality != "RTDOSE":
        raise ValueError(f"Modality harus 'RTDOSE', ditemukan '{ds.Modality}'.")

    raw_grid = ds.pixel_array.astype(np.float64)
    if raw_grid.ndim == 2:
        raw_grid = raw_grid[np.newaxis, :, :]

    scaling = float(getattr(ds, "DoseGridScaling", 1.0))
    dose_gy = raw_grid * scaling

    # Geometri orientasi dan posisi pasien (LPS)
    origin_mm = np.array([float(v) for v in ds.ImagePositionPatient], dtype=np.float64)
    iop = [float(v) for v in ds.ImageOrientationPatient]
    u_vec = np.array(iop[:3], dtype=np.float64)
    v_vec = np.array(iop[3:6], dtype=np.float64)
    w_vec = np.cross(u_vec, v_vec)

    # Catatan DICOM: PixelSpacing berurutan [row_spacing (dy), col_spacing (dx)]
    dy_mm = float(ds.PixelSpacing[0])
    dx_mm = float(ds.PixelSpacing[1])

    num_frames = dose_gy.shape[0]
    if hasattr(ds, "GridFrameOffsetVector") and len(ds.GridFrameOffsetVector) == num_frames:
        frame_offsets_mm = np.array([float(z) for z in ds.GridFrameOffsetVector], dtype=np.float64)
    else:
        slice_thick = float(getattr(ds, "SliceThickness", 1.0))
        frame_offsets_mm = np.arange(num_frames, dtype=np.float64) * slice_thick

    mean_dz_mm = (
        float(np.mean(np.abs(np.diff(frame_offsets_mm))))
        if num_frames > 1
        else float(getattr(ds, "SliceThickness", 1.0))
    )
    voxel_volume_cc = (dx_mm * dy_mm * mean_dz_mm) / 1000.0

    return RTDoseVolume(
        dose_gy=dose_gy,
        origin_mm=origin_mm,
        u_vec=u_vec,
        v_vec=v_vec,
        w_vec=w_vec,
        dx_mm=dx_mm,
        dy_mm=dy_mm,
        frame_offsets_mm=frame_offsets_mm,
        mean_dz_mm=mean_dz_mm,
        voxel_volume_cc=voxel_volume_cc,
    )


def list_rt_struct_rois(rt_struct_source: Union[str, Path, Dataset]) -> Dict[int, str]:
    """Mengembalikan pemetaan {ROINumber: ROIName} dari file DICOM RT-Struct."""
    ds = (
        rt_struct_source
        if isinstance(rt_struct_source, Dataset)
        else pydicom.dcmread(str(rt_struct_source))
    )
    if ds.Modality != "RTSTRUCT":
        raise ValueError(f"Modality harus 'RTSTRUCT', ditemukan '{ds.Modality}'.")

    roi_map: Dict[int, str] = {}
    for roi_item in getattr(ds, "StructureSetROISequence", []):
        roi_num = int(roi_item.ROINumber)
        roi_name = str(getattr(roi_item, "ROIName", f"ROI_{roi_num}"))
        roi_map[roi_num] = roi_name
    return roi_map


def rasterize_rt_struct_to_dose_grid(
    rt_struct_source: Union[str, Path, Dataset],
    dose_vol: RTDoseVolume,
    roi_identifier: Union[str, int],
) -> Tuple[str, np.ndarray]:
    """
    Memproyeksikan dan merasterisasi kontur poligon 3D dari DICOM RT-Struct
    menjadi masker boolean 3D yang sejajar dengan grid RT-Dose (Z, Y, X).
    """
    ds = (
        rt_struct_source
        if isinstance(rt_struct_source, Dataset)
        else pydicom.dcmread(str(rt_struct_source))
    )
    roi_map = list_rt_struct_rois(ds)

    # Resolusi nama ROI atau nomor ROI
    target_roi_num: Optional[int] = None
    target_roi_name: str = ""
    if isinstance(roi_identifier, int):
        if roi_identifier in roi_map:
            target_roi_num = roi_identifier
            target_roi_name = roi_map[roi_identifier]
    else:
        for rnum, rname in roi_map.items():
            if rname.strip().lower() == roi_identifier.strip().lower():
                target_roi_num = rnum
                target_roi_name = rname
                break

    if target_roi_num is None:
        raise KeyError(
            f"ROI '{roi_identifier}' tidak ditemukan. ROI tersedia: {list(roi_map.values())}"
        )

    # Cari ROIContourSequence yang sesuai
    target_roi_contour = None
    for rc in getattr(ds, "ROIContourSequence", []):
        if int(rc.ReferencedROINumber) == target_roi_num:
            target_roi_contour = rc
            break

    num_frames, rows, cols = dose_vol.dose_gy.shape
    mask_3d = np.zeros((num_frames, rows, cols), dtype=bool)

    if target_roi_contour is None or not hasattr(target_roi_contour, "ContourSequence"):
        return target_roi_name, mask_3d

    z_tolerance_mm = 0.55 * dose_vol.mean_dz_mm

    for contour in target_roi_contour.ContourSequence:
        geom_type = str(getattr(contour, "ContourGeometricType", "CLOSED_PLANAR"))
        if geom_type not in ("CLOSED_PLANAR", "OPEN_PLANAR"):
            continue

        raw_coords = np.array([float(c) for c in contour.ContourData], dtype=np.float64)
        if raw_coords.size < 9:  # Minimal 3 titik (9 angka)
            continue
        pts_world = raw_coords.reshape(-1, 3)

        # Proyeksi koordinat dunia (x, y, z) ke sistem koordinat grid RT-Dose
        rel_pts = pts_world - dose_vol.origin_mm
        col_coords = (rel_pts @ dose_vol.u_vec) / dose_vol.dx_mm
        row_coords = (rel_pts @ dose_vol.v_vec) / dose_vol.dy_mm
        w_offsets = rel_pts @ dose_vol.w_vec

        mean_w = float(np.mean(w_offsets))
        slice_diffs = np.abs(dose_vol.frame_offsets_mm - mean_w)
        nearest_z = int(np.argmin(slice_diffs))

        if slice_diffs[nearest_z] > z_tolerance_mm:
            continue

        # Rasterisasi poligon 2D hanya di dalam bounding-box untuk kecepatan tinggi
        min_c = max(0, int(np.floor(np.min(col_coords))))
        max_c = min(cols - 1, int(np.ceil(np.max(col_coords))))
        min_r = max(0, int(np.floor(np.min(row_coords))))
        max_r = min(rows - 1, int(np.ceil(np.max(row_coords))))

        if min_c > max_c or min_r > max_r:
            continue

        grid_c, grid_r = np.meshgrid(
            np.arange(min_c, max_c + 1, dtype=np.float64),
            np.arange(min_r, max_r + 1, dtype=np.float64),
        )
        test_points = np.column_stack([grid_c.ravel(), grid_r.ravel()])

        poly_vertices = np.column_stack([col_coords, row_coords])
        mpl_poly = MplPath(poly_vertices)
        inside_box = mpl_poly.contains_points(test_points).reshape(grid_r.shape)

        # XOR mendukung poligon berlubang (mis. struktur cincin Brain - GTV)
        mask_3d[nearest_z, min_r : max_r + 1, min_c : max_c + 1] ^= inside_box

    return target_roi_name, mask_3d


def compute_rt_dvh(
    dose_vol: RTDoseVolume,
    roi_mask_3d: np.ndarray,
    roi_name: str,
    num_bins: int = 100,
) -> RTDVHMetrics:
    """Menghitung metrik dosimetrik nyata (Dmax, Dmean, D95%, V12Gy) dan kurva cDVH."""
    if roi_mask_3d.shape != dose_vol.dose_gy.shape:
        raise ValueError("Dimensi masker ROI harus sama dengan grid RT-Dose.")

    roi_doses = dose_vol.dose_gy[roi_mask_3d]
    n_voxels = roi_doses.size
    vol_cc = float(n_voxels * dose_vol.voxel_volume_cc)

    if n_voxels == 0:
        return RTDVHMetrics(
            roi_name=roi_name,
            volume_cc=0.0,
            d_min_gy=0.0,
            d_mean_gy=0.0,
            d_max_gy=0.0,
            d95_gy=0.0,
            d50_gy=0.0,
            v12_gy_cc=0.0,
            v10_gy_cc=0.0,
            dvh_doses_gy=[0.0],
            dvh_vol_cc=[0.0],
            dvh_vol_pct=[0.0],
        )

    d_min = float(np.min(roi_doses))
    d_mean = float(np.mean(roi_doses))
    d_max = float(np.max(roi_doses))
    # D95% = dosis yang mencakup 95% volume target (persentil ke-5 dari distribusi dosis)
    d95 = float(np.percentile(roi_doses, 5))
    d50 = float(np.percentile(roi_doses, 50))

    v12_cc = float(np.sum(roi_doses >= 12.0) * dose_vol.voxel_volume_cc)
    v10_cc = float(np.sum(roi_doses >= 10.0) * dose_vol.voxel_volume_cc)

    max_bin = max(d_max * 1.05, 15.0)
    dose_bins = np.linspace(0.0, max_bin, num_bins)
    dvh_cc = [
        round(float(np.sum(roi_doses >= d_val) * dose_vol.voxel_volume_cc), 4)
        for d_val in dose_bins
    ]
    dvh_pct = [round((v / vol_cc) * 100.0, 2) for v in dvh_cc]

    return RTDVHMetrics(
        roi_name=roi_name,
        volume_cc=round(vol_cc, 3),
        d_min_gy=round(d_min, 2),
        d_mean_gy=round(d_mean, 2),
        d_max_gy=round(d_max, 2),
        d95_gy=round(d95, 2),
        d50_gy=round(d50, 2),
        v12_gy_cc=round(v12_cc, 3),
        v10_gy_cc=round(v10_cc, 3),
        dvh_doses_gy=[round(float(d), 2) for d in dose_bins],
        dvh_vol_cc=dvh_cc,
        dvh_vol_pct=dvh_pct,
    )


def create_synthetic_rt_dicom_pair(
    output_dir: Union[str, Path] = "artifacts/synthetic_dicom",
    prescription_gy: float = 20.0,
) -> Tuple[Path, Path]:
    """
    Membangkitkan sepasang file DICOM RT-Dose dan RT-Struct sintetis yang valid
    (GTV bola radius 10 mm + cincin Brain_Normal) untuk pengujian pipeline.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    nz, ny, nx = 40, 80, 80
    dx, dy, dz = 1.0, 1.0, 1.5
    origin = [-40.0, -40.0, -30.0]
    z_offsets = np.arange(nz, dtype=np.float64) * dz

    # Buat distribusi dosis SRS terpusat di (0, 0, 0)
    zz, yy, xx = np.meshgrid(
        origin[2] + z_offsets,
        origin[1] + np.arange(ny) * dy,
        origin[0] + np.arange(nx) * dx,
        indexing="ij",
    )
    radial_dist_mm = np.sqrt(xx**2 + yy**2 + zz**2)
    # Dosis puncak 24 Gy di pusat, 20 Gy di tepi GTV (r = 10 mm), meluruh eksponensial
    dose_gy = 24.0 * np.exp(-0.182 * np.maximum(0.0, radial_dist_mm - 9.0))
    dose_gy = np.clip(dose_gy, 0.0, 26.0)

    scaling = 0.001
    pixel_uint16 = np.rint(dose_gy / scaling).astype(np.uint16)

    study_uid = generate_uid()
    for_uid = generate_uid()

    # 1. Simpan DICOM RT-Dose
    meta_dose = FileMetaDataset()
    meta_dose.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.481.2"
    meta_dose.MediaStorageSOPInstanceUID = generate_uid()
    meta_dose.TransferSyntaxUID = ExplicitVRLittleEndian

    ds_dose = FileDataset(str(out_path / "rtdose.dcm"), {}, file_meta=meta_dose, preamble=b"\0" * 128)
    ds_dose.is_little_endian = True
    ds_dose.is_implicit_VR = False
    ds_dose.Modality = "RTDOSE"
    ds_dose.StudyInstanceUID = study_uid
    ds_dose.SeriesInstanceUID = generate_uid()
    ds_dose.SOPClassUID = meta_dose.MediaStorageSOPClassUID
    ds_dose.SOPInstanceUID = meta_dose.MediaStorageSOPInstanceUID
    ds_dose.FrameOfReferenceUID = for_uid
    ds_dose.PatientName = "PHANTOM^SRS"
    ds_dose.PatientID = "SRS-001"
    ds_dose.Rows = ny
    ds_dose.Columns = nx
    ds_dose.NumberOfFrames = str(nz)
    ds_dose.PixelSpacing = [dy, dx]
    ds_dose.ImagePositionPatient = origin
    ds_dose.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    ds_dose.GridFrameOffsetVector = [float(z) for z in z_offsets]
    ds_dose.DoseUnits = "GY"
    ds_dose.DoseType = "PHYSICAL"
    ds_dose.DoseSummationType = "PLAN"
    ds_dose.DoseGridScaling = scaling
    ds_dose.SamplesPerPixel = 1
    ds_dose.PhotometricInterpretation = "MONOCHROME2"
    ds_dose.BitsAllocated = 16
    ds_dose.BitsStored = 16
    ds_dose.HighBit = 15
    ds_dose.PixelRepresentation = 0
    ds_dose.PixelData = pixel_uint16.tobytes()

    rtdose_file = out_path / "rtdose.dcm"
    ds_dose.save_as(str(rtdose_file))

    # 2. Simpan DICOM RT-Struct (ROI 1: GTV radius 10 mm; ROI 2: Brain_Normal cincin 10-32 mm)
    meta_struct = FileMetaDataset()
    meta_struct.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.481.3"
    meta_struct.MediaStorageSOPInstanceUID = generate_uid()
    meta_struct.TransferSyntaxUID = ExplicitVRLittleEndian

    ds_struct = FileDataset(
        str(out_path / "rtstruct.dcm"), {}, file_meta=meta_struct, preamble=b"\0" * 128
    )
    ds_struct.is_little_endian = True
    ds_struct.is_implicit_VR = False
    ds_struct.Modality = "RTSTRUCT"
    ds_struct.StudyInstanceUID = study_uid
    ds_struct.SeriesInstanceUID = generate_uid()
    ds_struct.SOPClassUID = meta_struct.MediaStorageSOPClassUID
    ds_struct.SOPInstanceUID = meta_struct.MediaStorageSOPInstanceUID
    ds_struct.PatientName = "PHANTOM^SRS"
    ds_struct.PatientID = "SRS-001"
    ds_struct.StructureSetLabel = "SRS_PLAN_1FX"

    def _make_circle_contour_seq(radius_sphere_mm: float, max_z_mm: float) -> Sequence:
        seq = Sequence()
        angles = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        for z_val in origin[2] + z_offsets:
            if abs(z_val) < min(radius_sphere_mm, max_z_mm):
                r_slice = np.sqrt(radius_sphere_mm**2 - z_val**2)
                if r_slice < 1.5:
                    continue
                coords = []
                for ang in angles:
                    coords.extend([round(r_slice * np.cos(ang), 3), round(r_slice * np.sin(ang), 3), round(z_val, 3)])
                c_item = Dataset()
                c_item.ContourGeometricType = "CLOSED_PLANAR"
                c_item.NumberOfContourPoints = len(angles)
                c_item.ContourData = coords
                seq.append(c_item)
        return seq

    # Definisi StructureSetROISequence
    roi_defs = [(1, "GTV"), (2, "Brain_Normal")]
    ss_roi_seq = Sequence()
    for rnum, rname in roi_defs:
        item = Dataset()
        item.ROINumber = rnum
        item.ReferencedFrameOfReferenceUID = for_uid
        item.ROIName = rname
        item.ROIGenerationAlgorithm = "MANUAL"
        ss_roi_seq.append(item)
    ds_struct.StructureSetROISequence = ss_roi_seq

    # Definisi ROIContourSequence (Brain_Normal memuat poligon luar 32 mm + lubang dalam 10 mm)
    rc_gtv = Dataset()
    rc_gtv.ReferencedROINumber = 1
    rc_gtv.ROIDisplayColor = [255, 0, 0]
    rc_gtv.ContourSequence = _make_circle_contour_seq(radius_sphere_mm=10.0, max_z_mm=10.0)

    rc_brain = Dataset()
    rc_brain.ReferencedROINumber = 2
    rc_brain.ROIDisplayColor = [0, 180, 255]
    outer_seq = _make_circle_contour_seq(radius_sphere_mm=32.0, max_z_mm=26.0)
    inner_hole_seq = _make_circle_contour_seq(radius_sphere_mm=10.0, max_z_mm=10.0)
    combined_brain_seq = Sequence(list(outer_seq) + list(inner_hole_seq))
    rc_brain.ContourSequence = combined_brain_seq

    ds_struct.ROIContourSequence = Sequence([rc_gtv, rc_brain])

    rtstruct_file = out_path / "rtstruct.dcm"
    ds_struct.save_as(str(rtstruct_file))
    return rtdose_file, rtstruct_file


if __name__ == "__main__":
    dose_dcm, struct_dcm = create_synthetic_rt_dicom_pair()
    dose_volume = load_rt_dose(dose_dcm)
    print("Daftar ROI:", list_rt_struct_rois(struct_dcm))

    for roi in ["GTV", "Brain_Normal"]:
        name, mask = rasterize_rt_struct_to_dose_grid(struct_dcm, dose_volume, roi)
        dvh = compute_rt_dvh(dose_volume, mask, name)
        print(asdict(dvh))
