from typing import Dict, Tuple
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss


def compute_calibration_metrics(
    y_true_bin: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> Dict:
    """Menghitung kurva reliabilitas, Brier Score, ECE, serta Calibration Slope & Intercept."""
    y_true_bin = np.asarray(y_true_bin, dtype=int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)

    # 1. Reliability curve (proporsi aktual vs rata-rata prediksi per bin)
    prob_true, prob_pred = calibration_curve(
        y_true_bin, y_prob, n_bins=n_bins, strategy="uniform"
    )

    # 2. Expected Calibration Error (ECE) berbobot jumlah sampel tiap bin
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n_total = len(y_true_bin)
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (y_prob >= bin_edges[i]) & (y_prob <= bin_edges[i + 1])
        else:
            mask = (y_prob >= bin_edges[i]) & (y_prob < bin_edges[i + 1])
        if np.any(mask):
            bin_acc = np.mean(y_true_bin[mask])
            bin_conf = np.mean(y_prob[mask])
            ece += (np.sum(mask) / n_total) * abs(bin_acc - bin_conf)

    # 3. Logistic Recalibration (Cox's Calibration Slope & Intercept)
    # Ideal: Slope = 1.0, Intercept = 0.0
    logits = np.log(y_prob / (1.0 - y_prob)).reshape(-1, 1)
    lr = LogisticRegression(penalty=None, solver="lbfgs")
    lr.fit(logits, y_true_bin)
    cal_slope = float(lr.coef_[0][0])
    cal_intercept = float(lr.intercept_[0])

    return {
        "prob_true": prob_true,
        "prob_pred": prob_pred,
        "brier_score": round(float(brier_score_loss(y_true_bin, y_prob)), 4),
        "ece": round(float(ece), 4),
        "calibration_slope": round(cal_slope, 3),
        "calibration_intercept": round(cal_intercept, 3),
    }


def compute_decision_curve(
    y_true_bin: np.ndarray,
    y_prob: np.ndarray,
    thresholds: np.ndarray = np.linspace(0.05, 0.80, 76),
) -> pd.DataFrame:
    """Menghitung Net Benefit (Vickers & Elkin) dan pengurangan intervensi tidak perlu."""
    y_true_bin = np.asarray(y_true_bin, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    n_total = len(y_true_bin)
    prevalence = float(np.mean(y_true_bin))

    rows = []
    for pt in thresholds:
        odds = pt / (1.0 - pt)
        pred_pos = y_prob >= pt

        tp = np.sum(pred_pos & (y_true_bin == 1))
        fp = np.sum(pred_pos & (y_true_bin == 0))

        nb_model = (tp / n_total) - (fp / n_total) * odds
        nb_all = prevalence - (1.0 - prevalence) * odds
        nb_none = 0.0

        # Jumlah tindakan invasif/terapi yang dihindari per 100 pasien dibanding Treat All
        interventions_avoided = ((nb_model - nb_all) / odds) * 100.0

        rows.append(
            {
                "threshold": round(float(pt), 3),
                "nb_model": float(nb_model),
                "nb_all": float(nb_all),
                "nb_none": nb_none,
                "interventions_avoided_per_100": float(interventions_avoided),
            }
        )

    return pd.DataFrame(rows)


def build_calibration_and_dca_figures(
    y_test: pd.Series, test_probs: np.ndarray
) -> Tuple[go.Figure, go.Figure, Dict]:
    """Membuat panel visualisasi interaktif Calibration Curve & DCA untuk Kelas 1 (RN) dan Kelas 2 (TR)."""
    y_rn = (np.asarray(y_test) == 1).astype(int)
    y_tr = (np.asarray(y_test) == 2).astype(int)

    cal_rn = compute_calibration_metrics(y_rn, test_probs[:, 1])
    cal_tr = compute_calibration_metrics(y_tr, test_probs[:, 2])

    dca_rn = compute_decision_curve(y_rn, test_probs[:, 1])
    dca_tr = compute_decision_curve(y_tr, test_probs[:, 2])

    # --- FIGURE 1: RELIABILITY DIAGRAM (CALIBRATION CURVE) ---
    fig_cal = go.Figure()
    fig_cal.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Kalibrasi Sempurna (Ideal)",
            line=dict(color="gray", dash="dash"),
        )
    )
    fig_cal.add_trace(
        go.Scatter(
            x=cal_rn["prob_pred"],
            y=cal_rn["prob_true"],
            mode="lines+markers",
            name=f"Radionekrosis (Brier={cal_rn['brier_score']}, ECE={cal_rn['ece']})",
            line=dict(color="#E67E22", width=2.5),
            marker=dict(size=8),
        )
    )
    fig_cal.add_trace(
        go.Scatter(
            x=cal_tr["prob_pred"],
            y=cal_tr["prob_true"],
            mode="lines+markers",
            name=f"Rekurensi Tumor (Brier={cal_tr['brier_score']}, ECE={cal_tr['ece']})",
            line=dict(color="#C0392B", width=2.5),
            marker=dict(size=8),
        )
    )
    fig_cal.update_layout(
        title="Calibration Curve (Reliability Diagram) — Validasi Probabilitas Pasca-SRS",
        xaxis_title="Probabilitas Prediksi Rata-Rata Model",
        yaxis_title="Fraksi Kejadian Aktual (Observed)",
        xaxis=dict(range=[0, 1]),
        yaxis=dict(range=[0, 1]),
        legend=dict(yanchor="top", y=0.98, xanchor="left", x=0.02),
        height=440,
    )

    # --- FIGURE 2: DECISION CURVE ANALYSIS (SIDE-BY-SIDE SUBPLOTS) ---
    fig_dca = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "DCA: Tata Laksana Radionekrosis (Steroid / Bevacizumab)",
            "DCA: Intervensi Rekurensi Tumor (Reseksi / LITT / Re-SRS)",
        ),
    )

    # Panel Kiri: Radionekrosis
    fig_dca.add_trace(
        go.Scatter(
            x=dca_rn["threshold"],
            y=dca_rn["nb_model"],
            mode="lines",
            name="XGBoost Model (RN)",
            line=dict(color="#E67E22", width=3),
        ),
        row=1,
        col=1,
    )
    fig_dca.add_trace(
        go.Scatter(
            x=dca_rn["threshold"],
            y=dca_rn["nb_all"],
            mode="lines",
            name="Treat All (RN)",
            line=dict(color="#7F8C8D", dash="dot"),
        ),
        row=1,
        col=1,
    )
    fig_dca.add_trace(
        go.Scatter(
            x=dca_rn["threshold"],
            y=dca_rn["nb_none"],
            mode="lines",
            name="Treat None",
            line=dict(color="black", dash="dash"),
        ),
        row=1,
        col=1,
    )

    # Panel Kanan: Rekurensi Tumor
    fig_dca.add_trace(
        go.Scatter(
            x=dca_tr["threshold"],
            y=dca_tr["nb_model"],
            mode="lines",
            name="XGBoost Model (TR)",
            line=dict(color="#C0392B", width=3),
        ),
        row=1,
        col=2,
    )
    fig_dca.add_trace(
        go.Scatter(
            x=dca_tr["threshold"],
            y=dca_tr["nb_all"],
            mode="lines",
            name="Treat All (TR)",
            line=dict(color="#95A5A6", dash="dot"),
        ),
        row=1,
        col=2,
    )
    fig_dca.add_trace(
        go.Scatter(
            x=dca_tr["threshold"],
            y=dca_tr["nb_none"],
            mode="lines",
            name="Treat None (TR)",
            line=dict(color="black", dash="dash"),
            showlegend=False,
        ),
        row=1,
        col=2,
    )

    y_max_dca = max(dca_rn["nb_model"].max(), dca_tr["nb_model"].max()) + 0.05
    fig_dca.update_xaxes(title_text="Ambang Probabilitas Klinis (Threshold pt)", row=1, col=1)
    fig_dca.update_xaxes(title_text="Ambang Probabilitas Klinis (Threshold pt)", row=1, col=2)
    fig_dca.update_yaxes(title_text="Net Benefit", range=[-0.05, y_max_dca], row=1, col=1)
    fig_dca.update_yaxes(title_text="Net Benefit", range=[-0.05, y_max_dca], row=1, col=2)
    fig_dca.update_layout(
        title="Decision Curve Analysis (DCA): Evaluasi Utilitas Klinis vs. Intervensi Standar",
        height=450,
    )

    summary = {
        "cal_rn": cal_rn,
        "cal_tr": cal_tr,
        "dca_rn": dca_rn,
        "dca_tr": dca_tr,
    }
    return fig_cal, fig_dca, summary
