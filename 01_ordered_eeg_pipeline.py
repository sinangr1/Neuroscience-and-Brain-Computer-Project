"""
Strictly ordered EEG pipeline for IDUN/Guardian single-channel EEG.

IMPORTANT:
The processing order follows the requested scientific sequence exactly:

1. Rohdaten einlesen
2. Spalten validieren: timestamp/timestamps, ch1
3. Datentypen bereinigen
4. fehlende Werte / Duplikate entfernen
5. Zeitstempel sortieren
6. Samplingrate prüfen
7. Rohsignal visualisieren
8. Signal zentrieren / DC-Offset entfernen
9. Bandpass: 0.5-45 Hz
10. Notch: 50 Hz
11. gefiltertes Signal visualisieren
12. optionales Resampling mit Anti-Aliasing
13. optionales 1s-Epoching fuer QC
14. Feature-Fensterbildung: 5 Sekunden, 80 % Overlap, 1 Sekunde Schrittweite
15. Artefakt-Metriken pro Fenster berechnen
16. Artefaktfenster markieren
17. PSD mit Welch nur für gültige Fenster berechnen
18. Bandpower berechnen
19. relative Bandpower berechnen
20. Ratios berechnen
21. optionale Baseline-Normalisierung
22. Cognitive Load Proxy Score berechnen
23. Score glätten
24. Feature-/Score-Tabelle erzeugen
25. Export

Methodological notes:
- Welch PSD is used instead of raw FFT.
- Relative bandpower is emphasized.
- Artifact windows are marked, not deleted.
- PSD and feature extraction are performed only for valid artifact=False windows.
- Cognitive Load Proxy Score is interpreted only as baseline deviation.
- No supervised overload classifier is implemented.
- Raw CSV files are loaded from data/raw/ by default.
- Plots are created with Matplotlib PNG output only.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import json
import os
import time
from urllib.error import URLError
from urllib.request import Request, urlopen
import warnings
from idun_guardian_sdk import GuardianClient

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".matplotlib_cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.signal import butter, filtfilt, iirnotch, sosfiltfilt, welch
from scipy.stats import kurtosis, pearsonr, skew, spearmanr

from src.pipeline_config import CONFIG, frequency_bands, load_features
from src.preprocessing.epoching import create_epochs
from src.preprocessing.resampling import maybe_resample_signal
from src.scoring.state_machine import apply_cognitive_load_state_machine


EPS = 1e-12
PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FEATURES_DIR = PROJECT_ROOT / "data" / "features"
ARTIFACTS_DIR = PROJECT_ROOT / "data" / "artifacts"
PLOTS_DIR = PROJECT_ROOT / "outputs" / "plots"
SUMMARY_DIR = PROJECT_ROOT / "outputs"

SAMPLING_CONFIG = CONFIG["sampling"]
TRIMMING_CONFIG = CONFIG.get("trimming", {})
PREPROCESSING_CONFIG = CONFIG["preprocessing"]
WINDOWING_CONFIG = CONFIG["windowing"]
EPOCHING_CONFIG = CONFIG.get("epoching", {})
ARTIFACT_CONFIG = CONFIG["artifact_detection"]
PSD_CONFIG = CONFIG["psd"]
BASELINE_CONFIG = CONFIG["baseline"]
PROXY_CONFIG = CONFIG["cognitive_load_proxy"]
COGNITIVE_LOAD_CONFIG = CONFIG.get("cognitive_load", {})
EXTERNAL_SCORE_CONFIG = CONFIG["external_score"]
PLOT_CONFIG = CONFIG["plots"]

EXPECTED_FS = float(SAMPLING_CONFIG["expected_fs_hz"])
TRIM_START_SECONDS = float(TRIMMING_CONFIG.get("start_seconds", TRIMMING_CONFIG.get("edge_seconds", 0.0)))
TRIM_END_SECONDS = float(TRIMMING_CONFIG.get("end_seconds", TRIMMING_CONFIG.get("edge_seconds", 0.0)))
FREQUENCY_BANDS = frequency_bands()
BETA_GAMMA_DETAIL_BANDS = {
    "low_beta": (12.0, 15.0),
    "midrange_beta": (16.0, 20.0),
    "high_beta": (21.0, 30.0),
    "gamma_30_100": (30.0, 100.0),
}
LOAD_FEATURES = load_features()
USE_EXTERNAL_SCORE = bool(EXTERNAL_SCORE_CONFIG.get("enabled", EXTERNAL_SCORE_CONFIG.get("use_external_score", True)))
EXTERNAL_SCORE_COLUMN = str(EXTERNAL_SCORE_CONFIG["column"])
EXTERNAL_SCORE_TYPE = str(EXTERNAL_SCORE_CONFIG["type"])
HIGH_WORKLOAD_THRESHOLD = float(EXTERNAL_SCORE_CONFIG["high_workload_threshold"])
EXTERNAL_SCORE_USE_AS_FEATURE = bool(EXTERNAL_SCORE_CONFIG.get("use_as_feature", False))
EXTERNAL_SCORE_EXPORT_WITH_FEATURES = bool(EXTERNAL_SCORE_CONFIG.get("export_with_features", False))
EXTERNAL_SCORE_EXPORT_VALIDATION_FILE = bool(EXTERNAL_SCORE_CONFIG.get("export_validation_file", True))
BANDPASS_LOW_HZ = float(PREPROCESSING_CONFIG["bandpass_low_hz"])
BANDPASS_HIGH_HZ = float(PREPROCESSING_CONFIG["bandpass_high_hz"])
BANDPASS_ORDER = int(PREPROCESSING_CONFIG["bandpass_order"])
NOTCH_FREQ_HZ = float(PREPROCESSING_CONFIG["notch_freq_hz"])
NOTCH_QUALITY_FACTOR = float(PREPROCESSING_CONFIG["notch_quality_factor"])
WINDOW_SECONDS = float(WINDOWING_CONFIG.get("analysis_window_seconds", WINDOWING_CONFIG.get("window_seconds", 10.0)))
WINDOW_OVERLAP = float(WINDOWING_CONFIG["overlap"])
BASELINE_MINUTES = float(BASELINE_CONFIG["baseline_minutes"])
WINDOW_STEP_SECONDS = WINDOW_SECONDS * (1.0 - WINDOW_OVERLAP)
CONFIGURED_WINDOW_STEP_SECONDS = WINDOWING_CONFIG.get("window_step_seconds")
if CONFIGURED_WINDOW_STEP_SECONDS is not None and not np.isclose(WINDOW_STEP_SECONDS, float(CONFIGURED_WINDOW_STEP_SECONDS)):
    raise ValueError(
        "window_step_seconds ist inkonsistent mit analysis_window_seconds * (1 - overlap): "
        f"{CONFIGURED_WINDOW_STEP_SECONDS} != {WINDOW_STEP_SECONDS}"
    )
SHORT_TREND_SECONDS = float(COGNITIVE_LOAD_CONFIG.get("short_trend_seconds", PROXY_CONFIG.get("short_trend_seconds", 15.0)))
LONG_TREND_SECONDS = float(COGNITIVE_LOAD_CONFIG.get("long_trend_seconds", PROXY_CONFIG.get("long_trend_seconds", 120.0)))
SHORT_ROLLING_WINDOWS = max(1, int(round(SHORT_TREND_SECONDS / WINDOW_STEP_SECONDS)))
ROLLING_WINDOWS = max(1, int(round(LONG_TREND_SECONDS / WINDOW_STEP_SECONDS)))
DEVIATION_MEDIUM_WINDOWS = max(1, int(round(30.0 / WINDOW_STEP_SECONDS)))
ELEVATED_TREND_THRESHOLD = float(PROXY_CONFIG.get("elevated_trend_threshold", 0.25))
STRONG_TREND_THRESHOLD = float(PROXY_CONFIG.get("strong_trend_threshold", 0.5))
TOTAL_POWER_BAND = (float(PSD_CONFIG["total_power_low_hz"]), float(PSD_CONFIG["total_power_high_hz"]))
PSD_NPERSEG_MAX = int(PSD_CONFIG["nperseg_max"])
PSD_FULL_SIGNAL_NPERSEG_MAX = int(PSD_CONFIG["full_signal_nperseg_max"])
DETAIL_SECONDS = float(PLOT_CONFIG["detail_seconds"])
PLOT_DPI = int(PLOT_CONFIG["dpi"])
PLOT_FIGSIZE_WIDE = (14, 6)
PLOT_FIGSIZE_COMPACT = (10, 5)
COLOR_FEATURE = "#4C78A8"
COLOR_TREND = "#F58518"
COLOR_STRONG = "#E45756"
COLOR_THRESHOLD = "#54A24B"
COLOR_NEUTRAL = "#9D9D9D"


def _resolve_raw_csv_path(csv_path: str | Path | None) -> Path:
    """Resolve input CSV path, using data/raw/ as the default source directory."""
    if csv_path is None:
        csv_files = sorted(RAW_DIR.glob("*.csv"))
        if not csv_files:
            raise FileNotFoundError(
                f"Keine CSV-Datei in {RAW_DIR} gefunden. Lege Rohdaten dort ab "
                "oder übergib einen konkreten CSV-Pfad."
            )
        return csv_files[0]

    path = Path(csv_path)
    if path.exists():
        return path

    raw_path = RAW_DIR / path
    if raw_path.exists():
        return raw_path

    raise FileNotFoundError(
        f"CSV-Datei nicht gefunden: {csv_path}. Standard-Suchordner ist {RAW_DIR}."
    )


def _clear_numbered_plots(plots_dir: Path) -> None:
    """Remove stale numbered plot outputs before writing a fresh ordered plot set."""
    if not plots_dir.exists():
        return
    for path in plots_dir.glob("[0-9][0-9]_*.png"):
        path.unlink()


def run_ordered_eeg_pipeline(
    csv_path: str | Path | None = None,
    raw_df: pd.DataFrame | None = None,
    output_dir: str | Path | None = None,
    prefix: str | None = None,
    baseline_minutes: float = BASELINE_MINUTES,
    rolling_windows: int = ROLLING_WINDOWS,
    show_plots: bool = False,
    use_external_score: bool = USE_EXTERNAL_SCORE,
    external_score_column: str = EXTERNAL_SCORE_COLUMN,
    external_score_type: str = EXTERNAL_SCORE_TYPE,
    high_workload_threshold: float = HIGH_WORKLOAD_THRESHOLD,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Run the EEG pipeline in the exact requested order."""
    if raw_df is None:
        csv_path = _resolve_raw_csv_path(csv_path)
        input_label = str(csv_path)
        default_prefix = csv_path.stem
    else:
        input_label = str(csv_path) if csv_path is not None else "in_memory_live_api"
        default_prefix = "live_api"
    output_base = Path(output_dir) if output_dir is not None else PROJECT_ROOT
    prefix = prefix or default_prefix
    processed_dir = output_base / "data" / "processed"
    features_dir = output_base / "data" / "features"
    artifacts_dir = output_base / "data" / "artifacts"
    plots_dir = output_base / "outputs" / "plots"
    summary_dir = output_base / "outputs"
    reports_dir = output_base / "outputs" / "reports"
    _clear_numbered_plots(plots_dir)
    plot_index = 0

    def next_plot_path(filename: str) -> Path:
        nonlocal plot_index
        plot_index += 1
        return plots_dir / f"{plot_index:02d}_{filename}"

    summary: dict = {
        "method_notes": [],
        "pipeline_config": CONFIG,
        "external_score_config": {
            "USE_EXTERNAL_SCORE": bool(use_external_score),
            "EXTERNAL_SCORE_COLUMN": external_score_column,
            "EXTERNAL_SCORE_TYPE": external_score_type,
            "HIGH_WORKLOAD_THRESHOLD": float(high_workload_threshold),
            "USE_AS_FEATURE": bool(EXTERNAL_SCORE_USE_AS_FEATURE),
            "EXPORT_WITH_FEATURES": bool(EXTERNAL_SCORE_EXPORT_WITH_FEATURES),
            "EXPORT_VALIDATION_FILE": bool(EXTERNAL_SCORE_EXPORT_VALIDATION_FILE),
        },
    }

    # 1. Rohdaten einlesen
    print("\n1. Rohdaten einlesen")
    raw_df = pd.read_csv(csv_path) if raw_df is None else raw_df.copy()
    summary["step_1_csv_path"] = input_label
    summary["step_1_raw_rows"] = int(len(raw_df))
    print(f"Rohdaten geladen: {input_label}")
    print(f"Anzahl Zeilen / Spalten: {raw_df.shape[0]} / {raw_df.shape[1]}")

    # 2. Spalten validieren: timestamp/timestamps, ch1
    print("\n2. Spalten validieren")
    timestamp_col = _validate_columns(raw_df)
    summary["step_2_timestamp_column"] = timestamp_col
    print(f"Erkannte Zeitspalte: {timestamp_col}")
    print("Spalte ch1 gefunden.")

    # 3. Datentypen bereinigen
    print("\n3. Datentypen bereinigen")
    df = raw_df.copy()
    df[timestamp_col] = pd.to_numeric(df[timestamp_col], errors="coerce")
    df["ch1"] = pd.to_numeric(df["ch1"], errors="coerce")
    external_score_available = bool(use_external_score and external_score_column in df.columns)
    if external_score_available:
        df[external_score_column] = pd.to_numeric(df[external_score_column], errors="coerce")
        print(f"Externer Workload-Score erkannt: {external_score_column}")
    elif use_external_score:
        print("Hinweis: Kein externer Workload-Score vorhanden.")
    missing_before_cleaning = int(df[[timestamp_col, "ch1"]].isna().sum().sum())
    print(f"Fehlende/ungültige Werte vor Bereinigung: {missing_before_cleaning}")

    # 4. fehlende Werte / Duplikate entfernen
    print("\n4. Fehlende Werte / Duplikate entfernen")
    rows_before_cleaning = len(df)
    df = df.dropna(subset=[timestamp_col, "ch1"])
    rows_after_missing = len(df)
    df = df.drop_duplicates(subset=[timestamp_col])
    missing_after_cleaning = int(df[[timestamp_col, "ch1"]].isna().sum().sum())
    summary["step_4_removed_missing"] = int(rows_before_cleaning - rows_after_missing)
    summary["step_4_removed_duplicate_timestamps"] = int(rows_after_missing - len(df))
    print(f"Fehlende Werte nach Bereinigung: {missing_after_cleaning}")
    print(f"Anzahl Duplikate entfernt: {summary['step_4_removed_duplicate_timestamps']}")
    print(f"Verbleibende Zeilen: {len(df)}")

    if len(df) < 2:
        raise ValueError("Nach Bereinigung sind weniger als zwei valide Samples vorhanden.")

    # 5. Zeitstempel sortieren
    print("\n5. Zeitstempel sortieren")
    df = df.sort_values(timestamp_col).reset_index(drop=True)
    print("Zeitstempel sortiert.")

    # 6. Samplingrate prüfen
    print("\n6. Samplingrate prüfen")
    df, sampling_report = _check_sampling_rate(df, timestamp_col)
    fs = sampling_report["estimated_fs_median_hz"]
    summary["step_6_sampling"] = sampling_report
    for message in sampling_report["warnings"]:
        warnings.warn(message)
    rows_before_trim = len(df)
    df, trimming_report = _trim_recording_edges(
        df,
        start_seconds=TRIM_START_SECONDS,
        end_seconds=TRIM_END_SECONDS,
    )
    summary["step_6b_edge_trimming"] = trimming_report
    print(
        "Edge trimming: "
        f"{trimming_report['start_seconds']:.2f} s am Anfang und "
        f"{trimming_report['end_seconds']:.2f} s am Ende entfernt "
        f"({trimming_report['rows_removed']} Samples)."
    )
    duration_seconds = float(df["time_seconds"].iloc[-1])
    ch1_stats = {
        "mean": float(df["ch1"].mean()),
        "std": float(df["ch1"].std()),
        "min": float(df["ch1"].min()),
        "max": float(df["ch1"].max()),
    }
    print(f"Geschätzte Samplingrate: {fs:.2f} Hz")
    print(f"Gesamtdauer der Aufnahme: {duration_seconds:.2f} s")
    print(f"Zeilen vor/nach Edge-Trimming: {rows_before_trim} / {len(df)}")
    print(
        "Mittelwert / Standardabweichung / Min / Max von ch1: "
        f"{ch1_stats['mean']:.6f} / {ch1_stats['std']:.6f} / "
        f"{ch1_stats['min']:.6f} / {ch1_stats['max']:.6f}"
    )

    # 7. Rohsignal visualisieren
    print("\n7. Rohsignal visualisieren")
    _plot_signal(df, "ch1", "Rohsignal", "Zeit", "Amplitude", next_plot_path("raw_signal.png"))
    _plot_signal_zoom(df, "ch1", "Rohsignal Zoom", next_plot_path("raw_signal_zoom.png"), seconds=DETAIL_SECONDS)
    _plot_distribution(df["ch1"], "Signalverteilung ch1", "Amplitude", next_plot_path("signal_distribution.png"))

    # 8. Signal zentrieren / DC-Offset entfernen
    print("\n8. Signal zentrieren / DC-Offset entfernen")
    df["ch1_raw"] = df["ch1"]
    dc_offset = float(df["ch1_raw"].mean())
    df["ch1_centered"] = df["ch1_raw"] - dc_offset
    summary["step_8_dc_offset_removed"] = dc_offset
    print(f"DC-Offset entfernt: {dc_offset:.6f}")

    # 9. Bandpass: 1-40 Hz
    print(f"\n9. Bandpass {BANDPASS_LOW_HZ:g}-{BANDPASS_HIGH_HZ:g} Hz")
    sos = butter(N=BANDPASS_ORDER, Wn=[BANDPASS_LOW_HZ, BANDPASS_HIGH_HZ], btype="bandpass", fs=fs, output="sos")
    df["ch1_bandpassed"] = sosfiltfilt(sos, df["ch1_centered"].to_numpy(dtype=float))
    print("Bandpassfilter erfolgreich angewendet.")

    # 10. Notch: 50 Hz
    print(f"\n10. Notch {NOTCH_FREQ_HZ:g} Hz")
    if NOTCH_FREQ_HZ >= fs / 2.0:
        warnings.warn(f"{NOTCH_FREQ_HZ:g}-Hz-Notch liegt oberhalb Nyquist und wird übersprungen.")
        df["ch1_filtered"] = df["ch1_bandpassed"]
        print(f"Notch-Filter übersprungen, da {NOTCH_FREQ_HZ:g} Hz oberhalb Nyquist liegt.")
    else:
        b, a = iirnotch(w0=NOTCH_FREQ_HZ, Q=NOTCH_QUALITY_FACTOR, fs=fs)
        df["ch1_filtered"] = filtfilt(b, a, df["ch1_bandpassed"].to_numpy(dtype=float))
        print("Notch-Filter erfolgreich angewendet.")
    print("Filter erfolgreich angewendet.")

    # 11. gefiltertes Signal visualisieren
    print("\n11. Gefiltertes Signal visualisieren")
    _plot_signal(df, "ch1_filtered", "Gefiltertes Signal", "Zeit", "Amplitude", next_plot_path("filtered_signal.png"))
    _plot_raw_vs_filtered(df, next_plot_path("raw_vs_filtered.png"))
    _plot_psd_before_after_filtering(df, fs, next_plot_path("psd_before_after_filtering.png"))
    _plot_fft_power_spectrum(df, fs, next_plot_path("fft_frequency_power_1_45hz.png"), max_hz=45.0)
    _plot_fft_power_spectrum(df, fs, next_plot_path("fft_frequency_power_1_20hz.png"), max_hz=20.0)

    # 12. optionales Resampling mit Anti-Aliasing
    print("\n12. Optionales Resampling mit Anti-Aliasing")
    df, fs, resampling_report = maybe_resample_signal(df, fs, signal_col="ch1_filtered")
    summary["step_12_resampling"] = resampling_report
    if resampling_report.get("applied"):
        print(f"Resampling angewendet: {resampling_report['source_fs_hz']:.2f} Hz -> {fs:.2f} Hz")
    else:
        print("Resampling deaktiviert oder übersprungen.")

    # 13. optionales 1s-Epoching fuer QC
    print("\n13. Optionales 1s-Epoching fuer QC")
    epoch_df = pd.DataFrame()
    if bool(EPOCHING_CONFIG.get("enabled", False)):
        epochs = create_epochs(
            df,
            fs,
            signal_col="ch1_filtered",
            epoch_seconds=float(EPOCHING_CONFIG.get("epoch_seconds", 1.0)),
            overlap=float(EPOCHING_CONFIG.get("overlap", 0.0)),
        )
        epoch_df = _epochs_to_qc_dataframe(epochs)
        summary["step_13_epoching"] = {
            "enabled": True,
            "epoch_seconds": float(EPOCHING_CONFIG.get("epoch_seconds", 1.0)),
            "overlap": float(EPOCHING_CONFIG.get("overlap", 0.0)),
            "n_epochs": int(len(epoch_df)),
        }
        print(f"QC-Epochen erzeugt: {len(epoch_df)}")
    else:
        summary["step_13_epoching"] = {"enabled": False}
        print("Epoching deaktiviert.")

    # 14. Feature-Fensterbildung: 5 Sekunden, 80 % Overlap
    print("\n14. Feature-Fensterbildung")
    windows = _create_windows(df, fs, window_seconds=WINDOW_SECONDS, overlap=WINDOW_OVERLAP)
    summary["step_14_windowing"] = {
        "analysis_window_seconds": float(WINDOW_SECONDS),
        "overlap": float(WINDOW_OVERLAP),
        "step_seconds": float(WINDOW_STEP_SECONDS),
        "windows_per_minute": float(60.0 / WINDOW_STEP_SECONDS),
        "n_windows": int(len(windows)),
    }
    summary["step_14_n_windows"] = int(len(windows))
    print(f"Anzahl erzeugter Fenster: {len(windows)}")

    # 15. Artefakt-Metriken pro Fenster berechnen
    print("\n15. Artefakt-Metriken pro Fenster berechnen")
    artifact_df = pd.DataFrame([_compute_artifact_metrics(win) for win in windows])
    print(f"Artefakt-Metriken berechnet für {len(artifact_df)} Fenster.")

    # 16. Artefaktfenster markieren
    print("\n16. Artefaktfenster markieren")
    artifact_thresholds = _artifact_thresholds(artifact_df)
    artifact_df["artifact"] = (
        (artifact_df["p2p"] > artifact_thresholds["p2p_threshold"])
        | (artifact_df["std"] > artifact_thresholds["std_threshold"])
        | (artifact_df["variance"] > artifact_thresholds["variance_threshold"])
        | (artifact_df["max_abs"] > artifact_thresholds["max_abs_threshold"])
        | (artifact_df["energy"] > artifact_thresholds["energy_threshold"])
        | (artifact_df["max_abs_gradient"] > artifact_thresholds["gradient_threshold"])
    )
    summary["step_14_artifacts"] = {
        **artifact_thresholds,
        "artifact_windows": int(artifact_df["artifact"].sum()),
        "clean_windows": int((~artifact_df["artifact"]).sum()),
    }
    n_artifacts = int(artifact_df["artifact"].sum())
    n_valid = int((~artifact_df["artifact"]).sum())
    artifact_fraction = 100.0 * n_artifacts / max(len(artifact_df), 1)
    print(f"Anzahl Artefaktfenster: {n_artifacts}")
    print(f"Anteil Artefaktfenster in %: {artifact_fraction:.2f}")
    print(f"Anzahl gültiger Fenster: {n_valid}")
    _plot_artifact_windows(artifact_df, artifact_thresholds, next_plot_path("artifact_windows.png"))
    _plot_artifact_rate_per_minute(artifact_df, next_plot_path("artifact_rate_per_minute.png"))

    # 17. PSD mit Welch nur für gültige Fenster berechnen
    print("\n17. PSD mit Welch nur für gültige Fenster berechnen")
    psd_rows = []
    artifact_lookup = artifact_df.set_index("window_id")["artifact"].to_dict()
    for win in windows:
        if artifact_lookup[win["window_id"]]:
            continue
        freqs, psd = welch(
            win["signal_segment"],
            fs=fs,
            nperseg=min(PSD_NPERSEG_MAX, len(win["signal_segment"])),
            detrend="constant",
            scaling="density",
        )
        psd_rows.append({**_window_metadata(win), "freqs": freqs, "psd": psd})
    psd_df = pd.DataFrame(psd_rows)
    print(f"Anzahl berechneter PSDs: {len(psd_df)}")

    # 18. Bandpower berechnen
    print("\n18. Bandpower berechnen")
    feature_rows = []
    for _, row in psd_df.iterrows():
        absolute = {
            f"absolute_{name}": _bandpower(row["freqs"], row["psd"], band)
            for name, band in FREQUENCY_BANDS.items()
        }
        beta_gamma_detail = {
            f"absolute_{name}": _bandpower(row["freqs"], row["psd"], band)
            for name, band in BETA_GAMMA_DETAIL_BANDS.items()
        }
        total_power = _bandpower(row["freqs"], row["psd"], TOTAL_POWER_BAND)

        # 19. relative Bandpower berechnen
        relative = {
            f"relative_{name}": absolute[f"absolute_{name}"] / (total_power + EPS)
            for name in FREQUENCY_BANDS
        }

        # 20. Ratios berechnen
        ratios = {
            "theta_alpha_ratio": absolute["absolute_theta"] / (absolute["absolute_alpha"] + EPS),
            "alpha_theta_ratio": absolute["absolute_alpha"] / (absolute["absolute_theta"] + EPS),
            "beta_alpha_ratio": absolute["absolute_beta"] / (absolute["absolute_alpha"] + EPS),
        }

        win = windows[int(row["window_id"])]
        signal = win["signal_segment"]
        feature_rows.append(
            {
                "window_id": int(row["window_id"]),
                "start_sample": int(row["start_sample"]),
                "end_sample": int(row["end_sample"]),
                "start_time": row["start_time"],
                "end_time": row["end_time"],
                "center_time": win["center_time"],
                "center_time_minutes": float(win["center_time_minutes"]),
                "artifact": False,
                **absolute,
                **beta_gamma_detail,
                "total_power_1_40hz": total_power,
                **relative,
                **ratios,
                "signal_mean": float(np.mean(signal)),
                "signal_std": float(np.std(signal)),
                "signal_variance": float(np.var(signal)),
                "peak_to_peak": float(np.ptp(signal)),
                "max_abs": float(np.max(np.abs(signal))),
                "spectral_entropy": _spectral_entropy(row["psd"]),
            }
        )

    clean_features_df = pd.DataFrame(feature_rows)
    print(f"Absolute Bandpower berechnet für {len(clean_features_df)} gültige Fenster.")
    print("\n19. Relative Bandpower berechnen")
    print("Relative Bandpower berechnet.")
    print("\n20. Ratios berechnen")
    print("Theta/Alpha, Alpha/Theta und Beta/Alpha Ratios berechnet.")

    # 21. optionale Baseline-Normalisierung
    print("\n21. Optionale Baseline-Normalisierung")
    clean_features_df, baseline_report = _baseline_normalize(clean_features_df, baseline_minutes)
    summary["step_19_baseline"] = baseline_report
    print(
        "Baseline-Zeitraum: "
        f"{baseline_report['baseline_start']} bis {baseline_report['baseline_end']} "
        f"({baseline_report['baseline_windows']} Fenster)"
    )

    # 22. Cognitive Load Proxy Score berechnen
    print("\n22. Cognitive Load Proxy Score berechnen")
    clean_features_df["Cognitive_Load_Proxy_Score"] = _compute_proxy_score(clean_features_df)
    clean_features_df["Cognitive_Load_Proxy_Score_Raw"] = clean_features_df["Cognitive_Load_Proxy_Score"]
    print("Cognitive Load Score berechnet.")

    # 23. Score glätten
    print("\n23. Score glätten")
    if SHORT_ROLLING_WINDOWS < 1:
        raise ValueError("short_rolling_windows muss >= 1 sein.")
    if rolling_windows < 1:
        raise ValueError("rolling_windows muss >= 1 sein.")
    clean_features_df["Cognitive_Load_Proxy_Score_Raw_Trend"] = (
        clean_features_df["Cognitive_Load_Proxy_Score"]
        .rolling(window=SHORT_ROLLING_WINDOWS, min_periods=1, center=True)
        .mean()
    )
    clean_features_df["Cognitive_Load_Proxy_Score_Smoothed"] = (
        clean_features_df["Cognitive_Load_Proxy_Score"]
        .rolling(window=rolling_windows, min_periods=1, center=True)
        .mean()
    )
    for col in [
        "relative_theta",
        "relative_alpha",
        "relative_beta",
        "relative_gamma",
        "theta_alpha_ratio",
        "beta_alpha_ratio",
        "alpha_theta_ratio",
    ]:
        if col in clean_features_df.columns:
            clean_features_df[f"{col}_raw"] = clean_features_df[col]
            clean_features_df[f"{col}_trend"] = (
                clean_features_df[col].rolling(window=rolling_windows, min_periods=1, center=True).mean()
            )
    clean_features_df, score_thresholds = _assign_load_states(clean_features_df)
    summary["step_20_score_thresholds"] = score_thresholds
    summary["step_23_score_smoothing"] = {
        "short_rolling_windows": int(SHORT_ROLLING_WINDOWS),
        "long_rolling_windows": int(rolling_windows),
        "short_trend_seconds": float(SHORT_TREND_SECONDS),
        "long_trend_seconds": float(LONG_TREND_SECONDS),
        "step_seconds": float(WINDOW_STEP_SECONDS),
        "centered_windows": True,
        "short_score_column": "Cognitive_Load_Proxy_Score_Raw_Trend",
        "long_trend_column": "Cognitive_Load_Proxy_Score_Smoothed",
        "state_source_column": "Cognitive_Load_Proxy_Score_Smoothed",
    }
    print(
        "Cognitive Load Score geglättet: "
        f"Ebene 1 über {SHORT_ROLLING_WINDOWS} Fenster, "
        f"Ebene 2 über {rolling_windows} Fenster."
    )

    # 24. Feature-/Score-Tabelle erzeugen
    print("\n24. Feature-/Score-Tabelle erzeugen")
    artifact_feature_rows = artifact_df[artifact_df["artifact"]][
        [
            "window_id",
            "start_sample",
            "end_sample",
            "start_time",
            "end_time",
            "center_time",
            "center_time_minutes",
            "artifact",
        ]
    ].copy()
    artifact_feature_rows["cognitive_load_state"] = "artifact"
    features_df = pd.concat([clean_features_df, artifact_feature_rows], ignore_index=True)
    features_df = features_df.sort_values("window_id").reset_index(drop=True)

    features_df, deviation_report = _add_eeg_deviation_index(features_df)

    if external_score_available:
        print("\n24b. Externen Workload-Score pro Fenster zuordnen und validieren")
        features_df, external_report = _attach_and_validate_external_score(
            signal_df=df,
            features_df=features_df,
            windows=windows,
            score_thresholds=score_thresholds,
            external_score_column=external_score_column,
            external_score_type=external_score_type,
            high_workload_threshold=high_workload_threshold,
            scatter_plot_path=next_plot_path("external_score_vs_eeg_proxy.png"),
            confusion_plot_path=next_plot_path("external_score_confusion_matrix.png"),
        )
        summary["external_score_validation"] = external_report
        print(f"Externe Score-Fenster mit validem Wert: {external_report['valid_external_score_windows']}")
        print(f"Pearson r: {external_report['continuous_metrics']['pearson_r']}")
        print(f"Spearman rho: {external_report['continuous_metrics']['spearman_rho']}")
    else:
        summary["external_score_validation"] = {
            "available": False,
            "message": "Kein externer Workload-Score vorhanden. Pipeline wurde ohne externe Validierung ausgefuehrt.",
        }

    features_eeg_only_df = _make_eeg_only_features(
        features_df,
        external_score_column=external_score_column,
        export_with_features=EXTERNAL_SCORE_EXPORT_WITH_FEATURES,
        use_as_feature=EXTERNAL_SCORE_USE_AS_FEATURE,
    )
    scores_eeg_only_df = _make_eeg_only_scores(features_df)
    validation_df = _make_external_validation_table(
        features_df,
        external_report=summary["external_score_validation"],
        external_score_column=external_score_column,
    )
    print(f"Anzahl erzeugter Feature-Zeilen: {len(features_df)}")
    _plot_bandpower_over_time(clean_features_df, next_plot_path("bandpower_over_time.png"))
    _plot_single_band_trend(clean_features_df, "relative_theta", "Relative Theta", next_plot_path("relative_theta_trend.png"))
    _plot_single_band_trend(clean_features_df, "relative_alpha", "Relative Alpha", next_plot_path("relative_alpha_trend.png"))
    _plot_single_band_trend(clean_features_df, "relative_beta", "Relative Beta", next_plot_path("relative_beta_trend.png"))
    _plot_single_band_trend(clean_features_df, "theta_alpha_ratio", "Theta/Alpha Ratio", next_plot_path("theta_alpha_ratio_trend.png"))
    _plot_ratio_trends_over_time(clean_features_df, next_plot_path("ratio_trends_over_time.png"))
    _plot_beta_gamma_detail_over_time(clean_features_df, next_plot_path("beta_gamma_detail_over_time.png"))
    _plot_cognitive_load_score(clean_features_df, next_plot_path("cognitive_load_score.png"))
    _plot_cognitive_load_state_timeline(features_df, next_plot_path("cognitive_load_state_timeline.png"))
    _plot_smoothed_cognitive_load_score(clean_features_df, next_plot_path("smoothed_cognitive_load_score.png"))
    _plot_score_feature_contributions(clean_features_df, next_plot_path("score_feature_contributions.png"))
    _plot_top_score_events(clean_features_df, next_plot_path("top_score_events.png"))

    print("\nErweiterte wissenschaftliche Analyse")
    extended_analysis = _compute_extended_analysis(
        signal_df=df,
        artifact_df=artifact_df,
        features_df=features_df,
        clean_features_df=clean_features_df,
        deviation_report=deviation_report,
    )
    _create_extended_analysis_plots(features_df, next_plot_path)
    report_paths = _export_extended_reports(extended_analysis, reports_dir)
    for path in report_paths.values():
        print("Gespeichert:", path)

    # 25. Export
    print("\n25. Export")
    processed_dir.mkdir(parents=True, exist_ok=True)
    features_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    signal_path = processed_dir / f"{prefix}_cleaned_filtered_signal.csv"
    artifact_path = artifacts_dir / f"{prefix}_artifact_windows.csv"
    epoch_path = artifacts_dir / f"{prefix}_qc_epochs.csv"
    features_path = features_dir / f"{prefix}_features_eeg_only.csv"
    score_path = features_dir / f"{prefix}_scores_eeg_only.csv"
    validation_path = features_dir / f"{prefix}_validation_external_score.csv"
    summary_path = summary_dir / f"{prefix}_summary.json"

    df.to_csv(signal_path, index=False)
    print("Gespeichert:", signal_path)
    artifact_df.to_csv(artifact_path, index=False)
    print("Gespeichert:", artifact_path)
    epoch_exported = not epoch_df.empty
    if epoch_exported:
        epoch_df.to_csv(epoch_path, index=False)
        print("Gespeichert:", epoch_path)
    features_eeg_only_df.to_csv(features_path, index=False)
    print("Gespeichert:", features_path)
    scores_eeg_only_df.to_csv(score_path, index=False)
    print("Gespeichert:", score_path)
    validation_exported = bool(
        EXTERNAL_SCORE_EXPORT_VALIDATION_FILE
        and validation_df is not None
        and not validation_df.empty
    )
    if validation_exported:
        validation_df.to_csv(validation_path, index=False)
        print("Gespeichert:", validation_path)

    summary["exports"] = {
        "cleaned_filtered_signal": str(signal_path),
        "artifact_windows": str(artifact_path),
        "qc_epochs": str(epoch_path) if epoch_exported else None,
        "features_eeg_only": str(features_path),
        "scores_eeg_only": str(score_path),
        "validation_external_score": str(validation_path) if validation_exported else None,
        "extended_analysis_report_txt": str(report_paths["txt"]),
        "extended_analysis_report_json": str(report_paths["json"]),
    }
    summary["extended_analysis"] = extended_analysis
    summary["method_notes"] = [
        "Welch PSD statt roher FFT.",
        "Relative Bandpower wird bevorzugt interpretiert.",
        "Artefakte werden markiert, nicht sofort gelöscht.",
        "PSD und Feature-Extraktion erfolgen ausschliesslich auf artifact=False Fenstern.",
        "Cognitive Load Proxy Score ist eine Baseline-Abweichung, kein klassischer Klassifikator.",
        "NASA-TLX/externe Workload-Scores werden nie als EEG-Merkmal verwendet, sondern nur als externe Validierung.",
        "Ohne externen Referenzscore wird kein Cognitive Overload behauptet.",
        "Plot axes were robustly scaled for readability. Underlying data remain unchanged.",
        "Visualisierungen werden ausschliesslich mit Matplotlib erzeugt.",
    ]
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)
    print("Gespeichert:", summary_path)
    print("\nPipeline abgeschlossen.")

    return df, artifact_df, features_df, summary


def run_live_eeg_pipeline(
    csv_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    prefix: str | None = None,
    baseline_minutes: float = BASELINE_MINUTES,
    rolling_windows: int = ROLLING_WINDOWS,
    show_plots: bool = False,
    use_external_score: bool = USE_EXTERNAL_SCORE,
    external_score_column: str = EXTERNAL_SCORE_COLUMN,
    external_score_type: str = EXTERNAL_SCORE_TYPE,
    high_workload_threshold: float = HIGH_WORKLOAD_THRESHOLD,
    poll_interval_seconds: float = 10.0,
    min_new_rows: int = 250,
    max_runs: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict] | None:
    """
    Watch a growing CSV file and repeatedly run the ordered EEG pipeline.

    This mode is intended for live CSV writers: IDUN/Guardian data can be
    appended to the input file while this function periodically reprocesses the
    currently available recording. The normal batch pipeline remains unchanged.
    """
    csv_path = _resolve_raw_csv_path(csv_path)
    output_base = Path(output_dir) if output_dir is not None else PROJECT_ROOT
    live_output_dir = output_base / "live"
    prefix = prefix or f"{csv_path.stem}_live"
    poll_interval_seconds = max(float(poll_interval_seconds), 1.0)
    min_new_rows = max(int(min_new_rows), 1)

    print("\nLive-Modus gestartet")
    print(f"CSV wird beobachtet: {csv_path}")
    print(f"Aktualisierung alle {poll_interval_seconds:.1f} s bei mindestens {min_new_rows} neuen Zeilen.")
    print("Beenden mit Ctrl+C.")

    last_processed_rows = 0
    runs_completed = 0
    last_result: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict] | None = None

    while max_runs is None or runs_completed < max_runs:
        try:
            current_rows = _count_csv_data_rows(csv_path)
        except OSError as exc:
            print(f"Live-Wartezustand: CSV kann noch nicht gelesen werden ({exc}).")
            time.sleep(poll_interval_seconds)
            continue

        new_rows = current_rows - last_processed_rows
        if current_rows < 2:
            print("Live-Wartezustand: noch zu wenige Datenzeilen vorhanden.")
            time.sleep(poll_interval_seconds)
            continue
        if last_processed_rows > 0 and new_rows < min_new_rows:
            print(f"Live-Wartezustand: {new_rows} neue Zeilen, benötigt {min_new_rows}.")
            time.sleep(poll_interval_seconds)
            continue

        try:
            print(f"\nLive-Update {runs_completed + 1}: {current_rows} Datenzeilen werden verarbeitet.")
            last_result = run_ordered_eeg_pipeline(
                csv_path=csv_path,
                output_dir=live_output_dir,
                prefix=prefix,
                baseline_minutes=baseline_minutes,
                rolling_windows=rolling_windows,
                show_plots=show_plots,
                use_external_score=use_external_score,
                external_score_column=external_score_column,
                external_score_type=external_score_type,
                high_workload_threshold=high_workload_threshold,
            )
            last_processed_rows = current_rows
            runs_completed += 1
        except (pd.errors.EmptyDataError, ValueError, OSError) as exc:
            print(f"Live-Wartezustand: Pipeline noch nicht ausführbar ({exc}).")

        time.sleep(poll_interval_seconds)

    print(f"\nLive-Modus beendet nach {runs_completed} Verarbeitungsläufen.")
    return last_result


def _count_csv_data_rows(csv_path: Path) -> int:
    """Return CSV data rows without loading the whole file into memory."""
    with Path(csv_path).open("r", encoding="utf-8", errors="ignore") as f:
        return max(sum(1 for _ in f) - 1, 0)


def run_live_api_eeg_pipeline(
    api_url: str,
    output_dir: str | Path | None = None,
    prefix: str | None = None,
    baseline_minutes: float = BASELINE_MINUTES,
    rolling_windows: int = ROLLING_WINDOWS,
    show_plots: bool = False,
    use_external_score: bool = USE_EXTERNAL_SCORE,
    external_score_column: str = EXTERNAL_SCORE_COLUMN,
    external_score_type: str = EXTERNAL_SCORE_TYPE,
    high_workload_threshold: float = HIGH_WORKLOAD_THRESHOLD,
    poll_interval_seconds: float = 10.0,
    min_new_rows: int = 250,
    max_runs: int | None = None,
    api_key_env: str = "IDUN_API_KEY",
    api_auth_header: str = "Authorization",
    api_auth_scheme: str = "Bearer",
    api_data_path: str = "data",
    api_timestamp_field: str = "timestamp",
    api_signal_field: str = "ch1",
    output_json: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict] | None:
    """
    Poll an HTTP JSON API for live EEG samples and process them repeatedly.

    Expected API payload can either be a list of samples or a JSON object whose
    sample list is reachable through ``api_data_path``. Each sample must contain
    a timestamp field and a signal field. API keys are read from an environment
    variable and are never stored in the Python source file.
    """
    output_base = Path(output_dir) if output_dir is not None else PROJECT_ROOT
    live_output_dir = output_base / "live"
    live_output_dir.mkdir(parents=True, exist_ok=True)
    prefix = prefix or "api_live"
    live_csv_path = live_output_dir / f"{prefix}_api_buffer.csv"
    output_json_path = Path(output_json) if output_json is not None else output_base / "outputs" / f"{prefix}_live_measurements.json"
    poll_interval_seconds = max(float(poll_interval_seconds), 1.0)
    min_new_rows = max(int(min_new_rows), 1)

    print("\nAPI-Live-Modus gestartet")
    print(f"API endpoint: {api_url}")
    print(f"API key env: {api_key_env}")
    print(f"Live buffer CSV: {live_csv_path}")
    print(f"Messungen JSON: {output_json_path}")
    print("Beenden mit Ctrl+C.")

    all_samples = pd.DataFrame()
    last_processed_rows = 0
    runs_completed = 0
    last_result: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict] | None = None

    while max_runs is None or runs_completed < max_runs:
        measurement = {
            "measurement_time": pd.Timestamp.utcnow().isoformat(),
            "source": "api_live",
            "api_url": api_url,
            "pipeline_ran": False,
            "rows_available": int(len(all_samples)),
            "new_rows_since_last_pipeline": 0,
        }

        try:
            records = _fetch_live_api_records(
                api_url=api_url,
                api_key_env=api_key_env,
                api_auth_header=api_auth_header,
                api_auth_scheme=api_auth_scheme,
                api_data_path=api_data_path,
            )
            sample_df = _api_records_to_eeg_dataframe(
                records,
                timestamp_field=api_timestamp_field,
                signal_field=api_signal_field,
            )
            all_samples = _merge_live_api_samples(all_samples, sample_df)
            all_samples.to_csv(live_csv_path, index=False)

            current_rows = len(all_samples)
            new_rows = current_rows - last_processed_rows
            measurement["rows_available"] = int(current_rows)
            measurement["new_rows_since_last_pipeline"] = int(new_rows)

            if current_rows < 2:
                measurement["status"] = "waiting_for_samples"
                print("API-Live-Wartezustand: noch zu wenige Samples vorhanden.")
            elif last_processed_rows > 0 and new_rows < min_new_rows:
                measurement["status"] = "waiting_for_new_rows"
                print(f"API-Live-Wartezustand: {new_rows} neue Zeilen, benötigt {min_new_rows}.")
            else:
                print(f"\nAPI-Live-Update {runs_completed + 1}: {current_rows} Samples werden verarbeitet.")
                last_result = run_ordered_eeg_pipeline(
                    csv_path=live_csv_path,
                    output_dir=live_output_dir,
                    prefix=prefix,
                    baseline_minutes=baseline_minutes,
                    rolling_windows=rolling_windows,
                    show_plots=show_plots,
                    use_external_score=use_external_score,
                    external_score_column=external_score_column,
                    external_score_type=external_score_type,
                    high_workload_threshold=high_workload_threshold,
                )
                _, artifact_df, features_df, summary = last_result
                last_processed_rows = current_rows
                runs_completed += 1
                measurement.update(
                    _live_measurement_from_pipeline_result(
                        artifact_df=artifact_df,
                        features_df=features_df,
                        summary=summary,
                    )
                )
                measurement["pipeline_ran"] = True
                measurement["status"] = "processed"
        except (URLError, TimeoutError, ValueError, pd.errors.EmptyDataError, OSError) as exc:
            measurement["status"] = "error"
            measurement["error"] = str(exc)
            print(f"API-Live-Wartezustand: {exc}")

        _append_measurement_json(output_json_path, measurement)
        time.sleep(poll_interval_seconds)

    print(f"\nAPI-Live-Modus beendet nach {runs_completed} Verarbeitungsläufen.")
    return last_result


def _fetch_live_api_records(
    api_url: str,
    api_key_env: str,
    api_auth_header: str,
    api_auth_scheme: str,
    api_data_path: str,
) -> list[dict]:
    """Fetch JSON samples from an API endpoint."""
    headers = {"Accept": "application/json"}
    api_key = os.getenv(api_key_env)
    if api_key:
        auth_value = f"{api_auth_scheme} {api_key}".strip() if api_auth_scheme else api_key
        headers[api_auth_header] = auth_value

    request = Request(api_url, headers=headers, method="GET")
    with urlopen(request, timeout=20) as response:
        payload = json.loads(response.read().decode("utf-8"))

    records = _extract_json_path(payload, api_data_path)
    if isinstance(records, dict):
        records = [records]
    if not isinstance(records, list):
        raise ValueError(f"API data path '{api_data_path}' liefert keine Liste.")
    return [record for record in records if isinstance(record, dict)]


def _extract_json_path(payload, path: str):
    """Extract a dotted path from a JSON payload."""
    if not path or path == "$":
        return payload
    if isinstance(payload, list) and path == "data":
        return payload
    value = payload
    for part in path.split("."):
        if isinstance(value, dict) and part in value:
            value = value[part]
        else:
            raise ValueError(f"JSON-Pfad nicht gefunden: {path}")
    return value


def _api_records_to_eeg_dataframe(
    records: list[dict],
    timestamp_field: str,
    signal_field: str,
) -> pd.DataFrame:
    """Normalize API records to the CSV schema expected by the EEG pipeline."""
    if not records:
        raise ValueError("API hat keine EEG-Samples geliefert.")

    raw = pd.DataFrame(records)
    if timestamp_field not in raw.columns:
        raise ValueError(f"Timestamp-Feld fehlt im API-Payload: {timestamp_field}")
    if signal_field not in raw.columns:
        raise ValueError(f"Signal-Feld fehlt im API-Payload: {signal_field}")

    df = pd.DataFrame(
        {
            "timestamp": pd.to_numeric(raw[timestamp_field], errors="coerce"),
            "ch1": pd.to_numeric(raw[signal_field], errors="coerce"),
        }
    )
    if EXTERNAL_SCORE_COLUMN in raw.columns:
        df[EXTERNAL_SCORE_COLUMN] = pd.to_numeric(raw[EXTERNAL_SCORE_COLUMN], errors="coerce")
    return df.dropna(subset=["timestamp", "ch1"])


def _merge_live_api_samples(existing: pd.DataFrame, incoming: pd.DataFrame) -> pd.DataFrame:
    """Merge live samples and remove duplicate timestamps."""
    merged = pd.concat([existing, incoming], ignore_index=True)
    merged = merged.drop_duplicates(subset=["timestamp"])
    return merged.sort_values("timestamp").reset_index(drop=True)


def _live_measurement_from_pipeline_result(
    artifact_df: pd.DataFrame,
    features_df: pd.DataFrame,
    summary: dict,
) -> dict:
    """Build a compact JSON-serializable measurement snapshot."""
    clean = features_df[features_df["artifact"] == False].copy()
    latest = clean.sort_values("window_id").tail(1)
    latest_row = latest.iloc[0].to_dict() if not latest.empty else {}
    return {
        "artifact_windows": int(artifact_df["artifact"].sum()) if not artifact_df.empty else 0,
        "total_windows": int(len(artifact_df)),
        "latest_window_id": int(latest_row["window_id"]) if "window_id" in latest_row else None,
        "latest_center_time": str(latest_row.get("center_time")) if latest_row else None,
        "latest_cognitive_load_score": _json_safe_scalar(latest_row.get("Cognitive_Load_Proxy_Score")),
        "latest_cognitive_load_score_smoothed": _json_safe_scalar(latest_row.get("Cognitive_Load_Proxy_Score_Smoothed")),
        "latest_cognitive_load_state": latest_row.get("cognitive_load_state"),
        "exports": summary.get("exports", {}),
    }


def _append_measurement_json(path: Path, measurement: dict) -> None:
    """Append one measurement to a JSON array file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(existing, list):
                existing = [existing]
        except json.JSONDecodeError:
            existing = []
    else:
        existing = []
    existing.append(measurement)
    path.write_text(json.dumps(existing, indent=2, default=_json_default), encoding="utf-8")


def _json_safe_scalar(value):
    """Return a plain JSON scalar or None."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def _validation_columns(external_score_column: str) -> set[str]:
    return {
        external_score_column,
        "high_workload",
        "predicted_high_workload_proxy",
    }


def _make_eeg_only_features(
    features_df: pd.DataFrame,
    external_score_column: str,
    export_with_features: bool,
    use_as_feature: bool,
) -> pd.DataFrame:
    """Return feature exports that cannot silently include external scores."""
    eeg_df = features_df.copy()
    if not export_with_features or not use_as_feature:
        eeg_df = eeg_df.drop(columns=list(_validation_columns(external_score_column)), errors="ignore")
    return eeg_df


def _make_eeg_only_scores(features_df: pd.DataFrame) -> pd.DataFrame:
    score_cols = [
        "window_id",
        "start_time",
        "end_time",
        "artifact",
        "Cognitive_Load_Proxy_Score",
        "Cognitive_Load_Proxy_Score_Raw_Trend",
        "Cognitive_Load_Proxy_Score_Smoothed",
        "score_z",
        "cognitive_load_state_raw",
        "cognitive_load_state_hysteresis",
        "cognitive_load_state",
    ]
    score_df = features_df[[col for col in score_cols if col in features_df.columns]].copy()
    return score_df.rename(
        columns={
            "Cognitive_Load_Proxy_Score": "cognitive_load_score",
            "Cognitive_Load_Proxy_Score_Raw_Trend": "cognitive_load_score_raw_trend",
            "Cognitive_Load_Proxy_Score_Smoothed": "cognitive_load_score_smoothed",
            "score_z": "cognitive_load_score_z",
        }
    )


def _make_external_validation_table(
    features_df: pd.DataFrame,
    external_report: dict,
    external_score_column: str,
) -> pd.DataFrame | None:
    if not external_report.get("available", False) or external_score_column not in features_df.columns:
        return None

    validation_cols = [
        "window_id",
        "start_time",
        "end_time",
        "Cognitive_Load_Proxy_Score",
        "Cognitive_Load_Proxy_Score_Raw_Trend",
        "Cognitive_Load_Proxy_Score_Smoothed",
        "cognitive_load_state",
        external_score_column,
        "high_workload",
        "predicted_high_workload_proxy",
    ]
    validation_df = features_df[[col for col in validation_cols if col in features_df.columns]].copy()
    validation_df = validation_df.rename(
        columns={
            "Cognitive_Load_Proxy_Score": "cognitive_load_score",
            "Cognitive_Load_Proxy_Score_Raw_Trend": "cognitive_load_score_raw_trend",
            "Cognitive_Load_Proxy_Score_Smoothed": "cognitive_load_score_smoothed",
        }
    )

    metrics = external_report.get("continuous_metrics", {})
    for key in ["pearson_r", "pearson_p", "spearman_rho", "spearman_p"]:
        if key in metrics:
            validation_df[f"validation_{key}"] = metrics[key]
    return validation_df


def _epochs_to_qc_dataframe(epochs: list[dict]) -> pd.DataFrame:
    rows = []
    for epoch in epochs:
        signal = np.asarray(epoch["signal_segment"], dtype=float)
        rows.append(
            {
                "epoch_id": int(epoch["epoch_id"]),
                "start_sample": int(epoch["start_sample"]),
                "end_sample": int(epoch["end_sample"]),
                "start_time": epoch["start_time"],
                "end_time": epoch["end_time"],
                "p2p": float(np.ptp(signal)),
                "std": float(np.std(signal)),
                "variance": float(np.var(signal)),
                "max_abs": float(np.max(np.abs(signal))),
                "energy": float(np.mean(signal**2)),
            }
        )
    return pd.DataFrame(rows)


def _validate_columns(df: pd.DataFrame) -> str:
    timestamp_col = "timestamps" if "timestamps" in df.columns else "timestamp" if "timestamp" in df.columns else None
    if timestamp_col is None:
        raise ValueError("Erwartete Zeitspalte fehlt: 'timestamp' oder 'timestamps'.")
    if "ch1" not in df.columns:
        raise ValueError("Erwartete EEG-Spalte fehlt: 'ch1'.")
    return timestamp_col


def _check_sampling_rate(df: pd.DataFrame, timestamp_col: str) -> tuple[pd.DataFrame, dict]:
    df = df.copy()
    median_ts = float(np.nanmedian(df[timestamp_col]))
    unit = "ms" if median_ts > 1e11 else "s"
    df["timestamp_seconds"] = df[timestamp_col] / 1000.0 if unit == "ms" else df[timestamp_col]
    df["datetime"] = pd.to_datetime(df["timestamp_seconds"], unit="s", errors="coerce")
    df = df.dropna(subset=["datetime"]).reset_index(drop=True)
    df["time_seconds"] = df["timestamp_seconds"] - df["timestamp_seconds"].iloc[0]
    df["sample_interval"] = df["timestamp_seconds"].diff()

    intervals = df["sample_interval"].dropna().to_numpy(dtype=float)
    intervals = intervals[intervals > 0]
    median_dt = float(np.median(intervals))
    mean_dt = float(np.mean(intervals))
    fs = float(1.0 / median_dt)

    warnings_list = []
    tolerance = float(SAMPLING_CONFIG["fs_tolerance_fraction"])
    if not (EXPECTED_FS * (1.0 - tolerance) <= fs <= EXPECTED_FS * (1.0 + tolerance)):
        warnings_list.append(f"Samplingrate {fs:.2f} Hz weicht von ca. 250 Hz ab.")

    large_gap_min = float(SAMPLING_CONFIG["large_gap_min_seconds"])
    large_gap_factor = float(SAMPLING_CONFIG["large_gap_expected_dt_factor"])
    large_gaps = intervals[intervals > max(large_gap_min, large_gap_factor / EXPECTED_FS)]
    if len(large_gaps):
        warnings_list.append(f"{len(large_gaps)} grössere Zeitlücken erkannt.")

    return df, {
        "timestamp_unit": unit,
        "mean_dt": mean_dt,
        "median_dt": median_dt,
        "estimated_fs_median_hz": fs,
        "estimated_fs_mean_hz": float(1.0 / mean_dt),
        "warnings": warnings_list,
    }


def _trim_recording_edges(
    df: pd.DataFrame,
    start_seconds: float,
    end_seconds: float,
) -> tuple[pd.DataFrame, dict]:
    """Remove setup/teardown samples from recording edges and reset relative time."""
    if start_seconds <= 0 and end_seconds <= 0:
        return df, {
            "applied": False,
            "start_seconds": float(start_seconds),
            "end_seconds": float(end_seconds),
            "rows_before": int(len(df)),
            "rows_after": int(len(df)),
            "rows_removed": 0,
        }

    start_seconds = max(float(start_seconds), 0.0)
    end_seconds = max(float(end_seconds), 0.0)
    start_time = float(df["time_seconds"].iloc[0]) + start_seconds
    end_time = float(df["time_seconds"].iloc[-1]) - end_seconds
    if end_time <= start_time:
        raise ValueError(
            "Aufnahme ist zu kurz fuer Edge-Trimming von "
            f"{start_seconds:.2f} s am Anfang und {end_seconds:.2f} s am Ende."
        )

    rows_before = len(df)
    trimmed = df[(df["time_seconds"] >= start_time) & (df["time_seconds"] <= end_time)].copy()
    if len(trimmed) < 2:
        raise ValueError("Nach Edge-Trimming sind weniger als zwei valide Samples vorhanden.")

    original_start = trimmed["timestamp_seconds"].iloc[0]
    trimmed = trimmed.reset_index(drop=True)
    trimmed["time_seconds"] = trimmed["timestamp_seconds"] - original_start
    trimmed["sample_interval"] = trimmed["timestamp_seconds"].diff()

    return trimmed, {
        "applied": True,
        "start_seconds": float(start_seconds),
        "end_seconds": float(end_seconds),
        "rows_before": int(rows_before),
        "rows_after": int(len(trimmed)),
        "rows_removed": int(rows_before - len(trimmed)),
        "trimmed_start_datetime": trimmed["datetime"].iloc[0],
        "trimmed_end_datetime": trimmed["datetime"].iloc[-1],
    }


def _minutes_since_start(times: pd.Series, origin=None) -> pd.Series:
    """Return elapsed minutes from the first timestamp in a series."""
    datetime_values = pd.to_datetime(times)
    start = pd.to_datetime(origin) if origin is not None else datetime_values.iloc[0]
    return (datetime_values - start).dt.total_seconds() / 60.0


def _feature_minutes(df: pd.DataFrame) -> pd.Series:
    """Return feature center-time minutes when available."""
    if "center_time_minutes" in df.columns:
        return pd.to_numeric(df["center_time_minutes"], errors="coerce")
    return _minutes_since_start(df["start_time"])


def _robust_ylim(values: pd.Series | np.ndarray, low: float = 1.0, high: float = 99.0) -> tuple[float, float] | None:
    """Return percentile-based plot limits without modifying data."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size < 2:
        return None
    ymin, ymax = np.nanpercentile(arr, [low, high])
    if not np.isfinite(ymin) or not np.isfinite(ymax) or ymin == ymax:
        return None
    padding = 0.05 * (ymax - ymin)
    return float(ymin - padding), float(ymax + padding)


def _prepare_plot(title: str, xlabel: str, ylabel: str, figsize: tuple[float, float] = PLOT_FIGSIZE_WIDE) -> None:
    """Apply consistent plot styling."""
    plt.figure(figsize=figsize)
    ax = plt.gca()
    ax.set_title(title, fontsize=15, fontweight="bold", pad=12)
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.tick_params(axis="both", labelsize=10)
    ax.grid(True, alpha=0.3)


def _finish_plot(path: Path, legend_outside: bool = True) -> None:
    """Save and close a Matplotlib plot with consistent legend/layout handling."""
    handles, labels = plt.gca().get_legend_handles_labels()
    if handles:
        if legend_outside:
            plt.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0, fontsize=9)
            plt.tight_layout(rect=(0, 0, 0.82, 1))
        else:
            plt.legend(fontsize=9)
            plt.tight_layout()
    else:
        plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=PLOT_DPI)
    print("Gespeichert:", path)
    _show_plot()
    plt.close()


def _shade_state_regions(features_df: pd.DataFrame, y_min: float | None = None, y_max: float | None = None) -> None:
    """Shade elevated and strong state segments behind a time-series plot."""
    if "cognitive_load_state" not in features_df.columns:
        return
    minutes = _feature_minutes(features_df).reset_index(drop=True)
    states = features_df["cognitive_load_state"].reset_index(drop=True)
    for state, color, alpha in [("elevated", COLOR_TREND, 0.10), ("strong", COLOR_STRONG, 0.16)]:
        mask = states.eq(state)
        for start_idx, end_idx in _contiguous_true_ranges(mask.to_numpy(dtype=bool)):
            start = float(minutes.iloc[start_idx])
            end = float(minutes.iloc[end_idx])
            if np.isfinite(start) and np.isfinite(end):
                plt.axvspan(start, end, color=color, alpha=alpha, ymin=0, ymax=1)
    if y_min is not None and y_max is not None:
        plt.ylim(y_min, y_max)


def _contiguous_true_ranges(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return inclusive index ranges for contiguous True runs."""
    ranges: list[tuple[int, int]] = []
    start = None
    for idx, value in enumerate(mask):
        if value and start is None:
            start = idx
        elif not value and start is not None:
            ranges.append((start, idx - 1))
            start = None
    if start is not None:
        ranges.append((start, len(mask) - 1))
    return ranges


def _top_score_events(features_df: pd.DataFrame, top_n: int = 10) -> list[dict]:
    """Identify contiguous elevated/strong score events from the state timeline."""
    if "cognitive_load_state" not in features_df.columns:
        return []
    df = features_df.reset_index(drop=True).copy()
    minutes = _feature_minutes(df)
    active = df["cognitive_load_state"].isin(["elevated", "strong"]).to_numpy(dtype=bool)
    score_col = "Cognitive_Load_Proxy_Score_Smoothed" if "Cognitive_Load_Proxy_Score_Smoothed" in df else "Cognitive_Load_Proxy_Score"
    events = []
    for start_idx, end_idx in _contiguous_true_ranges(active):
        segment = df.iloc[start_idx : end_idx + 1]
        scores = pd.to_numeric(segment[score_col], errors="coerce").dropna()
        if scores.empty:
            continue
        events.append(
            {
                "start_minute": float(minutes.iloc[start_idx]),
                "end_minute": float(minutes.iloc[end_idx]),
                "duration_minutes": float(max(minutes.iloc[end_idx] - minutes.iloc[start_idx], 0.0)),
                "max_score": float(scores.max()),
                "mean_score": float(scores.mean()),
                "n_windows": int(len(segment)),
                "contains_strong": bool(segment["cognitive_load_state"].eq("strong").any()),
            }
        )
    return sorted(events, key=lambda item: (item["max_score"], item["duration_minutes"]), reverse=True)[:top_n]


def _plot_ranking_metrics(features_df: pd.DataFrame) -> list[dict]:
    """Rank plots with simple data-driven heuristics for the report."""
    clean_df = features_df[features_df["artifact"] == False].copy()
    strong_count = int(clean_df.get("cognitive_load_state", pd.Series(dtype=object)).eq("strong").sum())
    elevated_count = int(clean_df.get("cognitive_load_state", pd.Series(dtype=object)).isin(["elevated", "strong"]).sum())
    score_var = float(clean_df["Cognitive_Load_Proxy_Score_Smoothed"].var()) if "Cognitive_Load_Proxy_Score_Smoothed" in clean_df else 0.0
    deviation_var = float(clean_df["EEG_Deviation_Index"].var()) if "EEG_Deviation_Index" in clean_df else 0.0
    events = _top_score_events(clean_df)
    candidates = [
        ("cognitive_load_score.png", score_var + strong_count + elevated_count * 0.25, "Shows baseline-relative score, trends, strong peaks and state regions."),
        ("cognitive_load_state_timeline.png", strong_count + elevated_count, "Shows timing and duration of elevated/strong states."),
        ("top_score_events.png", len(events) * 2 + sum(event["duration_minutes"] for event in events), "Summarizes the strongest contiguous score events."),
        ("score_feature_contributions.png", score_var, "Explains which z-scored features drive the proxy score."),
        ("eeg_deviation_index.png", deviation_var + strong_count, "Shows baseline-relative deviation with trend and peak annotations."),
        ("artifact_rate_per_minute.png", float(features_df.get("artifact", pd.Series(dtype=bool)).mean()) * 100.0, "Shows whether artifact density may explain score changes."),
    ]
    ranked = sorted(candidates, key=lambda item: item[1], reverse=True)
    return [
        {"rank": idx + 1, "plot": plot, "score": float(score), "reason": reason}
        for idx, (plot, score, reason) in enumerate(ranked)
    ]


def _top_separated_points(values: pd.Series, minutes: pd.Series, n: int = 5, min_gap_minutes: float = 1.0) -> list[tuple[int, float, float]]:
    """Return top points separated in time to avoid duplicate labels on one plateau."""
    candidates = values.dropna().sort_values(ascending=False)
    selected: list[tuple[int, float, float]] = []
    for idx, value in candidates.items():
        minute = float(minutes.loc[idx])
        if all(abs(minute - existing_minute) >= min_gap_minutes for _, existing_minute, _ in selected):
            selected.append((idx, minute, float(value)))
        if len(selected) >= n:
            break
    return selected


def _plot_gap_aware_line(
    x: pd.Series | np.ndarray,
    y: pd.Series | np.ndarray,
    *,
    label: str,
    color: str,
    linewidth: float = 2.0,
    alpha: float = 1.0,
) -> None:
    """Plot a line while breaking segments across larger time gaps."""
    x_values = np.asarray(x, dtype=float)
    y_values = np.asarray(y, dtype=float)
    if len(x_values) < 2:
        plt.plot(x_values, y_values, color=color, linewidth=linewidth, alpha=alpha, label=label)
        return

    diffs = np.diff(x_values)
    typical_step = float(np.nanmedian(diffs[diffs > 0])) if np.any(diffs > 0) else 0.0
    gap_threshold = typical_step * 3.0 if typical_step > 0 else np.inf
    segment_start = 0
    label_pending = True

    for gap_idx in np.where(diffs > gap_threshold)[0]:
        segment_end = gap_idx + 1
        plt.plot(
            x_values[segment_start:segment_end],
            y_values[segment_start:segment_end],
            color=color,
            linewidth=linewidth,
            alpha=alpha,
            label=label if label_pending else "_nolegend_",
        )
        label_pending = False
        segment_start = segment_end

    plt.plot(
        x_values[segment_start:],
        y_values[segment_start:],
        color=color,
        linewidth=linewidth,
        alpha=alpha,
        label=label if label_pending else "_nolegend_",
    )


def _plot_signal(
    df: pd.DataFrame,
    col: str,
    title: str,
    x_label: str,
    y_label: str,
    path: Path,
) -> None:
    """Create and save a Matplotlib line plot for a signal column."""
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(14, 5))
    plt.plot(df["time_seconds"] / 60.0, df[col], linewidth=0.8)
    plt.title(title)
    plt.xlabel("Minuten seit Analysebeginn")
    plt.ylabel(y_label)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=PLOT_DPI)
    print("Gespeichert:", path)
    _show_plot()
    plt.close()


def _plot_signal_zoom(
    df: pd.DataFrame,
    col: str,
    title: str,
    path: Path,
    seconds: float = 20.0,
) -> None:
    """Create and save a zoomed signal plot for the first seconds."""
    path.parent.mkdir(parents=True, exist_ok=True)
    zoom_df = df[df["time_seconds"] <= seconds]
    plt.figure(figsize=(14, 5))
    plt.plot(zoom_df["time_seconds"] / 60.0, zoom_df[col], linewidth=0.9)
    plt.title(title)
    plt.xlabel("Minuten seit Analysebeginn")
    plt.ylabel("Amplitude")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=PLOT_DPI)
    print("Gespeichert:", path)
    _show_plot()
    plt.close()


def _plot_distribution(values: pd.Series, title: str, x_label: str, path: Path) -> None:
    """Create and save a histogram for signal distribution."""
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 5))
    plt.hist(values.dropna(), bins=100, color="#4C78A8", alpha=0.85)
    plt.title(title)
    plt.xlabel(x_label)
    plt.ylabel("Anzahl")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=PLOT_DPI)
    print("Gespeichert:", path)
    _show_plot()
    plt.close()


def _plot_raw_vs_filtered(df: pd.DataFrame, path: Path) -> None:
    """Create and save raw vs filtered signal comparison."""
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(14, 5))
    minutes = df["time_seconds"] / 60.0
    plt.plot(minutes, df["ch1_raw"], linewidth=0.6, alpha=0.45, label="Rohsignal")
    plt.plot(minutes, df["ch1_filtered"], linewidth=0.8, alpha=0.90, label="Gefiltert")
    plt.title("Rohsignal vs. gefiltertes Signal")
    plt.xlabel("Minuten seit Analysebeginn")
    plt.ylabel("Amplitude")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=PLOT_DPI)
    print("Gespeichert:", path)
    _show_plot()
    plt.close()


def _plot_psd_before_after_filtering(df: pd.DataFrame, fs: float, path: Path) -> None:
    """Create and save Welch PSD before and after filtering."""
    path.parent.mkdir(parents=True, exist_ok=True)
    freqs_before, psd_before = welch(
        df["ch1_centered"].to_numpy(dtype=float),
        fs=fs,
        nperseg=min(PSD_FULL_SIGNAL_NPERSEG_MAX, len(df)),
        detrend="constant",
        scaling="density",
    )
    freqs_after, psd_after = welch(
        df["ch1_filtered"].to_numpy(dtype=float),
        fs=fs,
        nperseg=min(PSD_FULL_SIGNAL_NPERSEG_MAX, len(df)),
        detrend="constant",
        scaling="density",
    )
    plt.figure(figsize=(12, 5))
    plt.semilogy(freqs_before, psd_before, linewidth=0.8, alpha=0.65, label="Vor Filterung")
    plt.semilogy(freqs_after, psd_after, linewidth=0.9, alpha=0.90, label="Nach Filterung")
    plt.xlim(0, min(80, fs / 2.0))
    plt.title("PSD vor/nach Filterung")
    plt.xlabel("Frequenz [Hz]")
    plt.ylabel("PSD")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=PLOT_DPI)
    print("Gespeichert:", path)
    _show_plot()
    plt.close()


def _plot_fft_power_spectrum(df: pd.DataFrame, fs: float, path: Path, max_hz: float = 45.0) -> None:
    """Create and save single-sided FFT power spectrum of the filtered signal."""
    path.parent.mkdir(parents=True, exist_ok=True)
    signal = df["ch1_filtered"].to_numpy(dtype=float)
    signal = signal - np.mean(signal)
    freqs = np.fft.rfftfreq(len(signal), d=1.0 / fs)
    fft_values = np.fft.rfft(signal)
    power = (np.abs(fft_values) ** 2) / max(len(signal), 1)
    mask = (freqs >= 1.0) & (freqs <= min(max_hz, fs / 2.0))

    _prepare_plot("FFT Power Spectrum (Diagnostic Only)", "Frequency [Hz]", "Power (log scale)", PLOT_FIGSIZE_COMPACT)
    plt.semilogy(freqs[mask], power[mask] + EPS, linewidth=0.9)
    band_boundaries = [
        (4.0, "Delta/Theta"),
        (8.0, "Theta/Alpha"),
        (12.0, "Alpha/Beta"),
        (30.0, "Beta/Gamma"),
    ]
    for hz, label in band_boundaries:
        if hz <= max_hz:
            plt.axvline(hz, color=COLOR_THRESHOLD, linestyle="--", linewidth=1.0, alpha=0.8, label=label)
    plt.xlim(1.0, min(max_hz, fs / 2.0))
    _finish_plot(path)


def _plot_artifact_windows(artifact_df: pd.DataFrame, thresholds: dict, path: Path) -> None:
    """Create and save artifact windows over time."""
    path.parent.mkdir(parents=True, exist_ok=True)
    colors = np.where(artifact_df["artifact"], "#E45756", "#4C78A8")
    minutes = _feature_minutes(artifact_df)
    plt.figure(figsize=(14, 5))
    plt.scatter(minutes, artifact_df["p2p"], c=colors, s=18)
    if "p2p_threshold" in thresholds:
        plt.axhline(
            thresholds["p2p_threshold"],
            color="#E45756",
            linestyle="--",
            linewidth=1.4,
            label="p2p artifact threshold",
        )
    plt.title("Artefaktfenster über Zeit")
    plt.xlabel("Minuten seit Analysebeginn")
    plt.ylabel("Peak-to-Peak-Amplitude")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=PLOT_DPI)
    print("Gespeichert:", path)
    _show_plot()
    plt.close()


def _plot_artifact_rate_per_minute(artifact_df: pd.DataFrame, path: Path) -> None:
    """Create and save artifact fraction per elapsed minute."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df = artifact_df.copy()
    df["minute_bin"] = np.floor(_feature_minutes(df)).astype(int)
    rate = df.groupby("minute_bin")["artifact"].mean().mul(100.0)
    _prepare_plot("Artefaktquote pro Minute", "Minuten seit Analysebeginn", "Artefaktfenster [%]")
    plt.bar(rate.index, rate.values, color="#E45756", alpha=0.75, width=0.85)
    high_rate_threshold = max(50.0, float(rate.quantile(0.90)) if not rate.empty else 50.0)
    for minute, value in rate.items():
        if value >= high_rate_threshold:
            plt.axvspan(minute - 0.45, minute + 0.45, color=COLOR_STRONG, alpha=0.12)
    plt.axhline(high_rate_threshold, color=COLOR_THRESHOLD, linestyle="--", linewidth=1.2, label="strong artifact block threshold")
    plt.ylim(0, 100)
    _finish_plot(path)


def _plot_bandpower_over_time(features_df: pd.DataFrame, path: Path) -> None:
    """Create and save raw and smoothed delta-excluded relative theta/alpha/beta trajectories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    minutes = _feature_minutes(features_df)
    denominator = (
        features_df["absolute_theta"]
        + features_df["absolute_alpha"]
        + features_df["absolute_beta"]
        + features_df["absolute_gamma"]
        + EPS
    )
    plot_bands = {
        "Theta / (Theta+Alpha+Beta+Gamma)": (features_df["absolute_theta"] / denominator, "blue"),
        "Alpha / (Theta+Alpha+Beta+Gamma)": (features_df["absolute_alpha"] / denominator, "orange"),
        "Beta / (Theta+Alpha+Beta+Gamma)": (features_df["absolute_beta"] / denominator, "green"),
    }

    plt.figure(figsize=(14, 5))
    for label, (values, color) in plot_bands.items():
        smoothed = values.rolling(window=ROLLING_WINDOWS, min_periods=1, center=True).mean()
        _plot_gap_aware_line(
            minutes,
            values,
            label="_nolegend_",
            color=color,
            linewidth=0.7,
            alpha=0.10,
        )
        _plot_gap_aware_line(minutes, smoothed, label=label, color=color, linewidth=2.2)
    plt.title("Relative Bandpower über Zeit (Delta ausgeschlossen, 120s Trend)")
    plt.xlabel("Minuten seit Analysebeginn")
    plt.ylabel("Relative Bandpower ohne Delta")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=PLOT_DPI)
    print("Gespeichert:", path)
    _show_plot()
    plt.close()


def _plot_single_band_trend(features_df: pd.DataFrame, col: str, label: str, path: Path) -> None:
    """Create one focused feature plot with raw values and the 120s trend."""
    if col not in features_df.columns:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    minutes = _feature_minutes(features_df)
    values = pd.to_numeric(features_df[col], errors="coerce")
    trend = values.rolling(window=ROLLING_WINDOWS, min_periods=1, center=True).mean()
    _prepare_plot(f"{label} Over Time", "Minutes since analysis start", label)
    plt.plot(minutes, values, color=COLOR_FEATURE, linewidth=0.7, alpha=0.12, label=f"{label} raw")
    plt.plot(minutes, trend, color=COLOR_TREND, linewidth=2.4, label=f"{label} 120s trend")
    ylim = _robust_ylim(pd.concat([values, trend], ignore_index=True), low=1.0, high=99.0)
    if ylim:
        plt.ylim(*ylim)
    _finish_plot(path)


def _plot_beta_gamma_detail_over_time(features_df: pd.DataFrame, path: Path) -> None:
    """Create and save detailed beta/gamma bandpower trajectories over time."""
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        ("absolute_low_beta", "Low beta 12-15 Hz", "#4C78A8"),
        ("absolute_midrange_beta", "Midrange beta 16-20 Hz", "#F58518"),
        ("absolute_high_beta", "High beta 21-30 Hz", "#54A24B"),
        ("absolute_gamma_30_100", "Gamma 30-100 Hz (Exploratory only)", "#B279A2"),
    ]

    minutes = _feature_minutes(features_df)
    _prepare_plot("Beta and Gamma Bandpower Over Time (Gamma Exploratory Only)", "Minutes since analysis start", "Absolute bandpower")
    for col, label, color in columns:
        if col in features_df.columns:
            values = pd.to_numeric(features_df[col], errors="coerce")
            plt.plot(minutes, values, color=color, linewidth=0.7, alpha=0.10, label="_nolegend_")
            trend = values.rolling(window=ROLLING_WINDOWS, min_periods=1, center=True).mean()
            plt.plot(minutes, trend, color=color, linewidth=2.2, label=label)
            mean_value = float(values.mean())
            plt.axhline(mean_value, color=color, linestyle=":", linewidth=1.0, alpha=0.8, label=f"{label} mean")
    _finish_plot(path)


def _plot_ratio_trends_over_time(features_df: pd.DataFrame, path: Path) -> None:
    """Create and save smoothed EEG ratio trajectories with transparent raw values."""
    path.parent.mkdir(parents=True, exist_ok=True)
    minutes = _feature_minutes(features_df)
    ratios = [
        ("theta_alpha_ratio", "Theta/Alpha Ratio", "#4C78A8"),
        ("beta_alpha_ratio", "Beta/Alpha Ratio", "#54A24B"),
    ]
    all_values = []
    plt.figure(figsize=(14, 5))
    for col, label, color in ratios:
        if col not in features_df.columns:
            continue
        plt.plot(minutes, features_df[col], color=color, linewidth=0.7, alpha=0.12, label="_nolegend_")
        trend = features_df[col].rolling(window=ROLLING_WINDOWS, min_periods=1, center=True).mean()
        plt.plot(minutes, trend, color=color, linewidth=2.2, label=f"{label} trend")
        all_values.append(trend)
    if all_values:
        ylim = _robust_ylim(pd.concat(all_values, ignore_index=True), low=1.0, high=99.0)
        if ylim:
            plt.ylim(*ylim)
    plt.title("Ratio Trends Over Time (120s centered rolling mean)")
    plt.xlabel("Minutes since analysis start")
    plt.ylabel("Ratio")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=PLOT_DPI)
    print("Gespeichert:", path)
    _show_plot()
    plt.close()


def _plot_cognitive_load_score(features_df: pd.DataFrame, path: Path) -> None:
    """Create and save the 1 Hz proxy score trajectory with the smoothed cognitive trend."""
    path.parent.mkdir(parents=True, exist_ok=True)
    _prepare_plot(
        "Cognitive Load Proxy Score Over Time",
        "Minutes since analysis start",
        "Baseline-relative proxy score",
    )
    minutes = _feature_minutes(features_df)
    raw = features_df["Cognitive_Load_Proxy_Score_Raw"] if "Cognitive_Load_Proxy_Score_Raw" in features_df else features_df["Cognitive_Load_Proxy_Score"]
    short_trend = (
        features_df["Cognitive_Load_Proxy_Score_Raw_Trend"]
        if "Cognitive_Load_Proxy_Score_Raw_Trend" in features_df.columns
        else raw.rolling(window=SHORT_ROLLING_WINDOWS, min_periods=1, center=True).mean()
    )
    long_trend = (
        features_df["Cognitive_Load_Proxy_Score_Smoothed"]
        if "Cognitive_Load_Proxy_Score_Smoothed" in features_df.columns
        else raw.rolling(window=ROLLING_WINDOWS, min_periods=1, center=True).mean()
    )
    _shade_state_regions(features_df)
    plt.plot(
        minutes,
        raw,
        color=COLOR_FEATURE,
        alpha=0.12,
        linewidth=0.7,
        label="Raw score",
    )
    plt.plot(minutes, short_trend, color=COLOR_TREND, linewidth=1.8, label="15s trend")
    plt.plot(minutes, long_trend, color="#1F4E79", linewidth=2.7, label="120s trend")
    if "cognitive_load_state" in features_df.columns:
        strong_df = features_df[features_df["cognitive_load_state"] == "strong"]
        if not strong_df.empty:
            strong_minutes = _feature_minutes(strong_df)
            plt.scatter(
                strong_minutes,
                strong_df["Cognitive_Load_Proxy_Score_Smoothed"],
                color=COLOR_STRONG,
                s=28,
                alpha=0.85,
                label="Strong peaks",
                zorder=5,
            )
            peak_idx = strong_df["Cognitive_Load_Proxy_Score_Smoothed"].idxmax()
            peak_minute = float(_feature_minutes(strong_df.loc[[peak_idx]]).iloc[0])
            peak_value = float(strong_df.loc[peak_idx, "Cognitive_Load_Proxy_Score_Smoothed"])
            plt.annotate(
                f"Peak {peak_minute:.1f} min\n{peak_value:.2f}",
                xy=(peak_minute, peak_value),
                xytext=(peak_minute, peak_value + 0.35),
                arrowprops={"arrowstyle": "->", "color": COLOR_STRONG, "linewidth": 1.0},
                fontsize=9,
                color=COLOR_STRONG,
            )
    stats = {
        "Mean": float(raw.mean()),
        "Max": float(long_trend.max()),
        "Strong states": int(features_df.get("cognitive_load_state", pd.Series(dtype=object)).eq("strong").sum()),
        "Elevated %": float(features_df.get("cognitive_load_state", pd.Series(dtype=object)).isin(["elevated", "strong"]).mean() * 100.0),
        "Strong %": float(features_df.get("cognitive_load_state", pd.Series(dtype=object)).eq("strong").mean() * 100.0),
    }
    stat_text = "\n".join(
        f"{key}: {value:.2f}" if isinstance(value, float) else f"{key}: {value}"
        for key, value in stats.items()
    )
    plt.text(
        0.012,
        0.98,
        stat_text,
        transform=plt.gca().transAxes,
        va="top",
        ha="left",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.86, "edgecolor": "#D0D0D0"},
    )
    plt.ylim(-1.5, 3)
    _finish_plot(path)


def _plot_cognitive_load_state_timeline(features_df: pd.DataFrame, path: Path) -> None:
    """Create a sleep-stage-like state timeline for cognitive load states."""
    if "cognitive_load_state" not in features_df.columns:
        return
    state_order = ["normal", "elevated", "strong"]
    state_to_y = {state: idx for idx, state in enumerate(state_order)}
    colors = {"normal": COLOR_FEATURE, "elevated": COLOR_TREND, "strong": COLOR_STRONG}
    df = features_df[features_df["cognitive_load_state"].isin(state_order)].copy()
    if df.empty:
        return
    minutes = _feature_minutes(df)
    y = df["cognitive_load_state"].map(state_to_y)
    _prepare_plot("Cognitive Load State Timeline", "Minutes since analysis start", "State", (14, 3.8))
    for state, color in colors.items():
        mask = df["cognitive_load_state"].eq(state)
        plt.scatter(minutes[mask], y[mask], color=color, s=18, label=state, alpha=0.9)
    plt.yticks(range(len(state_order)), [state.title() for state in state_order])
    plt.ylim(-0.5, len(state_order) - 0.5)
    _finish_plot(path)


def _plot_smoothed_cognitive_load_score(features_df: pd.DataFrame, path: Path) -> None:
    """Create and save smoothed Cognitive Load Proxy Score trajectory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(14, 5))
    minutes = _feature_minutes(features_df)
    plt.plot(
        minutes,
        features_df["Cognitive_Load_Proxy_Score_Smoothed"],
        linewidth=1.2,
        color="#F58518",
    )
    plt.title("Geglätteter Cognitive Load Proxy Score über Zeit")
    plt.xlabel("Minuten seit Analysebeginn")
    plt.ylabel("Geglätteter Proxy Score")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=PLOT_DPI)
    print("Gespeichert:", path)
    _show_plot()
    plt.close()


def _plot_score_feature_contributions(features_df: pd.DataFrame, path: Path) -> None:
    """Plot weighted z-score feature contributions to the cognitive load proxy."""
    contribution_cols = [
        ("theta_alpha_ratio_z", "theta/alpha", COLOR_FEATURE),
        ("beta_alpha_ratio_z", "beta/alpha", COLOR_TREND),
        ("relative_theta_z", "relative theta", "#72B7B2"),
        ("relative_alpha_z", "relative alpha", COLOR_THRESHOLD),
        ("spectral_entropy_z", "spectral entropy", "#B279A2"),
    ]
    available = [(col, label, color) for col, label, color in contribution_cols if col in features_df.columns]
    if not available:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    minutes = _feature_minutes(features_df)
    contributions = []
    labels = []
    colors = []
    for col, label, color in available:
        weighted = pd.to_numeric(features_df[col], errors="coerce") * float(PROXY_CONFIG["weights"].get(col, 0.0))
        contributions.append(
            weighted.rolling(window=ROLLING_WINDOWS, min_periods=1, center=True).mean().fillna(0.0).to_numpy(dtype=float)
        )
        labels.append(label)
        colors.append(color)
    _prepare_plot("Score Feature Contributions", "Minutes since analysis start", "Weighted z-score contribution")
    plt.stackplot(minutes.to_numpy(dtype=float), contributions, labels=labels, colors=colors, alpha=0.82)
    plt.axhline(0.0, color="#333333", linewidth=0.9)
    _finish_plot(path)


def _plot_top_score_events(features_df: pd.DataFrame, path: Path) -> None:
    """Plot the top contiguous elevated/strong score events."""
    events = _top_score_events(features_df, top_n=10)
    if not events:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    minutes = _feature_minutes(features_df)
    score = (
        features_df["Cognitive_Load_Proxy_Score_Smoothed"]
        if "Cognitive_Load_Proxy_Score_Smoothed" in features_df
        else features_df["Cognitive_Load_Proxy_Score"]
    )
    _prepare_plot("Top Cognitive Load Score Events", "Minutes since analysis start", "120s trend score")
    plt.plot(minutes, score, color="#1F4E79", linewidth=2.3, label="120s score trend")
    for idx, event in enumerate(events, start=1):
        color = COLOR_STRONG if event["contains_strong"] else COLOR_TREND
        plt.axvspan(event["start_minute"], event["end_minute"], color=color, alpha=0.14)
        mid = (event["start_minute"] + event["end_minute"]) / 2.0
        plt.text(mid, event["max_score"], str(idx), color=color, fontsize=9, ha="center", va="bottom")
    ylim = _robust_ylim(score, low=1.0, high=99.0)
    if ylim:
        plt.ylim(*ylim)
    _finish_plot(path)


def _show_plot() -> None:
    """Call plt.show() while keeping non-interactive Matplotlib runs quiet."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive.*")
        plt.show()


def _compute_proxy_score(features_df: pd.DataFrame) -> pd.Series:
    """Compute the configured baseline-relative Cognitive Load Proxy Score."""
    score = pd.Series(0.0, index=features_df.index, dtype=float)
    for z_col, weight in PROXY_CONFIG["weights"].items():
        if z_col not in features_df.columns:
            raise ValueError(f"Z-Score-Spalte fehlt fuer Proxy Score: {z_col}")
        score = score + float(weight) * features_df[z_col]
    return score


def _attach_and_validate_external_score(
    signal_df: pd.DataFrame,
    features_df: pd.DataFrame,
    windows: list[dict],
    score_thresholds: dict,
    external_score_column: str,
    external_score_type: str,
    high_workload_threshold: float,
    scatter_plot_path: Path,
    confusion_plot_path: Path,
) -> tuple[pd.DataFrame, dict]:
    """
    Attach an external workload reference to windows and validate the EEG proxy.

    The external score is never used as an EEG feature. It is aggregated per
    window and used only as ground-truth/reference information after the EEG
    proxy score already exists.
    """
    df = features_df.copy()
    window_scores = []
    for win in windows:
        start_sample = int(win["start_sample"])
        end_sample = int(win["end_sample"])
        values = signal_df[external_score_column].iloc[start_sample:end_sample]
        values = pd.to_numeric(values, errors="coerce").dropna()
        if values.empty:
            score = np.nan
        elif external_score_type == "binary":
            score = float(values.mode().iloc[0]) if not values.mode().empty else float(values.median())
        else:
            score = float(values.median())
        window_scores.append({"window_id": int(win["window_id"]), external_score_column: score})

    score_map = pd.DataFrame(window_scores)
    df = df.drop(columns=[external_score_column], errors="ignore")
    df = df.merge(score_map, on="window_id", how="left")

    df["high_workload"] = df[external_score_column] >= float(high_workload_threshold)
    elevated_threshold = float(score_thresholds["elevated_threshold"])
    score_source_col = str(score_thresholds.get("state_source_column", "Cognitive_Load_Proxy_Score_Smoothed"))
    if score_source_col not in df.columns:
        score_source_col = "Cognitive_Load_Proxy_Score"
    df["predicted_high_workload_proxy"] = df[score_source_col] >= elevated_threshold
    df.loc[df["artifact"] == True, "predicted_high_workload_proxy"] = np.nan

    valid = df[
        (df["artifact"] == False)
        & df[external_score_column].notna()
        & df[score_source_col].notna()
    ].copy()

    continuous_metrics = _external_continuous_metrics(
        valid[score_source_col],
        valid[external_score_column],
    )
    binary_metrics = _external_binary_metrics(
        valid["predicted_high_workload_proxy"],
        valid["high_workload"],
        valid[score_source_col],
    )

    _plot_external_score_scatter(
        valid,
        external_score_column,
        scatter_plot_path,
    )
    _plot_external_confusion_matrix(
        binary_metrics["confusion_matrix"],
        confusion_plot_path,
    )

    return df, {
        "available": True,
        "external_score_column": external_score_column,
        "external_score_type": external_score_type,
        "high_workload_threshold": float(high_workload_threshold),
        "valid_external_score_windows": int(valid[external_score_column].notna().sum()),
        "validation_windows": int(len(valid)),
        "continuous_metrics": continuous_metrics,
        "binary_metrics": binary_metrics,
        "method_note": (
            "Der externe Score wurde nicht als EEG-Merkmal verwendet, sondern nur "
            "als Referenz/Ground Truth zur Validierung des Cognitive_Load_Proxy_Score."
        ),
    }


def _external_continuous_metrics(proxy: pd.Series, external: pd.Series) -> dict:
    """Compute correlation and scale-aware error metrics for an external score."""
    pair = pd.DataFrame({"proxy": proxy, "external": external}).dropna()
    if len(pair) < 3:
        return {
            "n": int(len(pair)),
            "pearson_r": np.nan,
            "pearson_p": np.nan,
            "spearman_rho": np.nan,
            "spearman_p": np.nan,
            "mae_proxy_scaled_to_external": np.nan,
            "rmse_proxy_scaled_to_external": np.nan,
            "r2_proxy_scaled_to_external": np.nan,
        }

    if pair["proxy"].nunique() < 2 or pair["external"].nunique() < 2:
        pearson_r_value, pearson_p_value = np.nan, np.nan
        spearman_r_value, spearman_p_value = np.nan, np.nan
    else:
        pearson_r_value, pearson_p_value = pearsonr(pair["proxy"], pair["external"])
        spearman_r_value, spearman_p_value = spearmanr(pair["proxy"], pair["external"])

    proxy_scaled = _minmax_scale_to_reference(pair["proxy"], pair["external"])
    residual = proxy_scaled - pair["external"]
    mae = float(np.mean(np.abs(residual)))
    rmse = float(np.sqrt(np.mean(np.square(residual))))
    ss_res = float(np.sum(np.square(pair["external"] - proxy_scaled)))
    ss_tot = float(np.sum(np.square(pair["external"] - pair["external"].mean())))
    r2 = float(1.0 - ss_res / (ss_tot + EPS)) if ss_tot > 0 else np.nan

    return {
        "n": int(len(pair)),
        "pearson_r": float(pearson_r_value) if np.isfinite(pearson_r_value) else np.nan,
        "pearson_p": float(pearson_p_value) if np.isfinite(pearson_p_value) else np.nan,
        "spearman_rho": float(spearman_r_value) if np.isfinite(spearman_r_value) else np.nan,
        "spearman_p": float(spearman_p_value) if np.isfinite(spearman_p_value) else np.nan,
        "mae_proxy_scaled_to_external": mae,
        "rmse_proxy_scaled_to_external": rmse,
        "r2_proxy_scaled_to_external": r2,
        "error_metric_note": (
            "MAE/RMSE/R2 nutzen den min-max skalierten Proxy im Wertebereich des externen Scores, "
            "weil der EEG-Proxy ein baseline-relativer Index ist."
        ),
    }


def _external_binary_metrics(
    predicted: pd.Series,
    actual: pd.Series,
    proxy_score: pd.Series,
) -> dict:
    """Compute binary validation metrics for high workload labels."""
    pair = pd.DataFrame({"pred": predicted, "actual": actual, "score": proxy_score}).dropna()
    if pair.empty:
        return _empty_binary_metrics()

    y_true = pair["actual"].astype(bool).to_numpy()
    y_pred = pair["pred"].astype(bool).to_numpy()

    tp = int(np.sum(y_true & y_pred))
    tn = int(np.sum(~y_true & ~y_pred))
    fp = int(np.sum(~y_true & y_pred))
    fn = int(np.sum(y_true & ~y_pred))

    precision = tp / (tp + fp + EPS)
    recall = tp / (tp + fn + EPS)
    f1 = 2.0 * precision * recall / (precision + recall + EPS)
    roc_auc = _binary_roc_auc(y_true, pair["score"].to_numpy(dtype=float))

    return {
        "n": int(len(pair)),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "roc_auc": roc_auc,
        "roc_auc_note": "ROC-AUC wird nur berechnet, wenn beide Klassen vorhanden sind.",
    }


def _empty_binary_metrics() -> dict:
    return {
        "n": 0,
        "confusion_matrix": {"tn": 0, "fp": 0, "fn": 0, "tp": 0},
        "precision": np.nan,
        "recall": np.nan,
        "f1_score": np.nan,
        "roc_auc": np.nan,
    }


def _binary_roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Compute ROC-AUC from ranks without adding a sklearn dependency."""
    y_true = np.asarray(y_true, dtype=bool)
    scores = np.asarray(scores, dtype=float)
    if np.sum(y_true) == 0 or np.sum(~y_true) == 0:
        return np.nan
    ranks = pd.Series(scores).rank(method="average").to_numpy(dtype=float)
    n_pos = float(np.sum(y_true))
    n_neg = float(np.sum(~y_true))
    rank_sum_pos = float(np.sum(ranks[y_true]))
    auc = (rank_sum_pos - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg + EPS)
    return float(auc)


def _minmax_scale_to_reference(values: pd.Series, reference: pd.Series) -> pd.Series:
    """Scale values to the min/max range of a reference series."""
    v_min = float(values.min())
    v_max = float(values.max())
    r_min = float(reference.min())
    r_max = float(reference.max())
    if not np.isfinite(v_max - v_min) or abs(v_max - v_min) <= EPS:
        return pd.Series(np.full(len(values), reference.mean()), index=values.index)
    return r_min + (values - v_min) * (r_max - r_min) / (v_max - v_min + EPS)


def _plot_external_score_scatter(features_df: pd.DataFrame, score_col: str, path: Path) -> None:
    """Plot EEG proxy score against the external workload reference."""
    if features_df.empty:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 6))
    colors = np.where(features_df["high_workload"], "#E45756", "#4C78A8")
    plt.scatter(
        features_df[score_col],
        features_df["Cognitive_Load_Proxy_Score"],
        c=colors,
        alpha=0.75,
        edgecolor="none",
    )
    plt.title("EEG Proxy Score vs. externer Workload-Score")
    plt.xlabel(score_col)
    plt.ylabel("Cognitive_Load_Proxy_Score")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=PLOT_DPI)
    print("Gespeichert:", path)
    _show_plot()
    plt.close()


def _plot_external_confusion_matrix(confusion: dict, path: Path) -> None:
    """Plot a compact confusion matrix for external high-workload labels."""
    matrix = np.array([[confusion["tn"], confusion["fp"]], [confusion["fn"], confusion["tp"]]])
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(5.5, 4.8))
    plt.imshow(matrix, cmap="Blues")
    plt.title("Confusion Matrix: Proxy vs. externer Score")
    plt.xticks([0, 1], ["Proxy low", "Proxy high"])
    plt.yticks([0, 1], ["Extern low", "Extern high"])
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(matrix[i, j]), ha="center", va="center", color="black")
    plt.colorbar(label="Fenster")
    plt.tight_layout()
    plt.savefig(path, dpi=PLOT_DPI)
    print("Gespeichert:", path)
    _show_plot()
    plt.close()


def _add_eeg_deviation_index(features_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Add score_z, rolling stability metrics and EEG Deviation Index."""
    df = features_df.copy()
    clean_mask = df["artifact"] == False
    if "baseline_window" in df.columns:
        baseline_col = df["baseline_window"].fillna(False).astype(bool)
    else:
        baseline_col = pd.Series(False, index=df.index)
    baseline_mask = clean_mask & baseline_col
    if not baseline_mask.any():
        baseline_mask = clean_mask

    score_mean = float(df.loc[baseline_mask, "Cognitive_Load_Proxy_Score"].mean())
    score_std = float(df.loc[baseline_mask, "Cognitive_Load_Proxy_Score"].std())
    if not np.isfinite(score_std) or score_std == 0:
        score_std = EPS

    df["score_z"] = np.nan
    df.loc[clean_mask, "score_z"] = (
        df.loc[clean_mask, "Cognitive_Load_Proxy_Score"] - score_mean
    ) / (score_std + EPS)

    df["rolling_std_score"] = (
        df["Cognitive_Load_Proxy_Score"].rolling(window=int(PROXY_CONFIG["rolling_std_windows"]), min_periods=2, center=True).std()
    )
    df["rolling_std_theta_alpha_ratio"] = (
        df["theta_alpha_ratio"].rolling(window=int(PROXY_CONFIG["rolling_std_windows"]), min_periods=2, center=True).std()
    )
    df["rolling_std_relative_theta"] = (
        df["relative_theta"].rolling(window=int(PROXY_CONFIG["rolling_std_windows"]), min_periods=2, center=True).std()
    )

    df["EEG_Deviation_Index"] = (
        0.25 * df["theta_alpha_ratio_z"].abs()
        + 0.20 * df["relative_theta_z"].abs()
        + 0.20 * df["relative_alpha_z"].abs()
        + 0.20 * df["spectral_entropy_z"].abs()
        + 0.15 * df["score_z"].abs()
    )

    baseline_index = df.loc[baseline_mask, "EEG_Deviation_Index"].dropna()
    if baseline_index.empty:
        index_mean = 0.0
        index_std = EPS
    else:
        index_mean = float(baseline_index.mean())
        index_std = float(baseline_index.std())
        if not np.isfinite(index_std) or index_std == 0:
            index_std = EPS

    moderate_threshold = index_mean + index_std
    high_threshold = index_mean + 2.0 * index_std
    very_high_threshold = index_mean + 3.0 * index_std

    df["EEG_Deviation_Index_Level"] = "niedrig"
    df.loc[df["EEG_Deviation_Index"] > moderate_threshold, "EEG_Deviation_Index_Level"] = "moderat"
    df.loc[df["EEG_Deviation_Index"] > high_threshold, "EEG_Deviation_Index_Level"] = "hoch"
    df.loc[df["EEG_Deviation_Index"] > very_high_threshold, "EEG_Deviation_Index_Level"] = "stark auffällig"
    df.loc[df["artifact"] == True, "EEG_Deviation_Index_Level"] = "artifact"

    return df, {
        "score_z_baseline_mean": score_mean,
        "score_z_baseline_std": score_std,
        "index_baseline_mean": index_mean,
        "index_baseline_std": index_std,
        "moderate_threshold": moderate_threshold,
        "high_threshold": high_threshold,
        "very_high_threshold": very_high_threshold,
    }


def _compute_extended_analysis(
    signal_df: pd.DataFrame,
    artifact_df: pd.DataFrame,
    features_df: pd.DataFrame,
    clean_features_df: pd.DataFrame,
    deviation_report: dict,
) -> dict:
    """Compute extended scientific-but-non-diagnostic EEG analysis metrics."""
    clean_df = features_df[features_df["artifact"] == False].copy()
    total_windows = len(artifact_df)
    artifact_windows = int(artifact_df["artifact"].sum())
    valid_windows = int(total_windows - artifact_windows)
    artifact_percent = 100.0 * artifact_windows / max(total_windows, 1)
    valid_percent = 100.0 * valid_windows / max(total_windows, 1)
    windowing_and_trends = {
        "analysis_window_seconds": float(WINDOW_SECONDS),
        "overlap_percent": float(WINDOW_OVERLAP * 100.0),
        "step_seconds": float(WINDOW_STEP_SECONDS),
        "short_trend_seconds": float(SHORT_TREND_SECONDS),
        "long_trend_seconds": float(LONG_TREND_SECONDS),
        "short_trend_windows": int(SHORT_ROLLING_WINDOWS),
        "long_trend_windows": int(ROLLING_WINDOWS),
        "n_windows": int(total_windows),
        "artifact_fraction_percent": float(artifact_percent),
        "effective_windows_per_minute": float(60.0 / WINDOW_STEP_SECONDS),
        "plot_scaling_note": "Plot axes were robustly scaled for readability. Underlying data remain unchanged.",
    }

    noise_proxy = signal_df["ch1_centered"] - signal_df["ch1_filtered"]
    noise_std = float(noise_proxy.std())
    signal_std = float(signal_df["ch1_filtered"].std())
    snr_proxy = signal_std / (noise_std + EPS)
    stability_denominator = float(clean_df["signal_mean"].std()) if "signal_mean" in clean_df else np.nan
    stability_score = 1.0 / (stability_denominator + EPS) if np.isfinite(stability_denominator) else np.nan

    signal_quality = {
        "signal_to_noise_proxy": snr_proxy,
        "signal_std": signal_std,
        "noise_std": noise_std,
        "valid_windows_percent": valid_percent,
        "artifact_windows_percent": artifact_percent,
        "average_peak_to_peak_amplitude": float(artifact_df["p2p"].mean()),
        "average_signal_energy": float(artifact_df["energy"].mean()),
        "stability_score": stability_score,
        "quality_rating": _rate_signal_quality(artifact_percent, snr_proxy, stability_score),
    }

    feature_stat_cols = [
        "relative_theta",
        "relative_alpha",
        "relative_beta",
        "theta_alpha_ratio",
        "beta_alpha_ratio",
    ]
    feature_statistics = {col: _descriptive_stats(clean_df[col]) for col in feature_stat_cols if col in clean_df}

    dynamics_cols = [
        "relative_theta",
        "relative_alpha",
        "theta_alpha_ratio",
        "Cognitive_Load_Proxy_Score",
    ]
    feature_dynamics = {}
    for col in dynamics_cols:
        if col not in clean_df:
            continue
        delta = clean_df[col].diff().dropna()
        feature_dynamics[col] = {
            "mean_change": float(delta.mean()),
            "mean_absolute_change": float(delta.abs().mean()),
            "max_change": float(delta.abs().max()),
            "std_change": float(delta.std()),
        }

    score = clean_df["Cognitive_Load_Proxy_Score"].dropna()
    cognitive_load_analysis = {
        "mean_score": float(score.mean()),
        "median_score": float(score.median()),
        "std_score": float(score.std()),
        "min_score": float(score.min()),
        "max_score": float(score.max()),
        "p90_score": float(score.quantile(0.90)),
        "iqr_score": float(score.quantile(0.75) - score.quantile(0.25)),
        "skewness": float(skew(score, nan_policy="omit")) if len(score) > 2 else np.nan,
        "kurtosis": float(kurtosis(score, nan_policy="omit")) if len(score) > 3 else np.nan,
        "score_variability": float(score.std() / (abs(score.mean()) + EPS)),
    }

    high_load_phases = _high_load_phase_metrics(clean_df)

    corr_cols = [
        "relative_theta",
        "relative_alpha",
        "relative_beta",
        "theta_alpha_ratio",
        "beta_alpha_ratio",
        "spectral_entropy",
        "Cognitive_Load_Proxy_Score",
    ]
    corr_df = clean_df[[col for col in corr_cols if col in clean_df]].dropna()
    pearson_corr = corr_df.corr(method="pearson")
    spearman_corr = corr_df.corr(method="spearman")
    correlation_analysis = {
        "pearson": pearson_corr.to_dict(),
        "spearman": spearman_corr.to_dict(),
        "top_pearson_correlations": _top_correlations(pearson_corr),
        "top_spearman_correlations": _top_correlations(spearman_corr),
    }

    feature_importance = _feature_score_correlations(clean_df, corr_cols)
    baseline_deviation = _baseline_deviation_metrics(clean_df)
    top_events = _top_score_events(clean_df, top_n=10)
    plot_ranking = _plot_ranking_metrics(features_df)

    temporal_stability = {
        "rolling_window_count": int(PROXY_CONFIG["rolling_std_windows"]),
        "short_trend_window_count": int(SHORT_ROLLING_WINDOWS),
        "long_trend_window_count": int(ROLLING_WINDOWS),
        "mean_rolling_std_score": float(clean_df["rolling_std_score"].mean()),
        "max_rolling_std_score": float(clean_df["rolling_std_score"].max()),
        "mean_rolling_std_theta_alpha_ratio": float(clean_df["rolling_std_theta_alpha_ratio"].mean()),
        "mean_rolling_std_relative_theta": float(clean_df["rolling_std_relative_theta"].mean()),
    }

    eeg_deviation = {
        **deviation_report,
        "mean_index": float(clean_df["EEG_Deviation_Index"].mean()),
        "median_index": float(clean_df["EEG_Deviation_Index"].median()),
        "max_index": float(clean_df["EEG_Deviation_Index"].max()),
        "level_distribution_percent": (
            clean_df["EEG_Deviation_Index_Level"].value_counts(normalize=True).mul(100).to_dict()
        ),
    }

    automatic_interpretation = _automatic_interpretation(
        signal_quality,
        cognitive_load_analysis,
        high_load_phases,
        feature_dynamics,
        eeg_deviation,
    )

    return {
        "WINDOWING AND TREND CONFIG": windowing_and_trends,
        "SIGNAL QUALITY": signal_quality,
        "FEATURE STATISTICS": feature_statistics,
        "FEATURE DYNAMICS": feature_dynamics,
        "COGNITIVE LOAD ANALYSIS": cognitive_load_analysis,
        "HIGH LOAD PHASES": high_load_phases,
        "CORRELATION ANALYSIS": correlation_analysis,
        "FEATURE IMPORTANCE FOR SCORE": feature_importance,
        "TOP SCORE EVENTS": top_events,
        "MOST INFORMATIVE PLOTS": plot_ranking,
        "BASELINE DEVIATION": baseline_deviation,
        "TEMPORAL STABILITY": temporal_stability,
        "EEG DEVIATION INDEX": eeg_deviation,
        "AUTOMATIC INTERPRETATION": automatic_interpretation,
        "IMPORTANT LIMITATIONS": [
            "Keine medizinische Diagnose.",
            "Cognitive Overload wird ohne Labels oder Fragebögen nicht bewiesen.",
            "Alle Aussagen sind baseline-relative EEG-Abweichungen.",
        ],
    }


def _rate_signal_quality(artifact_percent: float, snr_proxy: float, stability_score: float) -> str:
    """Heuristic non-diagnostic signal-quality rating."""
    if artifact_percent <= 5 and snr_proxy >= 2.0:
        return "sehr gut"
    if artifact_percent <= 15 and snr_proxy >= 1.2:
        return "gut"
    if artifact_percent <= 30 and snr_proxy >= 0.7:
        return "brauchbar"
    return "kritisch"


def _descriptive_stats(series: pd.Series) -> dict:
    clean = series.dropna()
    return {
        "mean": float(clean.mean()),
        "median": float(clean.median()),
        "std": float(clean.std()),
        "min": float(clean.min()),
        "max": float(clean.max()),
        "p10": float(clean.quantile(0.10)),
        "p25": float(clean.quantile(0.25)),
        "p75": float(clean.quantile(0.75)),
        "p90": float(clean.quantile(0.90)),
    }


def _high_load_phase_metrics(clean_df: pd.DataFrame) -> dict:
    """Detect contiguous strongly elevated phases."""
    phases = []
    current_rows = []
    sorted_df = clean_df.sort_values("window_id")

    for _, row in sorted_df.iterrows():
        is_high = row.get("cognitive_load_state") == "strong"
        if is_high:
            current_rows.append(row)
        elif current_rows:
            phases.append(pd.DataFrame(current_rows))
            current_rows = []
    if current_rows:
        phases.append(pd.DataFrame(current_rows))

    phase_summaries = []
    total_high_duration = 0.0
    for idx, phase_df in enumerate(phases):
        start = phase_df["start_time"].iloc[0]
        end = phase_df["end_time"].iloc[-1]
        duration = float((pd.Timestamp(end) - pd.Timestamp(start)).total_seconds())
        total_high_duration += max(duration, 0.0)
        phase_summaries.append(
            {
                "phase_id": idx,
                "start_time": start,
                "end_time": end,
                "duration_seconds": duration,
                "mean_score": float(phase_df["Cognitive_Load_Proxy_Score"].mean()),
                "max_score": float(phase_df["Cognitive_Load_Proxy_Score"].max()),
                "n_windows": int(len(phase_df)),
            }
        )

    if phase_summaries:
        durations = [phase["duration_seconds"] for phase in phase_summaries]
        mean_scores = [phase["mean_score"] for phase in phase_summaries]
        max_scores = [phase["max_score"] for phase in phase_summaries]
    else:
        durations = [0.0]
        mean_scores = [np.nan]
        max_scores = [np.nan]

    recording_duration = float(
        (pd.Timestamp(clean_df["end_time"].max()) - pd.Timestamp(clean_df["start_time"].min())).total_seconds()
    )
    return {
        "n_high_load_phases": int(len(phase_summaries)),
        "average_duration_seconds": float(np.nanmean(durations)),
        "max_duration_seconds": float(np.nanmax(durations)),
        "average_score_during_high_load": float(np.nanmean(mean_scores)),
        "max_score_during_high_load": float(np.nanmax(max_scores)),
        "recording_fraction_high_load_percent": float(100.0 * total_high_duration / (recording_duration + EPS)),
        "phases": phase_summaries,
    }


def _top_correlations(corr: pd.DataFrame, n: int = 10) -> list[dict]:
    """Return strongest absolute off-diagonal correlations."""
    rows = []
    cols = list(corr.columns)
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            value = corr.loc[a, b]
            if pd.isna(value):
                continue
            rows.append({"feature_a": a, "feature_b": b, "correlation": float(value)})
    return sorted(rows, key=lambda item: abs(item["correlation"]), reverse=True)[:n]


def _feature_score_correlations(clean_df: pd.DataFrame, candidate_cols: list[str]) -> list[dict]:
    """Rank feature-score associations."""
    rows = []
    score_col = "Cognitive_Load_Proxy_Score"
    for col in candidate_cols:
        if col == score_col or col not in clean_df:
            continue
        pair = clean_df[[col, score_col]].dropna()
        if len(pair) < 3:
            continue
        rows.append(
            {
                "feature": col,
                "pearson_correlation_with_score": float(pair[col].corr(pair[score_col], method="pearson")),
                "spearman_correlation_with_score": float(pair[col].corr(pair[score_col], method="spearman")),
            }
        )
    return sorted(rows, key=lambda item: abs(item["pearson_correlation_with_score"]), reverse=True)


def _baseline_deviation_metrics(clean_df: pd.DataFrame) -> dict:
    """Compute absolute baseline deviations for z-scored features."""
    z_cols = [
        "theta_alpha_ratio_z",
        "beta_alpha_ratio_z",
        "relative_theta_z",
        "relative_alpha_z",
        "spectral_entropy_z",
        "score_z",
    ]
    results = {}
    for col in z_cols:
        if col not in clean_df:
            continue
        abs_dev = clean_df[col].abs()
        if abs_dev.dropna().empty:
            continue
        max_idx = abs_dev.idxmax()
        results[col.replace("_z", "")] = {
            "mean_deviation": float(abs_dev.mean()),
            "max_deviation": float(abs_dev.max()),
            "window_with_max_deviation": int(clean_df.loc[max_idx, "window_id"]),
            "time_with_max_deviation": clean_df.loc[max_idx, "start_time"],
        }
    return results


def _automatic_interpretation(
    signal_quality: dict,
    cognitive_load: dict,
    high_load: dict,
    dynamics: dict,
    eeg_deviation: dict,
) -> str:
    """Generate cautious baseline-relative interpretation text."""
    dynamic_ranking = sorted(
        dynamics.items(),
        key=lambda item: abs(item[1].get("mean_absolute_change", 0.0)),
        reverse=True,
    )
    strongest = ", ".join([item[0] for item in dynamic_ranking[:2]]) if dynamic_ranking else "keine eindeutigen Features"
    level_distribution = eeg_deviation.get("level_distribution_percent", {})
    dominant_level = max(level_distribution, key=level_distribution.get) if level_distribution else "nicht bestimmbar"
    return (
        f"Die EEG-Aufnahme zeigt einen Artefaktanteil von "
        f"{signal_quality['artifact_windows_percent']:.2f} %. "
        f"Die mittlere baseline-relative Aktivierung lag bei "
        f"{cognitive_load['mean_score']:.3f}. "
        f"Es wurden {high_load['n_high_load_phases']} zusammenhängende stark erhöhte Phasen erkannt. "
        f"Die stärksten zeitlichen Veränderungen zeigten {strongest}. "
        f"Der EEG Deviation Index liegt überwiegend im Bereich '{dominant_level}'. "
        "Diese Aussagen beschreiben nur baseline-relative EEG-Abweichungen und beweisen keinen Cognitive Overload."
    )


def _create_extended_analysis_plots(features_df: pd.DataFrame, next_plot_path) -> None:
    """Create additional Matplotlib plots for the extended report."""
    clean_df = features_df[features_df["artifact"] == False].copy()
    _plot_score_histogram(clean_df, next_plot_path("cognitive_load_score_histogram.png"))
    _plot_feature_boxplots(clean_df, next_plot_path("important_feature_boxplots.png"))
    _plot_correlation_heatmap(clean_df, next_plot_path("correlation_heatmap_pearson.png"), method="pearson")
    _plot_correlation_heatmap(clean_df, next_plot_path("correlation_heatmap_spearman.png"), method="spearman")
    _plot_score_distribution(clean_df, next_plot_path("score_distribution.png"))
    _plot_rolling_std(clean_df, next_plot_path("rolling_standard_deviation.png"))
    _plot_feature_dynamic_single(clean_df, "theta_alpha_ratio", next_plot_path("feature_dynamics_theta_alpha.png"))
    _plot_feature_dynamic_single(clean_df, "Cognitive_Load_Proxy_Score", next_plot_path("feature_dynamics_score.png"))
    _plot_eeg_deviation_index(clean_df, next_plot_path("eeg_deviation_index.png"))


def _plot_score_histogram(features_df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 5))
    plt.hist(features_df["Cognitive_Load_Proxy_Score"].dropna(), bins=40, color="#4C78A8", alpha=0.85)
    plt.title("Histogramm des Cognitive Load Proxy Scores")
    plt.xlabel("Cognitive Load Proxy Score")
    plt.ylabel("Anzahl Fenster")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=PLOT_DPI)
    print("Gespeichert:", path)
    _show_plot()
    plt.close()


def _plot_feature_boxplots(features_df: pd.DataFrame, path: Path) -> None:
    cols = [
        "relative_theta",
        "relative_alpha",
        "relative_beta",
        "theta_alpha_ratio",
        "beta_alpha_ratio",
        "spectral_entropy",
        "Cognitive_Load_Proxy_Score",
    ]
    available = [col for col in cols if col in features_df]
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(13, 6))
    plt.boxplot([features_df[col].dropna() for col in available], labels=available, showfliers=True)
    plt.title("Boxplots wichtiger EEG-Features")
    plt.xlabel("Feature")
    plt.ylabel("Wert")
    plt.xticks(rotation=35, ha="right")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=PLOT_DPI)
    print("Gespeichert:", path)
    _show_plot()
    plt.close()


def _cluster_correlation_order(corr: pd.DataFrame) -> list[str]:
    """Return a simple hierarchical-ish order without adding dependencies."""
    if corr.empty:
        return []
    remaining = list(corr.columns)
    order = [remaining.pop(0)]
    while remaining:
        last = order[-1]
        next_feature = max(remaining, key=lambda col: abs(float(corr.loc[last, col])))
        order.append(next_feature)
        remaining.remove(next_feature)
    return order


def _plot_correlation_heatmap(features_df: pd.DataFrame, path: Path, method: str = "pearson") -> None:
    cols = [
        "relative_theta",
        "relative_alpha",
        "relative_beta",
        "theta_alpha_ratio",
        "beta_alpha_ratio",
        "spectral_entropy",
        "Cognitive_Load_Proxy_Score",
    ]
    corr = features_df[[col for col in cols if col in features_df]].corr(method=method)
    ordered_cols = _cluster_correlation_order(corr)
    corr = corr.loc[ordered_cols, ordered_cols]
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(9, 7))
    plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar(label=f"{method.title()} correlation")
    plt.xticks(range(len(corr.columns)), corr.columns, rotation=45, ha="right")
    plt.yticks(range(len(corr.index)), corr.index)
    plt.title(f"{method.title()} Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(path, dpi=PLOT_DPI)
    print("Gespeichert:", path)
    _show_plot()
    plt.close()


def _plot_score_distribution(features_df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 5))
    values = features_df["Cognitive_Load_Proxy_Score"].dropna()
    plt.hist(values, bins=40, density=True, alpha=0.75, color="#72B7B2")
    plt.axvline(values.mean(), color="#E45756", linestyle="--", label="Mittelwert")
    plt.axvline(values.median(), color="#F58518", linestyle="--", label="Median")
    plt.title("Score-Verteilung")
    plt.xlabel("Cognitive Load Proxy Score")
    plt.ylabel("Dichte")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=PLOT_DPI)
    print("Gespeichert:", path)
    _show_plot()
    plt.close()


def _plot_rolling_std(features_df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    minutes = _feature_minutes(features_df)
    values_for_limits = []
    plt.figure(figsize=(14, 5))
    for col in ["rolling_std_score", "rolling_std_theta_alpha_ratio", "rolling_std_relative_theta"]:
        if col in features_df:
            trend = features_df[col].rolling(window=SHORT_ROLLING_WINDOWS, min_periods=1, center=True).mean()
            plt.plot(minutes, trend, linewidth=2.0, label=col)
            values_for_limits.append(trend)
    if values_for_limits:
        ylim = _robust_ylim(pd.concat(values_for_limits, ignore_index=True), low=1.0, high=99.0)
        if ylim:
            plt.ylim(*ylim)
    plt.title("Rolling Standardabweichung")
    plt.xlabel("Minuten seit Analysebeginn")
    plt.ylabel("Rolling Std")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=PLOT_DPI)
    print("Gespeichert:", path)
    _show_plot()
    plt.close()


def _plot_feature_dynamic_single(features_df: pd.DataFrame, col: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if col not in features_df:
        return
    minutes = _feature_minutes(features_df)
    delta = pd.to_numeric(features_df[col], errors="coerce").diff()
    trend_30 = delta.rolling(window=DEVIATION_MEDIUM_WINDOWS, min_periods=1, center=True).mean()
    trend_120 = delta.rolling(window=ROLLING_WINDOWS, min_periods=1, center=True).mean()
    _prepare_plot(f"Feature Dynamics: delta {col}", "Minuten seit Analysebeginn", "Delta zum vorherigen Fenster")
    plt.plot(minutes, delta, color=COLOR_FEATURE, linewidth=0.7, alpha=0.12, label=f"delta_{col} raw")
    plt.plot(minutes, trend_30, color=COLOR_TREND, linewidth=2.0, label="30s rolling mean")
    plt.plot(minutes, trend_120, color="#1F4E79", linewidth=2.4, label="120s rolling mean")
    ylim = _robust_ylim(pd.concat([delta, trend_30, trend_120], ignore_index=True), low=1.0, high=99.0)
    if ylim:
        plt.ylim(*ylim)
    _finish_plot(path)


def _plot_eeg_deviation_index(features_df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    minutes = _feature_minutes(features_df)
    raw = features_df["EEG_Deviation_Index"]
    medium_trend = raw.rolling(window=DEVIATION_MEDIUM_WINDOWS, min_periods=1, center=True).mean()
    long_trend = raw.rolling(window=ROLLING_WINDOWS, min_periods=1, center=True).mean()
    baseline_values = raw[features_df["baseline_window"] == True].dropna() if "baseline_window" in features_df else raw.dropna()
    baseline_mean = float(baseline_values.mean()) if not baseline_values.empty else 0.0
    baseline_std = float(baseline_values.std()) if len(baseline_values) > 1 else 0.0
    moderate_threshold = baseline_mean + baseline_std
    high_threshold = baseline_mean + 2.0 * baseline_std
    very_high_threshold = baseline_mean + 3.0 * baseline_std
    _prepare_plot("EEG Deviation Index Over Time", "Minuten seit Analysebeginn", "EEG Deviation Index")
    _shade_state_regions(features_df)
    plt.plot(minutes, raw, linewidth=0.7, alpha=0.12, color="#E45756", label="Raw")
    plt.plot(minutes, medium_trend, linewidth=2.0, color="#F58518", label="30s Trend")
    plt.plot(minutes, long_trend, linewidth=2.4, color="#B279A2", label="120s Trend")
    plt.axhline(moderate_threshold, color="#72B7B2", linestyle="--", linewidth=1.2, label="moderate threshold")
    plt.axhline(high_threshold, color="#54A24B", linestyle="--", linewidth=1.2, label="high threshold")
    plt.axhline(very_high_threshold, color="#E45756", linestyle="--", linewidth=1.2, label="strong threshold")
    ylim = _robust_ylim(pd.concat([raw, medium_trend, long_trend], ignore_index=True), low=1.0, high=99.0)
    if ylim:
        plt.ylim(*ylim)
    for rank, (idx, minute, value) in enumerate(_top_separated_points(long_trend, minutes, n=5, min_gap_minutes=1.0), start=1):
        plt.scatter([minute], [value], color=COLOR_STRONG, s=32, zorder=5)
        plt.annotate(
            f"{rank}: {minute:.1f} min\n{value:.2f}",
            xy=(minute, value),
            xytext=(minute + 0.3, value + 0.05 + rank * 0.02),
            fontsize=8,
            color=COLOR_STRONG,
            arrowprops={"arrowstyle": "->", "color": COLOR_STRONG, "linewidth": 0.8},
        )
    _finish_plot(path)


def _export_extended_reports(analysis: dict, reports_dir: Path) -> dict:
    """Export extended analysis report as TXT and JSON."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    txt_path = reports_dir / "extended_analysis_report.txt"
    json_path = reports_dir / "extended_analysis_report.json"

    with txt_path.open("w", encoding="utf-8") as f:
        for section in [
            "WINDOWING AND TREND CONFIG",
            "SIGNAL QUALITY",
            "FEATURE STATISTICS",
            "FEATURE DYNAMICS",
            "COGNITIVE LOAD ANALYSIS",
            "HIGH LOAD PHASES",
            "CORRELATION ANALYSIS",
            "FEATURE IMPORTANCE FOR SCORE",
            "TOP SCORE EVENTS",
            "MOST INFORMATIVE PLOTS",
            "BASELINE DEVIATION",
            "TEMPORAL STABILITY",
            "EEG DEVIATION INDEX",
            "AUTOMATIC INTERPRETATION",
            "IMPORTANT LIMITATIONS",
        ]:
            f.write(f"\n{section}\n")
            f.write("=" * len(section) + "\n")
            f.write(_format_report_value(analysis.get(section, {})))
            f.write("\n")

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(analysis, f, indent=2, default=_json_default)

    return {"txt": txt_path, "json": json_path}


def _format_report_value(value, indent: int = 0) -> str:
    """Format nested report values for readable TXT output."""
    prefix = " " * indent
    if isinstance(value, dict):
        lines = []
        for key, item in value.items():
            if isinstance(item, (dict, list)):
                lines.append(f"{prefix}{key}:")
                lines.append(_format_report_value(item, indent + 2))
            else:
                lines.append(f"{prefix}{key}: {item}")
        return "\n".join(lines) + "\n"
    if isinstance(value, list):
        lines = []
        for item in value:
            if isinstance(item, (dict, list)):
                lines.append(_format_report_value(item, indent + 2))
            else:
                lines.append(f"{prefix}- {item}")
        return "\n".join(lines) + "\n"
    return f"{prefix}{value}\n"


def _json_default(value):
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return str(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.ndarray,)):
        return value.tolist()
    if pd.isna(value):
        return None
    return str(value)


def _create_windows(df: pd.DataFrame, fs: float, window_seconds: float, overlap: float) -> list[dict]:
    window_size = int(round(window_seconds * fs))
    step_size = int(round(window_size * (1.0 - overlap)))
    if window_size <= 1:
        raise ValueError("Fenstergrösse ist zu klein.")
    if step_size < 1:
        raise ValueError("Schrittweite ist zu klein. Overlap reduzieren.")
    windows = []
    for window_id, start_sample in enumerate(range(0, len(df) - window_size + 1, step_size)):
        end_sample = start_sample + window_size
        center_sample = start_sample + (window_size - 1) / 2.0
        center_index = int(round(center_sample))
        center_time = df["datetime"].iloc[center_index]
        center_time_minutes = float((df["time_seconds"].iloc[start_sample] + df["time_seconds"].iloc[end_sample - 1]) / 120.0)
        windows.append(
            {
                "window_id": window_id,
                "start_sample": start_sample,
                "end_sample": end_sample,
                "start_time": df["datetime"].iloc[start_sample],
                "end_time": df["datetime"].iloc[end_sample - 1],
                "center_time": center_time,
                "center_time_minutes": center_time_minutes,
                "signal_segment": df["ch1_filtered"].iloc[start_sample:end_sample].to_numpy(dtype=float),
            }
        )
    return windows


def _compute_artifact_metrics(window: dict) -> dict:
    signal = window["signal_segment"]
    abs_gradients = np.abs(np.diff(signal))
    max_abs_gradient = float(np.max(abs_gradients)) if abs_gradients.size else 0.0
    mean_abs_gradient = float(np.mean(abs_gradients)) if abs_gradients.size else 0.0
    gradient_p95 = float(np.percentile(abs_gradients, 95)) if abs_gradients.size else 0.0
    return {
        **_window_metadata(window),
        "p2p": float(np.ptp(signal)),
        "std": float(np.std(signal)),
        "variance": float(np.var(signal)),
        "max_abs": float(np.max(np.abs(signal))),
        "energy": float(np.mean(signal**2)),
        "max_abs_gradient": max_abs_gradient,
        "mean_abs_gradient": mean_abs_gradient,
        "gradient_p95": gradient_p95,
    }


def _window_metadata(window: dict) -> dict:
    return {
        "window_id": int(window["window_id"]),
        "start_sample": int(window["start_sample"]),
        "end_sample": int(window["end_sample"]),
        "start_time": window["start_time"],
        "end_time": window["end_time"],
        "center_time": window["center_time"],
        "center_time_minutes": float(window["center_time_minutes"]),
    }


def _artifact_thresholds(artifact_df: pd.DataFrame) -> dict:
    return {
        "p2p_threshold": _configured_artifact_threshold("peak_to_peak_threshold", artifact_df["p2p"]),
        "std_threshold": _configured_artifact_threshold("std_threshold", artifact_df["std"]),
        "variance_threshold": _configured_artifact_threshold("variance_threshold", artifact_df["variance"]),
        "max_abs_threshold": _configured_artifact_threshold("absolute_amplitude_threshold", artifact_df["max_abs"]),
        "energy_threshold": _configured_artifact_threshold("energy_threshold", artifact_df["energy"]),
        "gradient_threshold": _configured_artifact_threshold("gradient_threshold", artifact_df["max_abs_gradient"]),
    }


def _configured_artifact_threshold(config_key: str, values: pd.Series | np.ndarray) -> float:
    configured = ARTIFACT_CONFIG.get(config_key)
    if configured is not None:
        return float(configured)
    return _robust_threshold(values)


def _robust_threshold(values: pd.Series | np.ndarray, factor: float = float(ARTIFACT_CONFIG["mad_factor"])) -> float:
    values = np.asarray(values, dtype=float)
    med = float(np.nanmedian(values))
    mad = float(np.nanmedian(np.abs(values - med)))
    return med + factor * 1.4826 * mad


def _bandpower(freqs: np.ndarray, psd: np.ndarray, band: tuple[float, float]) -> float:
    low, high = band
    mask = (freqs >= low) & (freqs < high)
    if np.sum(mask) < 2:
        return 0.0
    return float(trapezoid(psd[mask], freqs[mask]))


def _spectral_entropy(psd: np.ndarray) -> float:
    total = float(np.sum(psd))
    if total <= EPS:
        return 0.0
    p = psd / total
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)) / (np.log2(len(p)) if len(p) > 1 else 1.0))


def _baseline_normalize(features_df: pd.DataFrame, baseline_minutes: float) -> tuple[pd.DataFrame, dict]:
    df = features_df.copy()
    baseline_start = df["start_time"].min()
    baseline_end = baseline_start + pd.Timedelta(minutes=baseline_minutes)
    baseline_df = df[(df["start_time"] >= baseline_start) & (df["start_time"] <= baseline_end)].copy()
    if baseline_df.empty:
        baseline_df = df.head(30).copy()

    df["baseline_window"] = df["window_id"].isin(baseline_df["window_id"])

    normalized = []
    for feature in LOAD_FEATURES:
        mean = float(baseline_df[feature].mean())
        std = float(baseline_df[feature].std())
        if not np.isfinite(std) or std == 0:
            std = EPS
        df[f"{feature}_z"] = (df[feature] - mean) / (std + EPS)
        normalized.append(feature)

    return df, {
        "baseline_windows": int(len(baseline_df)),
        "baseline_start": baseline_df["start_time"].min(),
        "baseline_end": baseline_df["end_time"].max(),
        "normalized_features": normalized,
        "normalization_method": (
            "Mean and standard deviation are computed only from baseline windows "
            "and then applied to all clean windows."
        ),
    }


def _assign_load_states(features_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = features_df.copy()
    score_col = "Cognitive_Load_Proxy_Score_Smoothed"
    if score_col not in df.columns:
        raise ValueError(f"Trend-Spalte fuer State-Zuweisung fehlt: {score_col}")

    elevated_threshold = float(ELEVATED_TREND_THRESHOLD)
    strong_threshold = float(STRONG_TREND_THRESHOLD)
    states = pd.Series("normal", index=df.index, dtype=object)
    states.loc[df[score_col] >= elevated_threshold] = "elevated"
    states.loc[df[score_col] >= strong_threshold] = "strong"
    states.loc[df[score_col].isna()] = np.nan
    if "artifact" in df.columns:
        states.loc[df["artifact"] == True] = "artifact"

    df["cognitive_load_state_raw"] = states
    df["cognitive_load_state_hysteresis"] = states
    df["cognitive_load_state"] = states

    baseline_scores = (
        df.loc[df["baseline_window"], score_col].dropna()
        if "baseline_window" in df.columns and df["baseline_window"].any()
        else df[score_col].dropna()
    )
    report = {
        "state_source_column": score_col,
        "state_assignment_method": "fixed_threshold_on_long_term_trend",
        "elevated_threshold": elevated_threshold,
        "strongly_elevated_threshold": strong_threshold,
        "baseline_trend_mean": float(baseline_scores.mean()) if not baseline_scores.empty else np.nan,
        "baseline_trend_std": float(baseline_scores.std()) if len(baseline_scores) > 1 else np.nan,
        "hysteresis_enabled": False,
        "refractory_enabled": False,
        "method_note": (
            "Strong states are assigned only when the long-term centered cognitive trend "
            "exceeds the configured threshold, never from raw 1-second fluctuations."
        ),
    }
    return df, report


def _handle_fig(fig: plt.Figure, path: Path, show: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    if show:
        _show_plot()
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Main EEG pipeline for IDUN/Guardian CSV files with optional external workload validation."
    )
    parser.add_argument(
        "csv_path",
        nargs="?",
        default=None,
        help="CSV-Datei. Wenn leer, wird die erste CSV aus data/raw/ genutzt.",
    )
    parser.add_argument("--output-dir", default=None, help="Optionaler Output-Basisordner.")
    parser.add_argument("--prefix", default=None, help="Prefix fuer Exportdateien.")
    parser.add_argument("--baseline-minutes", type=float, default=BASELINE_MINUTES, help="Baseline-Laenge ab Aufnahmebeginn.")
    parser.add_argument("--rolling-windows", type=int, default=ROLLING_WINDOWS, help="Rolling-Mean-Fenster fuer den Proxy Score.")
    parser.add_argument("--show-plots", action="store_true", help="Plots zusaetzlich anzeigen.")
    parser.add_argument("--live", action="store_true", help="CSV-Datei live beobachten und bei neuen Daten erneut verarbeiten.")
    parser.add_argument(
        "--live-interval-seconds",
        type=float,
        default=10.0,
        help="Wartezeit zwischen Live-Pruefungen.",
    )
    parser.add_argument(
        "--live-min-new-rows",
        type=int,
        default=250,
        help="Mindestanzahl neuer CSV-Zeilen bis zur naechsten Live-Verarbeitung.",
    )
    parser.add_argument(
        "--live-max-runs",
        type=int,
        default=None,
        help="Optional: Live-Modus nach N Verarbeitungsläufen beenden.",
    )
    parser.add_argument(
        "--live-api-url",
        default=None,
        help="HTTP JSON API endpoint fuer Live-EEG-Daten. Wenn gesetzt, wird API-Live-Modus verwendet.",
    )
    parser.add_argument(
        "--live-api-key-env",
        default="IDUN_API_KEY",
        help="Name der Umgebungsvariable mit dem API key.",
    )
    parser.add_argument(
        "--live-api-auth-header",
        default="Authorization",
        help="HTTP Header fuer den API key.",
    )
    parser.add_argument(
        "--live-api-auth-scheme",
        default="Bearer",
        help="Auth-Schema vor dem API key, z.B. Bearer. Leerstring fuer direkten Header-Wert.",
    )
    parser.add_argument(
        "--live-api-data-path",
        default="data",
        help="Dotted JSON path zur Sample-Liste im API-Payload, z.B. data oder result.samples.",
    )
    parser.add_argument(
        "--live-api-timestamp-field",
        default="timestamp",
        help="Feldname des Zeitstempels pro API-Sample.",
    )
    parser.add_argument(
        "--live-api-signal-field",
        default="ch1",
        help="Feldname des EEG-Signals pro API-Sample.",
    )
    parser.add_argument(
        "--live-output-json",
        default=None,
        help="JSON-Datei fuer Live-Messungs-Snapshots.",
    )
    parser.add_argument("--no-external-score", action="store_true", help="Externe Score-Validierung deaktivieren.")
    parser.add_argument("--external-score-column", default=EXTERNAL_SCORE_COLUMN, help="Name der externen Score-Spalte.")
    parser.add_argument(
        "--external-score-type",
        default=EXTERNAL_SCORE_TYPE,
        choices=["continuous", "binary"],
        help="Typ des externen Scores.",
    )
    parser.add_argument(
        "--high-workload-threshold",
        type=float,
        default=HIGH_WORKLOAD_THRESHOLD,
        help="Schwelle fuer high_workload beim externen Score.",
    )
    return parser.parse_args()


def main() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict] | None:
    args = parse_args()
    if args.live_api_url:
        return run_live_api_eeg_pipeline(
            api_url=args.live_api_url,
            output_dir=args.output_dir,
            prefix=args.prefix,
            baseline_minutes=args.baseline_minutes,
            rolling_windows=args.rolling_windows,
            show_plots=args.show_plots,
            use_external_score=not args.no_external_score,
            external_score_column=args.external_score_column,
            external_score_type=args.external_score_type,
            high_workload_threshold=args.high_workload_threshold,
            poll_interval_seconds=args.live_interval_seconds,
            min_new_rows=args.live_min_new_rows,
            max_runs=args.live_max_runs,
            api_key_env=args.live_api_key_env,
            api_auth_header=args.live_api_auth_header,
            api_auth_scheme=args.live_api_auth_scheme,
            api_data_path=args.live_api_data_path,
            api_timestamp_field=args.live_api_timestamp_field,
            api_signal_field=args.live_api_signal_field,
            output_json=args.live_output_json,
        )
    if args.live:
        return run_live_eeg_pipeline(
            csv_path=args.csv_path,
            output_dir=args.output_dir,
            prefix=args.prefix,
            baseline_minutes=args.baseline_minutes,
            rolling_windows=args.rolling_windows,
            show_plots=args.show_plots,
            use_external_score=not args.no_external_score,
            external_score_column=args.external_score_column,
            external_score_type=args.external_score_type,
            high_workload_threshold=args.high_workload_threshold,
            poll_interval_seconds=args.live_interval_seconds,
            min_new_rows=args.live_min_new_rows,
            max_runs=args.live_max_runs,
        )
    return run_ordered_eeg_pipeline(
        csv_path=args.csv_path,
        output_dir=args.output_dir,
        prefix=args.prefix,
        baseline_minutes=args.baseline_minutes,
        rolling_windows=args.rolling_windows,
        show_plots=args.show_plots,
        use_external_score=not args.no_external_score,
        external_score_column=args.external_score_column,
        external_score_type=args.external_score_type,
        high_workload_threshold=args.high_workload_threshold,
    )


if __name__ == "__main__":
    main()
