from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
PIPELINE_PATH = PROJECT_ROOT / "01_ordered_eeg_pipeline.py"


def _load_pipeline_module():
    spec = importlib.util.spec_from_file_location("ordered_eeg_pipeline", PIPELINE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Pipeline konnte nicht geladen werden: {PIPELINE_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pipeline = _load_pipeline_module()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live EEG dashboard without CSV buffering.")
    parser.add_argument("--api-url", required=True, help="HTTP JSON API endpoint fuer Live-EEG-Daten.")
    parser.add_argument("--api-key-env", default="IDUN_API_KEY", help="Umgebungsvariable mit dem API key.")
    parser.add_argument("--api-auth-header", default="Authorization", help="HTTP Header fuer den API key.")
    parser.add_argument("--api-auth-scheme", default="Bearer", help="Auth-Schema, z.B. Bearer.")
    parser.add_argument("--api-data-path", default="data", help="Dotted JSON path zur Sample-Liste.")
    parser.add_argument("--api-timestamp-field", default="timestamp", help="Timestamp-Feld im API-Sample.")
    parser.add_argument("--api-signal-field", default="ch1", help="EEG-Signalfeld im API-Sample.")
    parser.add_argument("--poll-seconds", type=float, default=1.0, help="API-Abfrageintervall.")
    parser.add_argument("--plot-window-seconds", type=float, default=20.0, help="Raw-Plot-Zeitfenster.")
    parser.add_argument("--pipeline-seconds", type=float, default=30.0, help="Intervall fuer volle Pipeline-Exports.")
    parser.add_argument("--min-pipeline-samples", type=int, default=40000, help="Mindestanzahl Samples fuer Pipeline.")
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT), help="Output-Basisordner.")
    parser.add_argument("--prefix", default="api_live", help="Prefix fuer Pipeline-Exports.")
    parser.add_argument("--output-json", default="outputs/live_measurements.json", help="Live-Messungs-JSON.")
    parser.add_argument("--no-external-score", action="store_true", help="Externe Score-Validierung deaktivieren.")
    return parser.parse_args()


def _session_default(key: str, value) -> None:
    if key not in st.session_state:
        st.session_state[key] = value


def _append_json(path: Path, measurement: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        try:
            values = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(values, list):
                values = [values]
        except json.JSONDecodeError:
            values = []
    else:
        values = []
    values.append(measurement)
    path.write_text(json.dumps(values, indent=2, default=pipeline._json_default), encoding="utf-8")


def _latest_measurement(features_df: pd.DataFrame, artifact_df: pd.DataFrame, summary: dict) -> dict:
    clean = features_df[features_df["artifact"] == False].copy()
    latest = clean.sort_values("window_id").tail(1)
    if latest.empty:
        latest_row = {}
    else:
        latest_row = latest.iloc[0].to_dict()
    return {
        "measurement_time": pd.Timestamp.utcnow().isoformat(),
        "source": "streamlit_api_live",
        "pipeline_ran": True,
        "total_windows": int(len(artifact_df)),
        "artifact_windows": int(artifact_df["artifact"].sum()) if not artifact_df.empty else 0,
        "latest_window_id": int(latest_row["window_id"]) if "window_id" in latest_row else None,
        "latest_center_time": str(latest_row.get("center_time")) if latest_row else None,
        "latest_cognitive_load_score": pipeline._json_safe_scalar(latest_row.get("Cognitive_Load_Proxy_Score")),
        "latest_cognitive_load_score_smoothed": pipeline._json_safe_scalar(
            latest_row.get("Cognitive_Load_Proxy_Score_Smoothed")
        ),
        "latest_cognitive_load_state": latest_row.get("cognitive_load_state"),
        "exports": summary.get("exports", {}),
    }


def _fetch_samples(args: argparse.Namespace) -> pd.DataFrame:
    records = pipeline._fetch_live_api_records(
        api_url=args.api_url,
        api_key_env=args.api_key_env,
        api_auth_header=args.api_auth_header,
        api_auth_scheme=args.api_auth_scheme,
        api_data_path=args.api_data_path,
    )
    return pipeline._api_records_to_eeg_dataframe(
        records,
        timestamp_field=args.api_timestamp_field,
        signal_field=args.api_signal_field,
    )


def main() -> None:
    args = parse_args()
    st.set_page_config(page_title="Live EEG", layout="wide")
    st.title("Live EEG Monitor")

    _session_default("buffer", pd.DataFrame(columns=["timestamp", "ch1"]))
    _session_default("last_pipeline_at", 0.0)
    _session_default("last_measurement", {})
    _session_default("last_error", None)
    _session_default("last_fetch_at", None)
    _session_default("last_incoming_rows", 0)

    try:
        incoming = _fetch_samples(args)
        st.session_state.buffer = pipeline._merge_live_api_samples(st.session_state.buffer, incoming)
        st.session_state.last_fetch_at = pd.Timestamp.utcnow().isoformat()
        st.session_state.last_incoming_rows = int(len(incoming))
        st.session_state.last_error = None
    except Exception as exc:
        st.session_state.last_error = str(exc)
        st.session_state.last_incoming_rows = 0

    buffer = st.session_state.buffer.copy()
    output_base = Path(args.output_dir)
    output_json = Path(args.output_json)
    if not output_json.is_absolute():
        output_json = output_base / output_json

    now = time.time()
    should_run_pipeline = (
        len(buffer) >= int(args.min_pipeline_samples)
        and now - float(st.session_state.last_pipeline_at) >= float(args.pipeline_seconds)
    )

    if should_run_pipeline:
        try:
            _, artifact_df, features_df, summary = pipeline.run_ordered_eeg_pipeline(
                raw_df=buffer,
                output_dir=output_base,
                prefix=args.prefix,
                use_external_score=not args.no_external_score,
            )
            measurement = _latest_measurement(features_df, artifact_df, summary)
            _append_json(output_json, measurement)
            st.session_state.last_measurement = measurement
            st.session_state.last_pipeline_at = now
            st.session_state.last_error = None
        except Exception as exc:
            st.session_state.last_error = str(exc)

    st.subheader("Live Raw Signal")
    metric_cols = st.columns(5)
    metric_cols[0].metric("Samples", f"{len(buffer):,}")
    metric_cols[1].metric("New Samples", st.session_state.last_incoming_rows)
    metric_cols[2].metric("Last Fetch", st.session_state.last_fetch_at or "n/a")
    metric_cols[3].metric("State", st.session_state.last_measurement.get("latest_cognitive_load_state", "n/a"))
    metric_cols[4].metric(
        "Score",
        st.session_state.last_measurement.get("latest_cognitive_load_score_smoothed", "n/a"),
    )

    if st.session_state.last_error:
        st.error(st.session_state.last_error)
        st.info(
            "Kontrolliere API URL, API key, --api-data-path, --api-timestamp-field "
            "und --api-signal-field. Wenn API direkt eine Liste liefert, nutze --api-data-path $."
        )

    if not buffer.empty:
        plot_df = buffer.copy()
        timestamp_seconds = pd.to_numeric(plot_df["timestamp"], errors="coerce")
        unit_divisor = 1000.0 if float(timestamp_seconds.median()) > 1e11 else 1.0
        plot_df["time_seconds"] = timestamp_seconds / unit_divisor
        latest_time = float(plot_df["time_seconds"].max())
        plot_df = plot_df[plot_df["time_seconds"] >= latest_time - float(args.plot_window_seconds)]
        plot_df["seconds_from_now"] = plot_df["time_seconds"] - latest_time
        st.line_chart(plot_df.set_index("seconds_from_now")["ch1"], height=420)
        with st.expander("Latest samples"):
            st.dataframe(plot_df.tail(20), use_container_width=True)
    else:
        st.info("Noch keine Samples empfangen. Sobald die API Samples liefert, erscheint hier die Live-Kurve.")

    st.caption(f"Outputs: {output_base / 'data'} | JSON: {output_json}")
    time.sleep(max(float(args.poll_seconds), 0.2))
    if hasattr(st, "rerun"):
        st.rerun()
    else:
        st.experimental_rerun()


if __name__ == "__main__":
    main()
