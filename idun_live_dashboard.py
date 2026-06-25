from __future__ import annotations

import argparse
import asyncio
import importlib.util
import os
import queue
import threading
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
    parser = argparse.ArgumentParser(description="IDUN Guardian live EEG dashboard.")
    parser.add_argument("--token-env", default="IDUN_API_TOKEN", help="Umgebungsvariable mit dem IDUN API token.")
    parser.add_argument("--device-address", default=None, help="Optional: Bluetooth/MAC device address.")
    parser.add_argument("--recording-seconds", type=int, default=36000, help="Aufnahmedauer fuer SDK recording.")
    parser.add_argument("--poll-seconds", type=float, default=0.5, help="Dashboard refresh interval.")
    parser.add_argument("--plot-window-seconds", type=float, default=20.0, help="Raw-Plot-Zeitfenster.")
    parser.add_argument("--pipeline-seconds", type=float, default=30.0, help="Intervall fuer volle Pipeline-Exports.")
    parser.add_argument("--min-pipeline-samples", type=int, default=40000, help="Mindestanzahl Samples fuer Pipeline.")
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT), help="Output-Basisordner.")
    parser.add_argument("--prefix", default="idun_live", help="Prefix fuer Pipeline-Exports.")
    parser.add_argument("--no-external-score", action="store_true", help="Externe Score-Validierung deaktivieren.")
    parser.add_argument("--debug", action="store_true", help="IDUN SDK debug mode.")
    return parser.parse_args()


def _session_default(key: str, value) -> None:
    if key not in st.session_state:
        st.session_state[key] = value


def _extract_raw_eeg_samples(message) -> list[dict]:
    if not isinstance(message, dict):
        return []
    raw_eeg = message.get("raw_eeg", [])
    if not isinstance(raw_eeg, list):
        return []
    rows = []
    for sample in raw_eeg:
        if not isinstance(sample, dict):
            continue
        if "timestamp" in sample and "ch1" in sample:
            rows.append({"timestamp": sample["timestamp"], "ch1": sample["ch1"]})
    return rows


def _start_idun_thread(args: argparse.Namespace, sample_queue: queue.Queue, status_queue: queue.Queue) -> threading.Thread:
    def run_sdk() -> None:
        try:
            from idun_guardian_sdk import GuardianClient
        except Exception as exc:
            status_queue.put(("error", f"idun-guardian-sdk konnte nicht importiert werden: {exc}"))
            return

        token = os.getenv(args.token_env)
        if not token:
            status_queue.put(("error", f"Umgebungsvariable fehlt: {args.token_env}"))
            return

        def handler(event) -> None:
            message = getattr(event, "message", event)
            rows = _extract_raw_eeg_samples(message)
            for row in rows:
                sample_queue.put(row)
            if rows:
                status_queue.put(("samples", len(rows)))

        async def run_recording() -> None:
            kwargs = {"api_token": token, "debug": bool(args.debug)}
            if args.device_address:
                kwargs["address"] = args.device_address
            client = GuardianClient(**kwargs)
            client.subscribe_live_insights(raw_eeg=True, filtered_eeg=False, imu=False, handler=handler)
            status_queue.put(("status", "IDUN recording started"))
            await client.start_recording(recording_timer=int(args.recording_seconds), led_sleep=False)

        try:
            asyncio.run(run_recording())
            status_queue.put(("status", "IDUN recording finished"))
        except Exception as exc:
            status_queue.put(("error", str(exc)))

    thread = threading.Thread(target=run_sdk, daemon=True)
    thread.start()
    return thread


def _drain_samples(sample_queue: queue.Queue) -> pd.DataFrame:
    rows = []
    while True:
        try:
            rows.append(sample_queue.get_nowait())
        except queue.Empty:
            break
    if not rows:
        return pd.DataFrame(columns=["timestamp", "ch1"])
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
    df["ch1"] = pd.to_numeric(df["ch1"], errors="coerce")
    return df.dropna(subset=["timestamp", "ch1"])


def _drain_status(status_queue: queue.Queue) -> tuple[str | None, str | None, int]:
    status = None
    error = None
    sample_count = 0
    while True:
        try:
            kind, value = status_queue.get_nowait()
        except queue.Empty:
            break
        if kind == "error":
            error = str(value)
        elif kind == "status":
            status = str(value)
        elif kind == "samples":
            sample_count += int(value)
    return status, error, sample_count


def _run_pipeline_if_ready(args: argparse.Namespace, buffer: pd.DataFrame) -> None:
    now = time.time()
    if len(buffer) < int(args.min_pipeline_samples):
        return
    if now - float(st.session_state.last_pipeline_at) < float(args.pipeline_seconds):
        return

    _, artifact_df, features_df, summary = pipeline.run_ordered_eeg_pipeline(
        raw_df=buffer,
        output_dir=Path(args.output_dir),
        prefix=args.prefix,
        use_external_score=not args.no_external_score,
    )
    clean = features_df[features_df["artifact"] == False].copy()
    latest = clean.sort_values("window_id").tail(1)
    latest_row = latest.iloc[0].to_dict() if not latest.empty else {}
    st.session_state.last_measurement = {
        "state": latest_row.get("cognitive_load_state", "n/a"),
        "score": pipeline._json_safe_scalar(latest_row.get("Cognitive_Load_Proxy_Score_Smoothed")),
        "artifact_windows": int(artifact_df["artifact"].sum()) if not artifact_df.empty else 0,
        "total_windows": int(len(artifact_df)),
        "exports": summary.get("exports", {}),
    }
    st.session_state.last_pipeline_at = now


def main() -> None:
    args = parse_args()
    st.set_page_config(page_title="IDUN Live EEG", layout="wide")
    st.title("IDUN Guardian Live EEG")

    _session_default("sample_queue", queue.Queue())
    _session_default("status_queue", queue.Queue())
    _session_default("thread", None)
    _session_default("buffer", pd.DataFrame(columns=["timestamp", "ch1"]))
    _session_default("last_status", "not started")
    _session_default("last_error", None)
    _session_default("last_new_samples", 0)
    _session_default("last_pipeline_at", 0.0)
    _session_default("last_measurement", {})

    if st.session_state.thread is None or not st.session_state.thread.is_alive():
        st.session_state.thread = _start_idun_thread(args, st.session_state.sample_queue, st.session_state.status_queue)

    incoming = _drain_samples(st.session_state.sample_queue)
    if not incoming.empty:
        st.session_state.buffer = pipeline._merge_live_api_samples(st.session_state.buffer, incoming)

    status, error, sample_count = _drain_status(st.session_state.status_queue)
    if status:
        st.session_state.last_status = status
    if error:
        st.session_state.last_error = error
    st.session_state.last_new_samples = sample_count

    buffer = st.session_state.buffer.copy()
    try:
        _run_pipeline_if_ready(args, buffer)
    except Exception as exc:
        st.session_state.last_error = str(exc)

    cols = st.columns(5)
    cols[0].metric("Samples", f"{len(buffer):,}")
    cols[1].metric("New Samples", st.session_state.last_new_samples)
    cols[2].metric("SDK Status", st.session_state.last_status)
    cols[3].metric("State", st.session_state.last_measurement.get("state", "n/a"))
    cols[4].metric("Score", st.session_state.last_measurement.get("score", "n/a"))

    if st.session_state.last_error:
        st.error(st.session_state.last_error)

    if buffer.empty:
        st.info("Cihazdan raw_eeg sample bekleniyor. Cihaz bagli, sarjli ve recording baslatilabilir durumda olmali.")
    else:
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

    st.caption(f"Outputs: {Path(args.output_dir) / 'data'}")
    time.sleep(max(float(args.poll_seconds), 0.2))
    if hasattr(st, "rerun"):
        st.rerun()
    else:
        st.experimental_rerun()


if __name__ == "__main__":
    main()
