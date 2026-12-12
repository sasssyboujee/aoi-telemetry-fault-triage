from __future__ import annotations

import io
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from PIL import Image

load_dotenv()

st.set_page_config(
    page_title="KLA AOI & Telemetry Fault-Triage Console",
    page_icon="🔬",
    layout="wide",
)

ROOT_DIR = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT_DIR / "outputs" / "runs"


def _list_local_runs() -> list[str]:
    if not RUNS_DIR.exists():
        return []
    return sorted(
        [p.name for p in RUNS_DIR.iterdir() if p.is_dir() and (p / "inspection_events.ndjson").exists()],
        reverse=True,
    )


@st.cache_data(ttl=300)
def _load_local_run(run_name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    run_path = RUNS_DIR / run_name
    ev_lines = (run_path / "inspection_events.ndjson").read_text(encoding="utf-8").splitlines()
    events_df = pd.DataFrame([json.loads(l) for l in ev_lines if l.strip()])

    tr_path = run_path / "fault_triage_reports.ndjson"
    if tr_path.exists():
        tr_lines = tr_path.read_text(encoding="utf-8").splitlines()
        triage_df = pd.DataFrame([json.loads(l) for l in tr_lines if l.strip()])
    else:
        triage_df = pd.DataFrame()
    return events_df, triage_df


@st.cache_data(ttl=300)
def _load_bq_runs(project_id: str, dataset_id: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    from google.cloud import bigquery

    client = bigquery.Client(project=project_id)
    events_df = client.query(
        f"SELECT * FROM `{project_id}.{dataset_id}.inspection_events` ORDER BY ingested_at DESC LIMIT 2000"
    ).to_dataframe()
    triage_df = client.query(
        f"SELECT * FROM `{project_id}.{dataset_id}.fault_triage_reports` ORDER BY triage_timestamp DESC LIMIT 2000"
    ).to_dataframe()
    return events_df, triage_df


@st.cache_data(ttl=300)
def _download_gcs_bytes(gcs_uri: str, project_id: str) -> bytes | None:
    if not gcs_uri or not isinstance(gcs_uri, str) or not gcs_uri.startswith("gs://"):
        return None
    from google.cloud import storage

    without_scheme = gcs_uri[5:]
    bucket_name, _, blob_path = without_scheme.partition("/")
    if not bucket_name or not blob_path:
        return None
    client = storage.Client(project=project_id or None)
    blob = client.bucket(bucket_name).blob(blob_path)
    if not blob.exists():
        return None
    return blob.download_as_bytes()


def _as_list(val: object) -> list[str]:
    if val is None:
        return []
    if isinstance(val, (list, tuple, np.ndarray)):
        return [str(x) for x in val]
    return [str(val)]


def _classify_die_status(row: pd.Series, triage_map: dict[str, dict]) -> str:
    if bool(row["overall_pass"]):
        return "PASS"
    tr = triage_map.get(row["event_id"])
    if tr and tr.get("is_tool_induced_false_defect"):
        return "TOOL_EXCURSION"
    if not bool(row["electrical_motion_gate_pass"]) or not bool(row["optical_gate_pass"]):
        return "TOOL_EXCURSION"
    return "TRUE_DEFECT"


def main() -> None:
    st.title("KLA Optical Inspection & Electromechanical Fault-Triage Console")
    st.caption(
        "Deterministic 2-axis stage/electrical/optical metrology + ONNX edge vision + Gemini 3.5 Flash multimodal triage"
    )

    gcp_project = os.getenv("GCP_PROJECT_ID", "").strip()
    bq_dataset = os.getenv("BQ_DATASET", "kla_aoi_telemetry").strip()
    local_runs = _list_local_runs()

    with st.sidebar:
        st.header("Telemetry Source")
        backend_options = []
        if gcp_project:
            backend_options.append("Google Cloud BigQuery")
        if local_runs or not backend_options:
            backend_options.append("Local Run Archive")
        default_idx = 0 if (gcp_project and not local_runs) else (len(backend_options) - 1)
        backend = st.radio("Data Backend", backend_options, index=default_idx)

        selected_run = None
        if backend == "Local Run Archive":
            if not local_runs:
                st.warning("No local runs found yet. Run `uv run python scripts/run_demo_batch.py --dies 25`.")
                st.stop()
            selected_run = st.selectbox("Select Inspection Run", local_runs)
        else:
            st.info(f"Connected to `{gcp_project}.{bq_dataset}` (TTL 300s cache)")

    if backend == "Local Run Archive" and selected_run:
        events_df, triage_df = _load_local_run(selected_run)
        run_dir = RUNS_DIR / selected_run
    else:
        events_df, triage_df = _load_bq_runs(gcp_project, bq_dataset)
        if "run_id" in events_df.columns and not events_df.empty:
            run_ids = sorted(events_df["run_id"].unique().tolist(), reverse=True)
            chosen_id = st.sidebar.selectbox("Run ID", run_ids)
            events_df = events_df[events_df["run_id"] == chosen_id]
        run_dir = None

    if events_df.empty:
        st.info("Selected run contains 0 events.")
        st.stop()

    triage_map: dict[str, dict] = {}
    if not triage_df.empty and "event_id" in triage_df.columns:
        for _, trow in triage_df.iterrows():
            triage_map[str(trow["event_id"])] = trow.to_dict()

    events_df = events_df.copy()
    events_df["die_status"] = events_df.apply(lambda r: _classify_die_status(r, triage_map), axis=1)

    total_dies = len(events_df)
    pass_cnt = int((events_df["die_status"] == "PASS").sum())
    defect_cnt = int((events_df["die_status"] == "TRUE_DEFECT").sum())
    excursion_cnt = int((events_df["die_status"] == "TOOL_EXCURSION").sum())
    yield_pct = 100.0 * pass_cnt / max(1, total_dies)
    true_yield_pct = 100.0 * (pass_cnt + excursion_cnt) / max(1, total_dies)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Dies Inspected", total_dies)
    c2.metric("Raw Pass Yield", f"{yield_pct:.1f}%")
    c3.metric("True Substrate Yield (Excl. Tool Faults)", f"{true_yield_pct:.1f}%")
    c4.metric("True Surface Defects", defect_cnt)
    c5.metric("Tool-Induced Excursions", excursion_cnt)

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. Wafer Die-Grid Yield Map",
            "2. Virtual Oscilloscope & Metrology",
            "3. Optical Frames & Gemini Triage",
            "4. 3-Sigma Repeatability & Cp/Cpk",
        ]
    )

    with tab1:
        st.subheader("Aggregated Wafer Die-Grid Yield & Excursion Map")
        max_r = int(events_df["die_row"].max()) + 1
        max_c = int(events_df["die_col"].max()) + 1
        color_code = {"PASS": 1, "TRUE_DEFECT": 2, "TOOL_EXCURSION": 3}
        grid = np.zeros((max_r, max_c), dtype=int)
        for _, r in events_df.iterrows():
            grid[int(r["die_row"]), int(r["die_col"])] = color_code.get(r["die_status"], 0)

        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        cmap = plt.matplotlib.colors.ListedColormap(["#f0f2f6", "#2ca02c", "#d62728", "#ff7f0e"])
        ax.imshow(grid, cmap=cmap, vmin=0, vmax=3)
        for r_idx in range(max_r):
            for c_idx in range(max_c):
                sub = events_df[(events_df["die_row"] == r_idx) & (events_df["die_col"] == c_idx)]
                if not sub.empty:
                    st_lbl = sub.iloc[0]["die_status"]
                    short = {"PASS": "OK", "TRUE_DEFECT": "DEF", "TOOL_EXCURSION": "HW"}[st_lbl]
                    ax.text(c_idx, r_idx, short, ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        ax.set_xlabel("Die Column")
        ax.set_ylabel("Die Row")
        ax.set_title("Green=PASS | Red=True Surface Defect | Orange=Tool-Induced Excursion")
        st.pyplot(fig, use_container_width=False)
        plt.close(fig)

        st.dataframe(
            events_df[
                [
                    "event_id",
                    "die_row",
                    "die_col",
                    "dataset_source",
                    "die_status",
                    "pos_err_norm_um",
                    "peak_motor_current_ma",
                    "mean_led_current_ma",
                    "mean_luma",
                    "laplacian_sharpness",
                    "top_defect_class",
                ]
            ],
            use_container_width=True,
        )

    with tab2:
        st.subheader("50 Hz Bench Virtual Oscilloscope & Deterministic Gate Margins")
        chosen_eid = st.selectbox("Select Event for Oscilloscope Trace", events_df["event_id"].tolist())
        sel_row = events_df[events_df["event_id"] == chosen_eid].iloc[0]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Pos Error (spec <= 25 um)", f"{sel_row['pos_err_norm_um']:.1f} um")
        m2.metric("Peak Motor Current (<= 900 mA)", f"{sel_row['peak_motor_current_ma']:.1f} mA")
        m3.metric("Min 12V Bus (>= 11.5 V)", f"{sel_row['min_bus_voltage_v']:.3f} V")
        m4.metric("LED Current (>= 160 mA)", f"{sel_row['mean_led_current_ma']:.1f} mA")

        tdf = None
        if run_dir and (run_dir / "telemetry" / f"{chosen_eid}.csv").exists():
            tdf = pd.read_csv(run_dir / "telemetry" / f"{chosen_eid}.csv")
        elif pd.notna(sel_row.get("gcs_telemetry_csv_uri")):
            raw_csv = _download_gcs_bytes(str(sel_row["gcs_telemetry_csv_uri"]), gcp_project)
            if raw_csv:
                tdf = pd.read_csv(io.BytesIO(raw_csv))

        if tdf is not None and not tdf.empty:
            tdf["pos_err_norm_um"] = np.hypot(tdf["pos_err_x_um"], tdf["pos_err_y_um"])
            st.line_chart(tdf.set_index("timestamp_ms")[["pos_err_norm_um"]], height=200)
            st.line_chart(tdf.set_index("timestamp_ms")[["motor_current_ma", "led_current_ma"]], height=220)
            st.line_chart(tdf.set_index("timestamp_ms")[["bus_voltage_v"]], height=180)
        elif run_dir and (run_dir / "scope_plots" / f"{chosen_eid}_scope.png").exists():
            st.image(str(run_dir / "scope_plots" / f"{chosen_eid}_scope.png"))
        else:
            st.info("Per-sample 50 Hz CSV traces are archived for failed dies only (cost guardrail).")

    with tab3:
        st.subheader("Optical Inspection & Multimodal Fault-Triage Reports")
        failed_events = events_df[events_df["overall_pass"] == False]  # noqa: E712
        if failed_events.empty:
            st.success("All dies in this run passed all gates.")
        else:
            fail_eid = st.selectbox("Select Failed Event", failed_events["event_id"].tolist())
            f_row = failed_events[failed_events["event_id"] == fail_eid].iloc[0]

            col_a, col_b = st.columns(2)
            if run_dir:
                cap_p = run_dir / "images" / f"{fail_eid}_captured.png"
                ovl_p = run_dir / "overlays" / f"{fail_eid}_overlay.png"
                if cap_p.exists():
                    col_a.image(Image.open(cap_p), caption="Captured Frame", use_container_width=True)
                if ovl_p.exists():
                    col_b.image(Image.open(ovl_p), caption="Aligned Diff / ONNX Overlay", use_container_width=True)
            else:
                if pd.notna(f_row.get("gcs_image_uri")):
                    cap_bytes = _download_gcs_bytes(str(f_row["gcs_image_uri"]), gcp_project)
                    if cap_bytes:
                        col_a.image(Image.open(io.BytesIO(cap_bytes)), caption="Captured Frame (GCS)", use_container_width=True)
                if pd.notna(f_row.get("gcs_overlay_uri")):
                    ovl_bytes = _download_gcs_bytes(str(f_row["gcs_overlay_uri"]), gcp_project)
                    if ovl_bytes:
                        col_b.image(Image.open(io.BytesIO(ovl_bytes)), caption="Aligned Diff / ONNX Overlay (GCS)", use_container_width=True)

            tr = triage_map.get(fail_eid)
            if tr:
                st.markdown(
                    f"**Root Cause:** `{tr['root_cause_category']}` | "
                    f"**Subsystem:** `{tr['target_subsystem']}` | "
                    f"**Severity:** `{tr['severity']}` | "
                    f"**Tool-Induced:** `{tr['is_tool_induced_false_defect']}` | "
                    f"**Model:** `{tr.get('gemini_model', 'N/A')}`"
                )
                c_left, c_right = st.columns(2)
                with c_left:
                    st.write("**Telemetry Evidence**")
                    for item in _as_list(tr.get("telemetry_evidence")):
                        st.write(f"- {item}")
                    st.write("**Visual Evidence**")
                    for item in _as_list(tr.get("visual_evidence")):
                        st.write(f"- {item}")
                with c_right:
                    st.write("**Recommended Corrective Actions**")
                    for step in _as_list(tr.get("recommended_corrective_actions")):
                        st.write(f"1. {step}")
            else:
                st.info("No triage record found for this event.")

    with tab4:
        st.subheader("Stage Positioning Repeatability & Process Capability (3-Sigma / Cpk)")
        nom_df = events_df[events_df["electrical_motion_gate_pass"] == True]  # noqa: E712
        if not nom_df.empty:
            errs = nom_df["pos_err_norm_um"].to_numpy(dtype=float)
            mean_e = float(np.mean(errs))
            std_e = float(np.std(errs, ddof=1)) if len(errs) > 1 else 0.0
            three_sigma = mean_e + 3.0 * std_e
            usl = 25.0
            cpk = (usl - mean_e) / (3.0 * std_e) if std_e > 1e-6 else 99.9

            k1, k2, k3 = st.columns(3)
            k1.metric("Nominal Mean Error", f"{mean_e:.2f} um")
            k2.metric("Nominal Mean + 3-Sigma", f"{three_sigma:.2f} um")
            k3.metric("Upper Process Capability (Cpk @ 25 um USL)", f"{cpk:.2f}")

            fig_h, ax_h = plt.subplots(figsize=(7, 3.5))
            ax_h.hist(errs, bins=15, color="#1f77b4", edgecolor="white", alpha=0.85)
            ax_h.axvline(usl, color="#d62728", linestyle="--", label="25 um USL")
            ax_h.set_xlabel("Positioning Error Norm (um)")
            ax_h.set_ylabel("Die Count")
            ax_h.legend()
            st.pyplot(fig_h, use_container_width=False)
            plt.close(fig_h)


if __name__ == "__main__":
    main()
