"""Main entry point:  python run.py  (Gradio web UI for RAID Simulator)."""
import os, shutil, tempfile
from dataclasses import dataclass, field
from pathlib import Path
import gradio as gr, pandas as pd
from modules import data_analysis, data_cleaning, visualization
from modules import raid_calculations as calc, raid_simulation as sim

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DISKS_DIR = os.path.join(PROJECT_ROOT, "virtual_disks")
BLOCK_DISKS_DIR = os.path.join(DISKS_DIR, "block_level")

PARAMETER_FIELDS = [
    ("num_disks", "Number of disks"), ("disk_size_gb", "Disk size (GB)"), ("rpm", "Disk RPM"),
    ("seek_ms", "Average seek time (ms)"), ("transfer_rate_mbps", "Transfer rate (MB/s)"),
    ("raid_level", "RAID level"), ("total_iops", "Total workload IOPS"), ("read_percent", "Read %"),
    ("strip_size_kb", "Block / strip size (KB)"), ("required_gb", "Required capacity (GB)"),
    ("sim_size", "Simulation data size (0 = all)"), ("sim_unit", "Simulation size unit")]
PARAMETER_KEYS = [key for key, _ in PARAMETER_FIELDS]

CHARTS = {
    "Usable capacity under each RAID": lambda session, params: visualization.plot_capacity_comparison(params["num_disks"], params["disk_size_gb"]),
    "Capacity breakdown": lambda session, params: visualization.plot_capacity_breakdown(params["num_disks"], params["disk_size_gb"], params["raid_level"]),
    "Space saved after cleaning": lambda session, params: visualization.plot_space_saved(session.cleaned.efficiency["original_size"], session.cleaned.efficiency["cleaned_size"]) if session.cleaned else None,
    "RAID level vs total time": lambda session, params: visualization.plot_raid_comparison(session.runs, "TotalTime_s"),
    "RAID level vs effective IOPS": lambda session, params: visualization.plot_raid_comparison(session.runs, "IOPS_effective"),
    "Data size vs time": lambda session, params: visualization.plot_time_vs_size(session.runs.to_dict("records"))}

@dataclass
class Session:
    dataset: object = None; cleaned: object = None; stripe_map: object = None
    runs: pd.DataFrame = field(default_factory=data_analysis.new_results_frame)
    log_lines: list = field(default_factory=list); recovery_lines: list = field(default_factory=list)

def validate_params(raw_values):
    params = dict(zip(PARAMETER_KEYS, raw_values))
    if any(value is None or value == "" for value in params.values()): raise gr.Error("Fill in every parameter.")
    try:
        for int_key in ("num_disks", "strip_size_kb"):
            if params[int_key] != int(params[int_key]): raise ValueError(f"{int_key} must be a whole number.")
            params[int_key] = int(params[int_key])
        calc.validate_params(params)
    except ValueError as error: raise gr.Error(str(error))
    return params

def build_comparison_table(session):
    before, after = data_cleaning.analyse(session.dataset.frame), (session.cleaned.after if session.cleaned else {})
    rows = [[label, before[key], after.get(key, "-")] for label, key in
            (("Rows", "rows"), ("Columns", "columns"), ("Missing", "missing_values"),
             ("Duplicates", "duplicate_rows"), ("Extra spaces", "extra_space_cells"), ("Inconsistent", "inconsistent_values"))]
    rows.append(["File size (B)", session.dataset.size_bytes, len(session.cleaned.data) if session.cleaned else "-"])
    if session.cleaned:
        eff = session.cleaned.efficiency
        ratio = f"{eff['compression_ratio']:.3f}" if eff["compression_ratio"] else "undefined"
        rows += [["Space saved (B)", "-", eff["space_saved"]], ["Saving %", "-", f"{eff['saving_percent']:.2f}"], ["Compression ratio", "-", ratio]]
    return pd.DataFrame(rows, columns=["Measure", "Before", "After"]).astype(str)

def disk_choices(session):
    if session.stripe_map is None: return gr.update(choices=[], value=[])
    failed = sim.missing_disks(session.stripe_map, BLOCK_DISKS_DIR)
    return gr.update(choices=[f"Disk {d}" + (" (FAILED)" if d in failed else "") for d in range(session.stripe_map.num_disks)], value=[])

def load_dataset(session, file_path):
    if not file_path: raise gr.Error("Choose a CSV or TXT file first.")
    try: dataset = data_cleaning.load_dataset(file_path)
    except (ValueError, OSError) as error: raise gr.Error(str(error))
    session.dataset, session.cleaned, session.stripe_map = dataset, None, None
    info = f"**{dataset.name}** — {dataset.size_bytes:,} B | {len(dataset.frame):,} rows | {len(dataset.frame.columns)} cols"
    return session, info, dataset.frame.head(5), build_comparison_table(session), "Dataset loaded."

def clean_dataset(session, strip_spaces, drop_missing, drop_duplicates, fix_types):
    if session.dataset is None: raise gr.Error("Load a dataset first.")
    session.cleaned = data_cleaning.clean_dataset(session.dataset, strip_spaces, drop_missing, drop_duplicates, fix_types)
    output_path = os.path.join(tempfile.gettempdir(), f"Cleaned_{session.dataset.name}")
    Path(output_path).write_bytes(session.cleaned.data)
    eff = session.cleaned.efficiency
    return session, session.cleaned.frame.head(5), build_comparison_table(session), output_path, f"Cleaned: {session.cleaned.after['rows']} rows, saved {eff['space_saved']} B ({eff['saving_percent']:.2f}%)."

def run_calculation(session, *raw_values):
    params = validate_params(raw_values)
    return calc.format_calculation(params, calc.calculate(params)), "Calculation finished."

def run_simulation(session, sim_mode, uploaded_files, *raw_values, progress=gr.Progress()):
    params = validate_params(raw_values)
    calc_metrics, lines = calc.calculate(params), []
    report_progress = lambda pct: progress(pct / 100)
    if sim_mode == "File-level":
        if not uploaded_files: raise gr.Error("Upload files for file-level mode.")
        sim_result, stripe_map = sim.run_file_simulation(uploaded_files, params, os.path.join(DISKS_DIR, "file_level"), lines.append, report_progress)
    else:
        if session.cleaned is None or session.cleaned.frame.empty: raise gr.Error("Load and clean a dataset first.")
        try: sim_bytes = sim.prepare_data(session.cleaned.data, params["strip_size_kb"], params["sim_size"], params["sim_unit"])
        except ValueError as error: raise gr.Error(str(error))
        sim_result, stripe_map = sim.run_block_simulation(sim_bytes, params, BLOCK_DISKS_DIR, lines.append, report_progress)
        session.stripe_map = stripe_map
    mode_tag = "file" if sim_mode == "File-level" else "block"
    session.runs = data_analysis.append_run(session.runs, data_analysis.make_run_record(sim_result, params, calc_metrics, mode_tag))
    log_text = "\n".join(lines[-100:])
    session.log_lines.append(log_text)
    status = f"Done in {sim_result['TotalTime_s']:.2f}s | {sim_result['Throughput_MBps']:.2f} MB/s | {sim_result['IOPS_effective']:.1f} IOPS"
    return session, log_text, status, session.runs, data_analysis.summary_table(session.runs), disk_choices(session)

def benchmark_all(session, *raw_values, progress=gr.Progress()):
    params = validate_params(raw_values)
    if session.cleaned is None or session.cleaned.frame.empty: raise gr.Error("Load and clean a dataset first.")
    try: sim_bytes = sim.prepare_data(session.cleaned.data, params["strip_size_kb"], params["sim_size"], params["sim_unit"])
    except ValueError as error: raise gr.Error(str(error))
    plans = []
    for level in calc.RAID_LEVELS:
        try: level_params = {**params, "raid_level": level}; plans.append((level_params, calc.calculate(level_params)))
        except ValueError: continue
    lines, done, total = [], 0, len(plans) * 4
    for level_params, calc_metrics in plans:
        for step in range(1, 5):
            sim_result, _ = sim.run_block_simulation(sim_bytes[:max(1, len(sim_bytes) * step // 4)], level_params, os.path.join(DISKS_DIR, "benchmark"))
            session.runs = data_analysis.append_run(session.runs, data_analysis.make_run_record(sim_result, level_params, calc_metrics))
            lines.append(f"{level_params['raid_level']}: {sim_result['DataSize_MB']:.3f} MB in {sim_result['TotalTime_s']:.3f}s")
            done += 1; progress(done / total)
    log_text = "\n".join(lines); session.log_lines.append(log_text)
    return session, log_text, f"Benchmark finished: {done} runs.", session.runs, data_analysis.summary_table(session.runs)

def fail_disks(session, selected_disks):
    if session.stripe_map is None or not selected_disks: raise gr.Error("Run block simulation and select disk(s) first.")
    for label in selected_disks:
        disk_id = int(label.split()[1])
        try: sim.fail_disk(BLOCK_DISKS_DIR, disk_id)
        except ValueError as error: raise gr.Error(str(error))
        session.recovery_lines.append(f"Disk {disk_id} failed.")
    lost = sim.missing_disks(session.stripe_map, BLOCK_DISKS_DIR)
    session.recovery_lines.append(sim.recoverable(session.stripe_map.raid_level, session.stripe_map.num_disks, lost)[1])
    return "\n".join(session.recovery_lines), disk_choices(session), "Disk failure simulated."

def rebuild_disks(session, *raw_values, progress=gr.Progress()):
    params = validate_params(raw_values)
    if session.stripe_map is None: raise gr.Error("Run a block-level simulation first.")
    failed = sim.missing_disks(session.stripe_map, BLOCK_DISKS_DIR)
    if not failed: raise gr.Error("No failed disk to rebuild.")
    lines = []
    report = sim.simulate_rebuild(failed, session.stripe_map, calc.block_service_ms(params), BLOCK_DISKS_DIR, lines.append, lambda pct: progress(pct / 100))
    status_word = "SUCCESS" if report["success"] else "FAILURE"
    session.recovery_lines.append(f"Rebuild {status_word} in {report['rebuild_time']:.3f}s ({report['chunks_rebuilt']} chunks). {report['message']}")
    return "\n".join(session.recovery_lines), disk_choices(session), f"Rebuild {status_word}."

def render_chart(session, chart_name, *raw_values): return CHARTS[chart_name](session, validate_params(raw_values))

def export_report(session, export_folder, *raw_values):
    params = validate_params(raw_values)
    if session.dataset is None and session.runs.empty: raise gr.Error("Nothing to export yet.")
    folder = (export_folder or "").strip() or "reports"
    folder = folder if os.path.isabs(folder) else os.path.join(PROJECT_ROOT, folder)
    os.makedirs(folder, exist_ok=True)
    report_dir = data_analysis.export_report(folder, params, session.dataset, session.cleaned, session.runs, session.recovery_lines, "\n".join(session.log_lines))
    return f"Saved: {report_dir}", shutil.make_archive(os.path.join(tempfile.gettempdir(), os.path.basename(report_dir)), "zip", report_dir)

def save_log(session):
    path = os.path.join(tempfile.gettempdir(), "raid_log.txt")
    Path(path).write_text("\n\n".join(session.log_lines + session.recovery_lines) or "Log is empty.", encoding="utf-8")
    return path, "Log saved."

def build_interface():
    with gr.Blocks(title="RAID Storage Efficiency Simulator") as app:
        session_state = gr.State(lambda: Session())
        gr.Markdown("# Data Cleaning & RAID Storage Efficiency Simulator")
        with gr.Row():
            with gr.Column(scale=1, min_width=250):
                param_inputs = []
                for key, label in PARAMETER_FIELDS:
                    default = calc.DEFAULT_PARAMS[key]
                    if key == "raid_level": param_inputs.append(gr.Dropdown(calc.RAID_LEVELS, value=default, label=label))
                    elif key == "sim_unit": param_inputs.append(gr.Dropdown(["blocks", "MB"], value=default, label=label))
                    else: param_inputs.append(gr.Number(value=default, label=label))
                    if key == "read_percent":
                        write_pct = gr.Number(value=100 - default, label="Write % (auto)", interactive=False)
                        param_inputs[-1].change(lambda r: 100 - (r or 0), param_inputs[-1], write_pct)
            with gr.Column(scale=3):
                with gr.Tabs() as tabs:
                    with gr.Tab("Dataset", id="dataset"):
                        dataset_file = gr.File(label="Upload CSV / TXT", type="filepath", file_types=[".csv", ".txt"])
                        load_btn = gr.Button("Load Dataset"); dataset_info = gr.Markdown()
                        with gr.Row():
                            chk_sp, chk_ms = gr.Checkbox(True, label="Strip spaces"), gr.Checkbox(True, label="Drop missing")
                            chk_dp, chk_ty = gr.Checkbox(True, label="Drop duplicates"), gr.Checkbox(True, label="Fix types")
                        clean_btn = gr.Button("Clean Dataset", variant="primary")
                        preview_tbl = gr.Dataframe(label="Preview (first 5 rows)", interactive=False)
                        compare_tbl = gr.Dataframe(label="Before / After", interactive=False)
                    with gr.Tab("Calculations", id="calc"):
                        calc_box = gr.Textbox(label="Results", lines=14, interactive=False)
                    with gr.Tab("Simulation", id="sim"):
                        sim_mode = gr.Radio(["Block-level", "File-level"], value="Block-level", label="Mode")
                        extra_files = gr.File(label="Files (file-level mode)", file_count="multiple", type="filepath")
                        bench_btn = gr.Button("Benchmark all RAID levels")
                        log_box = gr.Textbox(label="Live log", lines=7, interactive=False)
                        disk_boxes = gr.CheckboxGroup([], label="Virtual disks")
                        with gr.Row():
                            fail_btn, rebuild_btn = gr.Button("Fail Selected Disk(s)"), gr.Button("Rebuild Failed Disk(s)")
                        recovery_box = gr.Textbox(label="Recovery log", lines=4, interactive=False)
                    with gr.Tab("Graphs", id="graphs"):
                        chart_dd = gr.Dropdown(list(CHARTS), value="Usable capacity under each RAID", label="Chart")
                        plot_out = gr.Plot(format="png")
                    with gr.Tab("Data", id="data"):
                        runs_tbl = gr.Dataframe(label="Simulation runs", interactive=False)
                        summary_tbl = gr.Dataframe(label="Summary statistics", interactive=False)
        with gr.Row():
            calc_btn, sim_btn = gr.Button("Run Calculation", variant="primary"), gr.Button("Run Simulation", variant="primary")
            export_dir = gr.Textbox(value="reports", label="Export folder", scale=2)
            export_btn, log_btn, reset_btn = gr.Button("Export Report"), gr.Button("Save Log"), gr.Button("Reset", variant="stop")
        status_box, downloads_box = gr.Textbox(label="Status", interactive=False), gr.File(label="Downloads")
        with gr.Accordion("Help: formulas", open=False): gr.Markdown(f"```\n{data_analysis.FORMULAS}\n```")

        params_in = [session_state, *param_inputs]
        redraw = dict(fn=render_chart, inputs=[session_state, chart_dd, *param_inputs], outputs=plot_out)
        load_btn.click(load_dataset, [session_state, dataset_file], [session_state, dataset_info, preview_tbl, compare_tbl, status_box])
        clean_btn.click(clean_dataset, [session_state, chk_sp, chk_ms, chk_dp, chk_ty], [session_state, preview_tbl, compare_tbl, downloads_box, status_box]).success(**redraw)
        calc_btn.click(lambda: gr.Tabs(selected="calc"), None, tabs).then(run_calculation, params_in, [calc_box, status_box]).success(**redraw)
        sim_btn.click(lambda: gr.Tabs(selected="sim"), None, tabs).then(run_simulation, [session_state, sim_mode, extra_files, *param_inputs], [session_state, log_box, status_box, runs_tbl, summary_tbl, disk_boxes]).success(**redraw)
        bench_btn.click(lambda: gr.Tabs(selected="sim"), None, tabs).then(benchmark_all, params_in, [session_state, log_box, status_box, runs_tbl, summary_tbl]).success(**redraw)
        fail_btn.click(fail_disks, [session_state, disk_boxes], [recovery_box, disk_boxes, status_box])
        rebuild_btn.click(rebuild_disks, params_in, [recovery_box, disk_boxes, status_box])
        chart_dd.change(**redraw)
        export_btn.click(export_report, [session_state, export_dir, *param_inputs], [status_box, downloads_box])
        log_btn.click(save_log, session_state, [downloads_box, status_box])
        reset_btn.click(None, None, None, js="() => window.location.reload()")
    return app

if __name__ == "__main__":
    build_interface().launch(inbrowser=True, allowed_paths=[PROJECT_ROOT, tempfile.gettempdir()])
