"""Store simulation runs in a Pandas DataFrame, summarise metrics, and export reports."""
import json, os
from datetime import datetime
from pathlib import Path
import pandas as pd
from modules import visualization
from modules.data_cleaning import serialise
from modules.raid_calculations import RAID_LEVELS, calculate, format_calculation

REQUIRED_COLUMNS = ["RunID", "RAID", "NumDisks", "BlockSizeKB", "TotalBlocks", "TotalTime_s",
                    "IOPS_effective", "Throughput_MBps", "UsableCapacity_GB", "DiskLoad_IOPS"]
COLUMNS = REQUIRED_COLUMNS + ["Mode", "DataSize_MB", "Redundancy_pct"]
METRICS = ["TotalTime_s", "IOPS_effective", "Throughput_MBps", "DiskLoad_IOPS"]
FORMULAS = ("Rotational latency = 30000 / RPM (ms) | Transfer = I/O / (MB/s * 1048576) * 1000\n"
            "Service time = seek + latency + transfer | Disk IOPS = 1000 / service time\n"
            "Disk load = reads + writes * penalty (RAID 0=1, 1=n, 5=4, 6=6, 10=2)\n"
            "Usable: 0=N*S, 1=S, 5=(N-1)*S, 6=(N-2)*S, 10=N/2*S | Redundancy% = (raw-usable)/raw*100\n"
            "Space saved = original - cleaned | Compression ratio = original / cleaned")

def new_results_frame(): return pd.DataFrame(columns=COLUMNS)

def append_run(results_df, run_info_dict):
    row = {**{col: run_info_dict.get(col) for col in COLUMNS}, "RunID": len(results_df) + 1}
    added = pd.DataFrame([row], columns=COLUMNS)
    return added if results_df.empty else pd.concat([results_df, added], ignore_index=True)

def make_run_record(simulation_result, params, calc_result, mode="block"):
    return {**simulation_result, "RAID": params["raid_level"], "NumDisks": params["num_disks"], "BlockSizeKB": params["strip_size_kb"],
            "Mode": mode, "UsableCapacity_GB": calc_result["usable"], "DiskLoad_IOPS": calc_result["disk_load_iops"],
            "Redundancy_pct": calc_result["redundancy_percent"]}

def summary_statistics(results_df):
    return results_df[METRICS].apply(pd.to_numeric, errors="coerce").agg(["mean", "std", "min", "max", "median"]).T.fillna(0).to_dict("index")

def summary_table(results_df):
    return pd.DataFrame(summary_statistics(results_df)).T.rename_axis("Metric").reset_index() if len(results_df) else pd.DataFrame()

def save_report_csv(results_df, path): results_df.to_csv(path, index=False, columns=COLUMNS, encoding="utf-8")

def build_summary(params, dataset, cleaned, runs, recoveries, charts):
    lines = [f"RAID STORAGE EFFICIENCY REPORT ({datetime.now():%Y-%m-%d %H:%M:%S})", "", "== Dataset ==",
             f"{dataset.name}: {dataset.size_bytes} bytes, {len(dataset.frame)} rows" if dataset else "No dataset loaded."]
    if cleaned:
        eff = cleaned.efficiency
        ratio = f"{eff['compression_ratio']:.3f}" if eff["compression_ratio"] else "undefined"
        lines += ["", "== Cleaning =="] + [f"{key}: {cleaned.before[key]} -> {cleaned.after[key]}" for key in cleaned.before]
        lines += [f"Cleaned: {eff['cleaned_size']} B | Saved: {eff['space_saved']} B ({eff['saving_percent']:.2f}%) | Ratio: {ratio}"]
    lines += ["", "== RAID Levels =="]
    for level in RAID_LEVELS:
        try:
            metrics = calculate({**params, "raid_level": level})
            lines.append(f"{level}: raw={metrics['raw']:g} GB, usable={metrics['usable']:g} GB, red={metrics['redundancy_percent']:.2f}%, load={metrics['disk_load_iops']:.1f}")
        except ValueError as error:
            lines.append(f"{level}: not possible ({error})")
    lines += ["", "== Selected ==", format_calculation(params, calculate(params)), "", "== Runs =="]
    lines += [f"#{r.RunID} {r.RAID} ({r.Mode}), {r.NumDisks} disks, {r.DataSize_MB:.3f} MB: {r.TotalTime_s:.4f}s, {r.Throughput_MBps:.3f} MB/s, {r.IOPS_effective:.1f} IOPS"
              for r in runs.itertuples()] or ["No simulation run."]
    if len(runs): lines += [f"{metric}: " + ", ".join(f"{k}={v:.4f}" for k, v in st.items()) for metric, st in summary_statistics(runs).items()]
    lines += ["", "== Recovery =="] + (recoveries or ["No recovery run."]) + ["", "== Charts =="] + [f"{f}: {t}" for f, t in charts]
    return "\n".join(lines + ["", "== Formulas ==", FORMULAS, ""])

def export_report(folder, params, dataset, cleaned, runs, recovery_log, log_text=""):
    report_folder = os.path.join(folder, f"report_{datetime.now():%Y%m%d_%H%M%S}")
    os.makedirs(report_folder)
    if cleaned: Path(report_folder, f"Cleaned_Dataset.{dataset.kind}").write_bytes(serialise(cleaned.frame, dataset))
    save_report_csv(runs, os.path.join(report_folder, "RAID_Report.csv"))
    plots = [("Usable capacity", lambda out: visualization.plot_capacity_comparison(params["num_disks"], params["disk_size_gb"], save_path=out)),
             ("Capacity breakdown", lambda out: visualization.plot_capacity_breakdown(params["num_disks"], params["disk_size_gb"], params["raid_level"], save_path=out))]
    if cleaned:
        eff = cleaned.efficiency
        plots.insert(0, ("Space saved", lambda out: visualization.plot_space_saved(eff["original_size"], eff["cleaned_size"], save_path=out)))
    if len(runs):
        plots += [("RAID vs time", lambda out: visualization.plot_raid_comparison(runs, "TotalTime_s", save_path=out)),
                  ("RAID vs IOPS", lambda out: visualization.plot_raid_comparison(runs, "IOPS_effective", save_path=out)),
                  ("Size vs time", lambda out: visualization.plot_time_vs_size(runs.to_dict("records"), save_path=out))]
    charts = [(f"plot_{idx}.png", title) for idx, (title, draw_fn) in enumerate(plots, 1) if draw_fn(os.path.join(report_folder, f"plot_{idx}.png"))]
    for name, text in (("Summary.txt", build_summary(params, dataset, cleaned, runs, recovery_log, charts)),
                       ("config.json", json.dumps({**params, "write_percent": 100 - params["read_percent"]}, indent=2)),
                       ("simulation_log.txt", log_text)):
        Path(report_folder, name).write_text(text, encoding="utf-8")
    return report_folder
