"""Matplotlib charts (no pyplot, safe for Gradio worker threads)."""
import functools
from matplotlib.figure import Figure
from modules.raid_calculations import KB, RAID_LEVELS, capacity_breakdown

COLORS = {"RAID 0": "#2563eb", "RAID 1": "#0d9488", "RAID 5": "#d97706", "RAID 6": "#dc2626", "RAID 10": "#7c3aed"}
LABELS = {"TotalTime_s": "Total time (s)", "IOPS_effective": "Effective IOPS", "Throughput_MBps": "Throughput (MB/s)"}

def _chart(draw_fn):
    @functools.wraps(draw_fn)
    def wrapper(*args, save_path=None, ax=None, **kwargs):
        figure = ax.figure if ax is not None else Figure(figsize=(7, 4.2))
        axis = ax if ax is not None else figure.add_subplot(111)
        draw_fn(axis, *args, **kwargs)
        figure.tight_layout()
        if save_path: figure.savefig(save_path, dpi=120)
        return figure
    return wrapper

def _empty_message(axis, text):
    axis.text(0.5, 0.5, text, ha="center", va="center", transform=axis.transAxes); axis.set_axis_off()

@_chart
def plot_raid_comparison(axis, df, metric="TotalTime_s"):
    runs = df[df["Mode"] == "block"] if len(df) else df
    if runs.empty: return _empty_message(axis, "Run a block-level simulation first.")
    latest = runs.groupby("RAID").tail(1).set_index("RAID")
    raid_levels = [level for level in RAID_LEVELS if level in latest.index]
    bars = axis.bar(raid_levels, [float(latest.loc[level, metric]) for level in raid_levels], color=[COLORS[level] for level in raid_levels])
    axis.bar_label(bars, fmt="%.3f" if metric == "TotalTime_s" else "%.0f")
    axis.set(title=f"RAID level vs {LABELS[metric]}", xlabel="RAID level", ylabel=LABELS[metric]); axis.margins(y=0.12)

@_chart
def plot_time_vs_size(axis, results_list):
    runs = [item for item in results_list if item.get("Mode", "block") == "block"]
    if not runs: return _empty_message(axis, "Run 'Benchmark all RAID levels' to fill this chart.")
    for level in RAID_LEVELS:
        points = {round(float(item["DataSize_MB"]), 4): float(item["TotalTime_s"]) for item in runs if item["RAID"] == level}
        if points:
            sizes = sorted(points)
            axis.plot(sizes, [points[size] for size in sizes], marker="o", label=level, color=COLORS[level])
    axis.set(title="Data size vs time", xlabel="Data size (MB)", ylabel="Total time (s)"); axis.grid(alpha=0.3); axis.legend()

@_chart
def plot_capacity_breakdown(axis, num_disks, disk_size_gb, raid_level):
    breakdown = capacity_breakdown(num_disks, disk_size_gb, raid_level)
    slices = [(label, breakdown[key], color) for label, key, color in
              (("Usable", "usable", "#16a34a"), ("Parity", "parity", "#d97706"), ("Mirror", "mirror", "#7c3aed")) if breakdown[key] > 0]
    wedges, _, _ = axis.pie([size for _, size, _ in slices], colors=[color for _, _, color in slices], autopct="%.1f%%", startangle=90)
    axis.legend(wedges, [f"{label}: {size:g} GB" for label, size, _ in slices], loc="lower left")
    axis.set_title(f"{raid_level} capacity ({num_disks} x {disk_size_gb:g} GB)")

@_chart
def plot_space_saved(axis, original_bytes, cleaned_bytes):
    saved_bytes = original_bytes - cleaned_bytes
    bars = axis.bar(["Original", "Cleaned", "Space saved"], [original_bytes / KB, cleaned_bytes / KB, saved_bytes / KB],
                    color=["#64748b", "#2563eb", "#16a34a"])
    axis.bar_label(bars, fmt="%.1f KB")
    axis.set(title=f"Space saved after cleaning ({saved_bytes / original_bytes * 100:.1f}%)", ylabel="Size (KB)"); axis.margins(y=0.12)

@_chart
def plot_capacity_comparison(axis, num_disks, disk_size_gb):
    raid_levels, breakdowns = [], []
    for level in RAID_LEVELS:
        try: breakdowns.append(capacity_breakdown(num_disks, disk_size_gb, level)); raid_levels.append(level)
        except ValueError: continue
    usable_values = [item["usable"] for item in breakdowns]
    bars = axis.bar(raid_levels, usable_values, label="Usable", color="#16a34a")
    axis.bar(raid_levels, [item["raw"] - item["usable"] for item in breakdowns], bottom=usable_values, label="Redundancy", color="#cbd5e1")
    axis.bar_label(bars, fmt="%.0f GB", label_type="center")
    axis.set(title=f"Usable capacity under each RAID ({num_disks} x {disk_size_gb:g} GB)", xlabel="RAID level", ylabel="Capacity (GB)")
    axis.legend(loc="upper right"); axis.margins(y=0.2)
