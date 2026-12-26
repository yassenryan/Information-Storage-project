# Data Cleaning & RAID Storage Efficiency Simulator (Gradio)

Loads messy CSV/TXT datasets, cleans them with Pandas/NumPy, calculates RAID 0/1/5/6/10 metrics, runs threaded block/file-level simulations with real XOR/GF(2^8) parity and recovery, visualizes results with Matplotlib, and exports reports — all in a clean **Gradio** web UI (no Tkinter).

## Run (Terminal or VS Code)
```bash
pip install -r requirements.txt
python run.py
```
In **VS Code**: open this folder and press **F5** (interpreter is pre-configured in `.vscode/settings.json`).

## Tests
```bash
python -m unittest discover -s tests -v
```

## Project Structure
- `run.py` — Gradio UI entry point
- `modules/raid_calculations.py` — RAID & disk performance formulas
- `modules/raid_simulation.py` — Threaded striping, parity, failure & rebuild
- `modules/data_cleaning.py` — CSV/TXT loading, quality checks & cleaning
- `modules/data_analysis.py` — Results DataFrame, statistics & report export
- `modules/visualization.py` — Matplotlib charts (no pyplot)
- `data/` — `sample_dataset.csv`, `sample_log.txt`
- `reports/`, `virtual_disks/`, `docs/`, `tests/test_project.py`
