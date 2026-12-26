"""Load and clean CSV / TXT datasets with Pandas and NumPy."""
import csv, io, os
from dataclasses import dataclass
from pathlib import Path
import numpy as np, pandas as pd

MISSING_WORDS = {"", "na", "n/a", "nan", "null", "none", "-", "?"}
NUMERIC_SHARE = 0.8

@dataclass
class Dataset:
    path: str; kind: str; delimiter: str; newline: str; size_bytes: int; frame: pd.DataFrame
    @property
    def name(self): return os.path.basename(self.path)

@dataclass
class CleaningResult:
    frame: pd.DataFrame; data: bytes; before: dict; after: dict; efficiency: dict

def load_dataset(path):
    kind = os.path.splitext(path)[1].lower().lstrip(".")
    if kind not in ("csv", "txt"): raise ValueError("Unsupported file type. Choose .csv or .txt.")
    raw_bytes = Path(path).read_bytes()
    if not raw_bytes.strip(): raise ValueError("The file is empty.")
    if b"\x00" in raw_bytes: raise ValueError("This looks like a binary file, not text.")
    for encoding in ("utf-8-sig", "cp1256", "latin-1"):
        try: text_content = raw_bytes.decode(encoding); break
        except UnicodeDecodeError: continue
    newline = "\r\n" if "\r\n" in text_content else "\n"
    delimiter = ""
    if kind == "csv":
        try: delimiter = csv.Sniffer().sniff(text_content[:8192], delimiters=",;\t|").delimiter
        except csv.Error: delimiter = ","
        try: frame = pd.read_csv(io.StringIO(text_content), sep=delimiter, dtype=str, keep_default_na=False, index_col=False)
        except (pd.errors.ParserError, pd.errors.EmptyDataError) as error: raise ValueError(f"Could not parse CSV: {error}") from error
    else:
        frame = pd.DataFrame({"line": text_content.splitlines()}, dtype=str)
    if frame.empty: raise ValueError("The file has no data records.")
    return Dataset(path, kind, delimiter, newline, len(raw_bytes), frame)

def missing_mask(frame):
    return frame.apply(lambda column: column.str.strip().str.lower().isin(MISSING_WORDS))

def normalise_spaces(frame):
    return frame.apply(lambda column: column.str.replace("[ \t\u00a0]+", " ", regex=True).str.strip())

def invalid_number_mask(frame):
    mask, missing = pd.DataFrame(False, index=frame.index, columns=frame.columns), missing_mask(frame)
    for col_name in frame.columns:
        is_number = pd.to_numeric(frame[col_name].str.strip(), errors="coerce").notna()
        if is_number[~missing[col_name]].mean() >= NUMERIC_SHARE:
            mask[col_name] = ~is_number & ~missing[col_name]
    return mask

def analyse(frame):
    return {"rows": len(frame), "columns": len(frame.columns),
            "missing_values": int(missing_mask(frame).to_numpy().sum()),
            "duplicate_rows": int(frame.duplicated().sum()),
            "extra_space_cells": int(frame.ne(normalise_spaces(frame)).to_numpy().sum()),
            "inconsistent_values": int(invalid_number_mask(frame).to_numpy().sum())}

def serialise(frame, dataset):
    if dataset.kind == "txt": return "".join(line + dataset.newline for line in frame["line"]).encode("utf-8")
    return frame.to_csv(index=False, sep=dataset.delimiter, lineterminator=dataset.newline).encode("utf-8")

def storage_efficiency(original_bytes, cleaned_bytes):
    space_saved = original_bytes - cleaned_bytes
    return {"original_size": original_bytes, "cleaned_size": cleaned_bytes, "space_saved": space_saved,
            "saving_percent": space_saved / original_bytes * 100 if original_bytes else 0.0,
            "compression_ratio": original_bytes / cleaned_bytes if cleaned_bytes else None}

def clean_dataset(dataset, strip_spaces=True, drop_missing=True, drop_duplicates=True, fix_types=True):
    cleaned_frame = dataset.frame.copy()
    quality_before = analyse(cleaned_frame)
    if strip_spaces: cleaned_frame = normalise_spaces(cleaned_frame)
    if fix_types: cleaned_frame = cleaned_frame.mask(invalid_number_mask(cleaned_frame), "")
    cleaned_frame = cleaned_frame.mask(missing_mask(cleaned_frame))
    cleaned_frame = cleaned_frame.dropna() if drop_missing else cleaned_frame.fillna("")
    if drop_duplicates: cleaned_frame = cleaned_frame.drop_duplicates()
    cleaned_frame = cleaned_frame.reset_index(drop=True)
    cleaned_bytes = serialise(cleaned_frame, dataset)
    return CleaningResult(cleaned_frame, cleaned_bytes, quality_before, analyse(cleaned_frame),
                          storage_efficiency(dataset.size_bytes, len(cleaned_bytes)))

def column_statistics(frame):
    rows = []
    for col_name in frame.columns:
        values = pd.to_numeric(frame[col_name], errors="coerce").to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        if values.size: rows.append({"Column": col_name, "Mean": values.mean(), "Std": values.std(), "Min": values.min(), "Max": values.max()})
    return pd.DataFrame(rows)
