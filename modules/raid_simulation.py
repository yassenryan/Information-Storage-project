"""Threaded RAID simulation with real XOR (RAID 5) and GF(2^8) (RAID 6) parity."""
import hashlib, math, os, re, shutil, threading, time
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from modules.raid_calculations import KB, MB, block_service_ms, service_time_ms, validate_raid

PARITY_RATE_MBPS, MAX_SIM_MB = 1000.0, 128

GF_EXP, GF_LOG = [0] * 512, [0] * 256
_gf_val = 1
for _exp in range(255):
    GF_EXP[_exp], GF_LOG[_gf_val] = _gf_val, _exp
    _gf_val = (_gf_val << 1) ^ (0x11D if _gf_val & 0x80 else 0)
GF_EXP[255:] = GF_EXP[:257]

def _gf_mul_table(coeff):
    return np.array([0] + [GF_EXP[GF_LOG[coeff] + GF_LOG[byte]] for byte in range(1, 256)], dtype=np.uint8)

POWER_TABLES = [_gf_mul_table(GF_EXP[idx]) for idx in range(32)]

def _to_uint8(chunk_bytes, width):
    padded = np.zeros(width, dtype=np.uint8)
    padded[:len(chunk_bytes)] = np.frombuffer(chunk_bytes, dtype=np.uint8)
    return padded

def compute_parity(chunks, width, with_q=False):
    parity_p, parity_q = np.zeros(width, dtype=np.uint8), np.zeros(width, dtype=np.uint8)
    for col_index, chunk_bytes in enumerate(chunks):
        block = _to_uint8(chunk_bytes, width)
        parity_p ^= block
        if with_q: parity_q ^= POWER_TABLES[col_index][block]
    return parity_p.tobytes(), (parity_q.tobytes() if with_q else None)

@dataclass
class Chunk:
    stripe: int; role: str; index: int; data: bytes; filename: str

@dataclass
class StripeMap:
    raid_level: str; num_disks: int; chunk_size: int; data_length: int; sha256: str; total_blocks: int; disks: list

def stripe_layout(raid_level, num_disks, stripe_index):
    if raid_level == "RAID 0": return [[disk_id] for disk_id in range(num_disks)], None, None
    if raid_level == "RAID 1": return [list(range(num_disks))], None, None
    if raid_level == "RAID 10": return [[disk_id, disk_id + 1] for disk_id in range(0, num_disks, 2)], None, None
    p_disk = num_disks - 1 - stripe_index % num_disks
    q_disk = (p_disk + 1) % num_disks if raid_level == "RAID 6" else None
    return [[disk_id] for disk_id in range(num_disks) if disk_id not in (p_disk, q_disk)], p_disk, q_disk

def strip_data_to_disks(data_blocks, num_disks, strip_size_kb, raid_level="RAID 0", names=None):
    validate_raid(num_disks, raid_level)
    chunk_width = strip_size_kb * KB
    if not data_blocks or any(len(block) > chunk_width for block in data_blocks):
        raise ValueError("Blocks must exist and not exceed strip size.")
    full_bytes = b"".join(data_blocks)
    stripe_map = StripeMap(raid_level, num_disks, chunk_width, len(full_bytes),
                           hashlib.sha256(full_bytes).hexdigest(), len(data_blocks), [[] for _ in range(num_disks)])
    columns = len(stripe_layout(raid_level, num_disks, 0)[0])
    for stripe_index, first_idx in enumerate(range(0, len(data_blocks), columns)):
        group = data_blocks[first_idx:first_idx + columns]
        data_disks, p_disk, q_disk = stripe_layout(raid_level, num_disks, stripe_index)
        for col_idx, block in enumerate(group):
            filename = f"{stripe_index:04d}_{names[first_idx + col_idx]}" if names else f"stripe_{stripe_index:06d}.bin"
            stored = block.ljust(chunk_width, b"\0") if p_disk is not None else block
            for copy_idx, disk_id in enumerate(data_disks[col_idx]):
                stripe_map.disks[disk_id].append(Chunk(stripe_index, "M" if copy_idx else "D", col_idx, stored, filename))
        if p_disk is not None:
            parity_p, parity_q = compute_parity(group, chunk_width, with_q=q_disk is not None)
            for col_idx in range(len(group), columns):
                stripe_map.disks[data_disks[col_idx][0]].append(Chunk(stripe_index, "D", col_idx, bytes(chunk_width), f"stripe_{stripe_index:06d}_pad.bin"))
            stripe_map.disks[p_disk].append(Chunk(stripe_index, "P", -1, parity_p, f"stripe_{stripe_index:06d}.P"))
            if q_disk is not None: stripe_map.disks[q_disk].append(Chunk(stripe_index, "Q", -1, parity_q, f"stripe_{stripe_index:06d}.Q"))
    return stripe_map

def prepare_data(data_bytes, strip_size_kb, sim_size=0, sim_unit="blocks"):
    if not data_bytes: raise ValueError("The dataset is empty; there is nothing to store.")
    target_bytes = len(data_bytes) if sim_size <= 0 else int(sim_size * (strip_size_kb * KB if sim_unit == "blocks" else MB))
    if not 0 < target_bytes <= MAX_SIM_MB * MB: raise ValueError(f"Simulation size must be 1 byte..{MAX_SIM_MB} MB.")
    return (data_bytes * math.ceil(target_bytes / len(data_bytes)))[:target_bytes]

def disk_folder(base_path, disk_id): return os.path.join(base_path, f"disk_{disk_id}")

def create_virtual_disks(num_disks, base_path):
    os.makedirs(base_path, exist_ok=True)
    for name in os.listdir(base_path):
        if re.fullmatch(r"disk_\d+", name): shutil.rmtree(os.path.join(base_path, name))
    for disk_id in range(num_disks): os.makedirs(disk_folder(base_path, disk_id))

def fail_disk(base_path, disk_id):
    folder = disk_folder(base_path, disk_id)
    if not os.path.isdir(folder): raise ValueError(f"Disk {disk_id} has already failed or does not exist.")
    shutil.rmtree(folder)

def missing_disks(stripe_map, base_path):
    return [disk_id for disk_id in range(stripe_map.num_disks) if not os.path.isdir(disk_folder(base_path, disk_id))]

def _run_threads(tasks):
    errors = []
    def guarded(task):
        try: task()
        except Exception as error: errors.append(error)
    threads = [threading.Thread(target=guarded, args=(task,)) for task in tasks]
    for thread in threads: thread.start()
    for thread in threads: thread.join()
    if errors: raise errors[0]

def _make_stepper(total_steps, log_fn, progress_fn):
    total, count, lock, step_every = max(total_steps, 1), [0], threading.Lock(), max(1, total_steps // 200)
    def step(message):
        with lock:
            count[0] += 1
            if log_fn and (count[0] % step_every == 0 or count[0] == total): log_fn(f"[{count[0]}/{total}] {message}")
            if progress_fn: progress_fn(count[0] / total * 100)
    return step

def simulate_write(disk_id, chunk, service_time_ms, disk_path=None):
    if disk_path: Path(disk_path, chunk.filename).write_bytes(chunk.data)
    time.sleep(service_time_ms / 1000.0)

def run_simulation(num_disks, strip_map, service_time_ms, simulate_parity=False, base_path=None, log=None, progress=None, start_time=None):
    if num_disks != strip_map.num_disks: raise ValueError("Disk count does not match the stripe map.")
    if base_path: create_virtual_disks(num_disks, base_path)
    total_writes = sum(len(chunks) for chunks in strip_map.disks)
    step = _make_stepper(total_writes, log, progress)
    parity_delay_ms = strip_map.chunk_size / (PARITY_RATE_MBPS * MB) * 1000.0
    def write_disk(disk_id):
        for chunk in strip_map.disks[disk_id]:
            extra_ms = parity_delay_ms if simulate_parity and chunk.role in ("P", "Q") else 0.0
            simulate_write(disk_id, chunk, service_time_ms + extra_ms, disk_folder(base_path, disk_id) if base_path else None)
            step(f"Wrote stripe {chunk.stripe} ({chunk.role}) to Disk{disk_id}")
    started = start_time if start_time is not None else time.perf_counter()
    _run_threads([lambda disk_id=disk_id: write_disk(disk_id) for disk_id in range(num_disks)])
    elapsed = time.perf_counter() - started
    return {"TotalTime_s": elapsed, "Throughput_MBps": strip_map.data_length / MB / elapsed,
            "IOPS_effective": total_writes / elapsed, "TotalBlocks": strip_map.total_blocks, "DataSize_MB": strip_map.data_length / MB}

def run_block_simulation(data_bytes, params, base_path, log=None, progress=None):
    started, chunk_bytes = time.perf_counter(), params["strip_size_kb"] * KB
    blocks = [data_bytes[pos:pos + chunk_bytes] for pos in range(0, len(data_bytes), chunk_bytes)]
    stripe_map = strip_data_to_disks(blocks, params["num_disks"], params["strip_size_kb"], params["raid_level"])
    return run_simulation(params["num_disks"], stripe_map, block_service_ms(params), True, base_path, log, progress, started), stripe_map

def run_file_simulation(file_paths, params, base_path, log=None, progress=None):
    contents = [Path(path).read_bytes() for path in file_paths]
    total_bytes = sum(len(item) for item in contents)
    if not 0 < total_bytes <= MAX_SIM_MB * MB: raise ValueError(f"Files must total 1 byte..{MAX_SIM_MB} MB.")
    started, strip_kb = time.perf_counter(), max(1, math.ceil(max(len(item) for item in contents) / KB))
    stripe_map = strip_data_to_disks(contents, params["num_disks"], strip_kb, params["raid_level"], [os.path.basename(path) for path in file_paths])
    avg_service = service_time_ms(params["seek_ms"], params["rpm"], max(1, total_bytes // len(contents)), params["transfer_rate_mbps"])
    return run_simulation(params["num_disks"], stripe_map, avg_service, True, base_path, log, progress, started), stripe_map

def recoverable(raid_level, num_disks, failed_disks):
    failed_set = set(failed_disks)
    if not failed_set: return True, "No disk has failed."
    if raid_level == "RAID 0": return False, "RAID 0 has no redundancy, recovery impossible."
    if raid_level == "RAID 1": can_recover = len(failed_set) < num_disks
    elif raid_level == "RAID 10": can_recover = not any({d, d + 1} <= failed_set for d in range(0, num_disks, 2))
    else: can_recover = len(failed_set) <= (1 if raid_level == "RAID 5" else 2)
    return can_recover, "Recoverable." if can_recover else f"{raid_level} cannot recover from {len(failed_set)} failed disks."

def _rebuild_stripe(stripe_map, stripe_index, present_chunks):
    width = stripe_map.chunk_size
    data_disks, p_disk, q_disk = stripe_layout(stripe_map.raid_level, stripe_map.num_disks, stripe_index)
    rebuilt = {}
    if p_disk is None:
        for group in data_disks:
            source = next((disk_id for disk_id in group if disk_id in present_chunks), None)
            for disk_id in group:
                if disk_id not in present_chunks and source is not None: rebuilt[disk_id] = present_chunks[source]
        return rebuilt
    data = [present_chunks.get(group[0]) for group in data_disks]
    lost_cols = [col for col, chunk in enumerate(data) if chunk is None]
    if lost_cols:
        p_surv, q_surv = compute_parity([chunk or b"" for chunk in data], width, with_q=True)
        delta_p = _to_uint8(present_chunks[p_disk], width) ^ _to_uint8(p_surv, width) if p_disk in present_chunks else None
        delta_q = _to_uint8(present_chunks[q_disk], width) ^ _to_uint8(q_surv, width) if q_disk in present_chunks else None
        if len(lost_cols) == 1 and delta_p is not None: data[lost_cols[0]] = delta_p.tobytes()
        elif len(lost_cols) == 1: data[lost_cols[0]] = _gf_mul_table(GF_EXP[255 - lost_cols[0]])[delta_q].tobytes()
        else:
            col_x, col_y = lost_cols
            first = _gf_mul_table(GF_EXP[255 - GF_LOG[GF_EXP[col_x] ^ GF_EXP[col_y]]])[delta_q ^ POWER_TABLES[col_y][delta_p]]
            data[col_x], data[col_y] = first.tobytes(), (delta_p ^ first).tobytes()
        for col in lost_cols: rebuilt[data_disks[col][0]] = data[col]
    if p_disk not in present_chunks or (q_disk is not None and q_disk not in present_chunks):
        parity_p, parity_q = compute_parity(data, width, with_q=q_disk is not None)
        if p_disk not in present_chunks: rebuilt[p_disk] = parity_p
        if q_disk is not None and q_disk not in present_chunks: rebuilt[q_disk] = parity_q
    return rebuilt

def _read_back(stripe_map, base_path):
    pieces = {(chunk.stripe, chunk.index): Path(disk_folder(base_path, disk_id), chunk.filename).read_bytes()
              for disk_id, chunks in enumerate(stripe_map.disks) for chunk in chunks if chunk.role == "D"}
    return b"".join(pieces[key] for key in sorted(pieces))[:stripe_map.data_length]

def simulate_rebuild(failed_disk_id, parity_map, service_time_ms, base_path, log=None, progress=None):
    declared = [failed_disk_id] if isinstance(failed_disk_id, int) else list(failed_disk_id)
    failed_disks = sorted(set(declared) | set(missing_disks(parity_map, base_path)))
    can_recover, reason = recoverable(parity_map.raid_level, parity_map.num_disks, failed_disks)
    report = {"raid": parity_map.raid_level, "failed_disks": failed_disks, "success": can_recover and not failed_disks,
              "rebuild_time": 0.0, "chunks_rebuilt": 0, "message": reason}
    if not can_recover or not failed_disks: return report
    started, surviving_disks = time.perf_counter(), [d for d in range(parity_map.num_disks) if d not in failed_disks]
    found_chunks, lock = {}, threading.Lock()
    step = _make_stepper(sum(len(parity_map.disks[d]) for d in range(parity_map.num_disks)), log, progress)
    def read_disk(disk_id):
        for chunk in parity_map.disks[disk_id]:
            content = Path(disk_folder(base_path, disk_id), chunk.filename).read_bytes()
            time.sleep(service_time_ms / 1000.0)
            with lock: found_chunks.setdefault(chunk.stripe, {})[disk_id] = content
            step(f"Read stripe {chunk.stripe} from Disk{disk_id}")
    _run_threads([lambda disk_id=disk_id: read_disk(disk_id) for disk_id in surviving_disks])
    rebuilt_chunks = {disk_id: {} for disk_id in failed_disks}
    for stripe_index in sorted(found_chunks):
        for disk_id, content in _rebuild_stripe(parity_map, stripe_index, found_chunks[stripe_index]).items():
            rebuilt_chunks[disk_id][stripe_index] = content
    def write_disk(disk_id):
        os.makedirs(disk_folder(base_path, disk_id), exist_ok=True)
        for chunk in parity_map.disks[disk_id]:
            Path(disk_folder(base_path, disk_id), chunk.filename).write_bytes(rebuilt_chunks[disk_id][chunk.stripe])
            time.sleep(service_time_ms / 1000.0)
            step(f"Rebuilt stripe {chunk.stripe} on Disk{disk_id}")
    _run_threads([lambda disk_id=disk_id: write_disk(disk_id) for disk_id in failed_disks])
    report["rebuild_time"], report["chunks_rebuilt"] = time.perf_counter() - started, sum(len(chunks) for chunks in rebuilt_chunks.values())
    mismatches = sum(rebuilt_chunks[d][chunk.stripe] != chunk.data for d in failed_disks for chunk in parity_map.disks[d])
    report["success"] = (hashlib.sha256(_read_back(parity_map, base_path)).hexdigest() == parity_map.sha256) and mismatches == 0
    report["message"] = "Recovered: rebuilt files match originals exactly." if report["success"] else f"Verification FAILED: {mismatches} mismatch(es)."
    return report
