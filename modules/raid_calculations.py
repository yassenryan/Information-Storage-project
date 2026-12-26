"""RAID and disk performance formulas (ms, KB=1024 B, MB/s, GB)."""
import math

KB, MB, IO_SIZE_KB, MAX_DISKS = 1024, 1024 * 1024, 4, 32
RAID_LEVELS = ["RAID 0", "RAID 1", "RAID 5", "RAID 6", "RAID 10"]
MIN_DISKS = {"RAID 0": 2, "RAID 1": 2, "RAID 5": 3, "RAID 6": 4, "RAID 10": 4}
WRITE_PENALTIES = {"RAID 0": 1, "RAID 1": 2, "RAID 5": 4, "RAID 6": 6, "RAID 10": 2}
FAULT_TOLERANCE = {"RAID 0": 0, "RAID 5": 1, "RAID 6": 2, "RAID 10": 1}
DEFAULT_PARAMS = dict(num_disks=4, disk_size_gb=200, rpm=15000, seek_ms=5, transfer_rate_mbps=40,
                      raid_level="RAID 5", total_iops=1200, read_percent=67, strip_size_kb=64,
                      required_gb=500, sim_size=100, sim_unit="blocks")

def _check_number(label, value, allow_zero=False):
    if not math.isfinite(value) or value < 0 or (value == 0 and not allow_zero):
        raise ValueError(f"{label} must be {'zero or more' if allow_zero else 'greater than zero'}.")

def validate_raid(num_disks, raid_level):
    if raid_level not in MIN_DISKS:
        raise ValueError(f"Unknown RAID level: {raid_level}")
    if num_disks != int(num_disks) or not MIN_DISKS[raid_level] <= num_disks <= MAX_DISKS:
        raise ValueError(f"{raid_level} needs {MIN_DISKS[raid_level]}..{MAX_DISKS} disks.")
    if raid_level == "RAID 10" and num_disks % 2:
        raise ValueError("RAID 10 needs an even number of disks.")

def validate_params(params):
    validate_raid(params["num_disks"], params["raid_level"])
    for key, label, allow_zero in (("disk_size_gb", "Disk size", False), ("rpm", "RPM", False), ("seek_ms", "Seek time", True),
                                   ("transfer_rate_mbps", "Transfer rate", False), ("total_iops", "Total IOPS", True),
                                   ("required_gb", "Required capacity", True), ("sim_size", "Simulation size", True)):
        _check_number(label, params[key], allow_zero)
    if not 0 <= params["read_percent"] <= 100: raise ValueError("Read % must be between 0 and 100.")
    if not 1 <= params["strip_size_kb"] <= 1024: raise ValueError("Strip size must be 1..1024 KB.")
    if params["sim_unit"] not in ("blocks", "MB"): raise ValueError("Simulation unit must be 'blocks' or 'MB'.")

def rotational_latency_ms(rpm):
    _check_number("RPM", rpm); return 30000.0 / rpm

def transfer_time_ms(io_size_bytes, transfer_rate_MBps):
    _check_number("I/O size", io_size_bytes); _check_number("Transfer rate", transfer_rate_MBps)
    return io_size_bytes / (transfer_rate_MBps * MB) * 1000.0

def service_time_ms(seek_ms, rpm, io_size_bytes, transfer_rate_MBps):
    _check_number("Seek time", seek_ms, allow_zero=True)
    return seek_ms + rotational_latency_ms(rpm) + transfer_time_ms(io_size_bytes, transfer_rate_MBps)

def iops_from_service_time(service_time_ms):
    _check_number("Service time", service_time_ms); return 1000.0 / service_time_ms

def write_penalty(raid_level, num_disks=None):
    if raid_level not in WRITE_PENALTIES: raise ValueError(f"Unknown RAID level: {raid_level}")
    return int(num_disks) if raid_level == "RAID 1" and num_disks else WRITE_PENALTIES[raid_level]

def disk_load(total_iops, read_ratio, write_ratio, raid_level, num_disks=None):
    _check_number("Total IOPS", total_iops, allow_zero=True)
    if not math.isclose(read_ratio + write_ratio, 1.0, abs_tol=1e-9) or min(read_ratio, write_ratio) < 0:
        raise ValueError("Read and write ratios must add up to 1.")
    return total_iops * read_ratio + total_iops * write_ratio * write_penalty(raid_level, num_disks)

def data_disks(num_disks, raid_level):
    return {"RAID 0": num_disks, "RAID 1": 1, "RAID 5": num_disks - 1, "RAID 6": num_disks - 2, "RAID 10": num_disks / 2}[raid_level]

def usable_capacity_gb(num_disks, disk_size_gb, raid_level):
    validate_raid(num_disks, raid_level); _check_number("Disk size", disk_size_gb)
    return float(data_disks(num_disks, raid_level) * disk_size_gb)

def capacity_breakdown(num_disks, disk_size_gb, raid_level):
    usable = usable_capacity_gb(num_disks, disk_size_gb, raid_level)
    raw = float(num_disks * disk_size_gb)
    parity = raw - usable if raid_level in ("RAID 5", "RAID 6") else 0.0
    return {"raw": raw, "usable": usable, "parity": parity, "mirror": raw - usable - parity, "redundancy_percent": (raw - usable) / raw * 100}

def disks_for_capacity(required_gb, disk_size_gb):
    _check_number("Required capacity", required_gb, allow_zero=True); _check_number("Disk size", disk_size_gb)
    return math.ceil(required_gb / disk_size_gb)

def disks_for_performance(required_iops, iops_per_disk):
    _check_number("Required IOPS", required_iops, allow_zero=True); _check_number("IOPS per disk", iops_per_disk)
    return math.ceil(required_iops / iops_per_disk)

def disks_needed(params, iops_per_disk):
    raid_level, read_ratio = params["raid_level"], params["read_percent"] / 100
    for disk_count in range(MIN_DISKS[raid_level], 10001):
        if raid_level == "RAID 10" and disk_count % 2: continue
        total_load = disk_load(params["total_iops"], read_ratio, 1 - read_ratio, raid_level, disk_count)
        if data_disks(disk_count, raid_level) * params["disk_size_gb"] >= params["required_gb"] and disks_for_performance(total_load, iops_per_disk) <= disk_count:
            return disk_count
    return None

def block_service_ms(params):
    return service_time_ms(params["seek_ms"], params["rpm"], params["strip_size_kb"] * KB, params["transfer_rate_mbps"])

def calculate(params):
    validate_params(params)
    raid_level, disk_count, read_ratio = params["raid_level"], params["num_disks"], params["read_percent"] / 100
    latency = rotational_latency_ms(params["rpm"])
    transfer = transfer_time_ms(IO_SIZE_KB * KB, params["transfer_rate_mbps"])
    service = service_time_ms(params["seek_ms"], params["rpm"], IO_SIZE_KB * KB, params["transfer_rate_mbps"])
    disk_iops = iops_from_service_time(service)
    total_load = disk_load(params["total_iops"], read_ratio, 1 - read_ratio, raid_level, disk_count)
    return {**capacity_breakdown(disk_count, params["disk_size_gb"], raid_level),
            "rotational_latency_ms": latency, "transfer_time_ms": transfer, "service_time_ms": service,
            "disk_iops": disk_iops, "write_penalty": write_penalty(raid_level, disk_count),
            "disk_load_iops": total_load, "load_per_disk_iops": total_load / disk_count,
            "fault_tolerance": disk_count - 1 if raid_level == "RAID 1" else FAULT_TOLERANCE[raid_level],
            "disks_for_capacity": disks_for_capacity(params["required_gb"], params["disk_size_gb"]),
            "disks_for_performance": disks_for_performance(total_load, disk_iops), "disks_needed": disks_needed(params, disk_iops)}

def format_calculation(params, metrics):
    reads = params["total_iops"] * params["read_percent"] / 100
    writes, needed = params["total_iops"] - reads, metrics["disks_needed"] or "not achievable"
    return "\n".join([
        f"{params['raid_level']} | {params['num_disks']} disks x {params['disk_size_gb']:g} GB (I/O={IO_SIZE_KB} KB)",
        f"Rotational latency = 30000 / {params['rpm']:g} = {metrics['rotational_latency_ms']:.3f} ms",
        f"Transfer time = {IO_SIZE_KB} KB / {params['transfer_rate_mbps']:g} MB/s = {metrics['transfer_time_ms']:.4f} ms",
        f"Service time = {params['seek_ms']:g} + {metrics['rotational_latency_ms']:.3f} + {metrics['transfer_time_ms']:.4f} = {metrics['service_time_ms']:.4f} ms",
        f"IOPS/disk = {metrics['disk_iops']:.2f} | Write penalty = {metrics['write_penalty']}",
        f"Disk load = {reads:g} + {writes:g} x {metrics['write_penalty']} = {metrics['disk_load_iops']:.1f} IOPS ({metrics['load_per_disk_iops']:.1f}/disk)",
        f"Capacity: raw={metrics['raw']:g} GB, usable={metrics['usable']:g} GB (parity={metrics['parity']:g}, mirror={metrics['mirror']:g}), redundancy={metrics['redundancy_percent']:.2f}%",
        f"Fault tolerance = {metrics['fault_tolerance']} disk(s) | Disks(cap)={metrics['disks_for_capacity']} | Disks(perf)={metrics['disks_for_performance']} | Needed={needed}"])
