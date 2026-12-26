"""Automated tests (run:  python -m unittest discover -s tests -v)."""
import itertools
import os
import shutil
import sys
import tempfile
import threading
import unittest

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from modules import data_analysis, data_cleaning, raid_calculations as calc, raid_simulation as sim  # noqa: E402

FAST = dict(seek_ms=0, rpm=10_000_000, transfer_rate_mbps=100_000)       # tiny sleeps -> quick tests


def params(**changes):
    return {**calc.DEFAULT_PARAMS, **FAST, "strip_size_kb": 4, **changes}


class TestCase(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.folder)


class Calculations(unittest.TestCase):
    def test_1_scenario_a_by_hand(self):
        r = calc.calculate(calc.DEFAULT_PARAMS)               # 4 disks, 15000 rpm, RAID 5, 1200 IOPS, 67 % reads
        self.assertEqual(r["rotational_latency_ms"], 2.0)
        self.assertAlmostEqual(r["service_time_ms"], 7.0977, places=3)
        self.assertAlmostEqual(r["disk_iops"], 140.89, places=1)
        self.assertAlmostEqual(r["disk_load_iops"], 1200 * 0.67 + 1200 * 0.33 * 4)
        self.assertEqual((r["raw"], r["usable"], r["redundancy_percent"]), (800, 600, 25))

    def test_capacity_and_penalties(self):
        expected = {"RAID 0": (1200, 1), "RAID 1": (200, 6), "RAID 5": (1000, 4), "RAID 6": (800, 6), "RAID 10": (600, 2)}
        for level, (usable, penalty) in expected.items():
            self.assertEqual(calc.usable_capacity_gb(6, 200, level), usable)
            self.assertEqual(calc.write_penalty(level, 6), penalty)

    def test_invalid_input_is_rejected(self):
        for level, disks in [("RAID 0", 1), ("RAID 5", 2), ("RAID 6", 3), ("RAID 10", 5)]:
            with self.assertRaises(ValueError):
                calc.validate_raid(disks, level)
        for change in [{"rpm": 0}, {"seek_ms": -1}, {"read_percent": 101}, {"strip_size_kb": 0}, {"total_iops": -5}]:
            with self.assertRaises(ValueError):
                calc.validate_params({**calc.DEFAULT_PARAMS, **change})


class Simulation(TestCase):
    def test_2_raid0_stripes_evenly(self):
        data = bytes(100 * 4096)                              # exactly 100 blocks of 4 KB
        _, stripe_map = sim.run_block_simulation(data, params(raid_level="RAID 0", num_disks=2), self.folder)
        for disk in range(2):
            self.assertEqual(len(os.listdir(sim.disk_folder(self.folder, disk))), 50)

    def test_3_no_threads_left_behind(self):
        before = threading.active_count()
        for _ in range(2):
            sim.run_block_simulation(os.urandom(50_000), params(), self.folder)
        self.assertEqual(threading.active_count(), before)

    def snapshot(self, disk):
        folder = sim.disk_folder(self.folder, disk)
        files = {}
        for name in os.listdir(folder):
            with open(os.path.join(folder, name), "rb") as handle:
                files[name] = handle.read()
        return files

    def test_4_rebuild_is_byte_for_byte(self):
        cases = [("RAID 1", 3, 1), ("RAID 5", 4, 1), ("RAID 6", 5, 2), ("RAID 10", 4, 1)]
        for level, disks, tolerance in cases:
            p = params(raid_level=level, num_disks=disks)
            _, stripe_map = sim.run_block_simulation(os.urandom(70_001), p, self.folder)
            originals = [self.snapshot(d) for d in range(disks)]
            for failed in itertools.combinations(range(disks), tolerance):
                for disk in failed:
                    sim.fail_disk(self.folder, disk)
                report = sim.simulate_rebuild(list(failed), stripe_map, 0, self.folder)
                self.assertTrue(report["success"], f"{level} failed {failed}: {report['message']}")
                for disk in failed:
                    self.assertEqual(self.snapshot(disk), originals[disk], f"{level} disk {disk}")

    def test_unrecoverable_cases_are_reported(self):
        _, stripe_map = sim.run_block_simulation(os.urandom(20_000), params(raid_level="RAID 5"), self.folder)
        sim.fail_disk(self.folder, 0)
        sim.fail_disk(self.folder, 1)
        self.assertFalse(sim.simulate_rebuild([0, 1], stripe_map, 0, self.folder)["success"])


class DataAndExport(TestCase):
    def test_cleaning_counts(self):
        path = os.path.join(self.folder, "messy.csv")
        with open(path, "w") as handle:
            handle.write("name,score\n  Ali ,10\nAli,10\nMona,\nOmar,abc\nSara,7\nNour,8\nHany,9\nAdel,6\n")
        result = data_cleaning.clean_dataset(data_cleaning.load_dataset(path))
        self.assertEqual((result.before["missing_values"], result.before["inconsistent_values"]), (1, 1))
        self.assertEqual(result.after["rows"], 5)             # Ali, Sara, Nour, Hany, Adel
        self.assertGreater(result.efficiency["space_saved"], 0)

    def test_5_export_integrity(self):
        dataset = data_cleaning.load_dataset(os.path.join(os.path.dirname(__file__), "..", "data", "sample_dataset.csv"))
        cleaned = data_cleaning.clean_dataset(dataset)
        p = params()
        result, _ = sim.run_block_simulation(cleaned.data, p, self.folder)
        runs = data_analysis.append_run(data_analysis.new_results_frame(),
                                        data_analysis.make_run_record(result, p, calc.calculate(p)))
        target = data_analysis.export_report(self.folder, p, dataset, cleaned, runs, [])
        for name in ("RAID_Report.csv", "Summary.txt", "config.json", "plot_1.png", "Cleaned_Dataset.csv"):
            self.assertTrue(os.path.isfile(os.path.join(target, name)), name)
        report = pd.read_csv(os.path.join(target, "RAID_Report.csv"))
        self.assertTrue(set(data_analysis.REQUIRED_COLUMNS) <= set(report.columns))
        self.assertTrue(report[["TotalTime_s", "IOPS_effective", "Throughput_MBps"]].gt(0).all().all())


class Interface(unittest.TestCase):
    def test_gradio_interface_builds(self):
        import gradio as gr
        import run as app_module

        app = app_module.build_interface()
        self.assertIsInstance(app, gr.Blocks)
        app.close()


if __name__ == "__main__":
    unittest.main()
