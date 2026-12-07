import contextlib
import csv
import datetime
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from emo_ocsort import sysmon
from tools import summarize_sysmon


ROOT = Path(__file__).resolve().parents[1]


class TestTegraStatsParser(unittest.TestCase):
    def test_existing_log_and_first_line_values(self):
        lines = [
            'RAM 2444/30697MB SWAP 0/0MB CPU [0%@2201,0%@2201,0%@2201,0%@2201,0%@2201,0%@2201,0%@2201,0%@2201,0%@2201,0%@2201,100%@2201,0%@2201] '
            'GR3D_FREQ 1% cpu@41.5C tj@41.5C VDD_GPU_SOC 4401mW/4400mW VDD_CPU_CV 3601mW/3600mW VIN_SYS_5V0 3511mW/3510mW',
            'RAM 2500/30697MB CPU [10%@2201] GR3D_FREQ 2% cpu@42C',
        ]
        parsed = [sysmon.parse_tegrastats_line(line) for line in lines]
        self.assertGreaterEqual(sum(x['ram_used_mb'] is not None for x in parsed) / len(lines), 0.99)
        first = parsed[0]
        self.assertEqual((first['ram_used_mb'], first['ram_total_mb']), (2444, 30697))
        self.assertEqual(len(first['cpu_cores']), 12)
        self.assertEqual(first['cpu_cores'][10], {'util_pct': 100.0, 'freq_mhz': 2201.0})
        self.assertEqual(first['temperatures_c']['cpu'], 41.5)
        self.assertEqual(first['temperatures_c']['tj'], 41.5)
        self.assertEqual(first['power_mw']['VDD_GPU_SOC']['instant_mw'], 4401)
        self.assertEqual(first['power_mw']['VDD_CPU_CV']['instant_mw'], 3601)
        self.assertEqual(first['power_mw']['VIN_SYS_5V0']['instant_mw'], 3511)

    def test_missing_fields_off_core_and_unknown_rail(self):
        p = sysmon.parse_tegrastats_line(
            'RAM 10/20MB SWAP 1/2MB CPU [off,55%@1000] cpu@42C UNKNOWN_RAIL 12mW/8mW')
        self.assertEqual(p['cpu_cores'], [{'util_pct': None, 'freq_mhz': None},
                                          {'util_pct': 55.0, 'freq_mhz': 1000.0}])
        self.assertIsNone(p['gpu_util_pct'])
        self.assertIsNone(p['gpu_freq_mhz'])
        self.assertEqual(p['power_mw']['UNKNOWN_RAIL']['instant_mw'], 12)
        self.assertEqual(p['temperatures_c']['cpu'], 42)

    def test_bad_log_line_is_counted(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'tegra.log'
            stamp = datetime.datetime.now().strftime('%m-%d-%Y %H:%M:%S')
            path.write_text(f'not a tegrastats record\n{stamp} RAM 1/2MB\n')
            rows = []
            bad = sysmon._merge_log(rows, path, time.time() - 2, time.time() + 2)
            self.assertEqual(bad, 1)
            self.assertEqual(len(rows), 1)


class TestProcSampling(unittest.TestCase):
    def test_current_and_child_process_readable(self):
        child = subprocess.Popen([sys.executable, '-c',
                                  'import time; t=time.process_time();\nwhile time.process_time()-t < .5: pass\ntime.sleep(.2)'])
        try:
            time.sleep(0.1)
            table = sysmon._process_table()
            self.assertIn(os.getpid(), table)
            self.assertIn(child.pid, table)
            tree = sysmon._descendants(table, os.getpid())
            by_pid = {p['pid']: p for p in tree}
            self.assertIn(child.pid, by_pid)
            self.assertGreater(by_pid[os.getpid()]['rss_mb'], 0)
            self.assertGreater(by_pid[child.pid]['rss_mb'], 0)
            self.assertGreaterEqual(by_pid[child.pid]['cpu_seconds'], 0)
        finally:
            child.terminate()
            child.wait(timeout=3)


class TestSysmonSummaries(unittest.TestCase):
    def _write_rows(self, directory):
        path = directory / 'sysmon.csv'
        proc_rows = [
            {'pid': 100, 'label': 'main', 'rss_mb': 10, 'pss_mb': 7, 'cpu_seconds': 1},
            {'pid': 101, 'label': 'sysmon', 'rss_mb': 5, 'pss_mb': 4, 'cpu_seconds': 0.2},
            {'pid': 102, 'label': 'tracker_0', 'rss_mb': 4, 'pss_mb': 3, 'cpu_seconds': 0.3},
        ]
        samples = [
            (100.0, [80, 20], [1400, 1400], 70, 80),
            (100.5, [60, 60], [1400, 1000], 60, 81),
            (102.0, [50, 30], [1000, 1000], 50, 82),
        ]
        with open(path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=['wall_time', 'source', 'tegra_json', 'cpu_cores_json',
                                               'processes_json', 'threads_json', 'raw'])
            w.writeheader()
            for i, (stamp, util, freq, power, temp) in enumerate(samples):
                tegra = {'cpu_cores': [{'util_pct': util[0], 'freq_mhz': freq[0]},
                                       {'util_pct': util[1], 'freq_mhz': freq[1]}],
                         'ram_used_mb': 100 + i * 10, 'swap_used_mb': i,
                         'gpu_util_pct': 10 + i, 'gpu_freq_mhz': None,
                         'temperatures_c': {'cpu': temp},
                         'power_mw': {'RAIL_A': {'instant_mw': power, 'avg_mw': power - 1}}}
                processes = [dict(p, cpu_seconds=p['cpu_seconds'] + i * 0.1) for p in proc_rows]
                sysmon._write_row(w, stamp, 'log', tegra,
                                  {'cpu0': util[0], 'cpu1': util[1]}, processes, threads=[
                                      {'pid': 100, 'tid': 100, 'label': 'main', 'name': 'python',
                                       'cpu_seconds': 1 + i * .1, 'cpu_pct': 50 + i},
                                      {'pid': 100, 'tid': 110, 'label': 'main', 'name': 'python',
                                       'cpu_seconds': .2 + i * .1, 'cpu_pct': 25 + i},
                                  ])

    def test_known_stats_gaps_throttle_and_long_windows(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            self._write_rows(out)
            events = [
                {'type': 'processed', 'sid': 0, 'frame': 1, 'arrival_s': 0.2, 'event_s': 0.3, 'latency_ms': 10},
                {'type': 'dropped', 'sid': 0, 'frame': 2, 'arrival_s': 0.6, 'event_s': 0.7},
                {'type': 'processed', 'sid': 0, 'frame': 3, 'arrival_s': 1.2, 'event_s': 1.3, 'latency_ms': 20},
            ]
            summary = {'frame_events': events, 'latency_ms_mean': 15, 'drop_ratio': 1/3}
            result = sysmon.summarize_capture(out, 100, 102, interval=.5, long_window_s=1,
                                               temp_threshold_c=80, runner_summary=summary)
            self.assertAlmostEqual(result['cpu']['max_core_mean_pct'], 190 / 3)
            self.assertEqual(result['cpu']['cores_over_50_mean'], 1)
            self.assertEqual(result['cpu']['hottest_core_util_pct_p50'], 60)
            self.assertEqual(result['window']['sample_gap_max_s'], 1.5)
            self.assertEqual(len(result['window']['gaps']), 1)
            self.assertEqual(result['gpu']['gpu_util_pct']['mean'], 11)
            self.assertEqual(result['gpu']['gpu_util_pct']['p95'], 11.9)
            self.assertEqual(result['gpu']['gpu_util_pct']['max'], 12)
            self.assertEqual(result['power']['RAIL_A']['mean_mw'], 60)
            self.assertEqual(result['power']['RAIL_A']['p95_mw'], 69)
            self.assertEqual(result['power']['RAIL_A']['max_mw'], 70)
            self.assertEqual(result['mem']['ram_used_mb']['max'], 120)
            self.assertEqual(len(result['cpu']['threads']), 2)
            self.assertEqual(result['cpu']['threads'][0]['cpu_pct_mean'], 51)
            self.assertTrue(result['thermal']['throttle_suspected'])
            self.assertEqual(result['thermal']['max_c']['cpu'], 82)
            self.assertEqual(result['windows'][0]['drop_ratio'], .5)
            self.assertEqual(result['windows'][1]['latency_ms_p95'], 20)

    def test_comparison_and_accept_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            phase = Path(tmp) / 'phase4'
            phase.mkdir()
            for exp, proc, drop, ipc in [('trial__proc0__r1', False, .1, 2),
                                         ('trial__proc0__r2', False, .2, 4),
                                         ('trial__proc1__r1', True, .05, 1)]:
                d = phase / exp
                d.mkdir()
                (d / 'config.json').write_text(json.dumps({'tracker_procs': proc}))
                (d / 'summary.json').write_text(json.dumps({'drop_ratio': drop, 'throughput_fps': 100,
                    'latency_ms_mean': 10, 'latency_ms_p95': 20, 'latency_ms_p99': 30, 'latency_ms_max': 40,
                    'ms_per_processed_frame': {'ipc': ipc}, 'det_busy_ratio': .5}))
                (d / 'sysmon.json').write_text(json.dumps({'cpu': {'max_core_mean_pct': 40},
                    'gpu': {'gpu_util_pct': {'mean': 50}}, 'mem': {'ram_used_mb': {'max': 100},
                    'total_pss_mb_max': 20}, 'power': {}, 'thermal': {'max_c': {'cpu': 60}}}))
            no_monitor = phase / 'offline_monitor_off__r1'
            no_monitor.mkdir()
            (no_monitor / 'config.json').write_text(json.dumps({'tracker_procs': False}))
            (no_monitor / 'summary.json').write_text(json.dumps({'drop_ratio': 0, 'throughput_fps': 90,
                'latency_ms_mean': None, 'latency_ms_p95': None, 'latency_ms_p99': None,
                'latency_ms_max': None, 'ms_per_processed_frame': {}, 'det_busy_ratio': 0}))
            no_monitor_group = summarize_sysmon.load_groups(phase)['offline_monitor_off__proc0']
            self.assertIsNone(no_monitor_group['max_core_mean_pct']['mean'])
            accept = phase / 'limits.json'
            accept.write_text(json.dumps({'ipc_ms_mean_max': 3, 'drop_ratio_max': .2}))
            with mock.patch.object(summarize_sysmon.paths, 'output_root', return_value=Path(tmp)), \
                 mock.patch.object(sys, 'argv', ['summarize_sysmon.py', '--phase', 'phase4',
                                                  '--compare', 'trial__proc0', 'trial__proc1',
                                                  '--accept', str(accept), '--config', 'trial__proc0']), \
                 contextlib.redirect_stdout(io.StringIO()) as output:
                summarize_sysmon.main()
            text = output.getvalue()
            self.assertIn('delta (B-A)', text)
            self.assertIn('ipc_ms_mean_max', text)
            self.assertIn('result=PASS', text)
            self.assertTrue((phase / 'sysmon_summary.csv').exists())
            self.assertTrue((phase / 'sysmon_summary.md').exists())

    def test_log_capture_process_merges_timestamped_tegra_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'exp'
            out.mkdir()
            log = Path(tmp) / 'tegrastats.log'
            log.write_text('')
            proc = subprocess.Popen([sys.executable, '-m', 'emo_ocsort.sysmon', 'capture',
                                     '--out', str(out), '--pid', str(os.getpid()), '--interval', '0.05',
                                     '--source', 'log', '--log', str(log)], cwd=ROOT)
            try:
                ready = out / 'sysmon.ready'
                deadline = time.monotonic() + 5
                while not ready.exists() and proc.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertTrue(ready.exists())
                stamp = datetime.datetime.now().strftime('%m-%d-%Y %H:%M:%S')
                log.write_text(f'{stamp} RAM 10/20MB SWAP 0/4MB CPU [10%@1000] GR3D_FREQ 1% cpu@40C RAIL_X 20mW/19mW\n')
                time.sleep(0.15)
                proc.terminate()
                proc.wait(timeout=5)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=5)
            rows = sysmon._read_csv(out / 'sysmon.csv')
            self.assertTrue(any(row['tegra'] and row['tegra']['ram_used_mb'] == 10 for row in rows))
            status = json.loads((out / 'sysmon_capture_status.json').read_text())
            self.assertEqual(status['source'], 'log')
            self.assertEqual(status['bad_tegrastats_lines'], 0)


if __name__ == '__main__':
    unittest.main()
