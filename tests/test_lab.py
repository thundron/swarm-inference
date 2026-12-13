"""Stdlib-only tests for the lab.

These run without NumPy and without Docker:

    python3 -m unittest tests/test_lab.py -v

They cover numpy-free imports, checkpoint geometry (260K and 15M), the
dynamic cutover policy helpers, thread-safety structure, the runner's cleanup
and argument policy, and the verified invariants over the real ``data/`` tree.
"""
from __future__ import annotations

import contextlib
import importlib
import io
import re
import struct
import subprocess
import sys
import threading
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

LAB_MODULES = ['lab', 'lab.model', 'lab.worker', 'lab.spec', 'lab.migrate',
               'lab.prefix', 'lab.runner', 'lab.summarize']
GEOMETRY_260K = (64, 172, 5, 8, 4, 512, 512)    # dim, hidden, layers, heads, kv heads, vocab, seq
GEOMETRY_15M = (288, 768, 6, 6, 6, 32000, 256)

from lab import migrate, model, prefix, runner, summarize, worker  # noqa: E402


def header(geometry, vocab_sign: int = 1) -> bytes:
    """Build a llama2.c legacy 28-byte checkpoint header."""
    dim, hidden, layers, heads, kv_heads, vocab, seq = geometry
    return struct.pack('<7i', dim, hidden, layers, heads, kv_heads, vocab * vocab_sign, seq)


class NumpyFreeImportTests(unittest.TestCase):
    """Every lab module must import on a host without NumPy."""

    def test_modules_import_without_numpy(self):
        code = (
            'import sys, importlib\n'
            'sys.modules["numpy"] = None\n'  # any "import numpy" now raises ImportError
            f'for name in {LAB_MODULES!r}:\n'
            '    importlib.import_module(name)\n'
            'assert "numpy" not in sys.modules or sys.modules["numpy"] is None\n'
            'print("ok")\n'
        )
        result = subprocess.run([sys.executable, '-c', code], cwd=REPO, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('ok', result.stdout)

    def test_require_numpy_reports_missing_dependency(self):
        code = (
            'import sys\n'
            'sys.modules["numpy"] = None\n'
            'import lab.model as m\n'
            'try:\n'
            '    m.require_numpy()\n'
            'except RuntimeError as exc:\n'
            '    print("RuntimeError:", exc)\n'
        )
        result = subprocess.run([sys.executable, '-c', code], cwd=REPO, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('NumPy is required', result.stdout)


class ModelRegistryTests(unittest.TestCase):
    """Pinned checkpoints and header geometry."""

    def test_registry_has_both_pinned_checkpoints(self):
        self.assertEqual(set(model.MODEL_SPECS), {'stories260K', 'stories15M'})
        for spec in model.MODEL_SPECS.values():
            self.assertRegex(spec.sha256, r'^[0-9a-f]{64}$')
            self.assertTrue(spec.url.startswith('https://huggingface.co/'))
            self.assertTrue(spec.description)
        self.assertEqual(model.MODEL_SPECS['stories260K'].filename, 'stories260K.bin')
        self.assertEqual(model.MODEL_SPECS['stories15M'].filename, 'stories15M.bin')

    def test_parse_260k_header(self):
        cfg = model.parse_checkpoint_header(header(GEOMETRY_260K))
        self.assertEqual((cfg.dim, cfg.n_layers, cfg.n_heads, cfg.n_kv_heads), (64, 5, 8, 4))
        self.assertEqual((cfg.vocab_size, cfg.seq_len, cfg.shared_weights), (512, 512, True))
        self.assertEqual(cfg.kv_dim, 32)

    def test_parse_15m_header(self):
        cfg = model.parse_checkpoint_header(header(GEOMETRY_15M))
        self.assertEqual((cfg.dim, cfg.n_layers, cfg.n_heads, cfg.n_kv_heads), (288, 6, 6, 6))
        self.assertEqual(cfg.kv_dim, 288)

    def test_negative_vocab_marks_unshared_weights(self):
        cfg = model.parse_checkpoint_header(header(GEOMETRY_260K, vocab_sign=-1))
        self.assertEqual(cfg.vocab_size, 512)
        self.assertFalse(cfg.shared_weights)

    def test_header_rejects_short_and_inconsistent_input(self):
        with self.assertRaises(ValueError):
            model.parse_checkpoint_header(b'\x00' * 10)
        with self.assertRaises(ValueError):
            model.parse_checkpoint_header(header((65, 172, 5, 8, 4, 512, 512)))  # dim not divisible by heads
        with self.assertRaises(ValueError):
            model.parse_checkpoint_header(header((64, 172, 5, 8, 3, 512, 512)))  # kv heads do not divide heads

    def test_kv_bytes_260k_stage1_is_768(self):
        cfg = model.parse_checkpoint_header(header(GEOMETRY_260K))
        self.assertEqual(model.kv_bytes_per_position(cfg, 3), 768)  # 2 * 3 * 32 * 4

    def test_kv_bytes_15m_stage_is_11520(self):
        cfg = model.parse_checkpoint_header(header(GEOMETRY_15M))
        self.assertEqual(model.kv_bytes_per_position(cfg, 5), 11520)  # 2 * 5 * 288 * 4

    def test_kv_bytes_rejects_out_of_range_stage(self):
        cfg = model.parse_checkpoint_header(header(GEOMETRY_260K))
        for layers in (0, 6):
            with self.assertRaises(ValueError):
                model.kv_bytes_per_position(cfg, layers)

    def test_verify_checkpoint_rejects_unpinned_bytes(self):
        with self.assertRaises(ValueError):
            model.verify_checkpoint(b'not a checkpoint')


class CutoverPolicyTests(unittest.TestCase):
    """Dynamic transfer estimates replace the hardcoded 768 B/pos and 2.0 s."""

    BW = 12_500_000.0  # 100 Mbit/s netem rate in bytes per second

    def test_transfer_estimate_scales_with_bytes_not_constant(self):
        self.assertAlmostEqual(migrate.estimate_transfer_s(768 * 100, self.BW), 0.006144)
        self.assertNotAlmostEqual(migrate.estimate_transfer_s(768 * 100, self.BW), 2.0)
        self.assertEqual(migrate.estimate_transfer_s(0, self.BW), 0.0)

    def test_transfer_estimate_rejects_bad_inputs(self):
        with self.assertRaises(ValueError):
            migrate.estimate_transfer_s(-1, self.BW)
        with self.assertRaises(ValueError):
            migrate.estimate_transfer_s(1, 0)

    def test_260k_and_15m_freeze_estimates_use_their_own_geometry(self):
        cfg_260 = model.parse_checkpoint_header(header(GEOMETRY_260K))
        cfg_15m = model.parse_checkpoint_header(header(GEOMETRY_15M))
        per_pos_260 = model.kv_bytes_per_position(cfg_260, 3)   # 768
        per_pos_15m = model.kv_bytes_per_position(cfg_15m, 5)   # 11520
        gaps = [90.0, 90.0, 90.0, 90.0]
        freeze_260 = migrate.freeze_estimate_ms(per_pos_260, 384, gaps, self.BW)
        freeze_15m = migrate.freeze_estimate_ms(per_pos_15m, 384, gaps, self.BW)
        # Transfer part is 1000 * pos * bytes / bandwidth; the slow-leg part (3 * 90 ms) is shared.
        self.assertAlmostEqual(freeze_260 - 270.0, 1000 * 384 * 768 / self.BW)
        self.assertAlmostEqual(freeze_15m - 270.0, 1000 * 384 * 11520 / self.BW)
        self.assertGreater(freeze_15m, freeze_260)

    def test_should_cutover_requires_slow_steps(self):
        self.assertFalse(migrate.should_cutover([10.0, 10.0, 10.0, 10.0], 24, 3.0, 1.0))
        self.assertFalse(migrate.should_cutover([90.0, 90.0], 24, 3.0, 1.0))

    def test_should_cutover_compares_saving_against_freeze(self):
        gaps = [90.0, 90.0, 90.0, 90.0]
        self.assertTrue(migrate.should_cutover(gaps, 24, 3.0, 100.0))    # 24*87 > 200
        self.assertFalse(migrate.should_cutover(gaps, 24, 3.0, 1200.0))  # saving cannot cover 2x freeze

    def test_cutover_decision_flips_across_geometries(self):
        """The same slow-step history yields different freezes at 260K and 15M."""
        gaps = [90.0, 90.0, 90.0, 90.0]
        freeze_260 = migrate.freeze_estimate_ms(768, 1, gaps, self.BW)
        freeze_15m = migrate.freeze_estimate_ms(11520, 1000, gaps, self.BW)
        self.assertTrue(migrate.should_cutover(gaps, 24, 3.0, freeze_260))
        self.assertFalse(migrate.should_cutover(gaps, 24, 3.0, freeze_15m))

    def test_prefix_module_reuses_migrate_policy(self):
        self.assertIs(prefix.moved_kv_bytes_per_position, migrate.moved_kv_bytes_per_position)
        self.assertIs(prefix.estimate_transfer_s, migrate.estimate_transfer_s)

    def test_update_bandwidth_measures_when_possible(self):
        self.assertEqual(migrate.update_bandwidth(5.0, 0, 1.0), 5.0)
        self.assertEqual(migrate.update_bandwidth(5.0, 100, 0.0), 5.0)
        self.assertEqual(migrate.update_bandwidth(5.0, 100, 2.0), 50.0)


class ThreadSafetyTests(unittest.TestCase):
    """Shared dicts are guarded by explicit locks."""

    def test_stage_registry_locks_shared_state(self):
        registry = worker.StageRegistry()
        self.assertIsInstance(registry.lock, type(threading.Lock()))
        self.assertEqual(registry.sessions, {})
        self.assertEqual(registry.pipes, {})
        self.assertEqual(registry.calls, 0)
        key = registry.new_key()
        registry.set_position(key, 7)
        self.assertEqual(registry.sessions[key], 7)
        self.assertEqual(registry.count_call(), 1)
        registry.release(key)
        self.assertNotIn(key, registry.sessions)

    def test_stage_registry_survives_concurrent_updates(self):
        registry = worker.StageRegistry()
        threads = [threading.Thread(target=lambda: [registry.count_call() for _ in range(500)])
                   for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(registry.calls, 4000)

    def test_migration_state_uses_one_lock_for_condition(self):
        state = migrate.MigrationState('b', 'shard', '/unused')
        self.assertIsInstance(state.lock, type(threading.Lock()))
        self.assertIs(state.cv._lock, state.lock)
        self.assertEqual((state.sessions, state.pipes, state.receipts, state.calls), ({}, {}, {}, 0))


class WireHelperTests(unittest.TestCase):
    """Protocol helpers used by the stage server and client."""

    def test_int32_round_trip(self):
        values = [1, 403, 407, 0, 511]
        self.assertEqual(worker.unpack_i32(worker.pack_i32(values)), values)

    def test_unpack_rejects_misaligned_payload(self):
        with self.assertRaises(worker.ProtocolError):
            worker.unpack_i32(b'\x00\x01\x02')

    def test_percentile_matches_linear_interpolation(self):
        self.assertEqual(worker.percentile([1.0, 2.0, 3.0, 4.0], 50), 2.5)
        self.assertAlmostEqual(worker.percentile([1.0, 2.0, 3.0, 4.0], 95), 3.85)
        with self.assertRaises(ValueError):
            worker.percentile([], 50)

    def test_spec_helpers_come_from_worker(self):
        from lab import spec
        self.assertIs(spec.pack_i32, worker.pack_i32)
        self.assertIs(spec.unpack_i32, worker.unpack_i32)


class RunnerPolicyTests(unittest.TestCase):
    """Argument policy and cleanup structure of the Docker runner."""

    def parse(self, *argv):
        parser = runner.build_parser()
        args = parser.parse_args(list(argv))
        runner.validate_args(args)
        return args

    def test_default_arguments_are_valid(self):
        args = self.parse()
        self.assertEqual(args.model, 'stories260K')
        self.assertEqual(args.prompt, [1])
        self.assertEqual(args.rtts_list, [0.0, 50.0, 200.0])

    def test_suite_flags_imply_migration_topology(self):
        args = self.parse('--cutover-suite')
        self.assertTrue(args.prefix_suite and args.migration)
        self.assertEqual((args.stages, args.peers, args.tokens), (2, 3, 64))

    def test_invalid_dimensions_are_rejected(self):
        with self.assertRaises(ValueError):
            self.parse('--stages', '6', '--peers', '8')
        with self.assertRaises(ValueError):
            self.parse('--draft-lengths', '2,4')          # must include 0
        with self.assertRaises(ValueError):
            self.parse('--tokens', '1')

    def test_prompt_must_fit_the_checkpoint_context(self):
        args = self.parse('--prompt-ids', '1,2,3')
        cfg = model.parse_checkpoint_header(header(GEOMETRY_260K))
        runner.validate_against_model(args, cfg)
        args.prompt = [600]
        with self.assertRaises(ValueError):
            runner.validate_against_model(args, cfg)

    def test_model_choice_is_restricted_to_registry(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            runner.build_parser().parse_args(['--model', 'stories42M'])

    def test_runner_cleans_up_with_rmtree_not_rmdir(self):
        source = (REPO / 'lab' / 'runner.py').read_text()
        self.assertIn('shutil.rmtree(folder, ignore_errors=True)', source)
        self.assertNotRegex(source, r'folder\.rmdir\(\)')

    def test_fetch_checkpoint_rejects_digest_mismatch(self):
        import tempfile
        spec = model.MODEL_SPECS['stories260K']
        with tempfile.TemporaryDirectory() as tmp:
            bogus = Path(tmp) / spec.filename
            bogus.write_bytes(b'corrupted checkpoint bytes')
            with self.assertRaises(RuntimeError):
                runner.fetch_checkpoint(spec, Path(tmp))


class PortabilityTests(unittest.TestCase):
    """No machine-specific paths or embedded secrets in the lab sources."""

    def test_no_hardcoded_user_paths(self):
        needle = '/' + 'Users' + '/'  # assembled so this file does not contain the literal
        for path in (REPO / 'lab').glob('*.py'):
            self.assertNotIn(needle, path.read_text(), path.name)
        self.assertNotIn(needle, (REPO / 'lab' / 'Dockerfile').read_text())

    def test_dockerfile_is_clean_and_pinned(self):
        text = (REPO / 'lab' / 'Dockerfile').read_text()
        self.assertIn('FROM python:3.12-slim', text)
        self.assertIn('numpy==2.2.6', text)
        self.assertIn('iproute2', text)
        self.assertIn('WORKDIR /app', text)
        self.assertIn('COPY lab ./lab', text)


class SummaryInvariantTests(unittest.TestCase):
    """Verified invariants over the curated benchmark data."""

    DATA = REPO / 'data'

    @classmethod
    def setUpClass(cls):
        cls.emu = summarize.summarize_emulated(cls.DATA)
        cls.nat = summarize.summarize_native(cls.DATA)

    def check(self, section, name):
        matches = [c for c in section.values() for c in c.get('checks', []) if c['name'] == name]
        self.assertEqual(len(matches), 1, f'expected one check named {name}')
        return matches[0]

    def assertPassed(self, section, name):
        check = self.check(section, name)
        self.assertTrue(check['passed'], f"{name}: {check['detail']}")

    def test_every_emulated_check_passes(self):
        for block in self.emu.values():
            for c in block.get('checks', []):
                self.assertTrue(c['passed'], f"{c['name']}: {c['detail']}")

    def test_every_native_check_passes(self):
        for block in self.nat.values():
            for c in block.get('checks', []):
                self.assertTrue(c['passed'], f"{c['name']}: {c['detail']}")

    def test_24_peer_fast_route_beats_slow_route(self):
        headline = self.emu['route_locality']['headline']
        self.assertGreater(headline['fast_tok_s_200ms'], 20)
        self.assertLess(headline['slow_tok_s_200ms'], 3)

    def test_speculation_helps_only_when_rtt_is_large(self):
        rows = {(r['rtt_ms'], r['k']): r['decode_tok_s'] for r in self.emu['speculative']['rows']}
        k_max = max(k for _, k in rows)
        self.assertGreater(rows[(200.0, k_max)], rows[(200.0, 0)])
        self.assertLess(rows[(0.0, k_max)], rows[(0.0, 0)])

    def test_cutover_reuse_worst_gap_below_prefix_five_of_five(self):
        rows = {(r['scenario'], r['policy']): r['worst_gap_ms'] for r in self.emu['cutover']['rows']
                if r['context'] == 384}
        self.assertLess(rows[('long', 'reuse')], rows[('long', 'prefix')])
        paired = next(p for p in self.emu['cutover']['paired']
                      if p['scenario'] == 'long' and p['comparison'] == 'reuse vs prefix')
        self.assertEqual((paired['n'], paired['wins']), (5, 5))
        self.assertPassed(self.emu, 'reuse_worst_gap_beats_prefix_long_5_of_5')

    def test_cutfail_aborts_and_stays_on_primary(self):
        self.assertPassed(self.emu, 'cutfail_aborts_and_stays_primary')

    def test_budgeted_admission_is_timely_more_than_static(self):
        rows = {r['policy']: r for r in self.nat['admission']['rows']}
        self.assertGreater(rows['budget']['timely'], rows['static']['timely'])
        self.assertEqual(sum(r['trials'] for r in rows.values()), 120)

    def test_soak_twelve_cycles_no_duplicate_effects(self):
        row = self.nat['soak']['rows'][0]
        self.assertEqual(row['effects'], 12)
        self.assertEqual(row['cycles'], 12)
        self.assertEqual(row['duplicate_effects'], 0)

    def test_snapshot_negative_rejects_every_corruption(self):
        rows = self.nat['snapshot_negative']['rows']
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(r['rejected'] for r in rows))

    def test_route_3to1_faster_with_identical_tokens(self):
        rows = {r['ratio']: r for r in self.nat['route_ratio']['rows']}
        self.assertLess(rows['3:1']['wall_s'], rows['1:1']['wall_s'])
        self.assertEqual(rows['3:1']['tokens'], rows['1:1']['tokens'])

    def test_sync_durable_policy_loses_no_acknowledged_tokens(self):
        self.assertPassed(self.nat, 'sync_policy_loses_nothing')

    def test_summarize_is_stdlib_only(self):
        source = (REPO / 'lab' / 'summarize.py').read_text()
        self.assertIsNone(re.search(r'^\s*(import|from)\s+numpy', source, re.MULTILINE))

    def test_cli_report_and_exit_status(self):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            status = summarize.main(['--data-dir', str(self.DATA)])
        self.assertEqual(status, 0)
        report = buffer.getvalue()
        self.assertIn('Result: all checks passed', report)
        self.assertIn('Emulated', report)
        self.assertIn('Native', report)

    def test_cli_json_output_parses(self):
        import json
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            summarize.main(['--json', '--data-dir', str(self.DATA)])
        self.assertTrue(json.loads(buffer.getvalue())['all_checks_passed'])


if __name__ == '__main__':
    unittest.main()
