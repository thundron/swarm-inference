"""Unified stdlib summarizer for the curated benchmark JSON under ``data/``.

Reads ``data/emulated/`` and ``data/native/`` and computes medians, paired
differences, and named invariant checks. Uses only the standard library, so it
runs on hosts without NumPy.

CLI::

    python3 -m lab.summarize [--json] [--data-dir data]

The exit status is 0 when every invariant check passes and 1 otherwise.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import OrderedDict
from pathlib import Path

KIB = 1024
SLOW_TARGET_MS = 200.0


# --- Helpers ----------------------------------------------------------------

def load(path) -> object:
    """Read a benchmark JSON file.

    Raises:
        FileNotFoundError: naming the missing file.
    """
    p = Path(path)
    try:
        return json.loads(p.read_text())
    except FileNotFoundError as exc:
        raise FileNotFoundError(f'missing benchmark file: {p}') from exc


def _med(values):
    """Median of non-null values, or ``None`` if none remain."""
    kept = [v for v in values if v is not None]
    return statistics.median(kept) if kept else None


def _mean(values):
    """Mean of non-null values, or ``None`` if none remain."""
    kept = [v for v in values if v is not None]
    return statistics.fmean(kept) if kept else None


def _r(value, digits=3):
    """Round a float for display, passing ``None`` through."""
    return None if value is None else round(value, digits)


def _check(name: str, passed: bool, detail: str) -> dict:
    """Build one named invariant record."""
    return {'name': name, 'passed': bool(passed), 'detail': detail}


def _target(value):
    """Normalise a ``target_rtt_ms`` field: ``'local'`` becomes ``None``."""
    return None if value == 'local' else float(value)


def _baseline_tokens(runs) -> list:
    """Greedy token IDs from the local single-node reference run."""
    local = [r for r in runs if r.get('target_rtt_ms') == 'local']
    if not local:
        raise ValueError('no local reference run in benchmark file')
    return local[0]['trials'][0]['tokens']


def _tokens_match(tokens, reference) -> bool:
    """True if ``tokens`` is a prefix of the reference greedy stream."""
    return tokens == reference[:len(tokens)]


# --- Emulated ----------------------------------------------------------------

def _rtt_sweep(doc: dict) -> dict:
    """Decode throughput by RTT and route for the 8-peer sweep."""
    runs = doc['runs']
    reference = _baseline_tokens(runs)
    local = _med([r['decode_tok_s'] for r in runs if _target(r['target_rtt_ms']) is None])
    groups: "OrderedDict" = OrderedDict()
    for r in runs:
        target = _target(r['target_rtt_ms'])
        if target is None:
            continue
        groups.setdefault((target, tuple(r['route'])), []).append(r)
    rows = []
    for (target, route), rs in sorted(groups.items()):
        rows.append(dict(
            rtt_ms=target, route=list(route), n=len(rs),
            decode_tok_s=_r(_med([r['decode_tok_s'] for r in rs])),
            ttft_ms=_r(_med([r['ttft_ms'] for r in rs])),
            itl_p50_ms=_r(_med([r['itl_p50_ms'] for r in rs])),
        ))
    remote = [r for r in runs if _target(r['target_rtt_ms']) is not None]
    worst = max(r['decode_tok_s'] for r in remote)
    tokens_ok = all(_tokens_match(t['tokens'], reference) for r in runs for t in r['trials'])
    checks = [
        _check('remote_slower_than_local', worst < local,
               f'local {local:.1f} tok/s vs fastest remote {worst:.1f} tok/s'),
        _check('rtt_sweep_tokens_match_reference', tokens_ok,
               'every trial reproduces the local greedy stream'),
    ]
    return dict(rows=rows, checks=checks, headline=dict(local_tok_s=_r(local, 1)))


def _route_locality(doc: dict) -> dict:
    """Fast-versus-slow route throughput for the 24-peer placement."""
    args = doc['args']
    profile = [float(v) for v in args['profile'].split(',')] if args.get('profile') else [1.0] * args['peers']
    runs = doc['runs']
    reference = _baseline_tokens(runs)
    groups: "OrderedDict" = OrderedDict()
    for r in runs:
        target = _target(r['target_rtt_ms'])
        if target is None:
            continue
        peers = [int(p[1:]) for p in r['route']]
        kind = 'fast' if statistics.fmean(profile[i] for i in peers) < 1.0 else 'slow'
        groups.setdefault((target, kind), []).append(r)
    rows = []
    for (target, kind), rs in sorted(groups.items()):
        rows.append(dict(
            rtt_ms=target, route_class=kind, n=len(rs),
            decode_tok_s=_r(_med([r['decode_tok_s'] for r in rs])),
            ttft_ms=_r(_med([r['ttft_ms'] for r in rs])),
        ))
    fast = _med([r['decode_tok_s'] for r in groups.get((SLOW_TARGET_MS, 'fast'), [])])
    slow = _med([r['decode_tok_s'] for r in groups.get((SLOW_TARGET_MS, 'slow'), [])])
    tokens_ok = all(_tokens_match(t['tokens'], reference) for r in runs for t in r['trials'])
    checks = [
        _check('fast_route_over_20_tok_s_at_200ms', fast is not None and fast > 20,
               f'fast route {fast} tok/s at 200 ms'),
        _check('slow_route_under_3_tok_s_at_200ms', slow is not None and slow < 3,
               f'slow route {slow} tok/s at 200 ms'),
        _check('route_tokens_match_reference', tokens_ok, 'every route reproduces the greedy stream'),
    ]
    return dict(rows=rows, checks=checks, headline=dict(fast_tok_s_200ms=_r(fast, 2),
                                                        slow_tok_s_200ms=_r(slow, 2)))


def _speculative(doc: dict) -> dict:
    """Fixed-route speculative k-sweep at each RTT."""
    runs = doc['runs']
    reference = _baseline_tokens(runs)
    spec_runs = [r for r in runs if 'k' in r]
    groups: "OrderedDict" = OrderedDict()
    for r in spec_runs:
        groups.setdefault((float(r['target_rtt_ms']), r['k']), []).append(r)
    rows = []
    for (rtt, k), rs in sorted(groups.items()):
        blocks = [b for r in rs for b in r['blocks']]
        proposed = sum(b['proposed'] for b in blocks)
        accepted = sum(b['accepted'] for b in blocks)
        rows.append(dict(
            rtt_ms=rtt, k=k, n=len(rs),
            decode_tok_s=_r(_med([r['decode_tok_s'] for r in rs]), 2),
            ttft_ms=_r(_med([r['ttft_ms'] for r in rs]), 2),
            commits_per_call=_r(_med([r['committed_per_call'] for r in rs]), 2),
            accept_pct=_r(100 * accepted / proposed, 1) if proposed else None,
            block_gap_ms=_r(_med([b['gap_ms'] for b in blocks]), 2),
        ))

    def tok(rtt, k):
        return _med([r['decode_tok_s'] for r in groups.get((rtt, k), [])])

    k_max = max(k for _, k in groups)
    checks = [
        _check('spec_200ms_kmax_beats_k0', tok(200.0, k_max) > tok(200.0, 0),
               f'k={k_max}: {tok(200.0, k_max):.2f} vs k=0: {tok(200.0, 0):.2f} tok/s'),
        _check('spec_0ms_kmax_loses_to_k0', tok(0.0, k_max) < tok(0.0, 0),
               f'k={k_max}: {tok(0.0, k_max):.2f} vs k=0: {tok(0.0, 0):.2f} tok/s'),
        _check('spec_tokens_match_reference',
               all(_tokens_match(r['tokens'], reference) for r in spec_runs),
               'every speculative run reproduces the greedy stream'),
    ]
    return dict(rows=rows, checks=checks, headline=dict(local_tok_s=_r(
        _med([r['decode_tok_s'] for r in runs if r.get('target_rtt_ms') == 'local']), 1)))


def _live_migration(doc: dict) -> dict:
    """Forced, abort, and policy-driven live handoff scenarios."""
    runs = doc['runs']
    reference = _baseline_tokens(runs)
    trials = [r for r in runs if 'policy' in r]
    groups: "OrderedDict" = OrderedDict()
    for r in trials:
        groups.setdefault((r['scenario'], r['policy']), []).append(r)
    rows = []
    for (scenario, policy), rs in groups.items():
        events = [e for r in rs for e in r['events'] if e['action'] in ('switch', 'abort')]
        rows.append(dict(
            scenario=scenario, policy=policy, n=len(rs),
            total_s=_r(_med([r['total_s'] for r in rs])),
            worst_gap_ms=_r(_med([r['max_gap_ms'] for r in rs]), 1),
            switched=sum(any(e['action'] == 'switch' for e in r['events']) for r in rs),
            aborted=sum(any(e['action'] == 'abort' for e in r['events']) for r in rs),
            handoff_at=_r(_med([e['at'] for e in events]), 1),
            freeze_ms=_r(_med([e.get('freeze_ms') for e in events]), 1),
            kv_bytes=_r(_med([e.get('bytes') for e in events]), 0),
        ))
    forced = [r for r in trials if r['policy'] == 'force']
    aborting = [r for r in trials if r['policy'] == 'abort']
    checks = [
        _check('forced_handoffs_switch', forced and all(
            any(e['action'] == 'switch' for e in r['events']) for r in forced),
               f'{len(forced)} forced runs'),
        _check('abort_runs_abort', aborting and all(
            any(e['action'] == 'abort' for e in r['events']) for r in aborting),
               f'{len(aborting)} abort runs'),
        _check('migration_tokens_match_reference',
               all(_tokens_match(r['tokens'], reference) for r in trials),
               'every migrated run reproduces the greedy stream'),
    ]
    return dict(rows=rows, checks=checks, headline=dict(trials=len(trials)))


def _prefix_rows(runs, key_fields):
    """Shared grouping for prefix and cutover records keyed by ``key_fields``."""
    groups: "OrderedDict" = OrderedDict()
    for r in runs:
        if 'context' not in r:
            continue
        groups.setdefault(tuple(r[f] for f in key_fields), []).append(r)
    rows = []
    for key, rs in groups.items():
        row = dict(zip(key_fields, key))
        row.update(
            n=len(rs),
            switched=[r['switch_after'] for r in rs],
            total_s=_r(_med([r['total_s'] for r in rs])),
            worst_gap_ms=_r(_med([r['max_gap_ms'] for r in rs]), 1),
            freeze_ms=_r(_med([r['freeze_ms'] for r in rs]), 1),
            prefix_KiB=_r(_med([r['prefix_bytes'] / KIB for r in rs]), 2),
            delta_KiB=_r(_med([r['delta_bytes'] / KIB for r in rs]), 2),
            unused_KiB=_r(_med([r['unused_kv_bytes'] / KIB for r in rs]), 2),
        )
        rows.append(row)
    return groups, rows


def _prefix_handoff(doc: dict) -> dict:
    """Stop-and-copy versus prefix copy, across prompt lengths."""
    runs = doc['runs']
    groups, rows = _prefix_rows(runs, ('context', 'scenario', 'policy'))
    pairs = []
    for (context, scenario, policy), rs in groups.items():
        if policy != 'stop':
            continue
        prefix_rs = groups.get((context, scenario, 'prefix'))
        if not prefix_rs:
            continue
        stop_delta = _med([r['delta_bytes'] for r in rs])
        prefix_delta = _med([r['delta_bytes'] for r in prefix_rs])
        # Only pairs where both arms actually moved KV bytes at switch time are comparable.
        if stop_delta and prefix_delta:
            pairs.append((context, scenario, stop_delta, prefix_delta))
    cheaper = all(p < s for _, _, s, p in pairs) and bool(pairs)
    checks = [
        _check('prefix_delta_below_stop_copy', cheaper,
               f'{len(pairs)} switched context/scenario pairs; prefix delta is smaller in each'),
    ]
    return dict(rows=rows, checks=checks, headline=dict(pairs=len(pairs)))


def _cutover(doc: dict) -> dict:
    """Paired direct-ack and wait-versus-freeze experiments at 384 positions."""
    runs = doc['runs']
    groups, rows = _prefix_rows(runs, ('context', 'scenario', 'policy'))
    by_rep: "OrderedDict" = OrderedDict()
    for r in runs:
        if r.get('context') == 384:
            by_rep.setdefault((r['scenario'], r['policy']), {})[r['rep']] = r
    paired = []
    for scenario in ('long', 'transient', 'short'):
        for old, new in (('prefix', 'reuse'), ('reuse', 'decide')):
            a = by_rep.get((scenario, old), {})
            b = by_rep.get((scenario, new), {})
            shared = sorted(set(a) & set(b))
            diffs = [a[i]['max_gap_ms'] - b[i]['max_gap_ms'] for i in shared]
            paired.append(dict(
                scenario=scenario, comparison=f'{new} vs {old}', n=len(diffs),
                median_gap_saving_ms=_r(_med(diffs), 1),
                wins=sum(d > 0 for d in diffs),
            ))
    long_pairs = by_rep.get(('long', 'prefix'), {})
    long_reuse = by_rep.get(('long', 'reuse'), {})
    shared_long = sorted(set(long_pairs) & set(long_reuse))
    reuse_wins = sum(long_reuse[i]['max_gap_ms'] < long_pairs[i]['max_gap_ms'] for i in shared_long)
    fault = by_rep.get(('fault', 'cutfail'), {})
    checks = [
        _check('reuse_worst_gap_beats_prefix_long_5_of_5',
               len(shared_long) == 5 and reuse_wins == 5,
               f'{reuse_wins}/{len(shared_long)} paired reps with lower worst gap'),
        _check('cutfail_aborts_and_stays_primary',
               bool(fault) and all(any(e[0] == 'abort' for e in r['events']) and not r['switch_after']
                                   for r in fault.values()),
               f'{len(fault)} fault reps'),
    ]
    return dict(rows=rows, paired=paired, checks=checks, headline=dict(reps=len(shared_long)))


def summarize_emulated(data_dir) -> dict:
    """Summarise every ``data/emulated`` benchmark file into one dict.

    Raises:
        FileNotFoundError: if a required file is missing.
        ValueError: if a file lacks its local reference run.
    """
    base = Path(data_dir) / 'emulated'
    return dict(
        rtt_sweep=_rtt_sweep(load(base / '8-peers.json')),
        route_locality=_route_locality(load(base / '24-peers.json')),
        speculative=_speculative(load(base / 'spec-fixed-route.json')),
        live_migration=_live_migration(load(base / 'live-migration.json')),
        prefix_handoff=_prefix_handoff(load(base / 'prefix-handoff.json')),
        cutover=_cutover(load(base / 'cutover-5.json')),
    )


# --- Native ----------------------------------------------------------------

def _state_economics(rows) -> dict:
    """Per-state prompt-cache economics from ``state.json``."""
    groups: "OrderedDict" = OrderedDict()
    for r in rows:
        groups.setdefault((r['state'], r['n']), []).append(r)
    out = []
    for (state, n), rs in groups.items():
        out.append(dict(state=state, positions=n, n=len(rs),
                        prompt_ms=_r(_med([r['prompt_ms'] for r in rs]), 1),
                        generate8_s=_r(_med([r['generate8'] for r in rs]), 3),
                        cached=_med([r['cached'] for r in rs]),
                        equal=all(r['equal'] for r in rs)))
    return out


def _calibration(rows) -> list:
    """Per-mode latency and energy from ``calibration.json``."""
    groups: "OrderedDict" = OrderedDict()
    for r in rows:
        groups.setdefault((r['mode'], r['n']), []).append(r)
    return [dict(mode=mode, positions=n, n=len(rs),
                 ttft_s=_r(_med([r['ttft'] for r in rs]), 3),
                 decode_s_per_tok=_r(_med([r['decode'] for r in rs]), 4),
                 joules=_r(_med([r['joules'] for r in rs]), 1))
            for (mode, n), rs in groups.items()]


def _route_ratio(bc: Path) -> dict:
    """Compare the 3:1 and 1:1 route drift runs (same tokens, different wall time)."""
    slow = load(bc / 'drift-1,1.json')
    fast = load(bc / 'drift-3,1.json')
    rows = [dict(ratio='1:1', wall_s=_r(slow['wall']), tokens=slow['tokens'], cache=slow['cache']),
            dict(ratio='3:1', wall_s=_r(fast['wall']), tokens=fast['tokens'], cache=fast['cache'])]
    checks = [
        _check('route_3to1_faster_than_1to1', fast['wall'] < slow['wall'],
               f"3:1 {fast['wall']:.3f}s vs 1:1 {slow['wall']:.3f}s"),
        _check('route_ratio_tokens_identical', slow['tokens'] == fast['tokens'],
               'both ratios produce the same token IDs'),
    ]
    return dict(rows=rows, checks=checks)


def _rebuild(rows) -> dict:
    """Immediate versus drain versus gated rebuild, by onset."""
    groups: "OrderedDict" = OrderedDict()
    for r in rows:
        groups.setdefault((r['policy'], r['onset']), []).append(r)
    out = []
    for (policy, onset), rs in groups.items():
        out.append(dict(
            policy=policy, onset=onset, n=len(rs),
            first_gap_s=_r(_med([r['first_gap'] for r in rs])),
            null_first_gap=sum(r['first_gap'] is None for r in rs),
            ready_s=_r(_med([r['ready'] for r in rs])),
            probe_offered=sum(bool(r['protected_probe_offered']) for r in rs),
            resident_maxgap_s=_r(_med([r['resident_maxgap'] for r in rs])),
            gpu_j=_r(_med([r['gpu_j'] for r in rs]), 1),
        ))
    return dict(rows=out)


def _admission(rows) -> dict:
    """Budgeted versus static versus shared admission over the block sweep."""
    groups: "OrderedDict" = OrderedDict()
    for block in rows:
        groups.setdefault(block['policy'], []).append(block)
    out = []
    totals = {}
    for policy, blocks in groups.items():
        results = [res for b in blocks for res in b['res']]
        timely = sum(bool(res['timely']) for res in results)
        totals[policy] = timely
        out.append(dict(policy=policy, trials=len(blocks), admitted=len(results), timely=timely,
                        refused=sum(b['refused'] for b in blocks),
                        loss_blocks=sum(bool(b['loss']) for b in blocks),
                        resident_maxgap_s=_r(_med([b['resident_maxgap'] for b in blocks]), 4)))
    checks = [
        _check('budgeted_timely_beats_static',
               totals.get('budget', 0) > totals.get('static', 0),
               f"budget {totals.get('budget', 0)} vs static {totals.get('static', 0)} timely admissions"),
        _check('admission_trial_count_120', sum(len(v) for v in groups.values()) == 120,
               f"{sum(len(v) for v in groups.values())} admission trials"),
    ]
    return dict(rows=out, checks=checks)


def _admit_frozen(doc: dict) -> dict:
    """Frozen admission configuration: TTFT by prompt length plus policy constants."""
    ttft = doc['ttft']
    row = {f'ttft_s_{length}': _r(value) for length, value in sorted(ttft.items(), key=lambda kv: int(kv[0]))}
    row.update(seed=doc['seed'], decode_s_per_tok=_r(doc['decode'], 4), margin=doc['margin'],
               fixed_s=doc['fixed'], blocks=doc['blocks'])
    return dict(rows=[row])


def _bounded_prefetch(rows) -> list:
    """Median counters per prefetch mode."""
    groups: "OrderedDict" = OrderedDict()
    for r in rows:
        groups.setdefault(r['mode'], []).append(r)
    out = []
    for mode, rs in groups.items():
        counters = [r['counters'] for r in rs]
        out.append(dict(mode=mode, n=len(rs),
                        useful_prefetch=_med([c.get('useful_prefetch', 0) for c in counters]),
                        miss0=_med([c.get('miss0', 0) for c in counters]),
                        miss1=_med([c.get('miss1', 0) for c in counters]),
                        evictions=_med([c.get('evictions', 0) for c in counters]),
                        prefetch=_med([c.get('prefetch', 0) for c in counters]),
                        wasted=_med([r['wasted'] for r in rs])))
    return out


def _pressure(rows) -> list:
    """Per-policy gaps and power under memory pressure."""
    groups: "OrderedDict" = OrderedDict()
    for r in rows:
        groups.setdefault(r['policy'], []).append(r)
    return [dict(policy=p, n=len(rs),
                 gap_s=_r(_med([r['gap'] for r in rs])),
                 after_signal_s=_r(_med([r['after_signal'] for r in rs])),
                 done_s=_r(_med([r['done'] for r in rs])),
                 neighbor_gap_s=_r(_med([r['neighbor_gap'] for r in rs])),
                 gpu_j=_r(_med([r['gpu_j'] for r in rs]), 1))
            for p, rs in groups.items()]


def _soak(cycles, final) -> dict:
    """Churn soak: per-cycle gaps plus final effect and delivery counts."""
    effects = final['effects']
    deliveries = final['deliveries']
    duplicate_effects = effects - len(cycles)
    checks = [
        _check('soak_effects_equal_cycles_12', effects == 12 and len(cycles) == 12,
               f'{effects} effects over {len(cycles)} cycles'),
        _check('soak_zero_duplicate_effects', duplicate_effects == 0,
               f'duplicate effects = effects - cycles = {duplicate_effects}'),
    ]
    return dict(rows=[dict(cycles=len(cycles), effects=effects, deliveries=deliveries,
                           redeliveries=deliveries - effects,
                           duplicate_effects=duplicate_effects,
                           gap_after_loss_s=_r(_med([c['gap_after_previous_loss'] for c in cycles])),
                           load_qualify_s=_r(_med([c['load_qualify'] for c in cycles])),
                           last_gap_s=_r(final['last_gap']),
                           gpu_j=_r(final['gpu_j'], 1))],
                checks=checks)


def _snapshot_negative(rows) -> dict:
    """Corrupted or mismatched snapshot rejection, one row per field."""
    rejected = [bool(ok) for _, _, ok in rows]
    checks = [_check('snapshot_negatives_all_rejected', rejected and all(rejected),
                     f'{sum(rejected)}/{len(rejected)} corrupted or mismatched caches rejected')]
    return dict(rows=[dict(field=name, rejected=bool(ok)) for name, _, ok in rows], checks=checks)


def _cold_selection(rows) -> dict:
    """Cold versus warm selection timing and fetched bytes."""
    groups: "OrderedDict" = OrderedDict()
    for r in rows:
        groups.setdefault(r['case'], []).append(r)
    out = []
    for case, rs in groups.items():
        out.append(dict(case=case, n=len(rs),
                        ttft_s=_r(_med([r['ttft_s'] for r in rs]), 5),
                        no_token=sum(r['ttft_s'] is None for r in rs),
                        decision_s=_r(_med([r['time_to_decision_s'] for r in rs]), 5),
                        fetched_bytes=_med([r['fetched_bytes'] for r in rs])))
    by_case = {row['case']: row for row in out}
    cold = by_case.get('cold', {}).get('ttft_s')
    warm = by_case.get('disk-warm', {}).get('ttft_s')
    checks = [
        _check('disk_warm_ttft_below_cold', cold is not None and warm is not None and warm < cold,
               f'disk-warm {warm} s vs cold {cold} s'),
        _check('no_seed_emits_no_token',
               by_case.get('no-seed', {}).get('no_token') == by_case.get('no-seed', {}).get('n'),
               'every no-seed rep withholds the first token'),
    ]
    return dict(rows=out, checks=checks)


def _detector_wire(rows) -> dict:
    """Failure-detector behaviour per fault, threshold, and worker."""
    groups: "OrderedDict" = OrderedDict()
    for r in rows:
        groups.setdefault((r['fault'], r['threshold']), []).append(r)
    out = []
    for (fault, threshold), rs in groups.items():
        out.append(dict(fault=fault, threshold=threshold, n=len(rs),
                        committed=_med([r['counts']['committed'] for r in rs]),
                        stale=_med([r['counts']['stale'] for r in rs]),
                        dups=_med([r['counts']['dups'] for r in rs]),
                        timeouts=sum(w['timeouts'] for r in rs for w in r['workers']),
                        worst_gap_s=_r(max(w['maxgap'] for r in rs for w in r['workers']), 4)))
    committed_ok = all(r['counts']['committed'] == 96 for r in rows)
    checks = [_check('detector_commits_96_everywhere', committed_ok,
                     'every detector case commits all 96 positions')]
    return dict(rows=out, checks=checks)


def _durable_faults(doc: dict) -> dict:
    """Acknowledged-token loss by commit policy and failure point."""
    rows = doc['rows']
    groups: "OrderedDict" = OrderedDict()
    for r in rows:
        groups.setdefault((r['policy'], r['loss']), []).append(r)
    out = []
    for (policy, loss), rs in groups.items():
        out.append(dict(policy=policy, loss=loss, n=len(rs),
                        lost_total=sum(r['lost'] for r in rs),
                        lost_max=max(r['lost'] for r in rs)))
    sync_lost = sum(r['lost'] for r in rows if r['policy'] == 'sync')
    cost = [dict(policy=c['policy'], rtt_ms=c['injected_RTT_ms'], mean_ms=_r(c['mean_ms'], 2),
                 max_ms=_r(c['max_ms'], 2)) for c in doc['cost']]
    checks = [_check('sync_policy_loses_nothing', sync_lost == 0,
                     f'sync policy lost {sync_lost} acknowledged tokens')]
    return dict(rows=out, cost=cost, checks=checks)


def summarize_native(data_dir) -> dict:
    """Summarise every ``data/native`` benchmark file into one dict.

    Raises:
        FileNotFoundError: if a required file is missing.
    """
    base = Path(data_dir) / 'native'
    bc = base / 'batch-continuity'
    snapshot = load(bc / 'snapshot-negative.json')
    cold = load(base / 'cold-selection.json')
    detector = load(base / 'detector-wire.json')
    durable = load(base / 'durable-faults.json')
    return dict(
        calibration=dict(rows=_calibration(load(bc / 'calibration.json'))),
        state_economics=dict(rows=_state_economics(load(bc / 'state.json'))),
        route_ratio=_route_ratio(bc),
        rebuild=_rebuild(load(bc / 'rebuild.json')),
        admission=_admission(load(bc / 'admission.json')),
        admit_frozen=_admit_frozen(load(bc / 'admit-frozen.json')),
        bounded_prefetch=dict(rows=_bounded_prefetch(load(bc / 'bounded-prefetch.json'))),
        pressure=dict(rows=_pressure(load(bc / 'pressure.json'))),
        soak=_soak(load(bc / 'soak.json'), load(bc / 'soak-final.json')),
        snapshot_negative=_snapshot_negative(snapshot),
        cold_selection=_cold_selection(cold),
        detector_wire=_detector_wire(detector),
        durable_faults=_durable_faults(durable),
    )


def summarize_all(data_dir) -> dict:
    """Run both benchmark summaries and report whether every check passed."""
    emulated = summarize_emulated(data_dir)
    native = summarize_native(data_dir)
    passed = all(c['passed'] for section in (emulated, native)
                 for block in section.values() for c in block.get('checks', []))
    return dict(emulated=emulated, native=native, all_checks_passed=passed)


# --- Report formatting ------------------------------------------------------

def _fmt(value) -> str:
    """Human-readable cell text."""
    if value is None:
        return '-'
    if isinstance(value, bool):
        return 'yes' if value else 'no'
    if isinstance(value, float):
        return f'{value:.4g}' if abs(value) < 1e-3 and value else f'{value:.3f}'.rstrip('0').rstrip('.')
    if isinstance(value, (list, tuple)):
        return ','.join(_fmt(v) for v in value) if value else '-'
    return str(value)


def _table(rows) -> list:
    """Render a list of uniform dicts as an aligned plain-text table."""
    if not rows:
        return ['  (no rows)']
    headers = list(rows[0].keys())
    cells = [[_fmt(row.get(h)) for h in headers] for row in rows]
    widths = [max(len(h), *(len(r[i]) for r in cells)) for i, h in enumerate(headers)]
    lines = ['  ' + '  '.join(h.ljust(w) for h, w in zip(headers, widths))]
    lines.append('  ' + '  '.join('-' * w for w in widths))
    for r in cells:
        lines.append('  ' + '  '.join(c.rjust(w) for c, w in zip(r, widths)))
    return lines


def _section(title: str, block: dict) -> list:
    """Render one summary block: table rows, extra tables, and checks."""
    lines = [f'== {title} ==']
    if 'headline' in block:
        lines.append('  ' + ', '.join(f'{k}={_fmt(v)}' for k, v in block['headline'].items()))
    if 'rows' in block:
        lines.extend(_table(block['rows']))
    for extra in ('paired', 'cost'):
        if block.get(extra):
            lines.append(f'  [{extra}]')
            lines.extend(_table(block[extra]))
    for c in block.get('checks', []):
        mark = 'PASS' if c['passed'] else 'FAIL'
        lines.append(f"  [{mark}] {c['name']}: {c['detail']}")
    lines.append('')
    return lines


TITLES = {
    'emulated': {
        'rtt_sweep': 'Emulated · 8-peer RTT sweep',
        'route_locality': 'Emulated · 24-peer route locality',
        'speculative': 'Emulated · fixed-route speculative k-sweep',
        'live_migration': 'Emulated · live migration',
        'prefix_handoff': 'Emulated · prefix handoff',
        'cutover': 'Emulated · cutover-5 paired comparisons',
    },
    'native': {
        'calibration': 'Native · calibration (per mode)',
        'state_economics': 'Native · state economics',
        'route_ratio': 'Native · route 3:1 vs 1:1',
        'rebuild': 'Native · rebuild immediate vs drain',
        'admission': 'Native · admission (budgeted vs static vs shared)',
        'admit_frozen': 'Native · admission frozen configuration',
        'bounded_prefetch': 'Native · bounded prefetch',
        'pressure': 'Native · memory pressure',
        'soak': 'Native · soak (12-cycle churn)',
        'snapshot_negative': 'Native · snapshot-negative',
        'cold_selection': 'Native · cold selection',
        'detector_wire': 'Native · detector wire',
        'durable_faults': 'Native · durable faults',
    },
}


def format_markdown_report(summary: dict) -> str:
    """Render a :func:`summarize_all` result as a plain-text report.

    Despite the name the output is aligned plain text, so it reads cleanly in a
    terminal and in a Markdown code block.
    """
    lines = ['Swarm inference lab · verified benchmark summary', '']
    for phase in ('emulated', 'native'):
        for name, block in summary[phase].items():
            if isinstance(block, dict) and 'checks' not in block and 'rows' not in block:
                continue
            title = TITLES[phase].get(name, f'{phase} · {name}')
            lines.extend(_section(title, block))
    failed = [c['name'] for section in (summary['emulated'], summary['native'])
              for block in section.values() for c in block.get('checks', []) if not c['passed']]
    lines.append(f"Result: {'all checks passed' if not failed else 'FAILED: ' + ', '.join(failed)}")
    return '\n'.join(lines)


def main(argv=None) -> int:
    """Command-line entry point; returns 0 when every invariant passes."""
    parser = argparse.ArgumentParser(description='Summarise data/emulated and data/native benchmarks.')
    parser.add_argument('--json', action='store_true', help='print the summary as JSON')
    parser.add_argument('--data-dir', default='data', help='directory containing emulated/ and native/')
    args = parser.parse_args(argv)
    try:
        summary = summarize_all(args.data_dir)
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2) if args.json else format_markdown_report(summary))
    return 0 if summary['all_checks_passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
