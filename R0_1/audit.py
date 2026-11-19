"""Reproduce CUDA checks and summarize retained recovery evidence."""

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def save(path, rows):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(rows, allow_nan=False, default=lambda x: x.item()), encoding='utf-8')
    temporary.replace(path)


def retained():
    from baselines import canonical_method
    rows = {}
    for folder in ('cuda_evaluation', 'cuda_direction_confirmation'):
        for file in (HERE / 'results' / folder).glob('*.json'):
            if file.stem.startswith('latency'):
                continue
            for item in json.loads(file.read_text(encoding='utf-8')):
                r = item.get('record', item)
                rows[r['count'], r['scenario'], canonical_method(r['method']), r['seed']] = r
    return rows


def planar(variants=False):
    from baselines import METHODS
    from study import SEEDS, episode
    refs = retained()
    out = HERE / 'results' / ('strict_boundary_variants.json' if variants else 'final_audit.json')
    rows = json.loads(out.read_text(encoding='utf-8')) if out.exists() else []
    if variants:
        cases = [key for key in refs if key[2] not in (*METHODS, 'CROS-MPC')]
    else:
        conditions = [(12, 'nominal'), (8, 'nominal'), (20, 'nominal'), (16, 'open'),
                      *((12, s) for s in ('weak brakes', 'delay', 'disturbed', 'combined'))]
        cases = [(n, s, 'CROS-MPC', seed) for n, s in conditions for seed in SEEDS]
    for key in cases:
        if any((r['count'], r['scenario'], r['method'], r['seed']) == key for r in rows):
            continue
        count, scenario, method, seed = key
        r, _ = episode(count, seed, scenario, method, audit_predictions=False)
        r['original_metrics_match'] = all(abs(r[k] - refs[key][k]) < 1e-7
                                          for k in ('success_rate', 'collision_rate', 'min_clearance'))
        if variants:
            keys = ('count', 'scenario', 'method', 'seed', 'backend', 'device', 'success_rate',
                    'collision_rate', 'min_clearance', 'plans', 'fallbacks', 'original_metrics_match')
            r = {k: r[k] for k in keys}
        else:
            for k in ('audit', 'wall_ms', 'max_degree', 'arrival_times'):
                r.pop(k, None)
        rows.append(r)
        save(out, rows)
        print(count, scenario, method, seed, r['original_metrics_match'], flush=True)


def warehouse():
    sys.path.insert(0, str(ROOT / 'MuJoCo'))
    from simulate import trial, EVALUATION_SEEDS
    from baselines import canonical_method
    methods = ('CROS-MPC', 'No roles', 'Fixed objective padding', 'No waiting', 'No rack cost', 'No lane cost')
    refs = {(canonical_method(r['method']), r['seed']): r for r in json.loads(
        (ROOT / 'MuJoCo/results/cuda_lane_evaluation.json').read_text(encoding='utf-8'))}
    out = ROOT / 'MuJoCo/results/strict_boundary_verification.json'
    rows = json.loads(out.read_text(encoding='utf-8')) if out.exists() else []
    for method in methods:
        for seed in EVALUATION_SEEDS:
            if any((r['method'], r['seed']) == (method, seed) for r in rows):
                continue
            r, _ = trial(seed, method)
            keys = ('method', 'seed', 'backend', 'device', 'success', 'robot_contact',
                    'wall_contact', 'clearance', 'wall_clearance')
            keep = {k: r[k] for k in keys}
            keep['original_metrics_match'] = all(abs(r[k] - refs[method, seed][k]) < 1e-7
                for k in ('success', 'robot_contact', 'wall_contact', 'clearance', 'wall_clearance'))
            rows.append(keep)
            save(out, rows)
            print(method, seed, keep['original_metrics_match'], flush=True)


def summarize_recovery():
    """Classify retained final states without replaying or modifying experiments."""
    import numpy as np
    from envs import HeterogeneousFleetEnv

    rows = json.loads((HERE / 'results' / 'final_audit.json').read_text(encoding='utf-8'))
    events = [(r, e) for r in rows for e in r['recovery_events']]
    unique = {}
    for row, event in events:
        if event['screened']:
            continue
        key = (row['count'], row['scenario'], row['seed'], event['agent'])
        if key in unique:
            previous = unique[key][1]
            for name in ('agent_flagged_by_end', 'task_completed_without_flag'):
                if previous[name] != event[name]:
                    raise ValueError(f'Inconsistent final state for {key}')
        unique[key] = row, event
    outcomes = []
    for (count, scenario, seed, agent), (row, event) in sorted(unique.items()):
        withdrawal = None
        if event['agent_flagged_by_end']:
            category = 'flagged'
        elif event['task_completed_without_flag']:
            category = 'completed_unflagged'
        else:
            # Construct only seeded membership metadata; no dynamics advance.
            env = HeterogeneousFleetEnv(count, seed, scenario == 'open', np.sqrt(count / 12))
            withdrawal = env.specs[agent].active_until
            category = ('withdrawn_unflagged_before_completion'
                        if withdrawal is not None and withdrawal <= row['steps']
                        else 'unfinished_unflagged_at_deadline')
        outcomes.append(dict(count=count, scenario=scenario, seed=seed, vehicle_id=agent,
                             category=category, scheduled_withdrawal_step=withdrawal))
    categories = {name: sum(r['category'] == name for r in outcomes) for name in (
        'flagged', 'completed_unflagged', 'withdrawn_unflagged_before_completion',
        'unfinished_unflagged_at_deadline')}
    return dict(plans=sum(r['plans'] for r in rows), recoveries=len(events),
                screened=sum(e['screened'] for _, e in events),
                unscreened=sum(not e['screened'] for _, e in events),
                unique_unscreened_instances=len(unique), final_categories=categories,
                instances=outcomes,
                provenance='Final-state booleans in final_audit.json; seeded membership schedules in envs.py. No simulation replay.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('planar', 'variants', 'warehouse', 'summary'))
    args = parser.parse_args()
    if args.mode == 'summary':
        summary = summarize_recovery()
        save(HERE / 'results' / 'recovery_outcome_audit.json', summary)
        print(json.dumps({k: v for k, v in summary.items() if k != 'instances'}, indent=2))
    elif args.mode == 'warehouse':
        warehouse()
    else:
        planar(variants=args.mode == 'variants')
