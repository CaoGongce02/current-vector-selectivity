"""Independent identity, completeness and arithmetic checks on copied run files.

This verifier does not import the model runner or its statistical analyzer.
It reads only existing results and emits a new verification receipt.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np


GRID = {'r4_a05': (4, .5), 'r6_a05': (6, .5), 'r8_a05': (8, .5),
        'r2_a025': (2, .25), 'r2_a10': (2, 1.)}
MODELS = ('gemma_3_12b_it', 'llama_3_2_3b_instruct', 'qwen3_8b',
          'deepseek_r1_distill_qwen_7b', 'qwen3_14b')
SYSTEMS = ('HET-3', 'Qwen-aligned')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def readj(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8-sig').splitlines() if line]


def key(row):
    return tuple(row[k] for k in ('story_id', 'cohort', 'sender_model', 'receiver_model', 'presentation_swap_id'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--assignment', type=Path, required=True)
    parser.add_argument('--analysis', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    checks = []

    def check(condition, name):
        if not condition:
            raise ValueError(name)
        checks.append(name)

    root = args.snapshot
    contract = readj(root/'inputs/contract.json')
    check(sha(root.parents[1]/'rank_alpha_runner.py') == contract['runner_sha256'], 'frozen runner hash')
    check(contract['configs'] == [['r2_a05', 2, .5]] + [[cid, r, a] for cid, (r, a) in GRID.items()], 'five configuration contract')
    check(contract['supplementary_family'].startswith('15 contrasts'), 'separate 15-contrast family')
    check(contract['analysis_status'] == 'post_outcome_sensitivity_on_previous_evaluation_roles', 'post-outcome status')
    alignment = readj(root/'inputs/alignment_fit_receipt.json')
    check(alignment['formation_reused'] == 256 and alignment['model_forwards'] == 0, 'cached formation reused without new calls')
    check(len(alignment['states']) == 6, 'six higher-rank states')
    for item in alignment['states']:
        path = root/f"inputs/alignment/{item['cohort']}_rank{item['rank']}.npz"
        check(sha(path) == item['sha256'], f"{path.name} identity")
        with np.load(path, allow_pickle=False) as arrays:
            check(int(arrays['shared_rank'][0]) == item['rank'] and arrays['consensus'].shape == (256, item['rank']), f'{path.name} rank and formation count')
            check(all(arrays[f'view_{v}_encoder'].shape[1] == arrays[f'view_{v}_decoder'].shape[0] == item['rank'] for v in range(6)), f'{path.name} six-view dimensions')
            check(all(np.isfinite(arrays[name]).all() for name in arrays if arrays[name].dtype.kind in 'fci'), f'{path.name} finite numeric arrays')

    check(sha(args.baseline) == 'e0b3855a92de65f7b7d2d473512b13be6e567cb8c8ce028d1e08a3ab8bd39c79', 'historical baseline hash')
    baseline = {key(row): row for row in rows(args.baseline)}
    check(len(baseline) == 2304, 'historical grid cardinality')
    assignment_hash = [digest for name, digest in contract['input_sha256'].items() if name.endswith('/donor_assignment_id_only.jsonl')]
    check(len(assignment_hash) == 1 and sha(args.assignment) == assignment_hash[0], 'historical assignment ledger hash')
    assignment = {r['target_story_id']: r['donor_story_id'] for r in rows(args.assignment)}
    check(len(assignment) == len(set(assignment.values())) == 96 and not (set(assignment) & set(assignment.values())), 'one-to-one disjoint assignment')
    extraction_calls = bridge_calls = sensitivity_calls = 0
    max_bridge_error = 0.
    bridge_keys = set()
    groups = defaultdict(list)
    for model in MODELS:
        meta = readj(root/f'runs/extraction/{model}/identity.json')
        check(meta['physical_forwards'] == 384 and len(set(meta['story_ids'])) == 192, f'{model} extraction accounting')
        check(sha(root/f'runs/extraction/{model}/deltas.npz') == meta['deltas_sha256'], f'{model} extraction hash')
        extraction_calls += meta['physical_forwards']
        for phase in ('bridge', 'sensitivity'):
            receipt = readj(root/f'runs/{phase}/{model}/receipt.json')
            expected_files = ['r2_a05'] if phase == 'bridge' else list(GRID)
            check(set(receipt['files']) == {f'{cid}.jsonl' for cid in expected_files}, f'{model} {phase} complete file set')
            count = 0
            for cid in expected_files:
                path = root/f'runs/{phase}/{model}/{cid}.jsonl'
                check(sha(path) == receipt['files'][path.name], f'{model} {cid} result hash')
                actual = rows(path)
                check(len(actual) == (768 if model == 'qwen3_8b' else 384), f'{model} {cid} row count')
                check(len({key(row) for row in actual}) == len(actual), f'{model} {cid} unique cells')
                expected_rank, expected_alpha = (2, .5) if phase == 'bridge' else GRID[cid]
                for row in actual:
                    ref = baseline[key(row)]
                    assert row['config_id'] == cid and row['rank'] == expected_rank and row['alpha'] == expected_alpha
                    assert row['donor_story_id'] == assignment[row['story_id']]
                    assert row['target_norm'] == ref['target_norm']
                    assert row['sender_model'] != row['receiver_model'] == model
                    tau = row['target_norm']
                    for arm in ('current', 'matched_donor'):
                        a, b = row['arms'][arm], ref['arms'][arm]
                        assert a['prompt_token_sha256'] == b['prompt_token_sha256']
                        assert a['candidate_token_sha256'] == b['candidate_token_sha256']
                        assert abs(a['complete_direction_norm'] - tau) < 1e-5 * max(1., tau)
                        assert abs(a['injected_patch_norm'] - expected_alpha*tau) < 1e-5 * max(1., tau)
                        assert math.isfinite(a['gold_candidate_margin'])
                        assert a['correct'] == (a['gold_candidate_margin'] > 0)
                        assert a['hook_fire_count'] == 1
                        if phase == 'bridge':
                            max_bridge_error = max(max_bridge_error, abs(a['gold_candidate_margin']-b['gold_candidate_margin']))
                    if phase == 'bridge':
                        bridge_keys.add(key(row))
                    else:
                        effect = row['arms']['current']['gold_candidate_margin'] - row['arms']['matched_donor']['gold_candidate_margin']
                        groups[cid, row['cohort'], row['story_id']].append(effect)
                checks.append(f'{model} {cid} rank alpha donor norms token hashes and readout')
                count += len(actual)
            check(count == receipt['rows'] and receipt['physical_forwards'] == 4*count, f'{model} {phase} receipt counts')
            if phase == 'bridge':
                bridge_calls += receipt['physical_forwards']
            else:
                sensitivity_calls += receipt['physical_forwards']
    check(bridge_keys == set(baseline) and max_bridge_error <= 1e-5, 'complete independently checked baseline bridge')
    check((extraction_calls, bridge_calls, sensitivity_calls) == (1920, 9216, 46080), 'exact forward accounting')
    check(len(groups) == 5*2*96 and all(len(v) == 12 for v in groups.values()), 'story-system-configuration complete grid')
    analysis = readj(args.analysis)
    check(analysis['family_size'] == 15 and analysis['rows'] == 11520, 'analysis family and row count')
    check(analysis['seed'] == 2026112601 and analysis['replicates'] == 10000, 'prespecified supplementary bootstrap settings')
    for result in analysis['results']:
        cid, system = result['configuration'], result['cohort']
        means = {s: math.fsum(math.fsum(values)/len(values) for (c, cohort, _), values in groups.items() if c == cid and cohort == s)/96 for s in SYSTEMS}
        expected = means[system] if system in SYSTEMS else means[SYSTEMS[0]]-means[SYSTEMS[1]]
        check(abs(result['mean'] - expected) < 1e-12, f'{cid} {system} independent aggregation')
    story_ids = sorted({row['story_id'] for row in baseline.values()})
    matrix = []
    for story in story_ids:
        values = []
        for cid in GRID:
            het = math.fsum(groups[cid, SYSTEMS[0], story])/12
            qwen = math.fsum(groups[cid, SYSTEMS[1], story])/12
            values.extend((het, qwen, het-qwen))
        matrix.append(values)
    matrix = np.array(matrix)
    rng = random.Random(contract['seed_bootstrap'])
    bootstrap = np.empty((contract['bootstrap_replicates'], 15))
    for b in range(len(bootstrap)):
        indices = [rng.randrange(96) for _ in range(96)]
        bootstrap[b] = matrix[indices].mean(axis=0)
    means = matrix.mean(axis=0)
    se = bootstrap.std(axis=0, ddof=1)
    critical = float(np.quantile(np.max(np.abs(bootstrap-means)/se, axis=1), .95))
    check(abs(critical-analysis['critical_value']) < 1e-10, 'independent 15-contrast critical value')
    indexed = {(r['configuration'], r['cohort']): r for r in analysis['results']}
    for j, (cid, system) in enumerate((cid, s) for cid in GRID for s in (*SYSTEMS, 'HET-minus-Qwen')):
        result = indexed[cid, system]
        check(max(abs(result['ci_low']-(means[j]-critical*se[j])), abs(result['ci_high']-(means[j]+critical*se[j]))) < 1e-10, f'{cid} {system} independently recomputed interval')
    result = {'status': 'PASS', 'check_count': len(checks), 'checks': checks,
              'max_baseline_margin_absolute_error': max_bridge_error,
              'physical_forwards': {'extraction': extraction_calls, 'bridge': bridge_calls,
                                    'five_configurations': sensitivity_calls,
                                    'total': extraction_calls+bridge_calls+sensitivity_calls},
              'rows': 11520, 'new_configs': 5,
              'contract_sha256': sha(root/'inputs/contract.json'),
              'analysis_sha256': sha(args.analysis),
              'verifier_sha256': sha(__file__)}
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write('\n')
    print(json.dumps({k: result[k] for k in ('status', 'check_count', 'max_baseline_margin_absolute_error', 'physical_forwards', 'rows', 'new_configs')}))


if __name__ == '__main__':
    main()
