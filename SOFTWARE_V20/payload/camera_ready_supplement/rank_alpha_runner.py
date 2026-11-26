#!/usr/bin/env python3
"""Bounded, append-only rank/strength sensitivity on the released XSC96 roles.

Historical inputs, extraction, prompt rendering, scoring, and transport are
imported read-only. Only the GCCA rank and patch multiplier vary. The baseline
bridge is an execution-identity test, not a replacement primary experiment.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent / 'xstorycloze_end_to_end'
BROOT = PUBLIC / 'execution'
RUNTIME = BROOT / 'vendor/iicp'
E3 = BROOT / 'vendor/e3_alignment_core_v1.py'
ODD = BROOT / 'vendor/d1_odd_operator_v1.py'
REGISTRY = BROOT / 'vendor/model_registry.json'
ASSIGNMENT = PUBLIC / 'data/matching/donor_assignment_id_only.jsonl'
BASE_ROWS = PUBLIC / 'data/results/confirmation_rows_public.jsonl'
PROJECT = S1 = EXPORT = MODEL_ROOT = None
CONFIGS = (('r2_a05', 2, .5), ('r4_a05', 4, .5), ('r6_a05', 6, .5),
           ('r8_a05', 8, .5), ('r2_a025', 2, .25), ('r2_a10', 2, 1.))
COHORTS = {'HET-3': ('gemma_3_12b_it', 'llama_3_2_3b_instruct', 'qwen3_8b'),
           'Qwen-aligned': ('deepseek_r1_distill_qwen_7b', 'qwen3_14b', 'qwen3_8b')}
MODELS = ('gemma_3_12b_it', 'llama_3_2_3b_instruct', 'qwen3_8b',
          'deepseek_r1_distill_qwen_7b', 'qwen3_14b')


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def readj(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8-sig').splitlines() if line.strip()]


def newj(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write('\n')


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    require(spec is not None and spec.loader is not None, 'import unavailable')
    obj = importlib.util.module_from_spec(spec)
    sys.modules[name] = obj
    spec.loader.exec_module(obj)
    return obj


def core():
    sys.path.insert(0, str(BROOT / 'src'))
    import xsc96_execution_controller_v1_2f as base
    import xsc96_execution_controller_v1_2g  # installs historical one-based label adapter
    e3, odd = base.load_bound_sources(E3, ODD)
    historical_validator = e3.validate_state

    def validate_rank_extension(state, expected_names):
        rank = int(state['shared_rank'])
        if rank == 2:
            return historical_validator(state, expected_names)
        require(rank in (4, 6, 8), 'rank outside approved grid')
        names = tuple(state['view_names'])
        require(names == tuple(expected_names), 'state view order mismatch')
        require(set(state['views']) == set(names), 'state view set mismatch')
        require(np.asarray(state['consensus']).shape[1] == rank, 'consensus rank mismatch')
        for name in names:
            view = state['views'][name]
            require(np.asarray(view['encoder']).shape[1] == rank, 'encoder rank mismatch')
            require(np.asarray(view['decoder']).shape[0] == rank, 'decoder rank mismatch')
            require(all(np.isfinite(np.asarray(v)).all() for v in view.values()), 'nonfinite state')
    # The historical fitter is already rank-parametric; only its rank-2-specific
    # validation is extended. Historical source bytes and rank-2 behavior stay intact.
    e3.validate_state = validate_rank_extension
    return base, e3, odd


def check_contract():
    contract = readj(PROJECT / 'inputs/contract.json')
    require(contract['configs'] == [list(c) for c in CONFIGS], 'configuration drift')
    for path, digest in contract['input_sha256'].items():
        require(sha(path) == digest, f'input changed: {path}')
    require(sha(__file__) == contract['runner_sha256'], 'runner changed after freeze')
    return contract


def data(base):
    targets = rows(EXPORT / 'confirmation_targets_96.jsonl')
    donors = rows(EXPORT / 'selected_assigned_donors_96.jsonl')
    assignment = rows(ASSIGNMENT)
    base.require_payload_rows(targets, 96, 'target')
    base.require_payload_rows(donors, 96, 'donor')
    lookup = {r['target_story_id']: r['donor_story_id'] for r in assignment}
    by_id = {r['story_id']: r for r in donors}
    require(len(lookup) == len(set(lookup.values())) == 96, 'not one-to-one')
    require(set(lookup) == {r['story_id'] for r in targets}, 'target roster drift')
    require(set(lookup.values()) == set(by_id), 'donor roster drift')
    require(not (set(lookup) & set(by_id)), 'overlapping donor/target roles')
    for target in targets:
        donor = by_id[lookup[target['story_id']]]
        require(target['official_answer'] == donor['official_answer'], 'official answer-position mismatch')
    return targets, donors, lookup, by_id


def prepare():
    base, e3, odd = core()
    targets, donors, _, _ = data(base)
    stage1_identity = readj(S1 / 'stage1_manifest.json')
    require(stage1_identity['status'] == 'STAGE1_INSTRUMENT_PASS', 'stage1 incomplete')
    require(len(rows(BASE_ROWS)) == 2304, 'baseline row count')
    inputs = [S1 / 'stage1_manifest.json', BASE_ROWS, REGISTRY, BROOT / 'release_execution_config_v7.json', E3, ODD,
              HERE / 'runtime_compat.py']
    inputs += [EXPORT / name for name in ('confirmation_targets_96.jsonl', 'selected_assigned_donors_96.jsonl')]
    inputs += [ASSIGNMENT]
    inputs += sorted((BROOT / 'src').glob('*.py'))
    inputs += sorted(RUNTIME.glob('*.py'))
    inputs += sorted((S1 / 'states').glob('*.npz'))
    contract = {
        'schema': 'arr4041_rank_alpha_sensitivity_v1', 'created_unix': time.time(),
        'analysis_status': 'post_outcome_sensitivity_on_previous_evaluation_roles',
        'configs': CONFIGS, 'historical_baseline_reused': True,
        'baseline_bridge_not_replacement': True, 'runner_sha256': sha(__file__),
        'input_sha256': {str(p): sha(p) for p in inputs},
        'seed_execution': 2026080303, 'seed_bootstrap': 2026112601,
        'bootstrap_replicates': 10000, 'unit': '96 target stories; paths and orders averaged within story',
        'estimand': 'gold_margin(current)-gold_margin(assigned_matched_donor)',
        'supplementary_family': '15 contrasts: HET, Qwen, paired HET-Qwen for each of 5 added configurations',
        'confidence_interval': '95% standardized maximum absolute deviation; common story resampling draws',
        'accuracy': 'descriptive secondary; separately identified from margin',
        'interpretation': 'report all signs and intervals; no configuration selection; historical primary family unchanged',
        'bridge_gate': 'all 4608 arm margins within 1e-5 of published baseline; prompt/candidate hashes identical',
        'no_new_protected_rows': True, 'new_configuration_forwards': 46080,
        'extraction_forwards': 1920, 'baseline_bridge_forwards': 9216,
        'chat_date': '02 Aug 2026', 'max_prompt_tokens': 512, 'dtype': 'bfloat16',
    }
    newj(PROJECT / 'inputs/contract.json', contract)
    out = PROJECT / 'inputs/alignment'
    out.mkdir()
    stage1 = readj(S1 / 'stage1_manifest.json')
    audit = []
    for cohort, models in COHORTS.items():
        views = {}
        for model in models:
            cached = base.load_npz(S1 / 'states' / f'{model}_deltas.npz')
            for depth in ('T1', 'T2'):
                views[f'{depth}__{model}'] = np.asarray(cached[f'formation_{depth}'], dtype=np.float64)
        for rank in (4, 6, 8):
            state = e3.fit_fixed_rank_gcca(views, e3.AlignmentConfig(shared_rank=rank))
            arrays = e3.state_to_arrays(state)
            restored = e3.state_from_arrays(arrays)
            for sender in models:
                for receiver in models:
                    if sender == receiver:
                        continue
                    x = views[f'T2__{sender}'][:2]
                    tau = stage1['target_norms'][receiver]
                    mapped = odd.mapped_antisymmetric_odd(restored, sender, receiver, x, tau)
                    reverse = odd.mapped_antisymmetric_odd(restored, sender, receiver, -x, tau)
                    require(np.array_equal(reverse, -mapped), 'oddness failed')
                    require(np.allclose(np.linalg.norm(mapped, axis=1), tau, rtol=1e-5), 'target norm failed')
            path = out / f'{cohort}_rank{rank}.npz'
            base.save_npz_new(path, arrays)
            audit.append({'cohort': cohort, 'rank': rank, 'sha256': sha(path), 'array_sha256': e3.array_bundle_sha256(arrays)})
    newj(PROJECT / 'inputs/alignment_fit_receipt.json', {'formation_reused': 256, 'model_forwards': 0, 'states': audit})
    print(json.dumps({'status': 'PREPARED', 'targets': len(targets), 'donors': len(donors), 'states': len(audit)}), flush=True)


def model_runtime():
    os.environ['IICP_FROZEN_CHAT_DATE'] = '02 Aug 2026'
    os.environ['TORCHDYNAMO_DISABLE'] = '1'
    os.environ['TORCH_COMPILE_DISABLE'] = '1'
    compat = module('public_rank_compat', HERE / 'runtime_compat.py')
    compat.install(BROOT, MODEL_ROOT)
    base, e3, odd = core()
    import torch
    import transformers
    require(torch.__version__.split('+')[0] == '2.11.0', 'Torch version drift')
    require(transformers.__version__ == '5.10.2', 'Transformers version drift')
    require(np.__version__ == '2.2.6', 'NumPy version drift')
    torch.set_num_threads(4)
    latent, anchor = base.import_runtime(RUNTIME)
    latent.set_determinism(base.SEED)
    return base, e3, odd, latent, anchor


def extract(model):
    check_contract()
    base, _, _, latent, anchor = model_runtime()
    targets, donors, _, _ = data(base)
    payload = targets + donors
    config = readj(BROOT / 'release_execution_config_v7.json')
    stage1 = readj(S1 / 'stage1_manifest.json')
    out = PROJECT / 'runs/extraction' / model
    require(not out.exists(), 'extraction already exists; inspect before any retry')
    out.mkdir(parents=True)
    started = time.time()
    count = 0
    bundle = latent.load_frozen_bundle(model, REGISTRY, .5)
    try:
        audit = []
        values = []
        for row in targets:
            for swapped in (False, True):
                p = base.receiver(row, swapped)
                rec = base.audit_receiver_prompt(bundle, p['messages'], latent)
                base.verify_stage2_model_identity(stage1['stage1_tokenizer_identities'][model], rec)
                audit.append({'story_id': row['story_id'], 'presentation': p['presentation_id'], 'record': rec})
        for index, row in enumerate(payload):
            _, delta, _, _ = base.extract_pair(anchor, bundle, row, config)
            count += 2
            require(np.isfinite(delta).all(), 'nonfinite extracted state')
            values.append(delta)
            # Independent chunks preserve completed extraction if interrupted.
            base.save_npz_new(out / 'chunks' / f'{index:03d}.npz', {'T2': delta})
        base.save_npz_new(out / 'deltas.npz', {'T2': np.stack(values)})
        newj(out / 'identity.json', {'story_ids': [r['story_id'] for r in payload], 'model': model,
                                   'model_identity': bundle.identity, 'prompt_audit': audit,
                                   'physical_forwards': count, 'wall_seconds': time.time() - started,
                                   'deltas_sha256': sha(out / 'deltas.npz')})
    finally:
        latent.release_bundle(bundle)
    require(count == 384, 'extraction accounting error')
    print(json.dumps({'status': 'EXTRACTION_COMPLETE', 'model': model, 'forwards': count}), flush=True)


def row_key(row):
    return (row['story_id'], row['cohort'], row['sender_model'], row['receiver_model'], row['presentation_swap_id'])


def evaluate(model, phase):
    check_contract()
    if phase == 'sensitivity':
        require(readj(PROJECT / 'runs/bridge_verification.json')['status'] == 'EXACT_BASELINE_BRIDGE_PASS', 'bridge not accepted')
    base, e3, odd, latent, _ = model_runtime()
    targets, donors, assignment, donor_by = data(base)
    config = readj(BROOT / 'release_execution_config_v7.json')
    stage1 = readj(S1 / 'stage1_manifest.json')
    baseline = {row_key(r): r for r in rows(BASE_ROWS)}
    deltas = {}
    for sender in MODELS:
        source = PROJECT / 'runs/extraction' / sender
        meta = readj(source / 'identity.json')
        require(sha(source / 'deltas.npz') == meta['deltas_sha256'], 'cache drift')
        values = base.load_npz(source / 'deltas.npz')['T2']
        deltas[sender] = dict(zip(meta['story_ids'], values))
    states = {}
    for cohort in COHORTS:
        for rank in (2, 4, 6, 8):
            path = S1 / stage1['state_files'][cohort]['path'] if rank == 2 else PROJECT / 'inputs/alignment' / f'{cohort}_rank{rank}.npz'
            states[cohort, rank] = e3.state_from_arrays(base.load_npz(path))
    selected = CONFIGS[:1] if phase == 'bridge' else CONFIGS[1:]
    out = PROJECT / 'runs' / phase / model
    require(not out.exists(), 'evaluation output exists; no automatic repeat')
    out.mkdir(parents=True)
    started = time.time()
    count = 0
    nrows = 0
    bundle = latent.load_frozen_bundle(model, REGISTRY, .5)
    try:
        for cid, rank, alpha in selected:
            base.PATCH_FRACTION = alpha
            with (out / f'{cid}.jsonl').open('x', encoding='utf-8', newline='\n') as stream:
                for cohort, members in COHORTS.items():
                    if model not in members:
                        continue
                    for sender in members:
                        if sender == model:
                            continue
                        for target in targets:
                            tid = target['story_id']
                            donor = donor_by[assignment[tid]]
                            tau = float(stage1['target_norms'][model])
                            directions = {}
                            for arm, source in (('current', target), ('matched_donor', donor)):
                                complete, raw, scale = base.mapped_with_decoder_audit(odd, states[cohort, rank], sender, model,
                                    deltas[sender][source['story_id']][None, :], tau)
                                complete = base.oriented(complete, base.candidates(source)[2])
                                directions[arm] = base.inject_complete(complete, tau, raw, scale)
                            require(abs(directions['current'][4] - directions['matched_donor'][4]) < 1e-5 * max(1., alpha * tau), 'arm-norm mismatch')
                            for swapped in (False, True):
                                p = base.receiver(target, swapped)
                                record = {'config_id': cid, 'rank': rank, 'alpha': alpha, 'story_id': tid,
                                    'donor_story_id': donor['story_id'], 'cohort': cohort, 'sender_model': sender,
                                    'receiver_model': model, 'directed_path': base.path_id(cohort, sender, model),
                                    'presentation_swap_id': p['presentation_id'], 'target_norm': tau, 'arms': {}}
                                reference = baseline[row_key(record)]
                                for arm, values in directions.items():
                                    patch, raw, scale, final, injected = values
                                    base.require_patch_shape(patch, bundle.hidden_size)
                                    scores, audit = base.score_native_ab_unbatched(bundle, p['messages'], patch,
                                        base.layer_cfg(config, model)[1], base.MAX_PROMPT_TOKENS, latent)
                                    count += 2
                                    ar = base.arm_record(scores, audit, p['gold_display_label'], raw, scale, final, injected)
                                    require(ar['prompt_token_sha256'] == reference['arms'][arm]['prompt_token_sha256'], 'prompt bytes changed')
                                    require(ar['candidate_token_sha256'] == reference['arms'][arm]['candidate_token_sha256'], 'candidate token identity changed')
                                    record['arms'][arm] = ar
                                stream.write(json.dumps(record, sort_keys=True, separators=(',', ':')) + '\n')
                                stream.flush()
                                nrows += 1
                                # First native cell is a real-data known-answer execution bridge.
                                if phase == 'bridge' and nrows == 1:
                                    for arm in record['arms']:
                                        require(abs(record['arms'][arm]['gold_candidate_margin'] - reference['arms'][arm]['gold_candidate_margin']) <= 1e-5,
                                                f'initial baseline bridge failed for {model} {arm}; inspect saved row')
            print(json.dumps({'event': 'configuration_complete', 'model': model, 'config_id': cid, 'rows_total': nrows, 'forwards': count}), flush=True)
    finally:
        latent.release_bundle(bundle)
    expected = sum(2 for members in COHORTS.values() if model in members) * 96 * 2 * len(selected)
    require(nrows == expected and count == nrows * 4, 'receiver accounting error')
    newj(out / 'receipt.json', {'status': 'COMPLETED_PENDING_VERIFICATION', 'rows': nrows,
         'physical_forwards': count, 'model': model, 'phase': phase,
         'wall_seconds': time.time() - started, 'files': {p.name: sha(p) for p in out.glob('*.jsonl')}})


def verify_bridge():
    baseline = {row_key(r): r for r in rows(BASE_ROWS)}
    actual = []
    for model in MODELS:
        meta = readj(PROJECT / 'runs/bridge' / model / 'receipt.json')
        require(meta['physical_forwards'] == meta['rows'] * 4, 'bridge counts')
        actual += rows(PROJECT / 'runs/bridge' / model / 'r2_a05.jsonl')
    require(len(actual) == len(baseline) == len({row_key(r) for r in actual}) == 2304, 'bridge coverage')
    discrepancies = []
    for row in actual:
        ref = baseline[row_key(row)]
        for arm in ('current', 'matched_donor'):
            difference = row['arms'][arm]['gold_candidate_margin'] - ref['arms'][arm]['gold_candidate_margin']
            if abs(difference) > 1e-5:
                discrepancies.append({'key': row_key(row), 'arm': arm, 'delta': difference})
    status = 'EXACT_BASELINE_BRIDGE_PASS' if not discrepancies else 'BRIDGE_MISMATCH_REQUIRES_DIAGNOSIS'
    newj(PROJECT / 'runs/bridge_verification.json', {'status': status, 'rows': len(actual),
        'arm_comparisons': 4608, 'mismatches': discrepancies, 'baseline_sha256': sha(BASE_ROWS)})
    require(not discrepancies, f'baseline bridge has {len(discrepancies)} differing arms')
    print(json.dumps({'status': status, 'comparisons': 4608}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('prepare', 'extract', 'bridge', 'verify-bridge', 'sensitivity'))
    parser.add_argument('--model', choices=MODELS)
    parser.add_argument('--work-root', type=Path, required=True)
    parser.add_argument('--stage1-output', type=Path, required=True)
    parser.add_argument('--export-root', type=Path, required=True)
    parser.add_argument('--model-root', type=Path, required=True)
    parser.add_argument('--registry', type=Path, required=True)
    args = parser.parse_args()
    global PROJECT, S1, EXPORT, MODEL_ROOT, REGISTRY
    PROJECT = args.work_root.resolve()
    S1 = args.stage1_output.resolve()
    EXPORT = args.export_root.resolve()
    MODEL_ROOT = args.model_root.resolve()
    REGISTRY = args.registry.resolve()
    if args.mode in ('extract', 'bridge', 'sensitivity') and args.model is None:
        parser.error('this mode requires --model')
    if args.mode == 'prepare':
        prepare()
    elif args.mode == 'extract':
        extract(args.model)
    elif args.mode == 'verify-bridge':
        verify_bridge()
    else:
        evaluate(args.model, args.mode)


if __name__ == '__main__':
    main()
