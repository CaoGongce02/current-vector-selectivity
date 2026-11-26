"""Rebuild every new appendix result; write outputs outside the release tree."""
from __future__ import annotations
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
ARTIFACT = ROOT.parent
XSC = ARTIFACT / 'xstorycloze_end_to_end'
BASE = XSC / 'data/results/confirmation_rows_public.jsonl'


def run(*args):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    result = subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, env=env,
                            capture_output=True, text=True, encoding='utf-8', errors='replace')
    if result.returncode:
        raise RuntimeError(result.stdout + '\n' + result.stderr)
    return result.stdout


def numerical_equal(actual, reference, path='result'):
    """Compare all scientific fields; input-path hashes are publication metadata."""
    if isinstance(reference, dict):
        ignored = {'input_sha256', 'input_hashes', 'inputs', 'source_paths'}
        for key, value in reference.items():
            if key not in ignored:
                if key not in actual:
                    raise AssertionError(f'{path}.{key}: missing')
                numerical_equal(actual[key], value, f'{path}.{key}')
    elif isinstance(reference, list):
        if len(actual) != len(reference):
            raise AssertionError(f'{path}: length')
        for index, value in enumerate(reference):
            numerical_equal(actual[index], value, f'{path}[{index}]')
    elif isinstance(reference, (float, int)) and not isinstance(reference, bool):
        if not math.isclose(actual, reference, rel_tol=1e-9, abs_tol=1e-10):
            raise AssertionError(f'{path}: {actual} != {reference}')
    elif actual != reference:
        raise AssertionError(f'{path}: {actual!r} != {reference!r}')


def main():
    with tempfile.TemporaryDirectory(prefix='camera_ready_check_') as tmp:
        out = Path(tmp)
        run(ROOT/'rebuild_shuffled_assignment.py')
        run(ROOT / 'test_rank_alpha.py')
        run(ROOT / 'analyze_rank_alpha.py', '--self-test')
        run(ROOT / 'analyze_rank_alpha.py', '--runs', ROOT/'data/rank/runs',
            '--baseline-rows', BASE, '--output', out/'rank')
        run(ROOT / 'verify_rank_alpha_outputs.py', '--snapshot', ROOT/'data/rank',
            '--baseline', BASE, '--assignment', XSC/'data/matching/donor_assignment_id_only.jsonl',
            '--analysis', out/'rank/rank_alpha_results.json', '--output', out/'rank_identity.json')
        run(ROOT/'moral_dependency_aware.py', '--pair-rows',
            ARTIFACT/'moral_stories_statistics/data/results/pair_rows/fresh_confirmation.jsonl',
            '--assignments', ARTIFACT/'moral_stories_statistics/data/results/matching/matching_assignments.jsonl',
            '--output-dir', out/'moral')
        run(ROOT/'analyze_xstory_shuffled.py', '--original-rows', BASE,
            '--rerun-rows', ROOT/'data/shuffled/receiver_rows.jsonl',
            '--rerun-manifest', ROOT/'data/shuffled/stage2_manifest.json',
            '--controller-exit', ROOT/'data/shuffled/controller_exit.json',
            '--output-dir', out/'shuffled')
        reports = [('rank', 'rank_alpha_results.json'),
                   ('moral', 'moral_dependency_results.json'),
                   ('shuffled', 'xstory_shuffled_results.json')]
        for folder, name in reports:
            actual = json.loads((out/folder/name).read_text(encoding='utf-8'))
            reference = json.loads((ROOT/'expected'/name).read_text(encoding='utf-8'))
            numerical_equal(actual, reference)
        identity = json.loads((out/'rank_identity.json').read_text(encoding='utf-8'))
        print(json.dumps({'status':'PASS', 'rank_rows':11520, 'shuffled_rows':2304,
                          'rank_contrasts':15, 'rank_identity_checks':identity['check_count'],
                          'max_baseline_margin_absolute_error':identity['max_baseline_margin_absolute_error'],
                          'recomputed':['moral_dependency','xstory_shuffled','rank_alpha'],
                          'model_forwards_in_this_verification':0}, indent=2))


if __name__ == '__main__':
    main()
