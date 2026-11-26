"""Recreate the executed ID-only answer-stratified donor derangement.

Embedding scores were descriptive; they did not enter this random permutation.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parent
XSC = ROOT.parent/'xstorycloze_end_to_end'


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    original = sorted(rows(XSC/'data/matching/donor_assignment_id_only.jsonl'), key=lambda r:str(r['target_story_id']))
    labels = {str(r['story_id']):int(r['official_answer']) for r in rows(XSC/'data/roles/eval_selected_role_manifest.jsonl')}
    by_target = {r['target_story_id']:r['donor_story_id'] for r in original}
    rng = random.Random(2026091701)
    chosen = {}
    for answer in (1,2):
        targets = [r['target_story_id'] for r in original if labels[r['target_story_id']] == answer]
        donors = [by_target[t] for t in targets]
        if not all(labels[d] == answer for d in donors):
            raise ValueError('original assignment is not answer matched')
        for trial in range(100000):
            shuffled = donors.copy()
            rng.shuffle(shuffled)
            if all(d != by_target[t] for t,d in zip(targets, shuffled)):
                break
        else:
            raise RuntimeError('derangement not found')
        chosen.update(zip(targets, shuffled))
    result = [{'target_story_id':t, 'donor_story_id':chosen[t]} for t in sorted(chosen)]
    text = ''.join(json.dumps(r, sort_keys=True, separators=(',',':'))+'\n' for r in result)
    digest = hashlib.sha256(text.encode('utf-8')).hexdigest()
    if digest != '678e78f3719dce3335a6382f6a37743c2e15d6629d4bc29538ffd941189fac53':
        raise AssertionError('assignment differs from executed experiment')
    if args.output:
        with args.output.open('x', encoding='utf-8', newline='\n') as stream:
            stream.write(text)
    print(json.dumps({'status':'PASS', 'rows':len(result), 'sha256':digest}))


if __name__ == '__main__':
    main()
