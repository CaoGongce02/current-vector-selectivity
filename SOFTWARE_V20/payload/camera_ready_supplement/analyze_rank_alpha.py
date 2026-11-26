#!/usr/bin/env python3
"""Recompute supplementary rank/strength results from individual receiver rows."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
from collections import defaultdict
import numpy as np

CONFIGS = ('r4_a05', 'r6_a05', 'r8_a05', 'r2_a025', 'r2_a10')
COHORTS = ('HET-3', 'Qwen-aligned')
MODELS = ('gemma_3_12b_it','llama_3_2_3b_instruct','qwen3_8b','deepseek_r1_distill_qwen_7b','qwen3_14b')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8-sig').splitlines() if line.strip()]


def aggregate(rows):
    require(len(rows) == 2304, 'expected 2304 receiver rows')
    keys = set()
    grouped = defaultdict(list)
    for row in rows:
        key = tuple(row[k] for k in ('story_id','cohort','sender_model','receiver_model','presentation_swap_id'))
        require(key not in keys, 'duplicate receiver cell')
        keys.add(key)
        arms = row['arms']
        current, donor = arms['current'], arms['matched_donor']
        for arm in (current, donor):
            require(np.isfinite(arm['gold_candidate_margin']), 'nonfinite margin')
            require(arm['correct'] == (arm['gold_candidate_margin'] > 0), 'accuracy/sign mismatch')
            require(arm['hook_fire_count'] == 1, 'hook count')
            require(abs(arm['complete_direction_norm'] - row['target_norm']) < 1e-5*max(1.,row['target_norm']), 'complete norm')
        require(current['prompt_token_sha256'] == donor['prompt_token_sha256'], 'prompt changes across arms')
        require(abs(current['injected_patch_norm']-donor['injected_patch_norm']) < 1e-5*max(1.,row['target_norm']), 'unequal intervention norms')
        grouped[(row['story_id'],row['cohort'])].append([
            current['gold_candidate_margin'], donor['gold_candidate_margin'],
            float(current['correct']), float(donor['correct'])])
    stories = sorted({r['story_id'] for r in rows})
    require(len(stories) == 96 and len(grouped) == 192, 'story/cohort count')
    require(all(len(x) == 12 for x in grouped.values()), 'not six paths by two orders')
    values = {c:np.array([np.mean(grouped[(s,c)],axis=0) for s in stories]) for c in COHORTS}
    effects = np.stack([values[c][:,0]-values[c][:,1] for c in COHORTS],axis=1)
    effects = np.column_stack((effects,effects[:,0]-effects[:,1]))
    return stories, values, effects


def family(matrix, seed, replicates=10000):
    require(matrix.ndim == 2 and np.isfinite(matrix).all(), 'bad bootstrap matrix')
    rng = random.Random(seed)
    draws = np.array([[rng.randrange(len(matrix)) for _ in range(len(matrix))] for _ in range(replicates)])
    boot = matrix[draws].mean(axis=1)
    observed = matrix.mean(axis=0)
    se = boot.std(axis=0,ddof=1)
    usable = se > 1e-15
    critical = float(np.quantile(np.max(np.abs(boot[:,usable]-observed[usable])/se[usable],axis=1),.95)) if usable.any() else 0.
    return observed, se, np.column_stack((observed-critical*se,observed+critical*se)), critical


def self_test():
    x = np.arange(96,dtype=float)/96
    matrix = np.column_stack((x,-x,np.zeros(96)))
    observed,se,ci,critical = family(matrix,2026112601,1000)
    np.testing.assert_allclose(observed[:2],[x.mean(),-x.mean()])
    np.testing.assert_allclose(ci[0],-ci[1,::-1])
    np.testing.assert_array_equal(ci[2],[0.,0.])
    require(1.5 < critical < 3.5,'invalid synthetic critical')
    try:
        family(np.full((5,2),np.nan),1,10)
        raise AssertionError('nonfinite test did not fail')
    except ValueError:
        pass
    print('SYNTHETIC_STATISTICS_PASS')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs',type=Path)
    parser.add_argument('--baseline-rows',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--baseline-check-only',action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    stories,base_values,base_effects = aggregate(read_rows(args.baseline_rows))
    bm,bs,bci,bc = family(base_effects,2026080303)
    np.testing.assert_allclose(bm,[.12293836805555555,.22607421875,-.10313585069444445],atol=1e-7)
    np.testing.assert_allclose(bc,2.3350143761,atol=1e-8)
    if args.baseline_check_only:
        print(json.dumps({'status':'HISTORICAL_PRIMARY_REPRODUCED','means':bm.tolist(),'ci':bci.tolist(),'critical':bc}))
        return
    require(not args.output.exists(),'no-clobber output')
    bridge = json.loads((args.runs/'bridge_verification.json').read_text())
    require(bridge['status']=='EXACT_BASELINE_BRIDGE_PASS','bridge missing')
    matrices=[]
    values_by={}
    inputs={str(args.baseline_rows):sha(args.baseline_rows)}
    for cid in CONFIGS:
        all_rows=[]
        for model in MODELS:
            path=args.runs/'sensitivity'/model/f'{cid}.jsonl'
            data=read_rows(path)
            require(all(r['config_id']==cid and r['receiver_model']==model for r in data),'config/model mismatch')
            receipt=json.loads((path.parent/'receipt.json').read_text())
            require(receipt['files'][path.name]==sha(path),'result file hash drift')
            all_rows.extend(data)
            inputs[str(path)]=sha(path)
        ids,values,effects=aggregate(all_rows)
        require(ids==stories,'changed story roster')
        matrices.append(effects)
        values_by[cid]=values
    full=np.concatenate(matrices,axis=1)
    means,se,ci,critical=family(full,2026112601)
    table=[]
    for index,cid in enumerate(CONFIGS):
        for k,cohort in enumerate((*COHORTS,'HET-minus-Qwen')):
            column=3*index+k
            effect=full[:,column]
            row={'configuration':cid,'cohort':cohort,'n':96,'mean':float(means[column]),
                 'ci_low':float(ci[column,0]),'ci_high':float(ci[column,1]),'se':float(se[column]),
                 'median':float(np.median(effect)),'trimmed_mean_10pct':float(np.sort(effect)[9:-9].mean()),
                 'positive_story_fraction':float(np.mean(effect>0)),
                 'change_from_original_baseline_mean':float(means[column]-bm[k])}
            if k<2:
                values=values_by[cid][cohort]
                row.update(current_margin=float(values[:,0].mean()),donor_margin=float(values[:,1].mean()),
                           current_accuracy=float(values[:,2].mean()),donor_accuracy=float(values[:,3].mean()),
                           accuracy_difference_pp=float(100*(values[:,2]-values[:,3]).mean()))
            table.append(row)
    args.output.mkdir(parents=True)
    with (args.output/'rank_alpha_table.csv').open('x',encoding='utf-8',newline='') as stream:
        columns=list(dict.fromkeys(k for row in table for k in row))
        writer=csv.DictWriter(stream,fieldnames=columns)
        writer.writeheader(); writer.writerows(table)
    result={'status':'RECOMPUTED_FROM_COMPLETE_ROW_GRID','analysis_status':'post_outcome_sensitivity',
            'new_configs':5,'rows':11520,'candidate_forwards':46080,'n_stories':96,
            'family_size':15,'replicates':10000,'seed':2026112601,'critical_value':critical,
            'method':'shared-story standardized maximum-absolute-deviation bootstrap',
            'historical_baseline':{'means':bm.tolist(),'ci':bci.tolist(),'critical':bc},
            'bridge':bridge,'input_sha256':inputs,'results':table}
    (args.output/'rank_alpha_results.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    for row in table:
        print(f"{row['configuration']} {row['cohort']}: {row['mean']:+.6f} [{row['ci_low']:+.6f}, {row['ci_high']:+.6f}]")


if __name__=='__main__':
    main()
