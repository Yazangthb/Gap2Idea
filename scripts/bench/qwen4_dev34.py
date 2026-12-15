"""Gap2Idea development split only. Reuse Qwen4 request/validation code with a separate data loader."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np
import qwen4_three_tests as q
from baseline_evidence import digest

D = q.ROOT / 'docs/experiments/qwen4_dev34_2026-12-15'
PLAN = D / 'plan.json'


def prepare():
    rows, clean, scores, sha = q.split('gold','val')
    labels = np.array([r['label'] != 'none' for r in rows])
    assert len(rows)==11201 and int(labels.sum())==699
    tau = float(np.sort(scores[clean & labels])[::-1][math.ceil(.90*int(labels.sum()))-1])
    selected = {(r['pid'],r['idx']) for r,keep in zip(rows,clean & (scores >= tau)) if keep}
    ids = sorted(q.dev.read(q.ROOT/'data/gold/splits.json')['val'])
    assert len(ids)==len(set(ids))==34 and {r['pid'] for r in rows}==set(ids)
    # Check every selected key against the original development-only comparison.
    prior = q.dev.read(q.dev.pilot.fmt.PLAN)
    assert set(ids)=={pid for g in prior['groups'] for pid in g['paper_ids']}
    for g in prior['groups']:
        assert g['split']=='val'
        assert digest(sorted(k for k in selected if k[0] in g['paper_ids']))==g['candidate_sha256']
    gs = []
    for pid in ids:
        rr = [r for r in rows if r['pid']==pid]
        keys = [(pid,r['idx']) for r in rr]
        assert [x[1] for x in keys]==list(range(len(keys)))
        gs.append(dict(rows=rr, keys=keys, fine=selected.intersection(keys), paper_ids=[pid]))
    model = q.dev.read(q.dev.DEST/'plan.json')
    config = {k:model[k] for k in ('model','revision','service','gpu','image','context','kv_cache','speculation','temperature','seed','thinking')}
    manifest = dict(split='val',tau=tau,papers=ids,rows=digest(rows),scores=sha,
                    candidates=len(selected),candidate_sha256=digest(sorted(selected)),prompts=q.prompts('gold'))
    plan = dict(backend=config, sets={'development':manifest}, methods=list(q.METHODS),
                runner=q.p.sha(Path(__file__)), request_code=q.p.sha(Path(q.__file__)),
                protocol='Development only. Fresh requests, one paper each. Original prompts, frozen 90% recall rule. Adaptive starts with targets only and adds up to three neighbors per side for flagged IDs. Neighbors always has one per side. Direct uses every sentence. All tokens including repairs.',
                review='Primary contrast: reference-negative targets accepted with neighbors and rejected by direct. Also report shared errors and reverse disagreements. Labels are provisional.')
    return {'development':gs},plan


def score(sets,plan):
    groups=sets['development']
    rows=[r for g in groups for r in g['rows']]
    truth={(r['pid'],r['idx']) for r in rows if r['label']!='none'}
    result={}
    keep={}
    for m in q.METHODS:
        attempts=[]
        keep[m]=set()
        targets=flags=changes=0
        for i,g in enumerate(groups,1):
            k,t,f,c,a=q.job(g,'development',i,m,plan)
            keep[m].update(k)
            targets+=t
            flags+=f
            changes+=c
            attempts.extend(a)
        inp=sum(a['usage']['prompt_tokens'] for a in attempts)
        out=sum(a['usage']['completion_tokens'] for a in attempts)
        metrics=q.p.metrics(rows,keep[m])
        assert metrics['tp']==len(keep[m]&truth) and metrics['fp']==len(keep[m]-truth)
        result[m]=dict(**metrics,fn=len(truth-keep[m]),kept=len(keep[m]),targets=targets,
                       input=inp,output=out,total=inp+out,calls=len(attempts),flags=flags,changed=changes,
                       repairs=sum(a['trial']>0 for a in attempts),extra=sum(a['extra'] for a in attempts))
        if m!='direct':
            other=keep['direct']
            result[m].update(savings=round(1-(inp+out)/result['direct']['total'],5),
                unique_fp=len(keep[m]-other-truth),shared_fp=len((keep[m]&other)-truth),
                direct_only_fp=len(other-keep[m]-truth),unique_tp=len((keep[m]-other)&truth),
                direct_only_tp=len((other-keep[m])&truth))
    diff=keep['neighbors']-keep['direct']-truth
    result['by_paper']=dict(Counter(pid for pid,j in sorted(diff)).most_common())
    result['also_adaptive']=len(diff & keep['adaptive'])
    result['adjacent_positive']=sum(any((pid,j+d) in truth for d in (-1,1)) for pid,j in diff)
    result['ids']=[list(k) for k in sorted(diff)]
    path=D/'summary.json'
    if path.exists():
        assert q.dev.read(path)==result
    else:
        q.dev.save(path,result)
    print(json.dumps({k:v for k,v in result.items() if k!='ids'},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','run','score'])
    action=parser.parse_args().action
    q.DEST=D
    q.PLAN=PLAN
    sets,plan=prepare()
    if action=='prepare':
        D.mkdir(exist_ok=True)
        q.dev.save(PLAN,plan)
        print(plan['sets']['development']['candidates'])
    else:
        assert plan==q.dev.read(PLAN)
        if action=='run':
            q.run(sets,plan)
        score(sets,plan)
