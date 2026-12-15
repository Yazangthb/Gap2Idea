"""Replay all cached development verdicts, including repairs, and compare by paper."""
import csv
import json
from random import Random

import numpy as np
from qwen4_error_prompt_dev34 import ARMS, D, activate, b, q, setup
from qwen4_error_prompt_resume import recover


def summarize(gs,meta,plan):
    rows=[r for g in gs for r in g['rows']]
    truth={(r['pid'],r['idx']) for r in rows if r['label']!='none'}
    assert len(truth)==699 and len(gs)==34
    rnd=Random(0)
    draws=[rnd.choices(range(len(gs)),k=len(gs)) for _ in range(2000)]
    direct=q.dev.read(b.base.D/'summary.json')['direct']
    result={'direct':direct}
    labels={label:{(r['pid'],r['idx']) for r in rows if r['label']==label}
            for label in ('research_gap','limitation','future_work')}
    shortlist=set.union(*(g['fine'] for g in gs))
    assert set.union(*labels.values())==truth and len(shortlist)==1746
    with (b.base.D/'review.csv').open(encoding='utf8') as f:
        review={(x['paper'],int(x['sentence_index'])):x['manual_description'] for x in csv.DictReader(f)}
    assert len(review)==79 and review.keys()<=shortlist-truth
    buckets={k:{i for i,v in review.items() if v==k} for k in sorted(set(review.values()))}
    direct_kept=set()
    for i,g in enumerate(gs,1):
        rec=q.dev.read(b.base.D/'calls'/'development'/f'{i:03}_direct.json')
        assert rec['pid']==g['paper_ids'][0]
        wanted=set(range(len(g['keys'])))
        for a in rec['attempts']:
            found,_=q.parse(a,'full',wanted)
            direct_kept.update(g['keys'][j] for j,v in found.items() if v['keep'])
            wanted.difference_update(found)
        assert not wanted
    assert len(direct_kept&truth)==direct['tp'] and len(direct_kept-truth)==direct['fp']
    result['classes']={k:dict(total=len(v),shortlisted=len(v&shortlist),direct=len(v&direct_kept))
                       for k,v in labels.items()}
    result['review_counts']={k:len(v) for k,v in buckets.items()}
    control=[]
    for arm in ARMS:
        decisions=[]
        runs=[]
        papers=[]
        for n in range(1,4):
            activate(n)
            per=[]
            kept=set()
            calls=[]
            for g in gs:
                k,a=recover(g,meta,arm,plan)
                assert a[0]['request']==plan['groups'][len(per)]['requests'][arm]
                per.append([len(k&truth),len(k),len(truth.intersection(g['keys']))])
                kept.update(k)
                calls.extend(a)
            if arm=='title':
                control.append(kept)
            ref=control[n-1]
            decisions.append(kept)
            papers.append(per)
            ip=sum(a['usage']['prompt_tokens'] for a in calls)
            op=sum(a['usage']['completion_tokens'] for a in calls)
            assert ip+op==sum(a['usage']['total_tokens'] for a in calls)
            tp=len(kept&truth)
            fp=len(kept-truth)
            assert q.p.metrics(rows,kept)['tp']==tp
            runs.append(dict(tp=tp,fp=fp,fn=len(truth-kept),kept=len(kept),
                             precision=tp/len(kept),recall=tp/len(truth),f1=2*tp/(len(kept)+len(truth)),
                             input=ip,output=op,total=ip+op,savings=1-(ip+op)/direct['total'],
                             calls=len(calls),extras=sum(a['extra'] for a in calls),
                             fp_removed=len(ref-kept-truth),fp_added=len(kept-ref-truth),
                             tp_lost=len((ref-kept)&truth),tp_added=len((kept-ref)&truth)))
        mean={k:round(sum(r[k] for r in runs)/len(runs),8) for k in runs[0]}
        tp,p,pos=np.asarray(papers)[:,draws].sum(2).T
        draws_prf=np.stack([tp/p,tp/pos,2*tp/(p+pos)],axis=-1).mean(axis=1)
        if arm=='title':
            baseline=draws_prf
        bounds=np.percentile(100*(draws_prf-baseline),[2.5,97.5],axis=0).round(4).tolist()
        def breakdown(sets):
            return {k:[len(v&d) for d in decisions] for k,v in sets.items()}
        result[arm]=dict(positive_counts=breakdown(labels),review_kept=breakdown(buckets),mean=mean,runs=runs,ci95_pp_vs_title_prf=bounds,
                         varying=len(set.union(*decisions)-set.intersection(*decisions)))
    return result


if __name__=='__main__':
    gs,meta,plan=setup()
    assert q.dev.read(D/'plan.json')==plan
    result=summarize(gs,meta,plan)
    path=D/'summary.json'
    if path.exists():
        assert q.dev.read(path)==result
    else:
        q.dev.save(path,result)
    for k in ARMS:
        print(k,json.dumps(result[k]['mean']),result[k]['ci95_pp_vs_title_prf'])
