"""Replay all cached development verdicts, including repairs, and compare by paper."""
import json
from random import Random

import numpy as np
from qwen4_group_headings_dev34 import ARMS, D, activate, b, q, setup


def summarize(gs,meta,plan):
    rows=[r for g in gs for r in g['rows']]
    truth={(r['pid'],r['idx']) for r in rows if r['label']!='none'}
    assert len(truth)==699 and len(gs)==34
    rnd=Random(0)
    draws=[rnd.choices(range(len(gs)),k=len(gs)) for _ in range(2000)]
    direct=q.dev.read(b.base.D/'summary.json')['direct']
    result={'direct':direct}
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
                k,a=b.job(g,meta,arm,plan)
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
        result[arm]=dict(mean=mean,runs=runs,ci95_pp_vs_title_prf=bounds,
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
