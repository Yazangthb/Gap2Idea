"""Two additional development repeats, same request hashes and rotated launch order."""
import argparse
import concurrent.futures
import json
from pathlib import Path
import qwen4_background_dev34 as b
from qwen4_background_dev34 import q

ROOT=b.D
REPEATS=ROOT/'repeats.json'


def repeat(gs,meta,plan,n):
    b.D=ROOT/f'repeat{n}'
    (b.D/'calls').mkdir(parents=True,exist_ok=True)
    c=q.p.client()
    assert any(m.id==q.dev.MODEL and m.root==plan['backend']['model'] and m.max_model_len==262144 for m in c.models.list().data)
    arms=b.ARMS[n-1:]+b.ARMS[:n-1]
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
        tasks=[pool.submit(b.job,g,meta,a,plan,c) for g in gs for a in arms]
        for j,t in enumerate(concurrent.futures.as_completed(tasks),1):
            t.result()
            if j%20==0 or j==len(tasks):
                print(n,j,len(tasks),flush=True)
    b.score(gs,meta,plan)


def summarize(gs,meta,plan):
    rows=[r for g in gs for r in g['rows']]
    truth={(r['pid'],r['idx']) for r in rows if r['label']!='none'}
    from random import Random
    import numpy as np
    # Matched paper bootstrap, recomputing each run before averaging.
    rnd=Random(0)
    draws=[rnd.choices(range(len(gs)),k=len(gs)) for _ in range(2000)]
    intervals={}
    results={}
    for arm in b.ARMS:
        decisions=[]
        runs=[]
        papers=[]
        for n in (1,2,3):
            b.D=ROOT if n==1 else ROOT/f'repeat{n}'
            summary=q.dev.read(b.D/'summary.json')[arm]
            kept=set()
            per=[]
            for g in gs:
                k,a=b.job(g,meta,arm,plan)
                per.append([len(k&truth),len(k),len(truth.intersection(g['keys']))])
                kept.update(k)
            assert q.p.metrics(rows,kept)['tp']==summary['tp'] and len(kept)==summary['kept']
            papers.append(per)
            decisions.append(kept)
            runs.append(summary)
        varying=set.union(*decisions)-set.intersection(*decisions)
        mean={k:round(sum(r[k] for r in runs)/3,6) for k in ('tp','fp','fn','precision','recall','f1','input','output','total','savings','calls','fp_removed','fp_added','tp_lost','tp_added')}
        def metrics(sample):
            tp,kept,pos=sample
            return np.stack([tp/kept,tp/pos,2*tp/(kept+pos)],axis=-1).mean(axis=1)
        draws_prf=metrics(np.asarray(papers)[:,draws].sum(2).T)
        if arm=='neighbors':
            baseline=draws_prf
        bounds=np.sort(100*(draws_prf-baseline),axis=0)[[50,1950]].round(3).tolist()
        results[arm]=dict(mean=mean,changed_across_runs=len(varying),delta_vs_neighbors_ci95_pp=bounds,
                          f1=[r['f1'] for r in runs],precision=[r['precision'] for r in runs],
                          recall=[r['recall'] for r in runs])
    path=ROOT/'means.json'
    if path.exists():
        assert q.dev.read(path)==results
    else:
        q.dev.save(path,results)
    print(json.dumps(results,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','run','score'])
    action=parser.parse_args().action
    gs,meta,plan=b.setup()
    assert plan==q.dev.read(b.PLAN)
    note=dict(source=q.p.sha(b.PLAN),script=q.p.sha(Path(__file__)),runs=3,
              reason='Identical neighbor requests in the first run differed from prior development outputs. Two extra matched repeats added after seeing this, with original settings. Rotate launch order. Summarize all three runs. No majority vote.')
    if action=='prepare':
        q.dev.save(REPEATS,note)
    else:
        assert q.dev.read(REPEATS)==note
        if action=='run':
            for n in [2,3]:
                repeat(gs,meta,plan,n)
        summarize(gs,meta,plan)
