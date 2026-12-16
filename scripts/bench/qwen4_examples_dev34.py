"""Frozen development-only comparison of Stage C with and without synthetic examples."""
import argparse
import collections
import concurrent.futures
import json
from pathlib import Path
import re

import numpy as np
import qwen4_error_prompt_dev34 as prior
import qwen4_error_prompt_resume as recovery
import qwen4_error_prompt_score as scoring
from qwen4_error_prompt_dev34 import b, q, digest
from gap2idea.pipeline import gap_funnel as gf
from nli_variants import DROP_SEC, load_corpus

D=q.ROOT/'docs/experiments/qwen4_examples_dev34_2026-12-16'
ARMS=['clarified','examples']
EXAMPLES="""Illustrative examples only. Do not return IDs for these examples.
YES — "Our detector achieved 94% accuracy overall but missed most faults in dim light."
NO — "Our detector achieved 94% accuracy, compared with 92% for the baseline."
NO — "We trained the model for 40 epochs using a batch size of 16."
YES — "Because memory was limited, we could evaluate only the shortest recordings."
YES — "The apparent improvement may partly reflect overlap between our training and validation sites."
NO — "The improvement may reflect faster convergence with the new optimizer."
NO — "A previous study used a single camera to record the trials."
YES — "Existing single-camera systems cannot resolve the depth of overlapping objects." """


def filter_audit():
    rows,clean,scores,_=q.split('gold','val')
    positive=np.array([r['label']!='none' for r in rows])
    tau=np.sort(scores[clean & positive])[::-1][int(np.ceil(.9*sum(positive)))-1]
    assert sum(clean & (scores>=tau))==1746
    causes=collections.Counter()
    variants=collections.defaultdict(list)
    ids={r['pid'] for r in rows}
    sections={p['paper_id']:p.get('secs') for p in load_corpus() if p['paper_id'] in ids}
    for r,ok,v in zip(rows,clean,scores):
        s=r['sentence']
        tags=sections[r['pid']]
        allowed=not tags or tags[r['idx']] not in DROP_SEC
        assert ok==(allowed and not gf._is_reference(s) and gf._looks_like_sentence(s))
        if ok:
            continue
        if r['label']=='limitation':
            if gf._is_reference(s):
                assert re.search(r'(?:Figure|Table|Fig\.|Tab\.)\s*\d+\s*[:.]',s,re.I)
                causes['figure_or_table']+=1
            elif len(s.split())<6:
                causes['short']+=1
            else:
                assert s.count('.')>6 or '. .' in s
                causes['periods']+=1
        # Diagnostic only. Mask decimal points within numbers for the existing tests.
        masked=re.sub(r'(?<=\d)\.(?=\d)','_',s)
        inline=re.sub(r'((?:Figure|Table|Fig\.|Tab\.)\s*\d+)\.(?=\d)',r'\1_',s,flags=re.I)
        for key,text in [('decimal_references',inline),('decimal_numbers',masked)]:
            if allowed and not gf._is_reference(text) and gf._looks_like_sentence(text):
                variants[key].append((r['label'],v>=tau))
        variants['bypass_all'].append((r['label'],v>=tau))
    return dict(blocked_limitations=dict(causes),fixed_threshold=float(tau),
                extra={k:dict(stage_a=len(v),stage_b=sum(int(p) for _,p in v),
                              labels=dict(collections.Counter(l for l,p in v if p))) for k,v in variants.items()})


def request(g,meta,arm,ids,system):
    body=prior.original(g,meta,'title',ids,system)
    if arm=='examples':
        marker='Return JSON of the form'
        assert system.count(marker)==1
        body['messages'][0]['content']=system.replace(marker,EXAMPLES.strip()+'\n\n'+marker)
    return body


def setup():
    gs,meta,src=prior.setup()
    assert src==q.dev.read(prior.D/'plan.json')
    system=src['systems']['clarified']
    groups=[]
    for g,old in zip(gs,src['groups'],strict=True):
        pid=g['paper_ids'][0]
        ids={j for j,k in enumerate(g['keys']) if k in g['fine']}
        req={a:request(g,meta[pid],a,ids,system) for a in ARMS}
        hashes={a:digest(r) for a,r in req.items()}
        assert pid==old['pid'] and hashes['clarified']==old['requests']['clarified']
        req['examples']['messages'][0]['content']=system
        assert req['examples']==req['clarified']
        groups.append(dict(pid=pid,count=len(ids),requests=hashes))
    plan=dict(source=q.p.sha(prior.D/'plan.json'),script=q.p.sha(Path(__file__)),
              system=system,examples=EXAMPLES.strip(),groups=groups,backend=src['backend'],
              arms=ARMS,runs=3,stage_a_diagnostic=filter_audit(),
              design='34 development papers only. Fixed title and neighbors, same 1746 IDs. Compare clarified versus adding four synthetic YES/NO pairs. Report micro precision, recall and F1, limitation recall and Qwen tokens with repairs. No filter change for these requests.')
    return gs,meta,plan


def activate(n):
    b.PLAN=D/'plan.json'
    b.request=request
    b.D=D/f'run{n}'
    recovery.exp.request=request


def run(gs,meta,plan):
    c=q.p.client()
    assert any(m.id==q.dev.MODEL and m.root==plan['backend']['model'] and m.max_model_len==262144 for m in c.models.list().data)
    for n in range(1,4):
        activate(n)
        (b.D/'calls').mkdir(parents=True,exist_ok=True)
        order=gs[11*(n-1):]+gs[:11*(n-1)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
            tasks=[pool.submit(recovery.recover,g,meta,a,plan,c) for i,g in enumerate(order)
                   for a in (ARMS if (i+n)%2 else ARMS[::-1])]
            for j,t in enumerate(concurrent.futures.as_completed(tasks),1):
                t.result()
                if j%10==0 or j==len(tasks):
                    print(n,j,len(tasks),flush=True)


def score(gs,meta,plan):
    # The earlier scorer uses 'title' as its fixed control name. Map it to the
    # fresh clarified calls, then restore unambiguous names in the summary.
    scoring.activate=activate
    scoring.ARMS=['title','examples']
    def replay(g,m,a,p):
        return recovery.recover(g,m,'clarified' if a=='title' else a,plan)
    scoring.recover=replay
    mapped={**plan,'groups':[{**g,'requests':dict(title=g['requests']['clarified'],
              examples=g['requests']['examples'])} for g in plan['groups']]}
    result=scoring.summarize(gs,meta,mapped)
    result['clarified']=result.pop('title')
    for a in ARMS:
        r=result[a]
        r['ci95_pp_vs_clarified_prf']=r.pop('ci95_pp_vs_title_prf')
        r['mean']['limitation_recall']=sum(r['positive_counts']['limitation'])/(3*268)
        print(a,r['mean'])
    path=D/'summary.json'
    if path.exists():
        assert q.dev.read(path)==result
    else:
        q.dev.save(path,result)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','run','score'])
    action=parser.parse_args().action
    gs,meta,plan=setup()
    print(json.dumps(plan['stage_a_diagnostic']),flush=True)
    D.mkdir(exist_ok=True)
    if action=='prepare':
        q.dev.save(D/'plan.json',plan)
    else:
        assert plan==q.dev.read(D/'plan.json')
        if action=='run':
            run(gs,meta,plan)
        score(gs,meta,plan)
