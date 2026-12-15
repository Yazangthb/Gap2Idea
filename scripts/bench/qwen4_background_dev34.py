"""Paper background ablation on the 34 development papers only."""
import argparse
import collections
import concurrent.futures
import json
from pathlib import Path
import re
import unicodedata

import qwen4_dev34 as base
from baseline_evidence import digest

q = base.q
D = q.ROOT/'docs/experiments/qwen4_background_dev34_2026-12-15'
PLAN = D/'plan.json'
ARMS = ['neighbors','title','abstract','outline']
# Nonempty PDF lines containing the title, in sorted development ID order.
TITLE = [(0,2),(0,2),(0,2),(1,3),(0,1),(0,2),(1,2),(0,2),(0,2),(1,3),
         (0,2),(3,5),(1,2),(1,3),(0,1),(0,1),(0,2),(0,2),(0,3),(0,2),
         (1,2),(0,2),(0,2),(0,2),(1,2),(1,3),(0,2),(0,2)]
# Manually checked PDF headings missing or corrupted in the LaTeX outline.
INSERT = {
  1: [(1,'Randomized spectral co-clustering')],
  5: [(3,'Sample-based Policy Iteration'),(4,'Sampled MuZero')],
  6: [(1,'Flexible EM-inspired discriminant analysis')],
  8: [(3,'Empirical findings')],
  9: [(0,'Feed-forward neural networks'),(7,'Validation and hyper-parameter tuning')],
  12: [(2,'L-SeqSleepNet with long sequence modelling capability')],
  14: [(1,'Markov Decision Processes: Definitions'),(2,'Uniformly Ergodic Markov Chains and Mixing Metrics'),
       (3,'Uniformly Ergodic MDPs: Algorithms and Sample Complexity'),(5,'Cumulative Reward of a (m, p)-Doeblin Chain')],
  15: [(2,'Universal Self-Adaptive Prompting')],
  22: [(3,'Is Sparse Rate Reduction Optimized in Transformer-like Models?')],
  23: [(2,'LLM-PKG')],
  24: [(3,'Training PASTA-LANG Capable Models')],
  27: [(3,'Evaluation #1: Reporting Hidden Behaviors in Weight Diffs'),
       (4,'Evaluation #2: Summarizing Finetuned Knowledge in Weight Diffs')]
}


def clean(text):
    text = re.sub(r'(?<=[a-z])-\n(?=[a-z])','',text)
    return ' '.join(unicodedata.normalize('NFKC',text).split())


def metadata(gs):
    ids = [g['paper_ids'][0] for g in gs]
    def lookup(path):
        with (q.ROOT/path).open(encoding='utf8') as f:
            return {r['id']:r for r in map(json.loads,f) if r['id'] in ids}
    papers = lookup('data/paper_texts.jsonl')
    blocks = lookup('data/gold/arxiv_latex_blocks.jsonl')
    sal = collections.defaultdict(list)
    for r in q.dev.read(q.ROOT/'stage_c_package/sal_criteria/sal_test_allmodels.json'):
        if r['pmcid'] in ids:
            sal[r['pmcid']].append(r)
    result = {}
    for i,pid in enumerate(ids,1):
        if pid.startswith('PMC'):
            rr = sal[pid]
            assert [r['sent'] for r in rr]==[x['sentence'] for x in gs[i-1]['rows']]
            title = clean(rr[0]['sent'])
            # Only the initial abstract block. Repeated body lines can carry the same tag.
            parts = []
            for r in rr[1:]:
                if r['sec']!='ABSTRACT' or r['sent'].startswith('Electronic supplementary material'):
                    break
                parts.append(r['sent'])
            abstract = clean(' '.join(parts))
            names = {'ABSTRACT':'Abstract','INTRO':'Introduction','METHODS':'Methods',
                     'RESULTS':'Results','DISCUSS':'Discussion','CONCL':'Conclusion'}
            heads = list(dict.fromkeys(names[r['sec']] for r in rr if r['sec'] in names))
        else:
            text = papers[pid]['text']
            start,end = TITLE[i-1]
            title = clean(' '.join([x.strip() for x in text.splitlines() if x.strip()][start:end]))
            tail = re.split(r'(?i)\babstract\b[.:\s—]*',text,maxsplit=1)[1]
            boundary = re.search(r'(?im)^(?:keywords\b|index terms\b|ACM Reference Format:|\*Equal contribution|Q\nuantum computing|(?:I|1)\.?\s+introduction\b)',tail)
            assert boundary, pid
            abstract = clean(tail[:boundary.start()])
            heads = [clean(b['text']) for b in blocks[pid]['blocks'] if b['role']=='heading']
            if i==20:
                heads[2]='JPEG-LM and AVC-LM'
            if i==26:
                heads=[v.strip() for v in re.findall(r'(?m)^[1-5]\. +([A-Za-z].{0,85})$',text)]
            if i==27:
                heads[2]='Diff Interpretation Tuning (DIT)'
            for idx,heading in INSERT.get(i,[]):
                heads.insert(idx,heading)
            heads.insert(0,'Abstract')
        assert len(heads)>=3 and len(title)>15 and 200<len(abstract)<4500, (pid,len(abstract),heads)
        result[pid]=dict(title=title,abstract=abstract,outline=heads)
    return result


def request(g,meta,arm,ids,system):
    body=q.make_request(g,'baseline',ids,False,system)
    if arm!='neighbors':
        lines=['Title: '+meta['title']]
        if arm in ('abstract','outline'):
            lines.append('Abstract: '+meta['abstract'])
        if arm=='outline':
            lines.append('Section headings: '+' | '.join(meta['outline']))
        header,rest=body['messages'][1]['content'].split('\n',1)
        body['messages'][1]['content']='\n'.join([header,'Paper background (context only):',*lines,'',rest])
    return body


def setup():
    sets,old=base.prepare()
    assert q.dev.read(base.PLAN)==old
    gs=sets['development']
    meta=metadata(gs)
    system=old['sets']['development']['prompts']['baseline']
    groups=[]
    for g in gs:
        pid=g['paper_ids'][0]
        ids={j for j,k in enumerate(g['keys']) if k in g['fine']}
        groups.append(dict(pid=pid,count=len(ids),title_hash=digest(meta[pid]['title']),
                           abstract_hash=digest(meta[pid]['abstract']),headings=meta[pid]['outline'],
                           requests={a:digest(request(g,meta[pid],a,ids,system)) for a in ARMS}))
    plan=dict(development_plan=q.p.sha(base.PLAN),runner=q.p.sha(Path(__file__)),arms=ARMS,
              system=system,groups=groups,backend=old['backend'],
              design='Four fresh one-paper requests per development paper. Unmodified neighbors or prepend title, title and abstract, or all plus available section outline. Fixed shortlist, original rubric and schema. Count all repair calls. Compare to previously recorded direct development results.')
    return gs,meta,plan


def job(g,meta,arm,plan,client=None):
    pid=g['paper_ids'][0]
    path=D/'calls'/f'{pid}_{arm}.json'
    cached=path.exists()
    seen={}
    ids={j for j,k in enumerate(g['keys']) if k in g['fine']}
    key=q.p.sha(PLAN)
    rec=q.dev.read(path) if cached else dict(pid=pid,arm=arm,plan=key,attempts=[])
    assert rec['plan']==key and rec['pid']==pid and rec['arm']==arm
    for trial in range(3):
        missing=ids-seen.keys()
        if not missing:
            break
        body=request(g,meta[pid],arm,missing,plan['system'])
        if not cached:
            assert client is not None
            a=q.call(client,body)
            rec['attempts'].append(a)
        a=rec['attempts'][trial]
        assert a['request']==digest(body) and a['model']==q.dev.MODEL
        assert not (a['usage'].get('completion_tokens_details') or {}).get('reasoning_tokens')
        good,extra=q.parse(a,'baseline',missing)
        seen.update(good)
        if not cached:
            a.update(extra=extra,unresolved=sorted(ids-seen.keys()))
        assert a['extra']==extra and a['unresolved']==sorted(ids-seen.keys())
    if not cached:
        q.dev.save(path,rec)
    assert set(seen)==ids and len(rec['attempts'])==trial+int(bool(missing))
    return {g['keys'][i] for i,v in seen.items() if v['keep']},rec['attempts']


def run(gs,meta,plan):
    c=q.p.client()
    assert any(m.id==q.dev.MODEL and m.root==plan['backend']['model'] and m.max_model_len==262144 for m in c.models.list().data)
    (D/'calls').mkdir(exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
        tasks=[pool.submit(job,g,meta,a,plan,c) for g in gs for a in ARMS]
        for n,t in enumerate(concurrent.futures.as_completed(tasks),1):
            t.result()
            if n%10==0 or n==len(tasks):
                print(n,'/',len(tasks),flush=True)


def score(gs,meta,plan):
    rows=[r for g in gs for r in g['rows']]
    truth={(r['pid'],r['idx']) for r in rows if r['label']!='none'}
    ref=q.dev.read(base.D/'summary.json')
    result={'direct':ref['direct']}
    for arm in ARMS:
        kept=set()
        calls=[]
        for g in gs:
            k,a=job(g,meta,arm,plan)
            kept.update(k)
            calls.extend(a)
        if arm=='neighbors':
            baseline=kept
        it=sum(a['usage']['prompt_tokens'] for a in calls)
        ot=sum(a['usage']['completion_tokens'] for a in calls)
        result[arm]=dict(**q.p.metrics(rows,kept),kept=len(kept),fn=len(truth-kept),calls=len(calls),
             extras=sum(a['extra'] for a in calls),input=it,output=ot,total=it+ot,
             savings=round(1-(it+ot)/ref['direct']['total'],5),
             fp_removed=len(baseline-kept-truth),fp_added=len(kept-baseline-truth),
             tp_lost=len((baseline-kept)&truth),tp_added=len((kept-baseline)&truth),
             f1_vs_neighbors=q.p.baseline.boot(rows,kept,baseline,n=2000))
    path=D/'summary.json'
    if path.exists():
        assert q.dev.read(path)==result
    else:
        q.dev.save(path,result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','run','score','check'])
    action=parser.parse_args().action
    gs,meta,plan=setup()
    if action=='check':
        for i,(pid,m) in enumerate(meta.items(),1):
            print(i,m['title'],len(m['abstract']),m['abstract'][:30],m['abstract'][-58:],len(m['outline']))
    elif action=='prepare':
        D.mkdir(exist_ok=True)
        q.dev.save(PLAN,plan)
    else:
        assert plan==q.dev.read(PLAN)
        if action=='run':
            run(gs,meta,plan)
        score(gs,meta,plan)
