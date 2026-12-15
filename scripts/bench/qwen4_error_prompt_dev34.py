"""Matched development-only prompt experiments on the frozen title and neighbor input."""
import argparse
import concurrent.futures
from pathlib import Path

import qwen4_background_dev34 as b
from qwen4_background_dev34 import digest, q

D=q.ROOT/'docs/experiments/qwen4_error_prompt_dev34_2026-12-15'
REFERENCE=q.ROOT/'docs/experiments/qwen4_group_headings_dev34_2026-12-15'
ARMS=['title','clarified','evidence']
original=b.request

CLARIFIED="""Use the title, Previous and Next only to resolve references and identify whose work is discussed. The numbered target itself must express the gap. A nearby gap does not transfer to the target.

Apply these distinctions:
- A real-world problem, known property, cost or technical difficulty alone is background. Keep a specific shortcoming of existing research or methods when the target says what they fail to capture, explain or achieve.
- A question introducing the present study, a conjectured explanation of a result or a comparison of scores alone is insufficient. Keep an explicitly unresolved question or a concrete caveat to the authors' own result, even in a sentence that also reports success.
- A design choice or assumption alone is setup. Keep a stated restriction, omission, bias or threat to validity of the present study, including ones implied by an explicit "only" or "did not" restriction.
- Forecasts, applications and practical advice alone are insufficient. Keep specific further research, extensions or tests proposed by the authors, even when phrased as possibilities."""

EVIDENCE="""You are identifying research gaps in scientific papers. Each numbered line is a separate target. Title, Previous and Next are context only. Use them to resolve references and ownership. Never copy a gap from a neighbor.

Keep a target only if its own wording supports at least one of these statements:
1. This study has a specific limitation. The authors identify a restriction, omission, failure, possible bias or reason their conclusions may not hold. A caveat in a positive result still counts.
2. The authors propose concrete research still to be done, such as a study, test or extension of this work.
3. Prior research leaves a specific question unresolved or existing approaches lack an identified capability. The target must express what remains unknown, missing or inadequately handled.

Before keeping, silently locate the clause that supplies that evidence. Drop if you would have to invent the research consequence. A practical problem, known technical property, experimental choice, numerical comparison, possible explanation, motivating question, forecast or recommendation alone does not qualify. Drop a statement of what this paper aims to do unless it also states the gap itself. Return only the requested JSON."""


def prompts(system):
    marker='Judge each sentence on the rules above, without favouring YES or NO.'
    assert system.count(marker)==1
    suffix=system[system.index('Return JSON of the form'):]
    return dict(title=system,clarified=system.replace(marker,CLARIFIED),
                evidence=EVIDENCE+'\n\n'+suffix)


def request(g,m,arm,ids,system):
    return original(g,m,'title',ids,prompts(system)[arm])


def setup():
    gs,meta,src=b.setup()
    assert src==q.dev.read(b.PLAN)
    ref=q.dev.read(REFERENCE/'plan.json')
    assert ref['source']==q.p.sha(b.PLAN) and ref['system']==src['system']
    groups=[]
    for g,old in zip(gs,ref['groups'],strict=True):
        pid=g['paper_ids'][0]
        ids={j for j,k in enumerate(g['keys']) if k in g['fine']}
        assert pid==old['pid'] and len(ids)==old['count']
        req={a:request(g,meta[pid],a,ids,src['system']) for a in ARMS}
        hashes={a:digest(r) for a,r in req.items()}
        assert hashes['title']==old['requests']['title']
        for body in req.values():
            body['messages'][0]['content']=src['system']
            assert digest(body)==hashes['title']
        groups.append(dict(pid=pid,count=len(ids),requests=hashes))
    plan=dict(source=q.p.sha(REFERENCE/'plan.json'),script=q.p.sha(Path(__file__)),
              system=src['system'],systems=prompts(src['system']),groups=groups,
              backend=src['backend'],arms=ARMS,runs=3,
              design='Development only. Change verifier system rubric only. Compare original, clarified boundaries and explicit clause evidence. Preserve schema and output formatting. Report all three fresh runs, mean micro precision first, recall, F1, per-label recall, false positives and usage with repairs. Paired bootstrap by paper. Prior review of development disagreements and title errors informed both revisions.')
    return gs,meta,plan


def activate(n):
    b.PLAN=D/'plan.json'
    b.request=request
    b.D=D/f'run{n}'


def run(gs,meta,plan):
    c=q.p.client()
    assert any(m.id==q.dev.MODEL and m.root==plan['backend']['model'] and m.max_model_len==262144 for m in c.models.list().data)
    for n in range(1,4):
        activate(n)
        (b.D/'calls').mkdir(parents=True,exist_ok=True)
        order=gs[11*(n-1):]+gs[:11*(n-1)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
            tasks=[]
            for i,g in enumerate(order):
                j=(i+n-1)%len(ARMS)
                tasks.extend(pool.submit(b.job,g,meta,a,plan,c) for a in ARMS[j:]+ARMS[:j])
            for j,t in enumerate(concurrent.futures.as_completed(tasks),1):
                t.result()
                if j%15==0 or j==len(tasks):
                    print(n,j,len(tasks),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','run'])
    action=parser.parse_args().action
    gs,meta,plan=setup()
    print(len(gs),sum(g['count'] for g in plan['groups']),plan['arms'])
    D.mkdir(exist_ok=True)
    if action=='prepare':
        q.dev.save(D/'plan.json',plan)
    else:
        assert plan==q.dev.read(D/'plan.json')
        run(gs,meta,plan)
