"""Matched single-paper Qwen4 direct, adaptive and fixed-neighbor test runs.

Prepare, run, then score. Run needs QWEN_BASE_URL and QWEN_API_KEY.
No third-party sentences or labels are written to the evidence directory.
"""
import argparse
import collections
import concurrent.futures
import json
import math
import time
from pathlib import Path

import numpy as np
import qwen4_dev as dev
from baseline_evidence import digest
from nli_variants import load_val

p = dev.p
ROOT = p.ROOT
DEST = ROOT / 'docs/experiments/qwen4_three_tests_2026-12-15'
PLAN = DEST / 'plan.json'
METHODS = ('direct', 'adaptive', 'neighbors')
EXPECTED = {'gold': (34,11741,664,1998), 'sal': (40,7968,205,702), 'fws': (209,1506,220,411)}
STAGES = {'direct':'full', 'adaptive':'first', 'neighbors':'baseline'}


def split(name, part):
    if name == 'gold':
        rows = load_val(part)[1]
        ok = [not r['junk'] for r in rows]
        hypotheses = ['lim_c','fw_c','gap_c']
    else:
        path = f'data/splits/{name}_{part}.jsonl'
        assert p.sha(ROOT/path) == dev.read(ROOT/'data/eval_meta/sha256.json')[path]
        rows = p.baseline.load_rows(name, part)
        ok = [name != 'sal' or r['section'] in {'DISCUSS','CONCL'} for r in rows]
        hypotheses = ['lim_c' if name == 'sal' else 'fw_c']
    score_path = ROOT / f'data/gold/nli_ft/nli_ft_{name}_{part}_scores.npz'
    with np.load(score_path) as f:
        scores = dev.batch.base.prior.evc
        values = np.stack([scores(f, h) for h in hypotheses], 1).max(1)
    assert len(rows) == len(values) and np.isfinite(values).all()
    return rows, np.asarray(ok), values, p.sha(score_path)


def prompts(name):
    ns = p.baseline.funnel_prompts()
    scope = {'sal':ns['limitation_scope'], 'fws':ns['future_scope'], 'gold':lambda s:s}[name]
    out = {}
    for stage in ['full','baseline','first','followup']:
        s = scope(dev.payload('',stage)['messages'][0]['content'])
        if name != 'gold':
            noun = 'limitation of this study' if name == 'sal' else 'future-work direction'
            s = s.replace('either a gap or an ordinary observation',f'either a {noun} or an ordinary observation')
        out[stage] = s
    assert out['full'] == out['baseline']
    return out


def data():
    manifest = {}
    sets = {}
    old = dev.read(dev.batch.PLAN)['groups']
    for name in EXPECTED:
        val, ok, vs, vh = split(name,'val' if name == 'gold' else 'dev')
        y = np.array([r['label'] != 'none' for r in val])
        tau = float(np.sort(vs[ok & y])[::-1][math.ceil(.90*int(y.sum()))-1])
        rows, passed, scores, th = split(name,'test')
        assert not {r['pid'] for r in val}.intersection(r['pid'] for r in rows)
        papers = collections.defaultdict(list)
        selected = set()
        for r, keep in zip(rows, passed & (scores >= tau)):
            papers[r['pid']].append(r)
            if keep:
                selected.add((r['pid'],r['idx']))
        assert (len(papers),len(rows),sum(r['label']!='none' for r in rows),len(selected)) == EXPECTED[name]
        sets[name] = []
        for pid, rr in sorted(papers.items()):
            keys = [(pid,r['idx']) for r in rr]
            assert len(keys) == len(set(keys))
            g = dict(rows=rr, keys=keys, fine=selected.intersection(keys), paper_ids=[pid])
            if name == 'gold':
                x = next(x for x in old if x['split']=='test' and x['batch']=='one' and x['paper_ids']==[pid])
                for method in ('full','fine_no_context','fine_surrounding'):
                    assert digest(dev.batch.input_for(g,method)[1]) == x['inputs'][method]['sha256']
            sets[name].append(g)
        manifest[name] = dict(tau=tau, score_sha256=[vh,th], dev_rows=digest(val), test_rows=digest(rows),
                              papers=list(sorted(papers)), selected_sha256=digest(sorted(selected)),
                              counts=list(EXPECTED[name]), prompts=prompts(name))
    model = dev.read(dev.DEST/'plan.json')
    config = {k:model[k] for k in ('model','revision','service','gpu','image','context','kv_cache','speculation','temperature','seed','thinking')}
    plan = dict(backend=config, sets=manifest, runner=p.sha(Path(__file__)), pilot=p.sha(dev.DEST/'plan.json'),
                methods=list(METHODS), unit='one original paper or one FWS conclusion per call, zero calls for empty shortlists',
                stage_b='Fine-tuned ModernBERT, highest dev threshold keeping 90% overall recall, per dataset',
                stage_c='Direct all IDs. Adaptive targets only then +/-3 on flagged IDs. Control +/-1 on all candidates. Neighbors clipped to 800 characters.',
                scoring='All original test sentences. Binary micro P/R/F1, paired paper bootstrap. Report arXiv subset separately. No pooling across datasets.',
                output='Strict JSON. 65536 tokens direct, 8192 otherwise. Count every attempt. Repair missing or duplicate IDs in up to two targeted calls, direct repairs retain all sentences as context. Exclude out-of-input IDs.')
    return sets, plan


def make_request(g, stage, wanted, retry, system):
    keys = {g['keys'][i] for i in wanted}
    if stage == 'full':
        user = dev.batch.input_for(g,'full')[1]
        if retry:
            user = '\n'.join(['PAPER '+g['paper_ids'][0]] + [
                (f'[{i}] ' if i in wanted else '') + r['sentence'] for i,r in enumerate(g['rows'])])
            system += '\nJudge only the numbered targets. The other lines provide context.'
    elif stage == 'followup':
        user = dev.pilot.prior.expanded(g,keys)
    else:
        user = dev.pilot.fmt.render({**g,'fine':keys},'no_context' if stage=='first' else 'surrounding')
    body = dev.payload(user,stage)
    body['messages'][0]['content'] = system
    return body


def parse(a, stage, wanted):
    if a['finish'] != 'stop':
        return {}, 0
    z = json.loads(a['response'])
    fields = {'id','keep'} | ({'needs_more_context'} if stage=='first' else set())
    assert set(z) == {'results'} and isinstance(z['results'], list)
    entries = collections.defaultdict(list)
    for v in z['results']:
        assert set(v)==fields and type(v['id']) is int
        assert all(type(v[k]) is bool for k in fields-{'id'})
        entries[v['id']].append(v)
    return ({i:x[0] for i,x in entries.items() if i in wanted and len(x)==1},
            sum(len(x) for i,x in entries.items() if i not in wanted))


def call(client, body):
    start = time.monotonic()
    r = client.chat.completions.create(**{k:v for k,v in body.items() if k!='chat_template_kwargs'},
                                      extra_body={'chat_template_kwargs':body['chat_template_kwargs']})
    choice = r.choices[0]
    return dict(model=r.model, request=digest(body), seconds=round(time.monotonic()-start,3),
                finish=choice.finish_reason, response=choice.message.content,
                usage=r.usage.model_dump())


def job(g, name, num, method, plan, client=None):
    pid = g['paper_ids'][0]
    folder = DEST/'calls'/name
    path = folder / f'{num:03}_{method}.json'
    cached = path.exists()
    assert cached or client is not None, path
    record = dict(plan=p.sha(PLAN), pid=pid, method=method, attempts=[])
    if cached:
        record = dev.read(path)
        assert record['plan']==p.sha(PLAN) and record['pid']==pid and record['method']==method
    cursor = 0

    def judge(stage, ids):
        nonlocal cursor
        out = {}
        for trial in range(3):
            missing = ids - out.keys()
            if not missing:
                break
            body = make_request(g,stage,missing,trial,plan['sets'][name]['prompts'][stage])
            if not cached:
                a = call(client,body)
                a.update(stage=stage,trial=trial,targets=len(missing))
                record['attempts'].append(a)
            a = record['attempts'][cursor]
            assert a['stage']==stage and a['trial']==trial and a['targets']==len(missing)
            assert a['model']==dev.MODEL and a['request']==digest(body)
            assert not (a['usage'].get('completion_tokens_details') or {}).get('reasoning_tokens')
            good, extra = parse(a,stage,missing)
            out.update(good)
            if not cached:
                a.update(extra=extra,unresolved=sorted(ids-out.keys()))
            assert a['extra']==extra and a['unresolved']==sorted(ids-out.keys())
            cursor += 1
        if set(out)!=ids:
            if not cached:
                dev.save(path.with_suffix('.failed.json'),record)
            raise ValueError(f'Unresolved IDs in {path}')
        return out

    ids = {i for i,k in enumerate(g['keys']) if method=='direct' or k in g['fine']}
    votes = judge(STAGES[method],ids)
    flags = {i for i,z in votes.items() if z.get('needs_more_context')}
    second = judge('followup',flags)
    changed = {i for i,z in second.items() if z['keep'] != votes[i]['keep']}
    votes.update(second)
    kept = {g['keys'][i] for i,z in votes.items() if z['keep']}
    assert cursor == len(record['attempts'])
    if not cached:
        dev.save(path,record)
    return kept, len(ids), len(flags), len(changed), record['attempts']


def run(sets, plan):
    c = p.client()
    models = c.models.list().data
    assert any(m.id==dev.MODEL and m.root==plan['backend']['model'] and m.max_model_len==262144 for m in models)
    for name in sets:
        (DEST/'calls'/name).mkdir(parents=True,exist_ok=True)
    jobs = [(g,name,i,m) for name,gs in sets.items() for i,g in enumerate(gs,1) for m in METHODS]
    # Interleave large full-text calls with small jobs to limit concurrent KV usage.
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
        tasks = [pool.submit(job,*args,plan,c) for args in jobs]
        for n,f in enumerate(concurrent.futures.as_completed(tasks),1):
            f.result()
            if n%25==0 or n==len(tasks):
                print(n,'/',len(tasks),flush=True)


def score(sets, plan):
    output = {}
    for name in ['gold','sal','fws','arxiv']:
        src = 'gold' if name=='arxiv' else name
        gs = [(i,g) for i,g in enumerate(sets[src],1) if name!='arxiv' or g['rows'][0]['dom']=='arxiv_cs']
        rows = [r for i,g in gs for r in g['rows']]
        result = dict(papers=len(gs), sentences=len(rows))
        for method in METHODS:
            kept = set()
            attempts = []
            targets = flagged = changed = 0
            for i,g in gs:
                k,t,f,d,a = job(g,src,i,method,plan)
                kept.update(k)
                targets += t
                flagged += f
                changed += d
                attempts.extend(a)
            inp = sum(a['usage']['prompt_tokens'] for a in attempts)
            out = sum(a['usage']['completion_tokens'] for a in attempts)
            stats = dict(**p.metrics(rows,kept), kept=len(kept), targets=targets, flagged=flagged,
                         changed=changed, calls=len(attempts), repairs=sum(a['trial']>0 for a in attempts),
                         extra=sum(a['extra'] for a in attempts), input=inp,output=out,total=inp+out)
            if method == 'direct':
                direct = kept
            else:
                stats.update(savings=round(1-(inp+out)/result['direct']['total'],5),
                             paired=p.baseline.boot(rows,kept,direct,n=2000))
            result[method] = stats
        output[name] = result
    print(json.dumps(output,indent=2))
    path = DEST/'summary.json'
    if path.exists():
        assert dev.read(path)==output
    else:
        dev.save(path,output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','run','score'])
    action = parser.parse_args().action
    sets, plan = data()
    if action=='prepare':
        DEST.mkdir(exist_ok=True)
        dev.save(PLAN,plan)
        for name,gs in sets.items():
            print(name,len(gs),plan['sets'][name]['tau'],sum(not g['fine'] for g in gs),'empty')
    else:
        assert dev.read(PLAN)==plan
        if action=='run':
            run(sets,plan)
        score(sets,plan)
