"""Replay the November 10-paper dev pilot with Qwen4 and matching full papers."""
import argparse
import concurrent.futures
import json
import time
from pathlib import Path

import adaptive_context_flag_gpu0_development as old
from baseline_evidence import digest

p, pilot, batch = old.p, old.prior, old.complete
DEST = p.ROOT / 'docs/experiments/qwen4_dev_2026-12-15'
MODEL = 'qwen4-35b-a3b'
METHODS = ['surrounding', 'no_context', 'full', 'flag_no_context', 'flag_surrounding']


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def save(path, obj):
    with path.open('x', encoding='utf8', newline='\n') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write('\n')


def cases():
    frozen = read(old.PLAN)
    groups = pilot.data()
    assert len(groups) == len(frozen['groups']) == 11
    assert frozen['baseline_prompt'] == batch.system(1) == pilot.prompt('baseline')
    assert frozen['first_prompt'] == old.probe.prompt()
    assert frozen['followup_prompt'] == pilot.prompt('followup')
    full = read(batch.PLAN)
    for i, (g, ref) in enumerate(zip(groups, frozen['groups']), 1):
        assert digest(g['rows']) == ref['rows_sha256']
        assert digest(sorted(g['fine'])) == ref['candidates_sha256']
        for layout in old.LAYOUTS:
            assert digest(pilot.fmt.render(g, layout)) == ref['inputs'][layout]
        if i <= 10:
            x = next(x for x in full['groups'] if x['split'] == 'val'
                     and x['batch'] == 'one' and x['paper_ids'] == g['paper_ids'])
            assert digest(batch.input_for(g, 'full')[1]) == x['inputs']['full']['sha256']
            g['reference'] = batch.result_path(x, 'full')
    return groups


def payload(user, stage):
    flag = stage == 'first'
    schema = pilot.prior.schema(False)
    if flag:
        item = schema['properties']['results']['items']
        item['required'].append('needs_more_context')
        item['properties']['needs_more_context'] = {'type': 'boolean'}
    system = old.probe.prompt() if flag else pilot.prompt('baseline' if stage == 'full' else stage)
    return dict(model=MODEL, temperature=0, seed=0, max_tokens=65536 if stage == 'full' else 8192,
                messages=[dict(role='system', content=system), dict(role='user', content=user)],
                response_format={'type': 'json_schema', 'json_schema': {
                    'name': 'flag' if flag else 'verdicts', 'strict': True, 'schema': schema}},
                chat_template_kwargs={'enable_thinking': False})


def invoke(client, g, i, layout, stage, ids):
    path = DEST / f'{i:02}_{layout}_{stage}.json'
    if path.exists():
        r = read(path)
        assert r['plan'] == p.sha(DEST/'plan.json') and set(r['ids']) == ids
        return r
    attempts, decisions = [], {}
    for trial in range(3):
        missing = ids - decisions.keys()
        if not missing:
            break
        keys = {g['keys'][j] for j in missing}
        if stage == 'followup':
            user = pilot.prior.expanded(g, keys)
        elif stage == 'full' and not trial:
            user = batch.input_for(g, 'full')[1]
        else:
            user = pilot.fmt.render({**g, 'fine': keys}, 'surrounding' if layout == 'full' else layout)
        body = payload(user, stage)
        start = time.monotonic()
        r = client.chat.completions.create(**{k: v for k,v in body.items() if k != 'chat_template_kwargs'},
                                          extra_body={'chat_template_kwargs': body['chat_template_kwargs']})
        choice = r.choices[0]
        attempt = dict(input_sha256=digest(user), request_sha256=digest(body), ids=sorted(missing),
                       seconds=round(time.monotonic()-start, 2), finish=choice.finish_reason,
                       usage=r.usage.model_dump(), response=choice.message.content, model=r.model)
        attempts.append(attempt)
        assert choice.finish_reason == 'stop', attempt['finish']
        entries = json.loads(attempt['response'])['results']
        fields = {'id','keep'} | ({'needs_more_context'} if stage == 'first' else set())
        assert all(set(z) == fields and type(z['id']) is int and
                   all(type(z[k]) is bool for k in fields - {'id'}) for z in entries)
        for j in missing:
            matches = [z for z in entries if z['id'] == j]
            if len(matches) == 1:
                decisions[j] = matches[0]
        attempt['extra'] = sum(z['id'] not in missing for z in entries)
        attempt['unresolved'] = sorted(ids - decisions.keys())
    result = dict(plan=p.sha(DEST/'plan.json'), ids=sorted(ids), decisions=list(decisions.values()),
                  attempts=attempts)
    save(path, result)
    assert set(decisions) == ids, path
    print(path.name, len(ids), 'targets', len(attempts), 'calls', flush=True)
    return result


def job(groups, method, i, client):
    g = groups[i-1]
    ids = {j for j,k in enumerate(g['keys']) if method == 'full' or k in g['fine']}
    layout = method.removeprefix('flag_')
    stage = 'full' if method == 'full' else ('first' if method.startswith('flag_') else 'baseline')
    first = invoke(client, g, i, layout, stage, ids)
    if stage == 'first':
        flags = {z['id'] for z in first['decisions'] if z['needs_more_context']}
        invoke(client, g, i, layout, 'followup', flags)


def summarize(groups):
    rows = [r for g in groups[:10] for r in g['rows']]
    out = {}
    for method in METHODS:
        layout = method.removeprefix('flag_')
        flag = layout != method
        stage = 'full' if method == 'full' else ('first' if flag else 'baseline')
        for model in ['qwen3.8', 'qwen4']:
            kept, calls, flagged, changed, count = set(), [], 0, 0, 0
            for i,g in enumerate(groups[:10] if method == 'full' else groups, 1):
                ids = {j for j,k in enumerate(g['keys']) if method == 'full' or k in g['fine']}
                count += len(ids)
                if model == 'qwen3.8':
                    if method == 'full':
                        r = read(g['reference'])
                        assert r['input_sha256'] == digest(batch.input_for(g, 'full')[1])
                        assert r['plan_sha256'] == p.sha(batch.PLAN)
                        kept.update(map(tuple,r['kept']))
                    else:
                        r = read(old.DEST / f'paper{i:02}_{layout}_{stage}.json')
                        assert r['plan_sha256'] == p.sha(old.PLAN)
                        assert {tuple(z['key']) for z in r['decisions']} == {g['keys'][j] for j in ids}
                        assert not any(z.get('needs_more_context') for z in r['decisions'])
                        kept.update(tuple(z['key']) for z in r['decisions'] if z.get('keep', z.get('decision') == 'keep'))
                    assert r['status'] == 'ok'
                    calls.extend(r['attempts'])
                    continue
                def collect(which, expected):
                    r = read(DEST / f'{i:02}_{layout}_{which}.json')
                    assert r['plan'] == p.sha(DEST/'plan.json')
                    assert {z['id'] for z in r['decisions']} == expected and len(r['decisions']) == len(expected)
                    calls.extend(r['attempts'])
                    return {z['id']:z for z in r['decisions']}
                verdicts = collect(stage, ids)
                if flag:
                    follow = collect('followup', {j for j,z in verdicts.items() if z['needs_more_context']})
                    flagged += len(follow)
                    changed += sum(z['keep'] != verdicts[j]['keep'] for j,z in follow.items())
                    verdicts.update(follow)
                kept.update(g['keys'][j] for j,z in verdicts.items() if z['keep'])
            out[model+'_'+method] = dict(**p.metrics(rows, kept), targets=count, kept=len(kept),
                flagged=flagged, changed=changed, calls=len(calls),
                input=sum(a['usage']['prompt_tokens'] for a in calls),
                output=sum(a['usage']['completion_tokens'] for a in calls))
    print(json.dumps(out, indent=2))
    if (DEST/'summary.json').exists():
        assert read(DEST/'summary.json') == out
    else:
        save(DEST/'summary.json', out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare','run','summary'])
    args = parser.parse_args()
    groups = cases()
    plan = dict(model='Qwen/Qwen4-35B-A3B-FP8', revision='4d35041fcd017a5608bd83bb65388757919d029c',
        service=MODEL, gpu='H100 PCIe GPU 0', image='vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286',
        context=262144, kv_cache='nvfp4', speculation='mtp 3', temperature=0, seed=0, thinking=False,
        methods=METHODS, reference_plan=p.sha(old.PLAN), full_plan=p.sha(batch.PLAN),
        runner=p.sha(Path(__file__)), sample='Same ten development papers, full text once per paper, funnel split paper ten as previously.',
        recovery='Up to two extra calls for missing or duplicate IDs only. Use immediate neighbors for full-paper repairs. Count all calls.')
    if args.action == 'prepare':
        DEST.mkdir(exist_ok=True)
        save(DEST/'plan.json',plan)
    else:
        assert plan == read(DEST/'plan.json')
        if args.action == 'run':
            client = p.client()
            assert MODEL in [m.id for m in client.models.list().data]
            job(groups, METHODS[0], 1, client)
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                tasks = [pool.submit(job,groups,m,i,client) for m in METHODS
                         for i in range(1,11 if m=='full' else 12)]
                for task in concurrent.futures.as_completed(tasks):
                    task.result()
        summarize(groups)
