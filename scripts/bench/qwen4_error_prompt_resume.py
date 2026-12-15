"""Preserve original calls and resolve any IDs still missing after two retries."""
import qwen4_error_prompt_dev34 as exp
from qwen4_error_prompt_dev34 import b, q, digest, D

normal=b.job


def recover(g,meta,arm,plan,client=None):
    pid=g['paper_ids'][0]
    name=f'{pid}_{arm}.json'
    path=b.D/'calls'/name
    if not path.exists():
        try:
            return normal(g,meta,arm,plan,client)
        except AssertionError:
            if not path.exists() or not q.dev.read(path)['attempts'][-1]['unresolved']:
                raise
    rec=q.dev.read(path)
    if not rec['attempts'][-1]['unresolved']:
        return normal(g,meta,arm,plan,client)
    assert rec['plan']==q.p.sha(b.PLAN) and rec['pid']==pid and rec['arm']==arm
    assert len(rec['attempts'])==3
    wanted={i for i,k in enumerate(g['keys']) if k in g['fine']}
    missing=wanted.copy()
    kept=set()
    for trial in range(5):
        body=exp.request(g,meta[pid],arm,missing,plan['system'])
        if trial<3:
            a=rec['attempts'][trial]
        else:
            assert missing
            ids=', '.join(map(str,sorted(missing)))
            body['messages'][1]['content']+='\nOnly return verdicts for these exact original IDs: '+ids+'.'
            if trial==4:
                body['messages'][0]['content']+='\nCopy the exact requested IDs without renumbering: '+ids+'.'
            out=b.D/f'repair{trial}'/name
            if not out.exists():
                assert client is not None
                out.parent.mkdir(exist_ok=True)
                a=q.call(client,body)
                good,extra=q.parse(a,'baseline',missing)
                a.update(extra=extra,unresolved=sorted(missing-good.keys()))
                q.dev.save(out,a)
            a=q.dev.read(out)
            rec['attempts'].append(a)
        assert a['request']==digest(body) and a['model']==q.dev.MODEL
        assert not (a['usage'].get('completion_tokens_details') or {}).get('reasoning_tokens')
        good,extra=q.parse(a,'baseline',missing)
        kept.update(g['keys'][i] for i,v in good.items() if v['keep'])
        missing.difference_update(good)
        assert a['extra']==extra and a['unresolved']==sorted(missing)
        if not missing:
            break
    assert not missing
    return kept,rec['attempts']


if __name__=='__main__':
    gs,meta,plan=exp.setup()
    assert plan==q.dev.read(D/'plan.json')
    b.job=recover
    exp.run(gs,meta,plan)
