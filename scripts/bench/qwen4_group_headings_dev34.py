"""Development-only section heading ablation. Reuse title requests and validation."""
import argparse
import collections
import concurrent.futures
from pathlib import Path
import qwen4_background_dev34 as b
from qwen4_background_dev34 import digest, q

D = q.ROOT/'docs/experiments/qwen4_group_headings_dev34_2026-12-15'
ARMS = ['title', 'grouped']
original = b.request

# Manually aligned starts, zero-based development row IDs in the previous outline order.
# Skip missing, truncated or spurious headings. Mixed rows use a single section.
STARTS = [
    [0,9,98,153,313,363,428,508,526,527,683,726,742],
    [0,6,20,58,76,184,189,195,232,276,291,297,310],
    [0,10,35,102,140,323,500],
    [0,6,59,82,113,150,156],
    [0,6,30,57,80,116,154,214,None],
    [2,7,29,47,71,97],
    [2,12,69,175,255,265,275],
    [3,11,40,62,120,193,246,None],
    [0,28,46,54,62,103,145,152,193,222,225,256,287,339,394,497,562,578,711],
    [0,10,84,107,167,224,334,343],
    [0,7,37,53,135,218,230,None],
    [3,12,55,89,147,209,221,None],
    [1,3,39,55,182,212],
    [0,4,62,102,171,332,374,None],
    [1,5,25,39,101,112,152,154],
    [0,4,17,28,45],
    [0,18,44,62,132,190,205],
    [0,4,92,175,201,352,459,484,None],
    [2,11,125,144,362,503,591,607,621,622,627],
    [0,7,32,54,76,102,157,171],
    [0,5,37,100,181,198,215,235,407],
    [0,7,25,37,51,103,135,156,163,None],
    [1,5,19,31,116,149],
    [2,10,65,75,141,176,237,288,299,None],
    [0,30,126,218,287,305,320,None],
    [0,12,75,180,275,293],
    [1,6,21,33,74,110,147,174,324],
    [0,7,28,54,109,160,207,216],
]
EXTRA = {
    1: {610:'Appendix B'},
    9: {10:'Prologue',812:'Further reading and concluding remarks'},
    13: {219:'References',258:'Appendix'},
    15: {162:'References',382:'Additional Related Works',394:'Datasets and Models',
         445:'Implementation Details',482:'Additional Experiments'},
    25: {5:None},
    27: {210:'References'},
}
NAMES = dict(INTRO='Introduction', ABSTRACT='Abstract', METHODS='Methods',
             RESULTS='Results', DISCUSS='Discussion', CONCL='Conclusion',
             TABLE='Table', FIG='Figure', ABBR='Abbreviations', AUTH_CONT='Author contributions',
             ACK_FUND='Acknowledgements and funding', COMP_INT='Competing interests', TITLE='Title')


def sections(gs,meta):
    sal=collections.defaultdict(list)
    for r in q.dev.read(q.ROOT/'stage_c_package/sal_criteria/sal_test_allmodels.json'):
        if r['pmcid'] in meta:
            sal[r['pmcid']].append(r)
    for i,g in enumerate(gs,1):
        pid=g['paper_ids'][0]
        m=meta[pid]
        if pid.startswith('PMC'):
            assert [r['sent'] for r in sal[pid]]==[x['sentence'] for x in g['rows']]
            seq=[]
            body=False
            for j,r in enumerate(sal[pid]):
                tag=r['sec']
                if tag not in ('ABSTRACT','TITLE'):
                    body=True
                seq.append(seq[-1] if body and tag in ('ABSTRACT','TITLE') else NAMES.get(tag))
        else:
            starts=STARTS[i-1]
            assert len(starts)==len(m['outline']), (i,starts,m['outline'])
            boundary={j:h for j,h in zip(starts,m['outline']) if j is not None}
            boundary.update(EXTRA.get(i,{}))
            assert max(boundary)<len(g['rows'])
            h=None
            seq=[]
            for j in range(len(g['rows'])):
                h=boundary.get(j,h)
                seq.append(h)
        m['section']=seq


def request(g,m,arm,ids,system):
    body=original(g,m,'title',ids,system)
    if arm=='title':
        return body
    assert arm=='grouped'
    msg=body['messages'][1]
    chunks=msg['content'].split('\nPrevious: ')
    assert len(chunks)==len(ids)+1
    text=chunks[0]
    last=-2
    for j,chunk in zip(sorted(ids),chunks[1:]):
        assert f'\n[{j}] ' in chunk
        heading=m['section'][j]
        if heading and (j!=last+1 or heading!=m['section'][last]):
            text+='\nSection: '+heading
        text+='\nPrevious: '+chunk
        last=j
    assert '\n'.join(x for x in text.split('\n') if not x.startswith('Section: '))==msg['content']
    msg['content']=text
    return body


def setup():
    gs,meta,src=b.setup()
    assert src==q.dev.read(b.PLAN)
    sections(gs,meta)
    groups=[]
    for g,old in zip(gs,src['groups']):
        pid=g['paper_ids'][0]
        assert old['pid']==pid
        m=meta[pid]
        ids={j for j,k in enumerate(g['keys']) if k in g['fine']}
        req={a:request(g,m,a,ids,src['system']) for a in ARMS}
        hashes={a:digest(r) for a,r in req.items()}
        assert hashes['title']==old['requests']['title']
        groups.append(dict(pid=pid,count=len(ids),labeled=sum(bool(m['section'][j]) for j in ids),
                           sections=digest(m['section']),requests=hashes,
                           inserts=req['grouped']['messages'][1]['content'].count('\nSection: ')))
    plan=dict(source=q.p.sha(b.PLAN),script=q.p.sha(Path(__file__)),system=src['system'],
              backend=src['backend'],groups=groups,arms=ARMS,runs=3,
              design='Development only. Fresh matched title control vs adding a section line before each contiguous candidate group, splitting on section changes. Fixed neighbors and order. Primary precision, also recall, F1 and all billed tokens. Mean of three micro scores, paired resampling by paper.')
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
            tasks=[pool.submit(b.job,g,meta,a,plan,c) for i,g in enumerate(order)
                   for a in (ARMS if (i+n)%2 else ARMS[::-1])]
            for j,t in enumerate(concurrent.futures.as_completed(tasks),1):
                t.result()
                if j%10==0 or j==len(tasks):
                    print(n,j,len(tasks),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','run'])
    action=parser.parse_args().action
    gs,meta,plan=setup()
    print({k:sum(g[k] for g in plan['groups']) for k in ('count','labeled','inserts')})
    D.mkdir(exist_ok=True)
    if action=='prepare':
        q.dev.save(D/'plan.json',plan)
    else:
        assert plan==q.dev.read(D/'plan.json')
        run(gs,meta,plan)
