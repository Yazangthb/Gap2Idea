"""Build the development background report from validated runs."""
import csv
import json
from pathlib import Path
from statistics import mean

D=Path(__file__).resolve().parents[2]/'docs/experiments/qwen4_background_dev34_2026-12-15'
def read(p):
    return json.loads(p.read_text(encoding='utf8'))

runs=[read(p/'summary.json') for p in (D,D/'repeat2',D/'repeat3')]
intervals=read(D/'means.json')
arms={'neighbors':'Neighbors only','title':'Add title','abstract':'Add title and abstract','outline':'Add title, abstract and headings'}
lines=['# Paper background with Qwen4 on the development split','',
       'We used the 34 Gap2Idea development papers, 11,201 sentences and 699 provisional LLM-labeled gaps. All four variants saw the same 1,746 fine-tuned ModernBERT candidates. Every paper was sent separately. Each numbered target retained one previous and one following sentence, clipped to 800 characters on each side. The three additions appeared once below the paper ID, as unnumbered context. The verification instructions and output schema stayed fixed.',
       '', '## Mean over three runs','',
       '| Input | Precision | Recall | F1 | Input tokens | Output tokens | Total tokens | Saved vs direct |',
       '|---|---:|---:|---:|---:|---:|---:|---:|']
metrics=[]
def line(arm,name,results):
    v={k:mean(r[k] for r in results) for k in ('precision','recall','f1','input','output','total')}
    saving='—' if arm=='direct' else f"{100*(1-v['total']/runs[0]['direct']['total']):.1f}%"
    lines.append(f"| {name} | {100*v['precision']:.2f}% | {100*v['recall']:.2f}% | {100*v['f1']:.2f}% | {v['input']:,.0f} | {v['output']:,.0f} | {v['total']:,.0f} | {saving} |")
    for n,r in enumerate(results,1):
        metrics.append(dict(method=arm,run=n,**{k:r[k] for k in ('tp','fp','fn','precision','recall','f1','input','output','total','calls')}))
line('direct','Direct, prior single run',[runs[0]['direct']])
for arm,name in arms.items():
    line(arm,name,[r[arm] for r in runs])
lines+=['','The direct row reuses the [single full-paper development run](../qwen4_dev34_2026-12-15/RESULTS.md). All other rows average three new runs with equal weight. Savings include Qwen input and output tokens for all attempts. They exclude NLI and preprocessing. Means of token counts are rounded independently.',
        '', '## Changes relative to the matching neighbor run','',
        '| Input | Mean FP | Mean TP | Precision change, 95% CI | Recall change, 95% CI | F1 change, 95% CI | Decisions varying across runs |',
        '|---|---:|---:|---:|---:|---:|---:|']
for arm,name in arms.items():
    vals=intervals[arm]
    lo,hi=vals['delta_vs_neighbors_ci95_pp']
    s=vals['mean']
    changes=[]
    for i,k in enumerate(['precision','recall','f1']):
        changes.append('—' if arm=='neighbors' else f"{100*(s[k]-intervals['neighbors']['mean'][k]):+.2f} [{lo[i]:+.2f}, {hi[i]:+.2f}]")
    lines.append(f"| {name} | {s['fp']:.1f} | {s['tp']:.1f} | "+' | '.join(changes)+f" | {vals['changed_across_runs']} |")
lines+=['','Changes are percentage points. For each of 2,000 paired bootstrap draws, resample papers with replacement using the same sample across methods and runs, recompute sentence-level metrics, then average the three differences. Intervals describe paper sampling conditional on these runs. They exclude uncertainty from tuning, multiple comparisons and future model runs. Decisions varying counts targets whose keep/drop verdict differed across the three runs.',
        '', '## Individual runs','',
        '| Input | Precision (%) | Recall (%) | F1 (%) | Extra repair calls |',
        '|---|---|---|---|---|']
for arm,name in arms.items():
    a=[' / '.join(f"{r[arm][k]*100:.2f}" for r in runs) for k in ['precision','recall','f1']]
    lines.append(f"| {name} | "+' | '.join(a)+' | '+' / '.join(str(r[arm]['calls']-34) for r in runs)+' |')
lines+=['','## Reproduction and limits','',
        '- The original run and two repeats used Qwen4-35B-A3B-FP8 on a single H100, temperature 0, seed 0, thinking disabled, with ten concurrent client workers. We added two repeats after identical baseline inputs yielded different verdicts, rotating launch order across variants. We kept every run. Direct Qwen was not repeated.',
        '- We extracted titles and abstracts from the local PDFs converted to text or biomedical records. Section headings are an available outline in paper order, with some PDF headings restored manually where LaTeX extraction missed them. Headings are not attached to individual targets. For biomedical papers we used the initial abstract block and distinct main section tags. No new test examples or scores were used.',
        '- Full coverage checks resolve missing or duplicate IDs in follow-up calls. The [plan](plan.json) includes input hashes. [Per-run CSV](metrics.csv) and [averages](means.json) accompany the three sets of saved responses. Run the score action of scripts/bench/qwen4_background_dev34.py and scripts/bench/qwen4_background_repeats.py with the benchmark data available, then run scripts/bench/qwen4_background_report.py.']
(D/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf8',newline='\n')
with (D/'metrics.csv').open('w',encoding='utf8',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(metrics[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(metrics)
