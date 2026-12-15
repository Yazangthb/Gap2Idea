# Paper background with Qwen4 on the development split

We used the 34 Gap2Idea development papers, 11,201 sentences and 699 provisional LLM-labeled gaps. All four variants saw the same 1,746 fine-tuned ModernBERT candidates. Every paper was sent separately. Each numbered target retained one previous and one following sentence, clipped to 800 characters on each side. The three additions appeared once below the paper ID, as unnumbered context. The verification instructions and output schema stayed fixed.

## Mean over three runs

| Input | Precision | Recall | F1 | Input tokens | Output tokens | Total tokens | Saved vs direct |
|---|---:|---:|---:|---:|---:|---:|---:|
| Direct, prior single run | 81.60% | 78.68% | 80.12% | 629,356 | 108,498 | 737,854 | — |
| Neighbors only | 75.06% | 78.59% | 76.78% | 239,230 | 17,019 | 256,249 | 65.3% |
| Add title | 78.37% | 76.82% | 77.58% | 242,059 | 17,035 | 259,094 | 64.9% |
| Add title and abstract | 75.65% | 78.78% | 77.18% | 251,040 | 17,024 | 268,064 | 63.7% |
| Add title, abstract and headings | 75.74% | 79.02% | 77.34% | 252,168 | 17,020 | 269,188 | 63.5% |

The direct row reuses the [single full-paper development run](../qwen4_dev34_2026-12-15/RESULTS.md). All other rows average three new runs with equal weight. Savings include Qwen input and output tokens for all attempts. They exclude NLI and preprocessing. Means of token counts are rounded independently.

## Changes relative to the matching neighbor run

| Input | Mean FP | Mean TP | Precision change, 95% CI | Recall change, 95% CI | F1 change, 95% CI | Decisions varying across runs |
|---|---:|---:|---:|---:|---:|---:|
| Neighbors only | 182.7 | 549.3 | — | — | — | 71 |
| Add title | 148.3 | 537.0 | +3.31 [+0.06, +7.38] | -1.77 [-4.14, +0.25] | +0.81 [-1.13, +2.88] | 77 |
| Add title and abstract | 177.3 | 550.7 | +0.60 [-2.40, +3.35] | +0.19 [-2.23, +2.79] | +0.40 [-1.17, +2.12] | 72 |
| Add title, abstract and headings | 177.0 | 552.3 | +0.68 [-2.40, +3.59] | +0.43 [-1.49, +2.57] | +0.56 [-0.66, +1.80] | 66 |

Changes are percentage points. For each of 2,000 paired bootstrap draws, resample papers with replacement using the same sample across methods and runs, recompute sentence-level metrics, then average the three differences. Intervals describe paper sampling conditional on these runs. They exclude uncertainty from tuning, multiple comparisons and future model runs. Decisions varying counts targets whose keep/drop verdict differed across the three runs.

## Individual runs

| Input | Precision (%) | Recall (%) | F1 (%) | Extra repair calls |
|---|---|---|---|---|
| Neighbors only | 74.24 / 75.48 / 75.45 | 79.97 / 77.97 / 77.83 | 77.00 / 76.71 / 76.62 | 2 / 2 / 3 |
| Add title | 78.65 / 77.40 / 79.06 | 76.39 / 77.40 / 76.68 | 77.50 / 77.40 / 77.85 | 8 / 4 / 5 |
| Add title and abstract | 76.35 / 74.70 / 75.91 | 78.97 / 79.40 / 77.97 | 77.64 / 76.98 / 76.92 | 3 / 4 / 3 |
| Add title, abstract and headings | 76.23 / 76.22 / 74.76 | 79.83 / 78.40 / 78.83 | 77.99 / 77.29 / 76.74 | 3 / 2 / 3 |

## Reproduction and limits

- The original run and two repeats used Qwen4-35B-A3B-FP8 on a single H100, temperature 0, seed 0, thinking disabled, with ten concurrent client workers. We added two repeats after identical baseline inputs yielded different verdicts, rotating launch order across variants. We kept every run. Direct Qwen was not repeated.
- We extracted titles and abstracts from the local PDFs converted to text or biomedical records. Section headings are an available outline in paper order, with some PDF headings restored manually where LaTeX extraction missed them. Headings are not attached to individual targets. For biomedical papers we used the initial abstract block and distinct main section tags. No new test examples or scores were used.
- Full coverage checks resolve missing or duplicate IDs in follow-up calls. The [plan](plan.json) includes input hashes. [Per-run CSV](metrics.csv) and [averages](means.json) accompany the three sets of saved responses. Run the score action of scripts/bench/qwen4_background_dev34.py and scripts/bench/qwen4_background_repeats.py with the benchmark data available, then run scripts/bench/qwen4_background_report.py.
