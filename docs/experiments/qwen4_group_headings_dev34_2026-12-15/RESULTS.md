# Local section headings in the Qwen4 development funnel

We used 34 development papers with 11,201 sentences and 699 provisional LLM-labeled gaps. Both variants scored the same 1,746 fine-tuned ModernBERT candidates. We kept each paper in one request, with the title at the start and one neighboring sentence on either side of every candidate, clipped to 800 characters per neighbor.

Precision was lower with local headings in all three pairs. We recommend retaining title and neighbors for now. All three paired intervals include zero, so these development results do not establish that headings generally hurt performance.

## Results

| Method | Precision | Recall | F1 | Input tokens | Output tokens | Total tokens | Saved vs direct |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full paper (earlier single run) | 81.60% | 78.68% | 80.12% | 629,356 | 108,498 | 737,854 | 0.0% |
| Title + neighbors | 77.44% | 78.35% | 77.89% | 241,253 | 17,827 | 259,079 | 64.9% |
| Title + neighbors + local heading | 75.66% | 77.83% | 76.73% | 246,946 | 18,818 | 265,764 | 64.0% |

The funnel rows average three new paired runs. The [full-paper reference](../qwen4_dev34_2026-12-15/RESULTS.md) is a single earlier run on the same development papers. Token counts include retries and exclude preprocessing and NLI. Means are rounded separately.

## Effect of adding local headings

| Metric | Change in percentage points | Paired 95% interval |
|---|---:|---:|
| Precision | -1.77 | [-4.92, +1.44] |
| Recall | -0.52 | [-2.85, +1.50] |
| F1 | -1.16 | [-2.78, +0.45] |

Across runs, adding headings removed 30.0 false positives and introduced 45.3 others on average. It lost 21.0 true positives and added 17.3. The mean change in total tokens was +6,685 (+2.6%).

| Input | Run | Precision | Recall | F1 | TP | FP | Repair calls |
|---|---:|---:|---:|---:|---:|---:|---:|
| title | 1 | 78.71% | 78.83% | 78.77% | 551 | 149 | 4 |
| title | 2 | 77.38% | 77.83% | 77.60% | 544 | 159 | 4 |
| title | 3 | 76.22% | 78.40% | 77.29% | 548 | 171 | 3 |
| grouped | 1 | 76.13% | 77.11% | 76.62% | 539 | 169 | 4 |
| grouped | 2 | 75.76% | 78.25% | 76.99% | 547 | 175 | 3 |
| grouped | 3 | 75.10% | 78.11% | 76.58% | 546 | 181 | 3 |

### Response checks

The parser accepted only unique requested IDs and reissued unresolved ones. It ignored 248 unrequested entries for the title control and 545 for the local headings over three passes, counting all their output tokens. One client connection closed without returning a response during the second pass. We resumed from completed records and filled the missing record. The service logged 225 completed POSTs, matching the 225 recorded calls. Before repairs, the initial input cost rose from 238,718 to 244,941 tokens per pass.

As a secondary sensitivity check, we removed the three papers with any unrequested entries from both methods across all runs. Mean precision on the other 31 papers was 76.66% for title and 75.30% with headings. The main results use all 34 papers.

## How we placed headings

We prefixed each group of consecutive shortlisted sentence IDs with one unnumbered line such as `Section: Discussion`, immediately before its first `Previous:` line. A skipped sentence or change of section starts a new group. This adds 1,065 heading lines per initial pass. The remaining text, IDs, order, instructions and output schema match the [title control](../qwen4_background_dev34_2026-12-15/RESULTS.md) exactly. No abstract or global outline was prepended.

We manually aligned the available top-level headings for 28 arXiv papers to extracted sentence indices and mapped the existing section tags for six biomedical papers. We used one section per target even when extraction merged a heading into surrounding text. These boundaries are approximate. We assigned headings to 1,739 candidates and left seven without a heading. This measures the effect of available section metadata. Automatic section extraction on new papers remains unvalidated.

## Reproduction and limits

Qwen4-35B-A3B-FP8 ran on one H100 with thinking disabled, temperature and seed zero, and ten concurrent client workers. We varied launch order and retained all three runs. Verdicts varied across runs for 88 title and 70 grouped targets. We averaged sentence-level micro metrics across runs. For each of 2,000 bootstrap samples we resampled papers with replacement, using the same sample across methods and runs, and recomputed the average difference. Percentile intervals describe paper sampling conditional on these runs. They exclude selection and future decoding uncertainty. We used only development papers.

The [plan](plan.json) fixes the request hashes. See the [summary](summary.json) and [per-run metrics](metrics.csv). From the repository root with benchmark data available, run `python scripts/bench/qwen4_group_headings_score.py` to validate the saved responses. The [runner](../../../scripts/bench/qwen4_group_headings_dev34.py) includes the section mapping. Its run command reuses existing response files.
