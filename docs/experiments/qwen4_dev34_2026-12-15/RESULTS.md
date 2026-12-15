# Gap2Idea development split with Qwen4

All 34 development papers were run afresh, one paper per request, with the original Qwen4 pilot prompts. The comparison covers 28 arXiv and six biomedical papers, 11,201 sentences and 699 provisional LLM-labeled gaps. Fine-tuned ModernBERT passed 1,746 sentences including 630 reference positives. The development split was used for threshold selection and prompt exploration. These are descriptive development results.

| Method | Precision | Recall | F1 | TP | FP | FN | Input | Output | Total | Saved |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Direct | 81.60% | 78.68% | 80.12% | 550 | 124 | 149 | 629,356 | 108,498 | 737,854 | — |
| One neighbor each side | 75.70% | 77.11% | 76.40% | 539 | 173 | 160 | 240,151 | 17,027 | 257,178 | 65.1% |
| Adaptive | 70.71% | 80.83% | 75.43% | 565 | 234 | 134 | 100,364 | 27,702 | 128,066 | 82.6% |

The direct method reads all sentences. The neighbor method presents each candidate with the previous and following sentences. Adaptive starts with targets alone and adds up to three neighbors per side for 17 flagged targets, changing five decisions. Token counts cover Qwen calls only. All target IDs were resolved, including one direct repair call for one ID and four neighbor repair calls for five IDs. All repairs count toward token usage.

## What differed on the same candidates

Of the neighbor method's 173 false positives, 94 were shared and 79 were unique to this comparison with direct Qwen. Direct had 30 unique false positives, of which 17 fell outside the shortlist. On the 1,746 shortlisted sentences, direct Qwen kept 512 reference positives and 107 negatives. The neighbor method kept 539 positives and 173 negatives. This is a comparison of saved decisions on matching targets. The full-text call still saw the whole paper.

The neighbor method recovered 43 labeled gaps missed by direct Qwen. Direct recovered 54 missed by the funnel, including 38 excluded by the shortlist and 16 rejected during verification. The results cannot isolate whether differences arise from neighboring text, the distribution of candidates, their formatting or other differences in request context.

## Review of the 79 reference negatives kept only by the neighbor method relative to direct

The [review](review.csv) assigns one descriptive category per target. These judgments describe the sentence's role and do not replace the labels. Of the 79, 48 were also kept by adaptive, 18 were adjacent to a labeled gap and one was a targeted repair. They came from 23 papers.

| Primary role | Count |
|---|---:|
| Background or property of existing data or methods | 23 |
| Reported finding or comparison | 15 |
| Proposed explanation or conjecture | 15 |
| Study setup, assumption or qualification | 14 |
| Motivating question or transition | 7 |
| Forecast, application or proposed direction | 5 |

Examples use zero-based sentence IDs. In 2210.01489, sentence 30 describes unavailable graphs. Sentence 48 specifies the resulting inability to estimate core scores and both methods kept it. In 2408.08459, sentence 8 forecasts a trend, while sentence 9 identifies a concrete obstacle and both methods kept it. In 2301.03441, sentence 195 describes the weakness of a specific model on long sequences. Sentence 52 gives a similar general limitation and is labeled positive. This last disagreement warrants a label review.

Run `python scripts/bench/qwen4_dev34.py score` to validate the saved requests and score development papers only. The runner uses the existing request and parsing functions with a development-only manifest and output directory. See [plan](plan.json) for the frozen inputs and [summary](summary.json) for counts.
