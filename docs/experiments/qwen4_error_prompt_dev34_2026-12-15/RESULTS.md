# Qwen4 verification prompts on the Gap2Idea development split

Clarifying the rules improved mean recall and F1 slightly, but the average false-positive count stayed flat. The stricter clause prompt recovered fewer true positives in every class. Neither version establishes a precision gain without a recall cost. The production prompt remains unchanged.

## Results

| Method | Precision | Recall | F1 | TP | FP | Input tokens | Output tokens | Total tokens | Saved vs direct |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Direct full paper (earlier single run) | 81.60% | 78.68% | 80.12% | 550.0 | 124.0 | 629,356 | 108,498 | 737,854 | 0.0% |
| Original | 77.72% | 77.11% | 77.41% | 539.0 | 154.7 | 241,280 | 18,630 | 259,910 | 64.8% |
| Clarified boundaries | 77.92% | 78.06% | 77.99% | 545.7 | 154.7 | 247,069 | 17,071 | 264,140 | 64.2% |
| Clause evidence | 82.55% | 64.09% | 72.12% | 448.0 | 95.0 | 243,328 | 28,455 | 271,783 | 63.2% |

The three funnel rows average three new runs each on all 34 development papers. The [direct reference](../qwen4_dev34_2026-12-15/RESULTS.md) reuses the earlier single full-paper run. We computed micro scores per run over 11,201 sentences and 699 provisional LLM-labeled positives, including the 69 positives outside the fixed 1,746-sentence fine-tuned ModernBERT shortlist. Token counts include input and output for every recorded Qwen call, including repairs. They exclude NLI and preprocessing. Means are rounded separately.

## Motivation and prompts

The [earlier manual review](../qwen4_dev34_2026-12-15/review.csv) covers 79 reference negatives kept with neighbors and rejected by direct Qwen. Frequent roles included background, comparisons, conjectures and study setup. Reviewing the [previous title control](../qwen4_group_headings_dev34_2026-12-15/RESULTS.md) also revealed 79 shortlisted reference positives rejected in at least two of three passes. Those were 44 limitations, 24 open gaps and 11 future directions. These two groups are distinct. Some apparent errors are plausible alternative readings of the provisional labels.

- **Original** uses the existing rubric with paper title, previous and next sentences.
- **Clarified boundaries** adds distinctions between setup and restrictions, findings and caveats, practical problems and missing capabilities, and forecasts and research proposals.
- **Clause evidence** rewrites the rubric around the clause in the target that supports a positive decision. The model returns only the original JSON verdicts.

The [exact prompts](PROMPTS.md) preserve the response instructions. We checked that replacing the revised system text with the original reproduced each original request hash. There were no section headings or abstract added. Each request contained one paper. Each target retained one neighbor per side clipped to 800 characters.

## Recall by reference label

| Label | Total | Shortlisted | Direct | Original | Clarified | Evidence |
|---|---:|---:|---:|---:|---:|---:|
| Research gap | 309 | 285 | 90.61% | 84.79% | 84.03% | 68.18% |
| Limitation | 268 | 230 | 64.93% | 66.04% | 68.03% | 55.22% |
| Future work | 122 | 115 | 78.69% | 81.97% | 84.97% | 73.22% |

These are binary keep rates over all positives of each type. The verifier does not predict the type.

## Previously reviewed false positives still accepted

| Role in earlier review | Reviewed | Original | Clarified | Evidence |
|---|---:|---:|---:|---:|
| Background or property of existing data or methods | 23 | 16.0 | 5.7 | 5.3 |
| Forecast, application or proposed direction | 5 | 2.7 | 2.7 | 1.7 |
| Motivating question or transition | 7 | 5.0 | 5.0 | 3.0 |
| Proposed explanation or conjecture | 15 | 11.3 | 10.0 | 5.0 |
| Reported finding or comparison | 15 | 7.0 | 6.7 | 1.0 |
| Study setup, assumption or qualification | 14 | 7.0 | 6.7 | 4.3 |
| Total | 79 | 49.0 | 36.7 | 20.3 |

Counts are mean accepted sentences from the same 79 reviewed negatives. This targeted subset informed the prompts and does not represent every false positive. Full-set metrics also count new mistakes.

## Changes relative to the fresh original control

| Variant | Precision | Recall | F1 | FP removed | FP added | TP lost | TP added |
|---|---:|---:|---:|---:|---:|---:|---:|
| Clarified boundaries | +0.21 [-3.45, +3.79] | +0.95 [-1.14, +3.33] | +0.58 [-0.98, +2.12] | 43.3 | 43.3 | 17.0 | 23.7 |
| Clause evidence | +4.83 [-0.56, +11.04] | -13.02 [-19.24, -7.23] | -5.28 [-9.34, -1.75] | 88.7 | 29.0 | 109.3 | 18.3 |

Differences use unrounded scores in percentage points with paired 95% percentile intervals. Each of 2,000 bootstrap draws resampled the 34 papers with replacement using the same sample across methods and runs, recomputed micro scores and averaged the three differences. Intervals describe sampled papers conditional on the runs. They exclude selection and future decoding uncertainty. Counts are means across matched runs.

## Run checks

| Variant | Run | Precision | Recall | F1 | TP | FP | Repair calls | Ignored extra entries | Total tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 1 | 76.56% | 77.11% | 76.84% | 539 | 165 | 4 | 0 | 258,323 |
| Original | 2 | 79.00% | 76.97% | 77.97% | 538 | 143 | 4 | 248 | 260,762 |
| Original | 3 | 77.59% | 77.25% | 77.42% | 540 | 156 | 4 | 248 | 260,645 |
| Clarified boundaries | 1 | 78.38% | 78.83% | 78.60% | 551 | 152 | 2 | 0 | 264,090 |
| Clarified boundaries | 2 | 76.76% | 77.97% | 77.36% | 545 | 165 | 2 | 0 | 264,100 |
| Clarified boundaries | 3 | 78.63% | 77.40% | 78.01% | 541 | 147 | 2 | 0 | 264,231 |
| Clause evidence | 1 | 84.09% | 63.52% | 72.37% | 444 | 84 | 10 | 1191 | 271,484 |
| Clause evidence | 2 | 81.11% | 66.95% | 73.35% | 468 | 109 | 9 | 1191 | 271,337 |
| Clause evidence | 3 | 82.44% | 61.80% | 70.65% | 432 | 92 | 13 | 1191 | 272,528 |

We used Qwen4-35B-A3B-FP8 on a single H100, thinking off, temperature and seed zero, ten concurrent client workers and rotated launch order. Only unique requested IDs count. Repeated or missing IDs trigger targeted repairs. All requested decisions were resolved. After run one, we added an [ID recovery step](../../../scripts/bench/qwen4_error_prompt_resume.py) for any target still missing after both normal repairs. This was needed for sentence 2 of 2201.02967 in each evidence pass. We appended the requested ID explicitly, preserved every attempt and counted the tokens. A connection error in run three left two records missing, so we resumed from cache. The server logged 356 successful requests, matching the recorded calls.

In a secondary check excluding the seven papers with any extra ID in any run or method, mean precision and recall on the other 27 were 78.85% and 76.76% for original, 78.57% and 78.26% for clarified, and 82.82% and 66.27% for evidence. The main table includes all papers.

The [plan](plan.json) fixes the prompts, model and request hashes. The [metrics](metrics.csv) and [summary](summary.json) include per-run values. To validate the cached calls with benchmark inputs available, run `python scripts/bench/qwen4_error_prompt_score.py` from the repository root. The [runner](../../../scripts/bench/qwen4_error_prompt_dev34.py) reuses existing response files. These are exploratory development comparisons. We did not tune or evaluate on test papers.
