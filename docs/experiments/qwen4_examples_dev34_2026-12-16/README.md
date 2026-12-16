# Stage A checks and Stage C examples on the 34 development papers

## What the text filter discarded

The original 268 limitation labels include 13 targets removed by the Stage A rules before the NLI threshold. A further 25 fell below the Stage B threshold, leaving 230 for Qwen. The 13 have the following primary triggers, counting reference matches first so that a row with multiple triggers appears only once.

| First filter match | Limitations removed |
|---|---:|
| Figure or table pattern anywhere in the row | 6 |
| More than six periods, or spaced dots | 5 |
| Fewer than six words | 2 |

Some rows contain a caption merged with prose. In 2510.05092, sentence 150, the caption pattern matches the beginning of “Table 6.1” inside a sentence reporting a failure to generalize. This is a genuine false rejection. The short group also includes generic statements introducing a limitations section.

## Replaying the saved NLI scores at the original threshold

| Hypothetical change to text filtering only | Extra after Stage A | Extra sent to Stage C | Labeled limitations | Other labeled gaps | Labeled negatives |
|---|---:|---:|---:|---:|---:|
| Ignore the decimal point in numbered figure and table references | 31 | 3 | 2 | 0 | 1 |
| Ignore decimal points between digits throughout | 99 | 16 | 5 | 0 | 11 |
| Bypass all Stage A checks | 2,022 | 77 | 11 | 10 | 56 |

The changes are alternatives. We masked decimal points only for testing the rules and retained the scores of the original text. These are counts reaching Qwen. No final Qwen gain can be inferred. The reference labels are provisional.

## Stage C design

Compare the existing clarified rubric with the same rubric plus four synthetic YES/NO pairs. Only the system message changes. Every paper has a separate request, with title and one neighbor per side. All 1,746 candidate IDs, the decoding settings and the JSON output format remain fixed for three runs per condition. The 13 filtered rows remain excluded. Compare mean micro precision, recall and F1, limitation recall and total tokens including repairs.

```text
Illustrative examples only. Do not return IDs for these examples.
YES — "Our detector achieved 94% accuracy overall but missed most faults in dim light."
NO — "Our detector achieved 94% accuracy, compared with 92% for the baseline."
NO — "We trained the model for 40 epochs using a batch size of 16."
YES — "Because memory was limited, we could evaluate only the shortest recordings."
YES — "The apparent improvement may partly reflect overlap between our training and validation sites."
NO — "The improvement may reflect faster convergence with the new optimizer."
NO — "A previous study used a single camera to record the trials."
YES — "Existing single-camera systems cannot resolve the depth of overlapping objects."
```

[Plan and hashes](plan.json) · [Experiment script](../../../scripts/bench/qwen4_examples_dev34.py)

With the benchmark data and matching Qwen4 endpoint, run `python scripts/bench/qwen4_examples_dev34.py run`. The score action verifies saved responses. The initial plan and filter replay contain no new Qwen results.
