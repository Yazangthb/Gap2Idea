# Qwen 4 on the ten-paper development pilot

We replayed the [previous pilot](../adaptive_context_flag_gpu0_development_2026-11-27/RESULTS.md) and scored the matching ten [single-paper full-text calls](../complete_split_batch_comparison_2026-11-26/RESULTS.md). The ten arXiv papers contain 3,837 sentences and 285 LLM-labeled gaps. Fine-tuned ModernBERT passed 682 targets. Paper ten uses two candidate groups, so each funnel has 11 initial requests versus 10 for full text. Recall includes gaps dropped before Qwen. The previously studied development sample supports exploratory comparisons only.

| Model and input | Precision | Recall | F1 | Input tokens | Output tokens |
|---|---:|---:|---:|---:|---:|
| Qwen3.8 27B FP8 full papers | 80.65% | 78.95% | 79.79% | 196,413 | 48,036 |
| Qwen3.8 targets only | 81.08% | 73.68% | 77.21% | 32,527 | 9,728 |
| Qwen3.8 one neighbor each side | 83.09% | 79.30% | 81.15% | 90,452 | 9,614 |
| Qwen3.8 targets first, request context | 77.93% | 81.75% | 79.79% | 33,462 | 15,128 |
| Qwen3.8 neighbors first, request context | 81.56% | 80.70% | 81.13% | 95,590 | 15,646 |
| Qwen4 35B-A3B FP8 full papers | 82.98% | 82.11% | 82.54% | 196,528 | 37,320 |
| Qwen4 targets only | 74.36% | 81.40% | 77.72% | 32,648 | 6,650 |
| Qwen4 one neighbor each side | 76.87% | 82.81% | 79.73% | 91,737 | 6,660 |
| Qwen4 targets first, request context | 77.05% | 82.46% | 79.66% | 39,515 | 10,875 |
| Qwen4 neighbors first, request context | 73.82% | 82.11% | 77.74% | 93,106 | 10,801 |

Qwen4 with targets first requested context for 11 sentences in six calls. Adding up to three neighbors per side changed three verdicts, all toward the reference. Starting with neighbors led to five requests for more context in two calls and zero changed decisions. Qwen3.8 flagged zero targets in either layout. Flagging changes the first prompt and output schema, so comparing against one pass mixes prompt effects with follow-up effects.

The Qwen4 targets-first adaptive run used 50,390 total Qwen tokens, 78.5% fewer than full text. It returned one more reference positive and 22 more false positives. Its F1 was 2.88 points lower. Token counts exclude preprocessing and NLI. Model sizes, runtimes and tokenizers differ across generations.

All Qwen4 initial and follow-up targets received one final decision. Two single-pass neighbor requests omitted three IDs in total, recovered in two targeted calls with immediate neighbors. Their batch context changed. All retries count toward usage. Full-text responses needed no repairs. All calls reported zero reasoning tokens. We reused the saved Qwen3.8 responses, including their documented recovery calls.

Run `python scripts/bench/qwen4_dev.py summary` from the repository root to verify the summary with the original benchmark data. The runner uses `QWEN_BASE_URL` and `QWEN_API_KEY` for inference. Its run command reuses saved calls. The frozen plan records the model revision and serving configuration.
