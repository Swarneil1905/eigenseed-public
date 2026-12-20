# Reproduction record · v0.2.0

## Story 30M

Use the [quick start](README.md#run-from-source) and the exact [model and tokenizer hashes](MODEL_CARD.md#file-identity). The public release supports independent inference, rebuilding the offline page and numerical checks. The dataset, training code, evaluation prompts and optimizer states are outside this release.

D65-W starts from the terminal Foundation parameters. Fine-tuning ran for 128 updates with a fresh AdamW optimizer. For each ending, the weighted sum of negative log likelihoods used per-ending normalization as described in the [README](README.md#how-it-works). Replay and end markers had unit weight. Total weight redistributed to resolution spans was approximately 7,181 target equivalents, or 6.61% of the total. Every update was clipped. The weighted objective cannot be compared directly to a uniform training loss.

For software checks see [the Studio build](studio/README.md) and [the native runtime](runtime/README.md). The public Python weight test compares cached inference against full computation. On the release pair the largest observed absolute logit difference was 0.00002385 across lengths 7, 127 and 512.

## Foundation pretraining · historical record

The following training and benchmark numbers describe the base model. See the [original Foundation card](FOUNDATION.md).

Native MPS, fallback off, BF16 math and FP32 masters. Seed 0. Unit norm
scales and normal matrices with standard deviation .02, reduced to .005 for
residual projections. AdamW betas .9/.95, epsilon 1e-8, matrix decay .1,
global gradient clipping 1. Warm up to .0005 over 326 updates then cosine to
.00005 at 32,514. Effective batch 16,384 scored labels in two-row microbatches.
Loss is the sum over labels divided by the actual update count of labels.

One EOT per trimmed document. PCG64(0) shuffled 1,040,429 full blocks.
Each shares only the input boundary ID with its neighbor. Score positions
512j+1 through min(512j+512,N−1). The 412-label tail went last. Final update
7,068 labels. Only the initial four-byte ID served exclusively as context.
532,700,060 unique scored positions, 530,004,566 lexical, 2,695,494 EOT,
2,157,479,459 lexical bytes. All training documents touched.

The completed run covered one logical pass. Recovery recomputed
36,683,776 labels, bringing physical exposure to 569,383,836 labels.

## Audit

Target-weighted loss was 1.35904 nats across the retained updates.
Lexical BPB is lexical NLL divided by UTF-8 byte count and ln(2).
The retained trajectory averaged 16,023 scored targets per instrumented second.
Activation traces and a continuous hardware memory trace are unavailable.

## Timings

Mac arm64 M6, CPython 3.12.16, torch 2.15.0 CPU FP32, one thread, batch one.
benchmark.py reports medians of five runs after one warm-up per length.
Fixed synthetic IDs, one prompt pass to first argmax, then 32 incremental
forward calls versus the same ID history recomputed. No file loading,
tokenization, sampling masks or terminal I/O in those timings.

| Prompt IDs | First argmax ms | Prefill IDs/s | Cached IDs/s | Recompute IDs/s |
|---:|---:|---:|---:|---:|
| 32 | 3.67 | 8,729 | 823 | 198 |
| 128 | 9.86 | 12,977 | 740 | 88 |
| 448 | 35.03 | 12,788 | 592 | 27 |

One load with validation took 83.13 ms. Process peak RSS 534,724,608 bytes.
A full 512-ID cache holds 2 × 8 × 512 × 512 × 4 bytes = 16 MiB.
Benchmark timings are machine-specific. CPU FP32 logits matched the training
project's evaluation path exactly at lengths 1, 7, 32, 127, 256, 511, 512.
Maximum incremental error 0.00002003 over lengths 7, 127 and 512, with all
greedy choices equal. No promise of device-independent sampling.
