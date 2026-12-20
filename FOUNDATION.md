# Eigenseed Foundation 30M v0.1.0 Research Preview

**Source-only research preview.** The model missed its development target.
A causal language model for English short-story research. Base pretraining
only. No chat alignment, instruction tuning, distillation or safety tuning.
It can lose track of characters, invent contradictions, repeat text or produce
inappropriate content. Do not use for decisions about people, facts, safety,
or interactive products for children.

## Evidence

One fixed sample per opening under a 768-visible-byte cap, temperature 0.8,
top-p 0.9 and seeds 43001–43012. The joint development packet was blinded
and AI-judged by ChatGPT. The evaluator had seen the 36 comparator responses
in an earlier assessment. There was no human validation or sealed test.
All five criteria and mechanical acceptance were required.

| Model | Grammar | Resolution | Entities | Relevant | Natural end | Usable /12 |
|---|---:|---:|---:|---:|---:|---:|
| Foundation 30M | 12 | 5 | 4 | 10 | 9 | 4 |

The model missed the target of 8/12. Actions and dialogue each scored 2/4.
Objects scored 0/4. Three samples reached the byte cap. One response
repeated a sentence below the exclusion threshold. No severe loops or
mechanical exclusions occurred. This small panel cannot establish general
performance.

| Open development measure | Update 16,257 | Update 32,514 |
|---|---:|---:|
| Lexical bits per byte, lower is better | 0.437505 | 0.397047 |
| Matched bigram BPB | 1.288417 | 1.275041 |
| Forced paired reversals | 12/12 | 12/12 |
| Free paired reversals, greedy | 7/12 | 10/12 |
| Free paired reversals, sampled | 6/12 | 10/12 |
| End token with final punctuation | 8/12 | 9/12 |

Language prediction and free grounding improved over the second half.
Both counterfactual variants must be right. These probes do not measure full
story coherence. Lexical BPB used 1,024 stories, 831,400 bytes and a 256-ID
evaluation window. Terminal EOT NLL was 0.33929 nats. A limited comparison with consumed training text found no exact
50-word match. Memorization and other safety risks remain.

## Model and data

A fresh seed-zero decoder. Tied input/output table 4,194,304 parameters,
eight attention blocks totaling 8,388,608 projection weights, SwiGLU projections
16,908,288 and 8,704 RMS scales. Total 29,499,904. Width 512, eight full heads,
head width 64, FFN width 1,376, pre-RMSNorm epsilon 1e-5, split-half RoPE
base 10,000, context 512. No biases, dropout or QK normalization.

The synthetic lineage uses Ronen Eldan and Yuanzhi Li's
[TinyStories V2 GPT-4 train](https://huggingface.co/datasets/roneneldan/TinyStories/blob/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/README.md)
under [CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/).
See the [TinyStories paper](https://arxiv.org/abs/2305.07759).
Screening, deduplication and development separation retained 2,695,494
training stories. Publisher validation was reserved. The Unicode-aware byte
BPE used a train-only prefix of 21,090 stories and 16,777,105 UTF-8 bytes.
It has 256 raw bytes, 7,935 learned merges and EOT 8191. No normalization.
No pretrained weights or imported merge table. No claim of human-only data.

See [the reproduction record](REPRODUCE.md) for training exposure, CPU tests
and limitations. The v0.1.0 release contains no model parameters or learned merges.
