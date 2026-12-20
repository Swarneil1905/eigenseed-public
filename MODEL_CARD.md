# Eigenseed Story 30M · D65-W

**Experimental English story completion, v0.2.0.** Start a fictional scene and sample a continuation. This is a causal decoder trained from scratch, then fine-tuned to emphasize actions in story endings. It has no chat template, instruction tuning, factual grounding or safety tuning. [Download and run it](https://github.com/Swarneil1905/eigenseed-public/blob/v0.2.0/README.md).

## What the scores measure

The table reports one continuation per opening on a reused development panel. It contains 48 practical problems, 48 social situations and 48 object-tracking scenes. The evaluator was ChatGPT, blinded to model identity, in a three-model comparison. The primary ratings determine the counts. A separate grader covered a predetermined subset of 108 of 432 responses across the three models and disagreed on usability twice. Agreement alone cannot establish correctness.

| D65-W success count | Practical | Social | Object tracking | Overall |
|---|---:|---:|---:|---:|
| Grammar | 44 | 42 | 45 | 131 |
| Relevant continuation | 28 | 39 | 32 | 99 |
| Consistent entities | 18 | 17 | 10 | 45 |
| Resolves the problem | 3 | 10 | 6 | 19 |
| Natural ending | 42 | 44 | 41 | 127 |
| Usable | 3 | 6 | 5 | **14** |
| Openings | 48 | 48 | 48 | 144 |

Usability required all five judgments and the mechanical checks. D65-W missed the development target of 96/144. Of 127 endings judged natural, 108 left the problem unresolved. A story can sound finished while the key event is missing. The comparison used an existing development panel, so it cannot estimate performance on unseen tasks without bias. Studio's interactive settings can also produce different outputs.

In an earlier two-model assessment on the same panel, D65-W scored 17/144 usable and 24/144 resolved. Its uniform-loss comparator resolved 13/144. The paired resolution difference was 17 gains and 6 losses (exact two-sided McNemar p = 0.0347). The net gain of 11 fell below the prespecified minimum of 18. These are separate assessments of overlapping material. Differences in grading context and interpretation can matter, and the results should not be pooled.

## Risks and appropriate use

- For creative drafts and research. Review outputs before sharing. Avoid factual advice, consequential decisions and unsupervised use by children.
- The model can produce inappropriate content, change who owns an object or give several characters the same role. It can repeat or stop abruptly.
- One of 144 generations reached its cap. No severe repetition was flagged in that sample. A limited contiguous word screen recorded a longest match of 20 words and no match of 50 or more. Shorter matches, memorization, paraphrases and leakage outside that screen remain possible. No comprehensive safety or copyright clearance is implied.
- The evaluation used automated judgments. No independent human validation or sealed test is claimed. The experimental release does not confer benchmark qualification.

## Training and provenance

The 29,499,904-parameter Foundation model learned from 2,695,494 English stories selected from **TinyStories V2 GPT-4 train**. The source is synthetic. Publisher validation was reserved. Foundation started from random weights and processed 532,700,060 scored positions in one logical pass. The byte BPE vocabulary was fitted on a training-only prefix of 21,090 stories (16,777,105 UTF-8 bytes). It includes 256 initial bytes, 7,935 learned merges and the end marker at ID 8191.

D65-W used 128 AdamW updates from Foundation on 1,024 scene endings plus 165 replay stories. An AI annotator identified resolution spans in 983 endings. The remaining 41 kept uniform loss. The 108,618 scored targets comprise 80,473 lexical ending tokens, 1,024 ending markers and 27,121 replay targets. Of the lexical tokens, 9,802 were marked. The method conserves each ending's lexical loss weight. Annotation error, common verbs and position effects can influence what the model learns.

The public package supports inference and numerical checks. The training pipeline, story corpus, evaluation texts and private run states are excluded. See the [architecture and math](https://github.com/Swarneil1905/eigenseed-public/blob/v0.2.0/README.md#how-it-works) and [training record](https://github.com/Swarneil1905/eigenseed-public/blob/v0.2.0/REPRODUCE.md).

## File identity

| File | Bytes | SHA-256 |
|---|---:|---|
| `model.safetensors` | 118,004,200 | `b9017019917b60ab7d1e2c3040a640929759f52b865553aad9dea34e0ee93e09` |
| `bpe.json` | 83,993 | `f90cae1053074e6e9cbffff4a289191c4f6e1dfe73518cc8afd13cd3d275c4a2` |

Use the two files together. Studio embeds the same pair losslessly. The [MIT License](LICENSE) applies to the publisher's rights in both files. See [attribution and third-party notices](NOTICES.md).
