# How to read the Eigenseed charts

The charts summarize development runs for Foundation and the released D65-W story model. All counts come from recorded runs. The files here contain aggregate measurements only. The [main README](../README.md#benchmarks) explains the formulas.

## Next-token prediction

[Development data](development.csv) · [Prediction chart](prediction.svg)

The evaluation uses 1,024 stories, a 256-token evaluation window, 831,400 UTF-8 text bytes, 204,220 lexical targets and 1,024 end markers. The model supports a longer window of 512 positions. The chart compares the same terminal bigram reference with three model checkpoints. The [historical record](../FOUNDATION.md) reports 0.437505 lexical BPB at Foundation update 16,257 and 1.275041 for the matched bigram at update 32,514.

- **Lexical BPB** excludes end markers. Lower is better. To recover it from the CSV, multiply `mean_nll` by 205,244, subtract 1,024 times `end_nll`, then divide by 831,400 and by ln(2).
- **Mean NLL** averages the negative natural log probability over all 205,244 predictions. Token perplexity is the exponential of that mean.
- **End-token loss** averages the negative log probability at the 1,024 genuine endings. Both models preferred the genuine end over the comparison position inside the story in 1,024 of 1,024 cases. The preference only measures relative scores.
- The **68.2%** reduction is relative to the bigram model. Relative to the terminal Foundation model, D65-W's BPB increased by 0.007967, about 2.0%.

## Context and termination

[Paired results](retention.svg) · [Source counts](development.csv)

Twelve scenarios each have two versions. A changed fact reverses the correct answer. The evaluator credits a pair only if the model gets both answers right. Forced choice compares supplied candidates. Greedy decoding generates answers without sampling. The fixed sample is part of the 32-suite summary.

Sampling used temperature 0.8, top-k 40, a 256-token context and a maximum of 160 generated IDs. Each scenario used 32 matched seeds. The 384 pairs are repeated measurements of 12 scenarios, so this result alone cannot establish transfer to unfamiliar problems. A two-pair difference does not establish equivalence or a reliable advantage.

Of 768 sampled D65-W replies, 649 gave the expected answer, 114 omitted it and 5 contradicted it. On a separate dimension, 574 reached the end marker and 194 reached the cap. The corresponding Foundation counts were 656 correct, 111 omitted, 1 contradictory, 328 ending markers and 440 capped replies. Reaching the marker does not establish that the problem was solved.

## Narrative quality

[Story counts](stories.csv) · [Story chart](stories.svg) · [Model card](../MODEL_CARD.md)

The chart uses the primary blinded ChatGPT ratings from the three-model development comparison, with 48 openings each for practical problems, social situations and object tracking. Different criteria can pass on the same story. The last bar counts their intersection after mechanical checks. It is not their average. The 108 natural but unresolved endings come from the recorded joint count. The model card also reports a separate two-model assessment on overlapping material.

## Learning curves

[Windowed loss](training.csv) · [Training chart](training.svg) · [Run details](../REPRODUCE.md)

Each row reports the last optimizer update in its window, the number of scored targets in that window and the target-weighted mean objective loss. Foundation windows cover 128 updates, except the final two-update window. Fine-tuning windows cover eight updates. Reconstruct a stage mean by summing each window's loss times its target count, then dividing by total targets in that stage. The CSV rounds window means to seven decimal places.

Foundation's horizontal axis is logarithmic to show early changes. The D65-W axis is linear. The vertical scales differ. Foundation used next-token prediction across the corpus, while fine-tuning used weighted ending targets and replay. Neither curve measures held-out story quality.

## Rebuild

Run `python3.12 metrics/charts.py` from the repository root. It uses only the standard library and writes the four SVGs alongside the CSVs. Both color schemes use the same data and scales.
