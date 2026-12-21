<p align="center">
  <img src="assets/eigenseed-logo.png" width="335" alt="Eigenseed Independent Intelligence Research">
</p>

# Eigenseed Story 30M

**[Try Story Studio in your browser](https://swarneil1905.github.io/eigenseed-public/)** &nbsp; · &nbsp; [Open on Hugging Face Spaces](https://huggingface.co/spaces/Swarneil19/Eigenseed-Story-Studio) &nbsp; · &nbsp; [Watch the 22-second demo](https://swarneil1905.github.io/eigenseed-public/story-demo.mp4)

**Write the first line of a story. Eigenseed continues it on your CPU.** You don’t need a GPU, a Python installation or an account.

Eigenseed Story 30M is an experimental English language model with **29.5 million parameters**, trained from scratch on [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories). You can [explore the math](#how-it-works), [compare the Python and C++ implementations](#run-from-source) or [inspect the weights on Hugging Face](https://huggingface.co/Swarneil19/Eigenseed-Story-30M).

**[Download Story Studio · 118 MB ZIP](https://github.com/Swarneil1905/eigenseed-public/releases/download/v0.2.0/Eigenseed-Story-Studio-v0.2.0.zip)** &nbsp; · &nbsp; **[Download weights + tokenizer · 110 MB ZIP](https://github.com/Swarneil1905/eigenseed-public/releases/download/v0.2.0/Eigenseed-D65-W-v0.2.0.zip)** &nbsp; · &nbsp; [Checksums](https://github.com/Swarneil1905/eigenseed-public/releases/download/v0.2.0/SHA256SUMS.txt)

[Benchmarks](#benchmarks) · [Training curves](#training-curves) · [Model card](MODEL_CARD.md) · [Release notes](https://github.com/Swarneil1905/eigenseed-public/releases/tag/v0.2.0)

<img src="studio/hills.svg" width="100%" alt="An orange sunset over a mountain lake and a cabin among the trees">

## Write your first story

1. Open [Story Studio](https://swarneil1905.github.io/eigenseed-public/) and type a few sentences or click **Try a story opening**.
2. Click **Generate**. The first run downloads and verifies about 118 MB of model files from Hugging Face. Your browser may cache them for your next visit.
3. Read the continuation, then click the dice beside **Seed** and generate another version.

Your opening and the generated text stay in your browser. The [demo video](https://swarneil1905.github.io/eigenseed-public/story-demo.mp4) replays the first paragraph of a local run, slowed for reading.

**For fully offline use**, extract the Story Studio ZIP and open **Story Studio.html** in a desktop browser. The ZIP includes the model. This version makes no network requests. Both versions need JavaScript, Web Crypto and local workers. If your browser restricts local pages, [run the native program](#run-from-source).

### Try a small experiment

> **Opening**<br>
> Once upon a time, there was a little dragon who was afraid of fire.
>
> **First paragraph from the released model (D65-W)**<br>
> One day, he decided to go for a walk in the forest. As he was walking, he saw a big, white smoke coming from a house. He was scared, but he wanted to see what was inside.

The dragon goes on to help a lost girl find her way home. The ending says he has overcome his fear, though he never has to face a fire.

To try this example, use temperature **0.7**, top-p **0.9**, maximum **256** tokens and seed **4240006657**. Different engines can produce different text.

Now change *afraid of fire* to *afraid of water* and keep the settings fixed. What does the dragon do differently? Does that explain how he overcomes his fear? This is why we [score natural endings and problem resolution separately](#what-it-gets-right).

## Benchmarks

### Prediction quality

**D65-W used 0.405014 bits per byte** on 1,024 development stories. That is 68.2% lower than a bigram baseline that uses only the previous token. Foundation, the base model before story fine-tuning, scored slightly better at 0.397047.

![Lexical BPB fell from 0.437505 halfway through Foundation to 0.397047 at completion, then rose to 0.405014 for D65-W. The bigram baseline scored 1.275041. D65-W token loss was 1.1385 nats, perplexity 3.1221 and end-token loss 0.2617 nats.](metrics/prediction.svg)

**Bits per byte (BPB)** measures how much information the model needs, on average, to predict one byte of the original text. A lower score means the model assigned higher probabilities to the text it actually saw. We sum the prediction loss in bits for text tokens and divide by the number of UTF-8 bytes. We score the end markers separately.

[How to calculate BPB and perplexity](#5-measure-prediction-quality)

### Context and stopping behavior

We changed one fact in each of 12 paired prompts. Both versions had to be correct for a pair to pass. **Forced choice** scores supplied answers. **Greedy generation** picks the most likely token at each step. The sampled test repeats the 12 pairs with 32 sets of random seeds.

![Foundation and D65-W both passed 12 of 12 forced choices and 10 of 12 greedy pairs. Fixed sampling yielded 10 and 8. Across 384 pairs they passed 281 and 279. They reached the end token in 328 and 574 of 768 replies respectively.](metrics/retention.svg)

D65-W reached its end token before the cap in **74.7%** of sampled replies, up from **42.7%** for Foundation. Contextual accuracy stayed close on this small set of prompts. The 384 pairs reuse the same 12 situations. Ending sooner says little about whether a story makes sense.

### What it gets right

A blinded ChatGPT grader read one D65-W continuation for each of 144 development openings. **127 endings sounded natural, yet 108 of those left the original problem unresolved.**

![Of 144 D65-W stories, 131 passed grammar, 127 had a natural ending, 99 stayed relevant, 45 tracked characters and objects consistently, 19 solved the problem and 14 passed the complete rubric.](metrics/stories.svg)

The full rubric requires all five judgments plus mechanical checks. D65-W passed **14/144** against a target of 96/144 on this reused panel. Treat the outputs as creative drafts. They can repeat, contradict the opening or include inappropriate content. Avoid factual advice and unsupervised use by children. See the [model card](MODEL_CARD.md) for grading variability and copying checks.

### Training curves

Foundation trained from scratch for **32,514 updates**. Story fine-tuning then ran for **128 updates**. The left panel shows ordinary next-token loss. The right panel gives extra weight to actions that solve a problem. The two averages measure different objectives, so compare the points within each chart.

![Foundation averaged 1.3590 nats per target over 532,700,060 targets. D65-W averaged 0.9335 weighted nats over 108,618 fine-tuning targets. The two curves use different axes and loss functions.](metrics/training.svg)

[Chart data and methods](metrics/README.md) · [Training record](REPRODUCE.md) · [Foundation results](FOUNDATION.md)

## How it works

### 1. Turn text into numbers

The tokenizer starts with 256 possible bytes. It learned 7,935 ways to merge frequently adjacent pieces within text groups. One more ID marks the end of a story. That gives $256 + 7{,}935 + 1 = 8{,}192$ possible tokens. A word may take several tokens.

Each token selects a row of 512 numbers from a learned table. The decoder processes up to 512 token positions at once. The first 512 describes the size of each representation. The second describes how far back the model can look.

### 2. Read the context

Each of eight layers has eight attention heads. Think of a **query** as the information the current token seeks, a **key** as what an earlier token can match, and a **value** as the information it can contribute. One head uses 64 numbers per query, key and value.

```math
\mathrm{Attention}(Q,K,V) = \mathrm{softmax}\left(\frac{QK^{\top}}{\sqrt{64}} + M\right)V
```

The dot products score matches. Dividing by 8 keeps scores from growing too large. The causal mask $M$ assigns zero to allowed positions and negative infinity to future ones. Softmax turns the scores into weights that sum to one. A head then takes a weighted average of values. For the word *dragon*, useful earlier details might include *little* and *afraid of fire*. Attention makes those details available, but the model may still ignore them.

Rotary position embeddings (RoPE) rotate queries and keys to encode position. Each layer also has a gated feed-forward network (SwiGLU) that transforms the information at each position. RMSNorm stabilizes the scale before each operation, and residual connections add each result back to its input.

### 3. Pick the next token

The final representation is scored against the same table used for input. A higher score, or **logit** $z_i$, makes a token more likely. At a positive temperature $T$, the probability of token $i$ among the allowed tokens is

```math
P(i \mid \mathrm{prefix}) = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}
```

If the top three tokens have probabilities 0.60, 0.32 and 0.08, **top-p = 0.9** keeps the first two because together they reach 0.92. Sampling gives them chances of about 65% and 35% after renormalization. Lower temperatures favor higher scores. At zero, Studio takes the highest allowed score. The chosen token becomes part of the prefix and the process repeats.

### 4. Learn which words matter in an ending

Foundation learned to predict the next token over **532,700,060 scored positions** in [TinyStories](https://arxiv.org/abs/2305.07759). If the model gives the correct next token probability $q_i$, its loss is $-\ln(q_i)$. A prediction with probability 0.1 costs about 2.30 nats. At 0.8 it costs only 0.22. Training adjusts the weights to reduce that cost.

D65-W then trained for **128 updates** on 1,024 story endings with 165 whole stories mixed back in. The goal was to give more weight to the action that solves a problem. Imagine a story about a missing key. *She found the key under the mat* carries more information about the solution than *everyone was happy*.

Suppose an ending has $n$ text tokens, including $m$ marked action tokens. The fraction marked is $p = m/n$. For each token, set $a_i$ to 1 if marked and 0 otherwise. Its training weight is

```math
w_i = \frac{1 + a_i}{1 + p}
```

For an update with $N$ scored targets, multiply the loss on each target by its weight, sum the results and divide by $N$.

```math
\mathcal{L} = -\frac{1}{N}\sum_{i=1}^{N} w_i \ln(q_i)
```

**Worked example.** If 20 out of 80 tokens are marked, $p=0.25$. Each marked token gets weight $2/1.25=1.6$ and each remaining token gets $1/1.25=0.8$. The total stays $20(1.6)+60(0.8)=80$. The marked share rises from **25% to 40%**. The ending keeps its original total weight.

This normalization is separate for each ending. Replay tokens and end markers keep weight 1. Padding and prompt-only positions contribute no loss. This gives errors on the resolving action more influence on the loss. It cannot guarantee the correct character takes that action.

### 5. Measure prediction quality

Let $q_i$ be the probability the model assigned to the correct token given its preceding context. The set $S$ contains the text token positions and $B$ is the number of bytes in the text.

```math
\mathrm{BPB} = -\frac{1}{B}\sum_{i \in S}\log_2(q_i)
```

Here $B = 831400$ and there were 204,220 text targets. For token loss and perplexity we include 1,024 end markers as well. That gives $N = 205244$ predictions. Mean negative log likelihood (NLL) uses natural logarithms, so its unit is the **nat**.

```math
\mathrm{NLL} = -\frac{1}{N}\sum_{i=1}^{N}\ln(q_i)
```

```math
\mathrm{Perplexity} = \exp(\mathrm{NLL})
```

For D65-W, exponentiating the mean loss of 1.1385 nats gives about **3.12**. This is the effective number of equally likely choices per prediction. It depends on the tokenizer. Compare perplexities only when the tokenization and evaluation setup match.

### Where the 29,499,904 parameters come from

| Component | Calculation | Parameters |
|---|---:|---:|
| Shared input and output table | 8,192 × 512 | 4,194,304 |
| Query, key, value and output projections | 8 × 4 × 512 × 512 | 8,388,608 |
| Gate, up and down projections | 8 × 3 × 512 × 1,376 | 16,908,288 |
| Two normalization scales per layer and one final scale | 17 × 512 | 8,704 |
| **Total** | | **29,499,904** |

Each parameter occupies four bytes in the FP32 release. The tensor values occupy 117,999,616 bytes, about 112.5 MiB. Safetensors adds a small header. The tokenizer is a separate file.

## Run from source

The [developer ZIP](https://github.com/Swarneil1905/eigenseed-public/releases/download/v0.2.0/Eigenseed-D65-W-v0.2.0.zip) contains `model.safetensors` and `bpe.json` in the same folder. GitHub's automatic source archives contain code only. Keep the two learned files together and use the included runtime for this architecture.

From a fresh directory on macOS or Linux, run the following to get the tagged source and verify the developer archive.

```sh
git clone --depth 1 --branch v0.2.0 https://github.com/Swarneil1905/eigenseed-public.git
base=https://github.com/Swarneil1905/eigenseed-public/releases/download/v0.2.0
curl -fLO "$base/Eigenseed-D65-W-v0.2.0.zip"
curl -fLO "$base/SHA256SUMS.txt"
grep '  Eigenseed-D65-W-v0.2.0.zip$' SHA256SUMS.txt | shasum -a 256 -c - &&
  unzip -q Eigenseed-D65-W-v0.2.0.zip
cd eigenseed-public
MODEL="../Eigenseed-D65-W-v0.2.0"
```

Continue only after the checksum shows **OK**. On Linux, `sha256sum -c -` also works in place of `shasum -a 256 -c -`. For Windows see the [native build guide](runtime/README.md#windows-x64). Individual file hashes appear in the [model card](MODEL_CARD.md#file-identity).

### C++17

Use CMake 3.20 or newer and a C++17 compiler. The program reads the opening from standard input and writes just the continuation.

```sh
cmake -S runtime -B ../eigenseed-build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build ../eigenseed-build --parallel 3
ctest --test-dir ../eigenseed-build --output-on-failure
printf %s 'A snail found a boot.' | ../eigenseed-build/eigenseed \
  --model "$MODEL" --temperature 0.7 --top-p 0.9 --seed 17 --cap 128
```

### Python

Use CPython 3.12 and [uv](https://docs.astral.sh/uv/). The Python reference prints the opening and continuation. It also supports partial-word completion with `--mode partial`.

```sh
uv venv --python 3.12 ../eigenseed-env
PY="$(cd .. && pwd)/eigenseed-env/bin/python"
uv pip install --python "$PY" -r requirements.txt
"$PY" -B generate.py "$MODEL" "A snail found a boot." --temperature 0.7 --top-p 0.9 --seed 17 --cap 128
"$PY" -B test_weights.py "$MODEL"
```

[Rebuild Story Studio](studio/README.md) · [Wire format and decoder](INTERFACE.md) · [Training record](REPRODUCE.md) · [Foundation baseline](FOUNDATION.md) · [macOS environment](requirements-mac.lock)

## License and attribution

Swarneil Pradhan releases the project code and the rights he controls in the D65-W weights and fitted tokenizer under the [MIT License](LICENSE). The model learned from Ronen Eldan and Yuanzhi Li's [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories). The dataset retains its own terms and is excluded from the downloads. See [notices](NOTICES.md), [citation](CITATION.cff) and [changelog](CHANGELOG.md).
