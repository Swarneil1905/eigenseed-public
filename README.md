<p align="center">
  <img src="assets/eigenseed-logo.png" width="335" alt="Eigenseed Independent Intelligence Research">
</p>

# Eigenseed Story 30M

**Give it the first line of a story. It writes what comes next on your computer.** Eigenseed is a 29.5 million parameter English language model trained from scratch on short stories. This experimental release includes the D65-W weights, the matching tokenizer and an offline writing app.

**[Download Story Studio · 118 MB ZIP](https://github.com/Swarneil1905/eigenseed-public/releases/download/v0.2.0/Eigenseed-Story-Studio-v0.2.0.zip)** &nbsp; · &nbsp; **[Download weights + tokenizer · 110 MB ZIP](https://github.com/Swarneil1905/eigenseed-public/releases/download/v0.2.0/Eigenseed-D65-W-v0.2.0.zip)** &nbsp; · &nbsp; [Checksums](https://github.com/Swarneil1905/eigenseed-public/releases/download/v0.2.0/SHA256SUMS.txt)

<img src="studio/hills.svg" width="100%" alt="An orange sunset over a mountain lake and a cabin among the trees">

## Write your first story

1. Download **Story Studio** above and extract the ZIP. The model is already inside.
2. Open **Story Studio.html** in a current desktop browser. Wait for **Verified locally**.
3. Click **Try a story opening** or type a few sentences. Click **Generate**. Use the dice beside **Seed** for another version.

After download, generation works offline. The page runs on your CPU, makes no network requests and needs no account, Python installation or GPU. It requires JavaScript, Web Crypto and local workers. If your browser restricts local pages, [run the native program](#run-from-source).

> **Opening**<br>
> Once upon a time, there was a little dragon who was afraid of fire.
>
> **D65-W, first paragraph**<br>
> One day, he decided to go for a walk in the forest. As he was walking, he saw a big, white smoke coming from a house. He was scared, but he wanted to see what was inside.

The dragon goes on to help a lost girl find her way home. The ending says he has overcome his fear, though he never has to face a fire. That gap is typical of what to watch for in a draft.

To try this example, use temperature **0.7**, top-p **0.9**, maximum **256** tokens and seed **4240006657**. Different engines can produce different text.

[Evaluation](#what-it-gets-right) · [Model math](#how-it-works) · [Developer quick start](#run-from-source) · [Model card](MODEL_CARD.md) · [Release notes](https://github.com/Swarneil1905/eigenseed-public/releases/tag/v0.2.0)

## What it gets right

On 144 development openings, a blinded AI grader judged **131** continuations grammatical. Only **19** resolved the problem, and **14** passed all five criteria and the mechanical checks. The model often writes a plausible ending while losing track of a person, object or goal.

| Criterion | Stories passing | Rate |
|---|---:|---:|
| Grammar | 131 / 144 | 91.0% |
| Natural ending | 127 / 144 | 88.2% |
| Relevance | 99 / 144 | 68.8% |
| Consistent characters and objects | 45 / 144 | 31.3% |
| Problem resolution | 19 / 144 | 13.2% |
| **Usable under the full rubric** | **14 / 144** | **9.7%** |

This was a reused development panel with ChatGPT grading. The model missed its 96/144 development target. Treat the outputs as **creative drafts**. They can repeat, contradict the opening or include inappropriate content. Avoid factual advice and unsupervised use by children. The [model card](MODEL_CARD.md) covers grading variability, copying checks and limitations.

## How it works

### 1. Turn text into numbers

The tokenizer starts with 256 possible bytes. It learned 7,935 ways to merge frequently adjacent pieces within text groups. One more ID marks the end of a story. That gives $256 + 7{,}935 + 1 = 8{,}192$ possible tokens. A word may take several tokens.

Each token selects a row of 512 numbers from a learned table. The decoder processes up to 512 token positions at once. The first 512 describes the size of each representation. The second describes how far back the model can look.

### 2. Read the context

Each of eight layers has eight attention heads. Think of a **query** as the information the current token seeks, a **key** as what an earlier token can match, and a **value** as the information it can contribute. One head uses 64 numbers per query, key and value.

$$
\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{64}}+M\right)V
$$

The dot products score matches. Dividing by 8 keeps scores from growing too large. The causal mask $M$ assigns zero to allowed positions and negative infinity to future ones. Softmax turns the scores into weights that sum to one. A head then takes a weighted average of values. For the word *dragon*, useful earlier details might include *little* and *afraid of fire*. Attention makes those details available, but the model may still ignore them.

Rotary position embeddings (RoPE) rotate queries and keys to encode position. Each layer also has a gated feed-forward network (SwiGLU) that transforms the information at each position. RMSNorm stabilizes the scale before each operation, and residual connections add each result back to its input.

### 3. Pick the next token

The final representation is scored against the same table used for input. A higher score, or **logit** $z_i$, makes a token more likely. For temperature $T>0$ the probabilities are

$$
P(i\mid\text{prefix})=\frac{\exp(z_i/T)}{\sum_j \exp(z_j/T)}.
$$

If the top three tokens have probabilities 0.60, 0.32 and 0.08, **top-p = 0.9** keeps the first two because together they reach 0.92. Sampling gives them chances of about 65% and 35% after renormalization. Lower temperatures favor higher scores. At zero, Studio takes the highest allowed score. The chosen token becomes part of the prefix and the process repeats.

### 4. Learn which words matter in an ending

Foundation learned to predict the next token over **532,700,060 scored positions** in [TinyStories](https://arxiv.org/abs/2305.07759). For the correct next token $y_i$, the loss is $-\log P(y_i\mid y_{<i})$. A prediction with probability 0.1 costs about 2.30 nats. At 0.8 it costs only 0.22. Training adjusts the weights to reduce that cost.

D65-W then trained for **128 updates** on 1,024 story endings with 165 whole stories mixed back in. The goal was to give more weight to the action that solves a problem. Imagine a story about a missing key. *She found the key under the mat* carries more information about the solution than *everyone was happy*.

For one ending with $n$ lexical tokens and $m$ marked action tokens, let $p=m/n$. Set $a_i=1$ for a marked token and $0$ otherwise. The weight for that token and the loss over an update with $N$ scored targets are

$$
w_i=\frac{1+a_i}{1+p},\qquad
\mathcal L=-\frac{1}{N}\sum_{i=1}^{N}w_i\log P(y_i\mid y_{<i}).
$$

**Worked example.** If 20 out of 80 tokens are marked, $p=0.25$. Each marked token gets weight $2/1.25=1.6$ and each remaining token gets $1/1.25=0.8$. The total stays $20(1.6)+60(0.8)=80$. The marked share rises from **25% to 40%**. The ending keeps its original total weight.

This normalization is separate for each ending. Replay tokens and end markers keep weight 1. Padding and prompt-only positions contribute no loss. This gives errors on the resolving action more influence on the loss. It cannot guarantee the correct character takes that action.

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
