# Foundation runtime v1 · CPU FP32

Use CPython 3.12, torch 2.15.0 and safetensors 0.8.0. In this directory run
**python fixtures.py synthetic** (new destination) then **python test_reference.py**.
Committed expected.json freezes the synthetic logits. Compare numerically.
The generator writes test weights, seven invented merges, split and ID cases,
eight greedy decisions or earlier EOT, and inclusive decimal Unicode category ranges.
Synthetic repetitions are intentional. Never embed real assets in a test.

## Wire contract

One model.safetensors. Standard little-endian u64 JSON byte length <=65536,
padded UTF-8 object, then contiguous little-endian F32 data. Metadata strings
format=pt and eigenseed=eigenseed-f32-v1. Order independent. Offsets are
half-open relative to payload. Require unique names and keys, correct type and
shape, checked lengths and products, full coverage without overlaps or holes,
finite weights and exact EOF. Reject malformed UTF-8, oversized inputs,
unknown versions, out-of-range IDs and invalid caches. Check trusted manifest
digests before use. No pickle. Fixture shape requires explicit test mode.

Tuple (V,D,L,H,F,C) is (8192,512,8,8,1376,512) or test (264,16,2,2,32,32).
Contiguous rows [output,input], no biases. Exactly 6L+2 keys, production
117999616 payload bytes. Synthetic values use sorted ASCII key index j,
flat index i, both from zero. Compute ((13i²+(17+j)i+31j) mod 257 −128)/1024
and add one for RMS scales. Use int64.

* token.weight [V,D] is both lookup and final projection. final.weight [D].
* blocks.i. for decimal i in [0,L) prefixes pre.weight [D], qkv.weight
  [3D,D], out.weight [D,D], mid.weight [D], gateup.weight [2F,D], down.weight [D,F].

RMS(x,w) = x w / sqrt(mean(x²)+1e-5) elementwise over width. For each block
project RMS(x,pre) into contiguous Q then K then V, heads consecutive within
each, h=D/H. For Q,K only, rotate (a,b)=(j,j+h/2) by p·10000^(-2j/h)
radians at zero-based position p. Output (a cos−b sin,b cos+a sin).
No QK norm. Per head causal stable softmax(QKᵀ/√h)V includes current token.
Concatenate heads, y=x+out(attention). Split gateup(RMS(y,mid)) into gate
then up. Return y+down(SiLU(gate)·up). Logits RMS(x,final) times token.weightᵀ.
Cache rotated K and plain V [batch,H,time,h] per layer. Offset queries by
previous length, mask future columns even on multi-token append. At overflow
recompute last C IDs from position zero. Never rotate cached keys twice.

## Tokenization and generation

bpe.json <=1 MB contains format eigenseed-bpe-v1, eot=V−1 and ordered
pairs of two integers. Bytes 0..255. Each distinct pair references earlier
pieces only, maps to 256+index and concatenates to <=256 bytes. No normalization
or special-string parsing. Validate Unicode scalars. Use unicode.txt from
CPython Unicode 15.0.0, 0 Python isspace, 1 L/M, 2 N, 3 other. At cursor
include one literal space if immediately before nonspace, then consume a maximal
run of one class. Otherwise consume maximal current run including whitespace.
Within each run's UTF-8 bytes repeatedly choose lowest rank present and replace
all nonoverlapping instances left to right. No cross-run merges.

Prefix one EOT. Raw mode predicts from all IDs. Default continue and explicit
partial roll back one last lexical piece if present. First prediction must
start with its bytes. Emit only the excess. Preserve prompt bytes exactly.
Follow foundation.py _intent, _SEPARATORS and _allowed verbatim. After a
complete word (LMN or underscore final scalar) require a separator, after
punctuation require whitespace or closing delimiter. Empty or trailing space
is free. Partial requires a word fragment and a word scalar next. Keep intent
until a whole scalar appears. Validate incomplete UTF-8 prefixes against
remaining decisions. EOT is allowed whenever no rollback bytes or partial
scalar are pending. Stop on EOT without emitting it. Cap counts decisions
including replacement. No penalties. Raw byte display can use U+FFFD.

Greedy picks first maximum. Otherwise stable descending FP64 temperature
softmax, retain shortest prefix reaching top-p and sample proportional to
retained mass with one uniform draw per decision. Record RNG and seed.
PyTorch CPU double uniforms may differ from C++ engines. Compare with shared
uniforms for sampler tests. No cross-engine seed equivalence assumption.

Require exact IDs, bytes, greedy choices and termination. For each finite
logit require absolute error <= 1e-5 + 1e-5·abs(reference) on fixtures,
2e-4 + 2e-5·abs(reference) on production, prefill and incremental. Report
max errors and top-two margins on mismatch, including ties. Test invalid
files, tokenizer, overflow, cached and full. Windows synthetic checks
and Mac production checks are separate gates.
