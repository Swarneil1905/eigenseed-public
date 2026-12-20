# Rebuild Story Studio

The [Studio download](https://github.com/Swarneil1905/eigenseed-public/releases/download/v0.2.0/Eigenseed-Story-Studio-v0.2.0.zip) already contains a working page with the learned parameters embedded. Unzip and open `Story Studio.html`. The source file `index.html` is a build template.

To reproduce the page from the repository root, extract the [developer download](https://github.com/Swarneil1905/eigenseed-public/releases/download/v0.2.0/Eigenseed-D65-W-v0.2.0.zip) beside the checkout. Use Python 3.12 and a new output path.

```sh
python3.12 studio/build.py ../Eigenseed-D65-W-v0.2.0 "../Story Studio.html"
```

The builder checks the two input digests, inserts the Unicode table, styles and artwork, and encodes the original binary files as data blocks. The page checks the decoded bytes again with Web Crypto. A dedicated worker generates tokens on CPU and keeps the key/value cache in memory. A desktop browser must allow local JavaScript, Web Crypto and blob workers. If local file execution is restricted, use [the native runtime](../runtime/README.md). Keep the notices with redistributed copies.

## Check the engine

After building the native CLI as described in the main README, run the following with Node 20 or later.

```sh
node studio/test.cjs ../Eigenseed-D65-W-v0.2.0 ../eigenseed-build/eigenseed
```

This checks the random stream, tokenization, short continuations and context guard. Studio stops at the first 512-position window, accepts openings up to 1,600 UTF-16 code units and samples only complete UTF-8 suffixes. The C++ decoder can roll the context and complete a Unicode scalar over several steps. Studio uses JS arithmetic with Float32 arrays. Rounding and sampling can differ across runtimes and platforms. Studio performance has to be measured separately from native throughput.
