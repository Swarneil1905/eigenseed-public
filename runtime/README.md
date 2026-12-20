# Foundation v1 native runtime

One sequence at a time, C++17, little-endian IEEE FP32. The executable
accepts a directory containing matching model.safetensors and bpe.json.
Both assets are in the [model ZIP](https://github.com/Swarneil1905/eigenseed-public/releases/download/v0.2.0/Eigenseed-D65-W-v0.2.0.zip), separate from this
source package. CMake 3.20+ and a C++17 toolchain are sufficient to build.
No inference-time Python or network dependency.

## macOS arm64

From the source root, keep generated files outside the snapshot.

    BUILD="$PWD/../native-build"
    cmake -S runtime -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
    cmake --build "$BUILD" --parallel 3
    ctest --test-dir "$BUILD" --output-on-failure
    "$BUILD/eigenseed" --help

For a verified local model path set MODEL to the absolute folder path.
The following example appends to a complete word.

    printf %s 'A tiny crab found a shell' | "$BUILD/eigenseed" --model "$MODEL" --cap 64
    printf %s 'The sky turned bri' | "$BUILD/eigenseed" --model "$MODEL" --mode partial --seed 17 --temperature .8 --top-p .9

## Windows x64

From a Visual Studio 2022 developer prompt with CMake available

    cmake -S runtime -B ../native-win -G "Visual Studio 17 2022" -A x64 -DBUILD_TESTING=ON
    cmake --build ../native-win --config Release --parallel 3
    ctest --test-dir ../native-win -C Release --output-on-failure
    ..\native-win\Release\eigenseed.exe --help

The Windows test binaries are in Release. Use cmd.exe input redirection for
a UTF-8 file without a BOM. An added newline changes the prompt.

## Inputs and controls

Read up to 65,536 UTF-8 bytes on stdin through EOF. Stdout contains just
the continuation. Diagnostic timing and stop reason go to stderr. Default
continue mode protects completed words. Partial mode extends a fragment.
Raw mode skips byte repair and can emit incomplete UTF-8. See the
[wire contract](../INTERFACE.md) for reconstruction and EOT.
The 512-ID window is rebuilt at overflow. The decision cap is 1–4,096,
including replacement and stop. Default 96. Temperature zero chooses the
first maximum. Positive temperatures up to 100 allow top-p in (0,1].
Seed defaults to zero. MT19937 unsigned draws divided by 2^32 differ from
PyTorch's uniforms. Do not expect identical samples across engines.

Use --uncached to recompute context, --tokenize for IDs and exclusive
split ends, --probe for raw logits through one window and --trace for
selection diagnostics. Traces can reveal input text. The strict reader
checks shape, lengths, unique names, non-overlapping contiguous offsets,
finite values, UTF-8 and merge references. Verify file digests separately.

## Synthetic tests without any learned artifacts

With the source root as cwd, the native build above, and PY set to an
absolute path to the interpreter from the source README

    export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
    S="$BUILD/synthetic"
    "$PY" fixtures.py "$S"
    "$BUILD/runtime_tests" "$S/unicode.txt"
    "$PY" runtime/tests/parity.py "$BUILD/fixture_runner" "$S" --fixture "$PWD/expected.json"
    "$PY" runtime/tests/rejections.py "$BUILD/fixture_runner" "$BUILD/eigenseed" "$S"

Use a fresh S each time. The synthetic small shape is accepted only by
fixture_runner. On x86 use MKL_CBWR=COMPATIBLE and ATEN_CPU_CAPABILITY=default
for the Python oracle. Fused or reordered sums can change tied winners.
For table regeneration, work in a scratch copy of runtime, run tests/categories.py
with CPython 3.12, and compare categories.inc byte for byte. Include the
[Unicode license](UNICODE-LICENSE.txt) in redistributions.

Mac native tests compared 491,520 real logits with Python. Maximum absolute
error was below 1.443e-5 and greedy choices, emitted bytes and stops agreed
on tested inputs. Windows x64 passed synthetic checks only. Linux and
Windows trained-weight parity have not been tested.
