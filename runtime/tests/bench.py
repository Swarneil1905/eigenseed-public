"""Single-stream smoke measurement on a generated full-dimensional folder."""

import statistics
import subprocess
import sys

exe, folder = sys.argv[1:]
for flags in ([], ["--uncached"]):
    prefill, decode, peak = [], [], []
    for _ in range(3):
        r = subprocess.run(
            [exe, "--model", folder, "--mode", "raw", "--cap", "17", *flags],
            input=b"abcdefghijklmno",
            check=True,
            capture_output=True,
        )
        print(r.stderr.decode().strip())
        log = dict(item.split("=") for item in r.stderr.decode().split())
        if log["prefill_ids"] != "16" or log["decode_calls"] != "16":
            raise ValueError("synthetic benchmark input mismatch")
        prefill.append(float(log["prefill_ms"]))
        decode.append(16000 / float(log["decode_ms"]))
        if "peak_working_set_bytes" in log:
            peak.append(int(log["peak_working_set_bytes"]))
    print(
        "uncached" if flags else "cached",
        "median prefill ms",
        statistics.median(prefill),
        "median decode IDs/s",
        statistics.median(decode),
        "peak Windows bytes",
        max(peak, default=None),
    )
