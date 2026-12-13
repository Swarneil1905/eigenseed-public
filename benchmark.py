"""Single-stream FP32. Includes attention and vocabulary projection, excludes UI."""

import json
import resource
import statistics
import sys
from time import perf_counter as clock

import torch
from foundation import load


@torch.inference_mode()
def bench(root):
    torch.set_num_threads(1)
    start = clock()
    m, _ = load(root)
    result = {
        "load_ms": 1000 * (clock() - start),
        "platform": sys.platform,
        "torch": torch.__version__,
        "threads": 1,
        "shapes": [],
    }
    for n in [32, 128, 448]:
        x = torch.arange(n)[None, :]
        pre, decode, full = [], [], []
        for _ in range(6):
            a = clock()
            y, kv = m(x)
            tok = y[:, -1].argmax(-1, keepdim=True)
            b = clock()
            seq = [x]
            for _step in range(32):
                seq.append(tok)
                y, kv = m(tok, kv)
                tok = y[:, -1].argmax(-1, keepdim=True)
            c = clock()
            history = x
            for item in seq[1:]:
                history = torch.cat((history, item), 1)
                z = m(history)[0][:, -1].argmax(-1, keepdim=True)
            d = clock()
            assert torch.equal(tok, z)
            pre.append(b - a)
            decode.append(c - b)
            full.append(d - c)
        seconds = statistics.median(pre[1:])
        result["shapes"].append(
            {
                "tokens": n,
                "ttft_ms": seconds * 1000,
                "prefill_tps": n / seconds,
                "cached_tps": 32 / statistics.median(decode[1:]),
                "recompute_tps": 32 / statistics.median(full[1:]),
                "cache_bytes": sum(t.nbytes for layer in kv for t in layer),
            }
        )
    result["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    bench(sys.argv[1])
