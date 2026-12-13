"""Run only on your reviewed local snapshot, with networking disabled."""

import sys

import foundation as f
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


@torch.inference_mode()
def verify(root):
    opts = {"local_files_only": True, "trust_remote_code": True}
    cfg = AutoConfig.from_pretrained(root, **opts)
    t = AutoTokenizer.from_pretrained(root, use_fast=False, **opts)
    m = AutoModelForCausalLM.from_pretrained(
        root, config=cfg, use_safetensors=True, **opts
    ).eval()
    p, c = f.load(root)
    assert t.eos_token_id == t.bos_token_id == 8191 and len(t) == 8192
    assert m.state_dict().keys() == p.state_dict().keys()
    for k, v in p.state_dict().items():
        assert torch.equal(v, m.state_dict()[k])
    for s in ["\tNora’s kite  flew.", "Cafe\u0301 🪁", "<|eot|>", "三 １２!", ""]:
        x = t(s, return_tensors="pt")
        assert x.input_ids[0].tolist() == [8191, *c.encode(s)]
        assert t.decode(x.input_ids[0], skip_special_tokens=True) == s
        torch.testing.assert_close(m(**x).logits, p(x.input_ids)[0], rtol=0, atol=0)
    for s in ["The sun rose.", "A dog ran so", "Little Bri"]:
        x = t(s, return_tensors="pt")
        raw = f.complete(p, c, s, 16, "raw")
        for cache in (False, True):
            a = m.generate(
                **x,
                max_new_tokens=16,
                do_sample=False,
                use_cache=cache,
                pad_token_id=8191,
            )
            assert a[0, x.input_ids.size(1) :].tolist() == raw[1] + [8191] * raw[2]
        mode = "partial" if s.endswith("Bri") else "continue"
        assert m.continue_text(t, s, cap=16, mode=mode) == f.complete(p, c, s, 16, mode)
    print(
        "AutoConfig, AutoTokenizer, AutoModelForCausalLM, tensors, UTF-8, raw/cache, healed PASS"
    )


if __name__ == "__main__":
    verify(sys.argv[1])
