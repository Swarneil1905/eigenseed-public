"""Transformers 4.57.6 adapter for one unpadded CPU stream."""

from pathlib import Path
from shutil import copyfile

import torch
from transformers import (
    GenerationMixin,
    PretrainedConfig,
    PreTrainedModel,
    PreTrainedTokenizer,
)
from transformers.modeling_outputs import CausalLMOutputWithPast

from .foundation import PROD, Codec, complete, forward, setup


class FoundationConfig(PretrainedConfig):
    model_type = "eigenseed_foundation"

    def __init__(self, **kwargs):
        fixed = {
            "vocab_size": 8192,
            "hidden_size": 512,
            "num_hidden_layers": 8,
            "num_attention_heads": 8,
            "num_key_value_heads": 8,
            "head_dim": 64,
            "intermediate_size": 1376,
            "max_position_embeddings": 512,
            "hidden_act": "silu",
            "rope_theta": 10000.0,
            "rms_norm_eps": 1e-5,
            "bos_token_id": 8191,
            "eos_token_id": 8191,
            "tie_word_embeddings": True,
            "use_cache": True,
        }
        for key, val in fixed.items():
            if kwargs.setdefault(key, val) != val:
                raise ValueError(key)
        super().__init__(**kwargs)


class FoundationForCausalLM(PreTrainedModel, GenerationMixin):
    token: torch.nn.Embedding
    config_class = FoundationConfig

    def __init__(self, config):
        super().__init__(config)
        setup(self, PROD)
        self.post_init()

    @classmethod
    def _supports_default_dynamic_cache(cls):
        return False

    def get_input_embeddings(self):
        return self.token

    def get_output_embeddings(self):
        return self.token

    def prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values=None,
        attention_mask=None,
        inputs_embeds=None,
        cache_position=None,
        use_cache=True,
        **kwargs,
    ):
        if inputs_embeds is not None:
            raise ValueError("pass token IDs only")
        if past_key_values is not None:
            input_ids = input_ids[:, past_key_values[0][0].size(2) :]
        return {
            "input_ids": input_ids,
            "past_key_values": past_key_values,
            "attention_mask": attention_mask,
            "use_cache": use_cache,
        }

    def forward(
        self,
        input_ids=None,
        past_key_values=None,
        attention_mask=None,
        use_cache=True,
        return_dict=True,
        **kwargs,
    ):
        if (
            input_ids is None
            or input_ids.size(0) != 1
            or input_ids.device.type != "cpu"
            or self.token.weight.dtype != torch.float32
            or (attention_mask is not None and not (attention_mask == 1).all())
        ):
            raise ValueError("one unpadded CPU FP32 sequence only")
        if kwargs.get("labels") is not None:
            raise ValueError("inference only")
        logits, new = forward(self, input_ids, past_key_values)
        result = CausalLMOutputWithPast(
            logits=logits, past_key_values=new if use_cache else None
        )
        return result if return_dict else result.to_tuple()

    def continue_text(self, tokenizer, prompt, **kwargs):
        return complete(Reference(self), tokenizer.codec, prompt, **kwargs)


class Reference:
    def __init__(self, model):
        self.model = model
        self.shape_spec = PROD

    def __call__(self, ids, cache):
        return forward(self.model, ids, cache)


class FoundationTokenizer(PreTrainedTokenizer):
    vocab_files_names = {"vocab_file": "bpe.json"}  # noqa: RUF012 - HF class API
    model_input_names = ["input_ids", "attention_mask"]  # noqa: RUF012 - HF class API

    def __init__(self, vocab_file, **kwargs):
        self.vocab_file = vocab_file
        self.codec = Codec.read(vocab_file)
        self.names = [f"b{i}" for i in range(8191)] + ["<|eot|>"]
        self.lookup = {v: k for k, v in enumerate(self.names)}
        kwargs.update(
            bos_token=self.names[-1],
            eos_token=self.names[-1],
            clean_up_tokenization_spaces=False,
        )
        super().__init__(**kwargs)

    @property
    def vocab_size(self):
        return len(self.names)

    def get_vocab(self):
        return dict(self.lookup)

    def tokenize(self, text, **kwargs):
        return self._tokenize(text)

    def _tokenize(self, text, **kwargs):
        return [self.names[i] for i in self.codec.encode(text)]

    def _convert_token_to_id(self, token):
        return self.lookup[token]

    def _convert_id_to_token(self, index):
        return self.names[index]

    def convert_tokens_to_string(self, tokens):
        return b"".join(
            b"<|eot|>" if t == self.names[-1] else self.codec.pieces[self.lookup[t]]
            for t in tokens
        ).decode(errors="replace")

    def build_inputs_with_special_tokens(self, token_ids_0, token_ids_1=None):
        if token_ids_1 is not None:
            raise ValueError("single sequence only")
        return [8191, *token_ids_0]

    def save_vocabulary(self, save_directory, filename_prefix=None):
        dst = Path(save_directory) / (
            (filename_prefix + "-" if filename_prefix else "") + "bpe.json"
        )
        if dst.resolve() != Path(self.vocab_file).resolve():
            copyfile(self.vocab_file, dst)
        return (str(dst),)
