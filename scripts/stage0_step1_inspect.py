"""Stage 0 Step 1: Inspect Colab L4 environment, transformers Lfm2Moe source, and tokenizer reserved tokens."""
import inspect
import json
import os
import subprocess
import sys

print("=== Hardware & System ===")
subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv"], check=False)
subprocess.run(["free", "-h"], check=False)

import torch
print("torch:", torch.__version__, "cuda:", torch.cuda.is_available(), "bf16:", torch.cuda.is_bf16_supported())

for pkg in ["transformers", "bitsandbytes", "accelerate", "datasets", "safetensors"]:
    try:
        m = __import__(pkg)
        print(f"{pkg}: {getattr(m, '__version__', 'installed')}")
    except ImportError:
        print(f"{pkg}: NOT INSTALLED")

from transformers import AutoConfig, AutoTokenizer
model_id = "LiquidAI/LFM2.5-8B-A1B-Base"
cfg = AutoConfig.from_pretrained(model_id)
print("\n=== Config ===")
print("model_type:", cfg.model_type)
print("hidden_size:", cfg.hidden_size)
print("num_hidden_layers:", cfg.num_hidden_layers)
print("num_dense_layers:", cfg.num_dense_layers)
print("num_experts:", cfg.num_experts, "top_k:", cfg.num_experts_per_tok)
print("moe_intermediate_size:", cfg.moe_intermediate_size, "intermediate_size:", cfg.intermediate_size)
print("conv_L_cache:", cfg.conv_L_cache, "use_expert_bias:", cfg.use_expert_bias, "norm_topk_prob:", cfg.norm_topk_prob)
print("tie_word_embeddings:", cfg.tie_word_embeddings)
full_attn_layers = [i for i, t in enumerate(cfg.layer_types) if t == "full_attention"]
print("full_attention layers:", full_attn_layers)
print("layer_types:", cfg.layer_types)

tok = AutoTokenizer.from_pretrained(model_id)
print("\n=== Tokenizer ===")
print("vocab_size:", tok.vocab_size, "len(tok):", len(tok))
print("special_tokens_map:", tok.special_tokens_map)
added = tok.get_added_vocab()
print("num added_vocab:", len(added))
reserved = [(k, v) for k, v in sorted(added.items(), key=lambda x: x[1]) if "reserved" in k.lower() or "unused" in k.lower() or "special" in k.lower()]
print("reserved/special candidates (first 20):", reserved[:20])
tail_tokens = [(tok.convert_ids_to_tokens(i), i) for i in range(max(0, len(tok) - 20), len(tok))]
print("tail tokens:", tail_tokens)

# Inspect modeling_lfm2_moe source
import transformers.models.lfm2_moe.modeling_lfm2_moe as lfm_mod
print("\n=== modeling_lfm2_moe classes ===")
for name in dir(lfm_mod):
    if "Lfm2" in name:
        print(" ", name)

for cls_name in ["Lfm2MoeExperts", "Lfm2MoeTopKRouter", "Lfm2MoeSparseMoeBlock", "Lfm2MoeShortConv", "Lfm2MoeDecoderLayer", "Lfm2MoeHybridConvCache"]:
    cls = getattr(lfm_mod, cls_name, None)
    if cls is not None:
        print(f"\n================ SOURCE: {cls_name} ================")
        print(inspect.getsource(cls))
