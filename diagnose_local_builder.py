#!/usr/bin/env python3
"""Find why a local Builder model produces inf/nan logits.

    python diagnose_local_builder.py /data/open-weight-llms/models/gemma-4-12b

Loads the model once in bfloat16 and reports:
  1. versions, GPU, the model class transformers picked, and any weights that were
     missing from or unused in the checkpoint (a wrong class shows up here);
  2. whether the logits are finite with each attention implementation (sdpa, eager);
  3. for a failing setting, the first layer whose output is not finite.
Optional: --dtype float32 to test float32 instead (needs about twice the memory).
"""
import argparse
import os

import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("path")
ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
args = ap.parse_args()
path = os.path.expanduser(args.path)

print(f"transformers {transformers.__version__} | torch {torch.__version__}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)} | bf16 supported: {torch.cuda.is_bf16_supported()} | "
          f"GPUs visible: {torch.cuda.device_count()}")
cfg = AutoConfig.from_pretrained(path)
print(f"config: model_type={cfg.model_type} architectures={getattr(cfg, 'architectures', None)} "
      f"checkpoint dtype={getattr(cfg, 'torch_dtype', None) or getattr(cfg, 'dtype', None)}")

tok = AutoTokenizer.from_pretrained(path)
msgs = [{"role": "user", "content": "Place a small blue block in the corner."}]
try:
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
except Exception as e:  # noqa: BLE001
    print(f"chat template failed ({e}); using plain text")
    ids = tok(msgs[0]["content"], return_tensors="pt").input_ids
if not torch.is_tensor(ids):
    ids = ids["input_ids"]
print(f"prompt tokens: {ids.shape[1]}")

model, info = AutoModelForCausalLM.from_pretrained(
    path, dtype=getattr(torch, args.dtype), device_map="auto", output_loading_info=True)
model.eval()
print(f"loaded class: {type(model).__name__} | dtype {args.dtype} | "
      f"devices: {sorted({str(p.device) for p in model.parameters()})}")
for k in ("missing_keys", "unexpected_keys", "mismatched_keys"):
    v = info.get(k) or []
    print(f"{k}: {len(v)}" + (f"  e.g. {list(v)[:5]}" if v else ""))
ids = ids.to(model.device)


def set_attn(name):
    if hasattr(model, "set_attn_implementation"):
        model.set_attn_implementation(name)
    else:
        model.config._attn_implementation = name
        for sub in ("text_config",):
            if hasattr(model.config, sub):
                getattr(model.config, sub)._attn_implementation = name


def first_bad_layer():
    """Name of the first module whose output contains inf/nan (forward hooks)."""
    bad, hooks = [], []

    def hook(name):
        def f(_m, _i, out):
            t = out[0] if isinstance(out, (tuple, list)) else out
            if not bad and torch.is_tensor(t) and t.is_floating_point() and not torch.isfinite(t).all():
                bad.append(name)
        return f
    for name, mod in model.named_modules():
        if name and len(list(mod.children())) == 0:
            hooks.append(mod.register_forward_hook(hook(name)))
    with torch.no_grad():
        model(ids)
    for h in hooks:
        h.remove()
    return bad[0] if bad else None


results = {}
for attn in ("sdpa", "eager"):
    try:
        set_attn(attn)
        with torch.no_grad():
            logits = model(ids).logits[0, -1].float()
        ok = bool(torch.isfinite(logits).all())
        top = tok.decode([int(logits.argmax())]) if ok else None
        results[attn] = ok
        print(f"attention={attn}: logits finite={ok}" + (f" | top next token {top!r}" if ok else ""))
        if not ok:
            print(f"   first non-finite layer output: {first_bad_layer()}")
    except Exception as e:  # noqa: BLE001
        results[attn] = None
        print(f"attention={attn}: could not run ({type(e).__name__}: {str(e)[:200]})")

print()
if results.get("eager") and not results.get("sdpa"):
    print("=> Use --builder_attn eager.")
elif results.get("sdpa") and results.get("eager"):
    print("=> Both finite here. Check that run_craft.py loads the same path and dtype.")
elif not any(results.values()):
    print("=> Non-finite with both attention settings. Check the missing/unexpected keys above (a wrong "
          "model class), try --dtype float32, and update transformers if Gemma 4 support is new.")
