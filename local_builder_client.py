"""Run the Builder from a model on disk (run_craft.py --builder_path).

LocalChatClient loads a Hugging Face causal LM (or a PEFT/LoRA adapter on top of
its base model) with transformers and answers `client.chat.completions.create(...)`
like the OpenAI SDK does, so BuilderAgent, the token ledger and the parse retries
work unchanged:

    client = LocalChatClient("/data/models/qwen7b_dpo_r32_from_sft")
    resp = client.chat.completions.create(model="x", messages=[...], max_tokens=400)
    resp.choices[0].message.content, resp.choices[0].finish_reason, resp.usage.prompt_tokens

Tool calls are not supported: run the Builder with --no_tools.
"""
import json
import os
import time
from types import SimpleNamespace


class _Completions:
    def __init__(self, owner):
        self._owner = owner

    def create(self, **kwargs):
        return self._owner._create(**kwargs)


class LocalChatClient:
    def __init__(self, path, base_model=None, quantize=None, dtype="auto", device_map="single",
                 trust_remote_code=False, sample=False, check=True, attn=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        path = os.path.expanduser(path)
        adapter_cfg = os.path.join(path, "adapter_config.json")
        is_adapter = os.path.isfile(adapter_cfg)
        if is_adapter:
            with open(adapter_cfg) as f:
                base = base_model or json.load(f).get("base_model_name_or_path")
            if not base:
                raise SystemExit(f"[builder] {path} is a PEFT adapter without base_model_name_or_path; "
                                 f"pass --builder_base /path/to/base/model")
        else:
            base = path

        # device_map "single" (default): the whole model on ONE GPU, the one with the most free
        # memory. Splitting across GPUs ("auto") gave intermittent inf/nan on two PCIe-linked
        # RTX PRO 6000s (bad data passed between the cards), so it is opt-in only.
        if device_map == "single":
            if torch.cuda.is_available():
                free = [torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count())]
                gpu = max(range(len(free)), key=lambda i: free[i])
                device_map = {"": gpu}
                print(f"[builder] placing the whole model on cuda:{gpu} "
                      f"({free[gpu] / 2**30:.0f} GiB free)", flush=True)
            else:
                device_map = None
        self.device_map = device_map
        load_kwargs = {"device_map": device_map, "trust_remote_code": trust_remote_code}
        # attn: "eager" / "sdpa" / None (transformers' default). Gemma models can produce
        # nan with sdpa attention; eager is the implementation Google recommends for them.
        # It is applied AFTER loading (below), exactly as diagnose_local_builder.py does:
        # load-time attn_implementation set up Gemma 4's combined model differently.
        self.attn = attn
        if quantize in ("4bit", "8bit"):
            from transformers import BitsAndBytesConfig
            load_kwargs["quantization_config"] = (
                BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
                if quantize == "4bit" else BitsAndBytesConfig(load_in_8bit=True))
        else:
            # "auto": bfloat16 where the GPU supports it, else float32. Never float16 by
            # default: models trained in bfloat16 (Gemma especially) overflow in float16,
            # and the resulting inf/nan logits crash sampling with a CUDA device-side assert.
            if dtype == "auto":
                bf16_ok = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
                dtype = "bfloat16" if bf16_ok else "float32"
            load_kwargs["dtype"] = getattr(torch, dtype)
        self.dtype = None if quantize in ("4bit", "8bit") else dtype
        # The Builder's calls ask for temperature 0.1. By default the local model decodes
        # greedily instead (nearly the same output, and no sampling step that a bad
        # logit can crash); sample=True honours the requested temperature.
        self.sample = sample

        print(f"[builder] loading local model from {base}"
              + (f" with adapter {path}" if is_adapter else "")
              + (f" ({quantize})" if quantize else f" ({dtype})")
              + (f", attention={attn}" if attn else ""), flush=True)
        # The adapter folder usually carries the fine-tune's tokenizer / chat template.
        tok_src = path if (is_adapter and os.path.isfile(os.path.join(path, "tokenizer_config.json"))) else base
        self.tokenizer = AutoTokenizer.from_pretrained(tok_src, trust_remote_code=trust_remote_code)
        if not getattr(self.tokenizer, "chat_template", None):
            # Vision-language models (e.g. Qwen2.5-VL) often keep the chat template with
            # their processor (chat_template.json), not the tokenizer.
            tmpl, where = None, None
            for d in dict.fromkeys([tok_src, path, base]):          # the folder's own template files first
                jinja, js = os.path.join(d, "chat_template.jinja"), os.path.join(d, "chat_template.json")
                if os.path.isfile(jinja):
                    tmpl, where = open(jinja).read(), jinja
                elif os.path.isfile(js):
                    with open(js) as f:
                        tmpl, where = json.load(f).get("chat_template"), js
                if tmpl:
                    break
            if not tmpl:
                try:
                    from transformers import AutoProcessor
                    tmpl = getattr(AutoProcessor.from_pretrained(tok_src, trust_remote_code=trust_remote_code),
                                   "chat_template", None)
                    where = "the model's processor"
                except Exception as e:  # noqa: BLE001
                    print(f"[builder] could not load a processor for its chat template ({str(e)[:150]})")
            if tmpl:
                self.tokenizer.chat_template = tmpl
                print(f"[builder] chat template taken from {where}", flush=True)
            else:
                raise SystemExit(f"[builder] {path} has no chat template (tokenizer, chat_template.jinja/.json "
                                 f"or processor); the Builder's prompts can't be formatted for it.")
        try:
            model = AutoModelForCausalLM.from_pretrained(base, **load_kwargs)
            self.model_class = "AutoModelForCausalLM"
        except ValueError as e:
            if "Unrecognized configuration class" not in str(e):
                raise
            # Vision-language models (Qwen2.5-VL, ...) are not causal-LM classes in
            # transformers; their image-text-to-text class takes text-only prompts fine.
            from transformers import AutoModelForImageTextToText
            model = AutoModelForImageTextToText.from_pretrained(base, **load_kwargs)
            self.model_class = "AutoModelForImageTextToText"
        print(f"[builder] loaded {type(model).__name__} via {self.model_class}", flush=True)
        if is_adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, path)
        if attn:
            # Also switch after loading, as diagnose_local_builder.py does: for multimodal
            # models (e.g. Gemma4UnifiedForConditionalGeneration) the load-time setting may
            # not reach the language model's sub-config, leaving it on sdpa.
            target = getattr(model, "base_model", model) if is_adapter else model
            for m in (target, getattr(target, "model", None)):
                if m is not None and hasattr(m, "set_attn_implementation"):
                    try:
                        m.set_attn_implementation(attn)
                        break
                    except Exception as e:  # noqa: BLE001
                        print(f"[builder] set_attn_implementation({attn!r}) failed: {e}")
        self.attn_effective = self._attn_in_use(model)
        print(f"[builder] attention in use: {self.attn_effective}", flush=True)
        model.eval()
        self.model = model
        self.torch = torch
        self.path, self.base, self.is_adapter = path, base, is_adapter
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.chat = SimpleNamespace(completions=_Completions(self))
        if check:
            self._check_logits()

    @staticmethod
    def _attn_in_use(model):
        """The attention implementation each (sub-)config reports, e.g. {'model': 'eager', 'text_config': 'eager'}."""
        cfg = getattr(model, "config", None)
        out = {}
        if cfg is not None:
            out["model"] = getattr(cfg, "_attn_implementation", None)
            for sub in ("text_config", "language_config"):
                sc = getattr(cfg, sub, None)
                if sc is not None:
                    out[sub] = getattr(sc, "_attn_implementation", None)
        return out

    def _first_bad_layer(self, ids):
        """Name of the first module whose output contains inf/nan (as in diagnose_local_builder.py)."""
        bad, hooks = [], []

        def hook(name):
            def f(_m, _i, out):
                t = out[0] if isinstance(out, (tuple, list)) else out
                if (not bad and self.torch.is_tensor(t) and t.is_floating_point()
                        and not self.torch.isfinite(t).all()):
                    bad.append(name)
            return f
        for name, mod in self.model.named_modules():
            if name and not list(mod.children()):
                hooks.append(mod.register_forward_hook(hook(name)))
        try:
            with self.torch.no_grad():
                self.model(ids)
        finally:
            for h in hooks:
                h.remove()
        return bad[0] if bad else None

    def _check_logits(self):
        """One forward pass before any game: stop now if the model produces inf/nan."""
        ids = self._input_ids([{"role": "user", "content": "Place a small blue block in the corner."}])
        ids = ids.to(self.model.device)
        # Several passes on the same input: a broken model can be bad only some of the time
        # (Gemma 4 in bfloat16 gave [False, True, False]), so every pass must be finite.
        finite = []
        for _ in range(5):
            with self.torch.no_grad():
                logits = self.model(ids).logits[0, -1].float()
            finite.append(bool(self.torch.isfinite(logits).all()))
        print(f"[builder] check passes finite: {finite}", flush=True)
        if not all(finite):
            bad_layer = self._first_bad_layer(ids)
            print(f"[builder] first non-finite layer output: {bad_layer}", flush=True)
            raise SystemExit(
                f"[builder] {self.path} produces inf/nan logits with dtype={self.dtype} "
                f"(quantized={self.dtype is None}, attention requested={self.attn or 'default'}, "
                f"in use={self.attn_effective}). "
                + ("Try --builder_attn eager. " if self.attn != "eager" else "")
                + "Next: --builder_dtype float32, or run diagnose_local_builder.py on this machine. "
                  "Stopping now: a CUDA error mid-game would break the run.")
        print("[builder] local model check passed (finite logits)", flush=True)

    # ── prompt ────────────────────────────────────────────────────────
    def _input_ids(self, messages):
        msgs = [{"role": m.get("role", "user"), "content": m.get("content") if isinstance(m.get("content"), str)
                 else str(m.get("content"))} for m in messages if m.get("role") in ("system", "user", "assistant")]
        try:
            ids = self.tokenizer.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
        except Exception:  # noqa: BLE001 - e.g. Gemma templates reject a system role
            system = "\n\n".join(m["content"] for m in msgs if m["role"] == "system")
            rest = [m for m in msgs if m["role"] != "system"]
            if system and rest and rest[0]["role"] == "user":
                rest[0] = {"role": "user", "content": system + "\n\n" + rest[0]["content"]}
            ids = self.tokenizer.apply_chat_template(rest, add_generation_prompt=True, return_tensors="pt")
        if isinstance(ids, dict) or hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
        return ids

    # ── one call ──────────────────────────────────────────────────────
    def _create(self, model=None, messages=(), max_tokens=None, temperature=None, tools=None, **_ignored):
        if tools:
            raise ValueError("Local Builder (--builder_path) can't make tool calls: run with --no_tools.")
        input_ids = self._input_ids(list(messages)).to(self.model.device)
        limit = int(max_tokens or 400)
        gen = {"max_new_tokens": limit, "pad_token_id": self.tokenizer.pad_token_id,
               # Replace any inf/nan logits rather than letting sampling assert on the GPU,
               # which leaves CUDA unusable for the rest of the process (policy included).
               "remove_invalid_values": True}
        if self.sample and temperature and temperature > 0:
            gen.update(do_sample=True, temperature=float(temperature))
        else:
            gen.update(do_sample=False)
        t0 = time.time()
        with self.torch.no_grad():
            out = self.model.generate(input_ids, attention_mask=self.torch.ones_like(input_ids), **gen)
        new = out[0, input_ids.shape[1]:]
        n_out = int(new.shape[0])
        text = self.tokenizer.decode(new, skip_special_tokens=True).strip()
        eos = self.tokenizer.eos_token_id
        stopped = n_out < limit or (eos is not None and n_out and int(new[-1]) == eos)
        n_in = int(input_ids.shape[1])
        print(f"  [builder] local: {n_in} in / {n_out} out in {time.time() - t0:.1f}s", flush=True)
        return SimpleNamespace(
            choices=[SimpleNamespace(index=0, finish_reason="stop" if stopped else "length",
                                     message=SimpleNamespace(role="assistant", content=text, tool_calls=None))],
            usage=SimpleNamespace(prompt_tokens=n_in, completion_tokens=n_out, total_tokens=n_in + n_out),
            model=model,
        )