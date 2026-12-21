"""MacBook Pro M5 Max (128 GB) Dense-BF16 MLX Backend (0 4-bit, unmerged FP32 LoRI-D, Arm-F)."""

from __future__ import annotations

import gc
import hashlib
import importlib
import json
import math
import os
import platform
import random
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any

import numpy as np

from nullspace_lora.config import ArenaCoreConfig, format_lean_prompt, sha256_file

LORA_TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
_PEFT_PREFIX, _LORA_CLS = "base_model.model.", None

def is_apple_silicon() -> bool:
    """Return True iff running natively on Apple Silicon (`Darwin arm64`)."""
    return sys.platform == "darwin" and platform.machine() == "arm64"
def compute_col_norm_projector_np(gram_z: np.ndarray, energy_keep: float = 0.80, max_block_frac: float = 0.375, ridge: float = 1e-4, min_null_dims: int = 8) -> np.ndarray:
    """Exact `col_norm_v1` FP64 `[r, r]` projector `P_z = I - Q_k Q_k^T` (>= 62.5% free dims)."""
    if (r := int((g := np.asarray(gram_z, dtype=np.float64)).shape[0])) == 0:
        return np.zeros((0, 0), dtype=np.float32)
    diag = np.maximum(np.diag(g := 0.5 * (g + g.T)), float(ridge))
    evals, evecs = np.linalg.eigh(0.5 * ((c_z := ((inv_s := 1.0 / np.sqrt(diag))[:, None] * g) * inv_s[None, :]) + c_z.T))
    evals, evecs = np.maximum(evals[::-1], 0.0), evecs[:, ::-1]
    max_k = min(int(math.floor(float(max_block_frac) * r)), r - max(1, int(min_null_dims)))
    if (tot := float(evals.sum())) <= 1e-12 or max_k <= 0:
        return np.eye(r, dtype=np.float32)
    k_blk = max(1, min(int(np.sum(np.cumsum(evals) / tot < float(energy_keep))) + 1, max_k))
    q_k, _ = np.linalg.qr(np.sqrt(diag)[:, None] * evecs[:, :k_blk], mode="reduced")
    return (0.5 * ((p_z := np.eye(r, dtype=np.float64) - q_k @ q_k.T) + p_z.T)).astype(np.float32)
def generate_mlx_bf16_multi(*, model_path: str, jobs: Sequence[Mapping[str, Any]], lora_path: str | None = None, gpu_memory_utilization: float = 0.88, max_model_len: int = 4096) -> list[list[list[dict[str, Any]]]]:
    """Run dense-BF16 MLX generation jobs in an isolated subprocess (100% Metal reset)."""
    return [] if not jobs else _run_subproc("_mlx_gen_worker", {"model_path": model_path, "lora_path": lora_path, "jobs": list(jobs), "gpu_memory_utilization": float(gpu_memory_utilization), "max_model_len": int(max_model_len)})
def run_mlx_train_subprocess(op: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Run an MLX dense-BF16 training op in an isolated subprocess (100% Metal reset)."""
    return _run_subproc("_mlx_train_worker", {"op": op, "payload": payload})
def _apply_stop_seqs(text: str, stops: Sequence[str], *, include_fence: bool) -> tuple[str, bool]:
    if not (hits := [(pos, s) for s in stops if s and (pos := text.find(s)) >= 0]):
        return text, False
    pos, s = min(hits, key=lambda x: x[0])
    return text[: pos + (len(s) if include_fence and s == "```" else 0)], True
def _run_subproc(tag: str, payload: Mapping[str, Any]) -> Any:
    with tempfile.TemporaryDirectory(prefix=f"nullspace_lora_{tag}_") as tmp:
        in_p, out_p = Path(tmp) / "in.json", Path(tmp) / "out.json"
        in_p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        subprocess.run([sys.executable, "-m", "nullspace_lora.backend_mlx", tag, str(in_p), str(out_p)], check=True)
        return json.loads(out_p.read_text(encoding="utf-8"))
def _mlx() -> tuple[Any, Any, Any, Any, Any]:
    mx, nn, optim, mxu, mlx_lm = (importlib.import_module(m) for m in ("mlx.core", "mlx.nn", "mlx.optimizers", "mlx.utils", "mlx_lm"))
    if hasattr(mx, "set_cache_limit"):
        mx.set_cache_limit(2 << 30)
    return mx, nn, optim, mxu, mlx_lm
def _clear_cache(mx: Any) -> None:
    gc.collect()
    if callable(fn := getattr(mx, "clear_cache", None) or getattr(getattr(mx, "metal", None), "clear_cache", None)):
        fn()
def _mean(xs: Sequence[float], d: float = 1.0, n: int = 4) -> float:
    return round(sum(xs) / len(xs), n) if xs else d
def _enc(tok: Any, text: str, *, add_special: bool = True) -> list[int]:
    try:
        ids = tok.encode(text, add_special_tokens=add_special)
    except TypeError:
        ids = tok.encode(text)
    out = [int(t) for t in (ids.tolist() if hasattr(ids, "tolist") else ids)]
    if (bos_id := getattr(tok, "bos_token_id", None)) is not None:
        out = [int(bos_id), *out] if (add_special and (not out or out[0] != int(bos_id))) else out
        out = out[1:] if (len(out) >= 2 and out[0] == out[1] == int(bos_id)) else out
    return out
def _dec_skip_special(tok: Any, ids: Sequence[int]) -> str:
    try:
        return str(getattr(tok, "_tokenizer", tok).decode(list(ids), skip_special_tokens=True))
    except TypeError:
        return str(tok.decode(list(ids)))
def _seq_lp(mx: Any, m: Any, inp: Any, start: int = 0) -> Any:
    lg = (out.logits if hasattr(out := m(inp), "logits") else (out[0] if isinstance(out, tuple) else out))[0, start:-1, :].astype(mx.float32)
    return lg - mx.logsumexp(lg, axis=-1, keepdims=True)
def _gold_lp(mx: Any, m: Any, inp: Any, pl: int) -> Any:
    return mx.take_along_axis(_seq_lp(mx, m, inp, pl - 1), inp[0, pl:][:, None], axis=-1).squeeze(-1)
def _load_bf16(model_path: str, lora_path: str | None = None) -> tuple[Any, Any, str, Path | None]:
    mx, nn, _, _, mlx_lm = _mlx()
    ad = Path(lora_path) if lora_path else (Path(model_path) if (Path(model_path) / "adapter_model.safetensors").is_file() else None)
    base_ref = json.loads((ad / "adapter_config.json").read_text(encoding="utf-8"))["base_model_name_or_path"] if (ad and not lora_path and (ad / "adapter_config.json").is_file()) else model_path
    model, tok = mlx_lm.load(base_ref)
    q_t = tuple(t for t in (getattr(nn, "QuantizedLinear", None), getattr(nn, "QuantizedEmbedding", None)) if t)
    for name, mod in model.named_modules():
        if (q_t and isinstance(mod, q_t)) or "Quantized" in type(mod).__name__ or (hasattr(mod, "scales") and hasattr(mod, "biases")) or (isinstance(mod, nn.Linear) and getattr(mod, "weight", None) is not None and mod.weight.dtype == mx.uint32):
            raise RuntimeError(f"Refusing quantized MLX weight at {name} ({type(mod).__name__}); dense BF16 only.")
    return model, tok, base_ref, ad
def _attach_lora(model: Any, *, rank: int = 32, scale: float = 2.0, seed: int = 42, ad_dir: Path | None = None, reset: bool = False) -> dict[str, Any]:
    global _LORA_CLS
    mx, nn, _, mxu, _ = _mlx()
    if _LORA_CLS is None:
        class LoRALinear(nn.Module):
            def __init__(self, linear: Any, r: int, sc: float = 2.0) -> None:
                super().__init__()
                self.linear, self.scale, self._active, self._cap_z, self._last_z = linear, float(sc), True, False, None
                od, ind = linear.weight.shape
                self.lora_a, self.lora_b = mx.random.uniform(-(b := 1.0 / math.sqrt(float(ind))), b, shape=(r, ind), dtype=mx.float32), mx.zeros((od, r), dtype=mx.float32)
            def __call__(self, x: Any) -> Any:
                y = self.linear(x)
                if not self._active and not self._cap_z:
                    return y
                z = x.astype(mx.float32) @ self.lora_a.T
                self._last_z = z.reshape(-1, z.shape[-1]).astype(mx.float32) if self._cap_z else self._last_z
                return y if not self._active else y + ((z @ self.lora_b.T) * self.scale).astype(y.dtype)
        _LORA_CLS = LoRALinear
    if ad_dir is not None and (cfg_p := ad_dir / "adapter_config.json").is_file():
        acfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        rank, scale = (rv := int(acfg.get("r", rank))), float(acfg.get("lora_alpha", rv * 2)) / max(1, rv)
    mx.random.seed(int(seed))
    mods = {k: m for k, m in model.named_modules() if isinstance(m, _LORA_CLS)}
    if not mods or reset or int(next(iter(mods.values())).lora_a.shape[0]) != int(rank):
        if not (repl := [(k, _LORA_CLS(m.linear if isinstance(m, _LORA_CLS) else m, r=int(rank), sc=float(scale))) for k, m in model.named_modules() if isinstance(m, (_LORA_CLS, nn.Linear)) and k.split(".")[-1] in LORA_TARGET_MODULES]):
            raise RuntimeError("No target nn.Linear modules found for MLX LoRA.")
        model.update_modules(mxu.tree_unflatten(repl))
        mods = dict(repl)
    if ad_dir is not None and (ws_p := ad_dir / "adapter_model.safetensors").is_file():
        ws = mx.load(str(ws_p))
        for k, mod in mods.items():
            mod.scale, mod._active = float(scale), True
            for attr, tag in (("lora_a", "lora_A.weight"), ("lora_b", "lora_B.weight")):
                if (w := ws.get(f"{_PEFT_PREFIX}{k}.{tag}", ws.get(f"{k}.{tag}"))) is not None:
                    setattr(mod, attr, (w.T if tuple(w.shape) != (ts := getattr(mod, attr).shape) and tuple(w.shape) == ts[::-1] else w).astype(mx.float32))
    model.freeze()
    for mod in mods.values():
        mod.unfreeze(keys=["lora_b"], recurse=False)
    mx.eval(model.parameters())
    return mods
def _save_peft(mods: Mapping[str, Any], base_ref: str, out_dir: Path, rank: int, scale: float = 2.0) -> str:
    mx = _mlx()[0]
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors = {f"{'' if k.startswith(_PEFT_PREFIX) else _PEFT_PREFIX}{k}.{tag}": getattr(m, attr).astype(mx.float32) for k, m in mods.items() for attr, tag in (("lora_a", "lora_A.weight"), ("lora_b", "lora_B.weight"))}
    mx.save_safetensors(str(w_file := out_dir / "adapter_model.safetensors"), tensors, metadata={"format": "pt"})
    (out_dir / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": base_ref, "inference_mode": True, "r": int(rank), "lora_alpha": int(round(float(rank) * float(scale))), "lora_dropout": 0.0, "fan_in_fan_out": False, "bias": "none", "target_modules": list(LORA_TARGET_MODULES)}, indent=2) + "\n", encoding="utf-8")
    return sha256_file(w_file)
def _a0_sha256(mx: Any, mods: Mapping[str, Any]) -> str:
    h = hashlib.sha256()
    for k in sorted(mods, key=lambda s: s.removeprefix(_PEFT_PREFIX)):
        arr = np.ascontiguousarray((mx.eval(w := mods[k].lora_a.astype(mx.float32)), w)[1], dtype="<f4")
        h.update(f"{k.removeprefix(_PEFT_PREFIX)}\0{tuple(int(d) for d in arr.shape)}\0".encode() + arr.tobytes())
    return h.hexdigest() if mods else ""
def _lora_b_delta_l2(mx: Any, mods: Mapping[str, Any], init_b: Mapping[str, Any] | None = None) -> float:
    vals = [mx.sum((m.lora_b.astype(mx.float32) - init_b[k]) ** 2 if init_b is not None else m.lora_b.astype(mx.float32) ** 2) for k, m in mods.items() if init_b is None or k in init_b]
    return 0.0 if not vals else round(math.sqrt(max(0.0, float((mx.eval(t := sum(vals[1:], vals[0])), t)[1].item()))), 6)
def _enable_grad_checkpoint(model: Any) -> None:
    if layers := getattr(model, "layers", None) or getattr(getattr(model, "model", None), "layers", None):
        for mn in ("mlx_lm.tuner.trainer", "mlx_lm.tuner.utils"):
            with suppress(Exception):
                if callable(gc_fn := getattr(importlib.import_module(mn), "grad_checkpoint", None)):
                    for ly in {type(x): x for x in layers}.values():
                        gc_fn(ly)
                    return
def _load_or_calibrate_pz(model: Any, mods: Mapping[str, Any], tok: Any, anchors: Sequence[str], cfg: ArenaCoreConfig, *, pz_p: Path | None = None, save: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    mx, meta = _mlx()[0], {"enabled": cfg.use_arm_f}
    if not cfg.use_arm_f or (not anchors and not (pz_p is not None and pz_p.is_file())):
        return {}, meta
    if pz_p is not None and pz_p.is_file():
        try:
            loaded, md = mx.load(str(pz_p), return_metadata=True)
        except TypeError:
            loaded, md = mx.load(str(pz_p)), {}
        if (c_sha := str((md or {}).get("a0_sha256") or "")) and c_sha != (cur := _a0_sha256(mx, mods)):
            raise RuntimeError(f"Cached P_z a0_sha256 mismatch: cache={c_sha[:12]} != model={cur[:12]}")
        norm_l = {k.removeprefix(_PEFT_PREFIX): v.astype(mx.float32) for k, v in loaded.items()}
        mx.eval(list((projs := {k: p_z for k in mods if (p_z := norm_l.get(k.removeprefix(_PEFT_PREFIX))) is not None}).values()))
        return projs, {**meta, "loaded_from_cache": True, "num_modules": len(projs)}
    r, samples = int(next(iter(mods.values())).lora_a.shape[0]), [s for s in anchors if s and s.strip()][: max(1, int(cfg.arm_f_k_x))]
    grams = {k: np.zeros((r, r), dtype=np.float64) for k in mods}
    for m in mods.values():
        m._cap_z, m._last_z = True, None
    try:
        for txt in samples:
            if len(ids := _enc(tok, txt)[:512]) >= 2:
                model(mx.array([ids], dtype=mx.int32))
                mx.eval(*(m._last_z for m in mods.values() if m._last_z is not None))
                for k, m in mods.items():
                    if m._last_z is not None:
                        grams[k], m._last_z = grams[k] + (z_np := np.asarray(m._last_z, dtype=np.float64)).T @ z_np, None
        p_nps = {k: compute_col_norm_projector_np(grams[k]) for k in mods}
    finally:
        for m in mods.values():
            m._cap_z, m._last_z = False, None
    projs = {k: mx.array(p_np, dtype=mx.float32) for k, p_np in p_nps.items()}
    if save and pz_p is not None:
        pz_p.parent.mkdir(parents=True, exist_ok=True)
        mx.save_safetensors(str(pz_p), {k.removeprefix(_PEFT_PREFIX): v for k, v in projs.items()}, metadata={"a0_sha256": _a0_sha256(mx, mods)})
    return projs, {**meta, "loaded_from_cache": False, "num_modules": len(projs), "anchors_used": len(samples), "mean_null_frac": round(sum(float(np.trace(p)) / max(1, p.shape[0]) for p in p_nps.values()) / max(1, len(p_nps)), 4)}
def _setup_arm_f(model: Any, mods: Mapping[str, Any], tok: Any, anchors: Sequence[str], cfg: ArenaCoreConfig, lr: float, steps: int, *, pz_p: Path | None = None) -> tuple[Any, dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    mx, _, optim, _, _ = _mlx()
    projs, meta = _load_or_calibrate_pz(model, mods, tok, anchors, cfg, pz_p=pz_p, save=False)
    mx.eval(list((init_b := {k: m.lora_b.astype(mx.float32) for k, m in mods.items()}).values()))
    n, w = (nt := max(1, int(steps))), min(max(1, int(round(0.10 * nt))), max(1, nt - 1))
    sched: Any = float(lr) if n <= 1 else (optim.join_schedules([optim.linear_schedule(float(lr) / w, float(lr), w - 1), optim.cosine_decay(float(lr), max(1, n - w), end=float(lr) * 0.50)], [w - 1]) if w > 1 else optim.cosine_decay(float(lr), max(1, n - 1), end=float(lr) * 0.50))
    return optim.AdamW(learning_rate=sched, weight_decay=0.0, bias_correction=True), projs, init_b, dict(init_b), meta
def _arm_f_step(model: Any, mods: Mapping[str, Any], opt: Any, grads: Any, projs: Mapping[str, Any], pb: dict[str, Any]) -> tuple[float, float, float]:
    mx, _, optim, mxu, _ = _mlx()
    g_nd, s_nd = [], []
    if projs:
        pf = []
        for k, g in mxu.tree_flatten(grads):
            if k.endswith(".lora_b") and (p_z := projs.get(k[:-7])) is not None:
                g_nd.append((mx.sqrt(mx.sum((pg := (g32 := g.astype(mx.float32)) @ p_z) ** 2)), mx.sqrt(mx.sum(g32 * g32))))
                g = pg.astype(g.dtype)
            pf.append((k, g))
        grads = mxu.tree_unflatten(pf)
    opt.update(model, (cg := optim.clip_grad_norm(grads, 1.0))[0])
    for k, mod in mods.items():
        if (p_z := projs.get(k)) is not None:
            s_nd.append((mx.sqrt(mx.sum(((sd := (w := mod.lora_b.astype(mx.float32)) - pb[k]) @ p_z) ** 2)), mx.sqrt(mx.sum(sd * sd))))
            mod.lora_b = pb[k] = w @ p_z
    gp, sp = (mx.stack([x[0] for x in g_nd]), mx.stack([x[1] for x in g_nd])) if g_nd else None, (mx.stack([x[0] for x in s_nd]), mx.stack([x[1] for x in s_nd])) if s_nd else None
    mx.eval(model.parameters(), opt.state, cg[1], *(gp or ()), *(sp or ()))
    gr, sr = (round(sum(rs) / len(rs), 4) if (rs := [float(n) / float(d) for n, d in zip(np.asarray(pr[0], dtype=np.float64), np.asarray(pr[1], dtype=np.float64), strict=True) if float(d) > 1e-12] if pr else []) else 1.0 for pr in (gp, sp))
    return gr, sr, float(cg[1].item())
def _encode_bank(tok: Any, rows: Sequence[Mapping[str, Any]], max_len: int) -> list[tuple[list[int], int]]:
    eos = [int(eid)] if (eid := getattr(tok, "eos_token_id", None)) is not None else []
    return [(full, len(p)) for r in rows if (p := _enc(tok, format_lean_prompt(str(r["theorem_header"])), add_special=True)) and len(full := (p + _enc(tok, "\n".join("  " + ln if ln.strip() else "" for ln in str(r["proof_body"]).splitlines()) + "\n```", add_special=False) + eos)[:max_len]) - len(p) >= 2]
def _fmt_chat(tok: Any, p: str) -> str:
    try:
        return str(tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, enable_thinking=False))
    except TypeError:
        return str(tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True))
def _run_mlx_gen_worker(in_json: Path, out_json: Path) -> None:
    mx, _, _, _, mlx_lm = _mlx()
    make_sampler, bg_cls, req = importlib.import_module("mlx_lm.sample_utils").make_sampler, getattr(importlib.import_module("mlx_lm.generate"), "BatchGenerator", None), json.loads(in_json.read_text(encoding="utf-8"))
    model, tok, _, ad = _load_bf16(req["model_path"], req.get("lora_path"))
    default_lora, mods = (str(ad) if ad is not None else None), (_attach_lora(model, ad_dir=ad) if ad is not None else {})
    loaded_lora, has_chat, bos, all_out = default_lora, bool(hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None)), getattr(tok, "bos_token", None), []
    eos_ids = set(getattr(tok, "eos_token_ids", None) or ([tok.eos_token_id] if getattr(tok, "eos_token_id", None) is not None else []))
    for job_i, job in enumerate(req["jobs"]):
        if not (raw_p := job["prompts"]):
            all_out.append([])
            continue
        if (j_lora := str(lp) if (lp := job.get("lora_path", default_lora)) else None) is not None and j_lora != loaded_lora:
            mods, loaded_lora = _attach_lora(model, ad_dir=Path(j_lora)), j_lora
        for m in mods.values():
            m._active = j_lora is not None
        fmt = [_fmt_chat(tok, p) for p in raw_p] if (use_chat := bool(job.get("use_chat_template", False)) and has_chat) else list(raw_p)
        stops = list(job["stop"]) if job.get("stop") is not None else (["```", "\n### Question:", "\n### Instruction:", "<|EOT|>"] if (not use_chat and all("```lean4\n" in p and p.count("```") % 2 == 1 for p in raw_p)) else ["\n### Question:", "\n### Instruction:", "<|EOT|>"])
        stop_seqs = [[int(e)] for e in sorted(eos_ids)] + [s_ids for s in (*stops, *(["\n```", "```\n"] if "```" in stops else [])) if (s_ids := _enc(tok, s, add_special=False))]
        n_s, temp, max_tok = int(job.get("n_samples", 1)), float(job.get("temperature", 0.0)), int(job.get("max_tokens", 1536))
        mx.random.seed(int(job.get("seed", 42)))
        sampler = make_sampler(temp=temp, top_p=float(job.get("top_p", 1.0)) if temp > 0.0 else 1.0)
        flat = sorted([(pi, si, txt, _enc(tok, txt, add_special=not (isinstance(bos, str) and bos and txt.startswith(bos)))) for pi, txt in enumerate(fmt) for si in range(n_s)], key=lambda x: (len(x[3]), x[0], x[1]))
        payload: list[list[dict[str, Any]]] = [[{} for _ in range(n_s)] for _ in range(len(fmt))]
        if callable(bg_cls):
            args = getattr(model, "args", None)
            n_l, n_h = int(getattr(args, "num_hidden_layers", 30) or 30), int(getattr(args, "num_attention_heads", 32) or 32)
            n_kv = int(getattr(args, "num_key_value_heads", n_h) or n_h)
            hd = int(getattr(args, "head_dim", None) or (int(getattr(args, "hidden_size", 4096) or 4096) // max(1, n_h)) or 128)
            kv_bpt, l_worst = max(1, n_l * 2 * n_kv * hd * 2), max((len(c[3]) for c in flat), default=256) + max_tok + 256
            comp_bs = max(4, min(20, (15 << 30) // max(1, l_worst * kv_bpt)))
            gen, resps, r = bg_cls(model, max_tokens=max_tok, stop_tokens=stop_seqs, sampler=sampler, completion_batch_size=comp_bs, prefill_batch_size=min(4, comp_bs), prefill_step_size=512), None, None
            try:
                if callable(getattr(mx, "set_wired_limit", None)):
                    rec, env_b = int((mx.device_info() if callable(getattr(mx, "device_info", None)) else {}).get("max_recommended_working_set_size") or 0), 0
                    with suppress(ValueError, OverflowError):
                        if math.isfinite(ev := float((os.environ.get("NULLSPACE_LORA_MLX_WIRED_LIMIT_GB") or "").strip() or 0.0)) and ev > 0.0:
                            env_b = int(ev * (1 << 30))
                    if (w_cap := min(rec, env_b) if (rec and env_b > 0) else (rec or env_b)) > 0:
                        mx.set_wired_limit(int(w_cap * 0.85))
                if callable(getattr(mx, "reset_peak_memory", None)):
                    with suppress(Exception):
                        mx.reset_peak_memory()
                uids = gen.insert([c[3] for c in flat], [max_tok] * len(flat))
                toks_by_uid, fin_by_uid, step_i, clear_next = {u: [] for u in uids}, {}, 0, False
                while (resps := gen.next_generated()):
                    step_i, fin_any = step_i + 1, False
                    for r in resps:
                        if r.finish_reason is None or r.finish_reason == "length" or (r.finish_reason == "stop" and int(r.token) not in eos_ids):
                            toks_by_uid[r.uid].append(int(r.token))
                        if r.finish_reason is not None:
                            fin_by_uid[r.uid], fin_any = str(r.finish_reason), True
                    resps = r = None
                    if (clear_next or step_i % 64 == 0) and callable(cc := getattr(mx, "clear_cache", None)):
                        cc()
                    clear_next = fin_any
            finally:
                with suppress(Exception):
                    gen.close()
                gen = resps = r = None
            for (pi, si, _, _), uid in zip(flat, uids, strict=True):
                txt, hit = _apply_stop_seqs(_dec_skip_special(tok, toks_by_uid[uid]), stops, include_fence="```" in stops)
                payload[pi][si] = {"text": txt, "tokens": len(_enc(tok, txt, add_special=False)) if txt else 0, "finish_reason": "stop" if hit else (fin_by_uid.get(uid) or "stop")}
            del uids, toks_by_uid, fin_by_uid, flat
            _clear_cache(mx)
            with suppress(Exception):
                if callable(gp := getattr(mx, "get_peak_memory", None)) and callable(ga := getattr(mx, "get_active_memory", None)) and callable(gc_m := getattr(mx, "get_cache_memory", None)):
                    print(f"[mlx-gen] job={job_i} bs={comp_bs} l_worst={l_worst} peak={gp() / (1 << 30):.2f}GiB active={ga() / (1 << 30):.2f}GiB cache={gc_m() / (1 << 30):.2f}GiB", flush=True)
        else:
            for pi, si, pt, _ in flat:
                txt, hit = _apply_stop_seqs(rt := str(mlx_lm.generate(model, tok, prompt=pt, max_tokens=max_tok, sampler=sampler, verbose=False)), stops, include_fence="```" in stops)
                payload[pi][si] = {"text": txt, "tokens": len(_enc(tok, txt, add_special=False)) if txt else 0, "finish_reason": "stop" if hit else ("length" if rt and len(_enc(tok, rt, add_special=False)) >= max_tok else "stop")}
            del flat
            _clear_cache(mx)
        all_out.append(payload)
    out_json.write_text(json.dumps(all_out, ensure_ascii=False), encoding="utf-8")
def _run_mlx_train_worker(in_json: Path, out_json: Path) -> None:
    mx, nn, _, mxu, _ = _mlx()
    op, p, ga, cfg = str((req := json.loads(in_json.read_text(encoding="utf-8")))["op"]), dict(req["payload"]), 4, ArenaCoreConfig(**req["payload"]["cfg"])
    if op == "init_basis_pz":
        basis_dir, pz_path = Path(p["basis_adapter_dir"]), Path(p["pz_cache_path"])
        model, tok, base_ref, _ = _load_bf16(p["base_model_path"], str(basis_dir) if (existed := (basis_dir / "adapter_model.safetensors").is_file()) else None)
        mods = _attach_lora(model, rank=cfg.lora_rank, scale=2.0, seed=int(cfg.seed), ad_dir=basis_dir if existed else None, reset=not existed)
        basis_sha = sha256_file(basis_dir / "adapter_model.safetensors") if existed else _save_peft(mods, base_ref, basis_dir, cfg.lora_rank, 2.0)
        if not existed and pz_path.is_file():
            pz_path.unlink()
        a0_sha, (_, af) = _a0_sha256(mx, mods), _load_or_calibrate_pz(model, mods, tok, p.get("anchor_texts") or [], cfg, pz_p=pz_path, save=True)
        pz_ok = bool(cfg.use_arm_f and pz_path.is_file())
        out_json.write_text(json.dumps({"basis_adapter_dir": str(basis_dir), "basis_adapter_sha256": basis_sha, "a0_sha256": a0_sha, "arm_f_pz_path": str(pz_path) if pz_ok else None, "arm_f_pz_sha256": sha256_file(pz_path) if pz_ok else "", "arm_f": af}, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        return _clear_cache(mx)
    if op == "eval_anchor_kl":
        model, tok, _, ad = _load_bf16(p["base_model_path"], p.get("adapter_dir"))
        mods, kl_sum, n0_sum, n1_sum, tok_cnt, n_eval, per_kls = (_attach_lora(model, rank=cfg.lora_rank, scale=2.0, seed=int(cfg.seed), ad_dir=ad) if ad is not None else {}), 0.0, 0.0, 0.0, 0, 0, []
        for txt in p.get("anchor_texts") or []:
            if len(ids := _enc(tok, str(txt), add_special=True)[:512]) < 2:
                continue
            inp, tgt = mx.array([ids], dtype=mx.int32), mx.array(ids[1:], dtype=mx.int32)[:, None]
            for m in mods.values():
                m._active = False
            lp0 = _seq_lp(mx, model, inp, 0)
            mx.eval(lp0)
            for m in mods.values():
                m._active = True
            lp1 = _seq_lp(mx, model, inp, 0)
            mx.eval(*(t := (mx.sum(mx.exp(lp0) * (lp0 - lp1)), -mx.sum(mx.take_along_axis(lp0, tgt, axis=-1)), -mx.sum(mx.take_along_axis(lp1, tgt, axis=-1)))))
            a_kl, n_t = float(t[0].item()), len(ids) - 1
            per_kls.append(max(0.0, a_kl / float(n_t)))
            kl_sum, n0_sum, n1_sum, tok_cnt, n_eval = kl_sum + a_kl, n0_sum + float(t[1].item()), n1_sum + float(t[2].item()), tok_cnt + n_t, n_eval + 1
        out_json.write_text(json.dumps({"anchor_kl_vs_gen0": round(max(0.0, kl_sum / float(tok_cnt)) if tok_cnt else 0.0, 6), "anchor_nll_delta": round((n1_sum - n0_sum) / float(tok_cnt) if tok_cnt else 0.0, 6), "anchors_evaluated": n_eval, "per_anchor_kl": [round(x, 6) for x in per_kls]}, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        return _clear_cache(mx)
    ad_out, init_ad_raw, pz_p = Path(p["adapter_out_dir"]), p.get("init_adapter_dir") or p.get("init_adapter_path"), (Path(p["pz_cache_path"]) if p.get("pz_cache_path") else None)
    if op == "dr_grpo_update" and not [i for i, r in enumerate(p["grouped_rewards"]) if 0.0 < sum(r) < float(len(r))] and init_ad_raw and (Path(init_ad_raw) / "adapter_model.safetensors").is_file():
        if ad_out.resolve() != Path(init_ad_raw).resolve():
            shutil.copytree(init_ad_raw, ad_out, dirs_exist_ok=True)
        w_f = ad_out / "adapter_model.safetensors"
        tot_b = round(math.sqrt(max(0.0, sum(float(mx.sum(v.astype(mx.float32) ** 2).item()) for k, v in mx.load(str(w_f)).items() if "lora_B" in k))), 6)
        out_json.write_text(json.dumps({"primitive": "dr_grpo", "prompts_sampled": len(p["prompts"]), "active_groups": 0, "steps": 0, "start_loss": 0.0, "end_loss": 0.0, "mean_pg_loss": 0.0, "mean_grad_norm": 0.0, "clip_frac": 0.0, "start_kl": 0.0, "end_kl": 0.0, "mean_kl": 0.0, "max_kl": 0.0, "kl_clamp_frac": 0.0, "delta_b_l2": 0.0, "total_b_l2": tot_b, "arm_f_mean_grad_retained": 1.0, "arm_f_mean_retained": 1.0, "adapter_sha256": sha256_file(w_f), "adapter_dir": str(ad_out), "merged_dir": str(ad_out)}, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        return
    model, tok, base_ref, ad = _load_bf16(p.get("base_model_path") or p["init_model_path"], init_ad_raw)
    if op == "bank_rest_em":
        if not (enc := _encode_bank(tok, list(p["bank_rows"])[:512], cfg.max_new_tokens + 512)):
            raise RuntimeError("Cannot run train_bank_rest_em on empty ProofBank.")
        use_dft, rng = bool(getattr(cfg, "use_dft", cfg.ablation != "ce_sft")), random.Random(int(p["branch_seed"]))
        enc, mods, steps = rng.sample(enc, len(enc)), _attach_lora(model, rank=cfg.lora_rank, scale=2.0, seed=int(p["branch_seed"]), ad_dir=ad), min(int(p.get("max_steps", 128)), max(1 if len(enc) < 4 else 32, math.ceil(len(enc) / ga)))
        opt, projs, init_b, pb, af = _setup_arm_f(model, mods, tok, p["anchor_texts"], cfg, float(cfg.lr) * 0.4, steps, pz_p=pz_p)
        _enable_grad_checkpoint(model)
        vag, losses, rets, cur = nn.value_and_grad(model, lambda m, inp, pl: -mx.mean((glp := _gold_lp(mx, m, inp, pl)) * (mx.clip(mx.exp(mx.stop_gradient(glp)) ** 0.5, 0.20, 1.0) if use_dft else 1.0)) / float(ga)), [], [], 0
        for _ in range(steps):
            ag, sl = None, 0.0
            for _ in range(ga):
                val, g = (rng.shuffle(enc) if cur > 0 and cur % len(enc) == 0 else None) or vag(model, mx.array([enc[cur % len(enc)][0]], dtype=mx.int32), enc[cur % len(enc)][1])
                mx.eval(val, ag := g if ag is None else mxu.tree_map(lambda a, b: a + b, ag, g))
                cur, sl = cur + 1, sl + float(val.item())
            rets.append(_arm_f_step(model, mods, opt, ag, projs, pb))
            ag = g = None
            _clear_cache(mx)
            losses.append(sl)
        res = {"primitive": "bank_rest_em", "use_dft": use_dft, "steps": len(losses), "start_loss": round(losses[0], 4) if losses else 0.0, "end_loss": round(losses[-1], 4) if losses else 0.0, "mean_loss": _mean(losses, 0.0), "mean_grad_norm": _mean([r[2] for r in rets], 0.0, 5), "delta_b_l2": _lora_b_delta_l2(mx, mods, init_b), "total_b_l2": _lora_b_delta_l2(mx, mods, None), "arm_f_mean_grad_retained": _mean([r[0] for r in rets]), "arm_f_mean_retained": _mean([r[1] for r in rets]), "arm_f": af}
    elif op == "dr_grpo_update":
        from nullspace_lora.train import compute_dr_grpo_advantages
        prompts, rollouts, g_rews, ref_ad = p["prompts"], p["rollouts"], p["grouped_rewards"], (Path(p["ref_adapter_dir"]) if p.get("ref_adapter_dir") else None)
        gs, active, same_ref, eos_id, raw_groups = (len(g_rews[0]) if g_rews else 8), [i for i, r in enumerate(g_rews) if 0.0 < sum(r) < float(len(r))], (ref_ad is None and ad is None) or (ref_ad is not None and ad is not None and ref_ad.resolve() == ad.resolve()), getattr(tok, "eos_token_id", None), []
        for pi in active:
            valid: list[tuple[list[int], np.ndarray, float, float]] = []
            for ro, rew in (zip(rollouts[pi], g_rews[pi], strict=False) if (p_ids := _enc(tok, prompts[pi], add_special=True)) else ()):
                c_ids = _enc(tok, str(ro["text"]), add_special=False) + ([int(eos_id)] if (add_eos := str(ro.get("finish_reason") or "") == "stop" and eos_id is not None) else [])
                if (comp_len := len(full := (p_ids + c_ids)[: cfg.max_new_tokens + 512]) - len(p_ids)) >= 2:
                    mask = np.ones((comp_len,), dtype=np.float32)
                    if float(rew) <= 0.0 and add_eos and eos_id is not None and full[-1] == int(eos_id) and mask.size > 1:
                        mask[-1] = 0.0
                    if (n_tok := float(mask.sum())) >= 1.0:
                        valid.append((full, mask, float(rew), n_tok))
            if (v_rews := [r for _, _, r, _ in valid]) and 0.0 < sum(v_rews) < float(len(v_rews)) and (items := [(mx.array([full], dtype=mx.int32), len(p_ids), mx.array(mk), float(adv), max(64.0, nt) if rew > 0.0 else max(128.0, nt), nt, float(mk.size)) for (full, mk, rew, nt), adv in zip(valid, compute_dr_grpo_advantages(v_rews), strict=True) if abs(adv) >= 1e-8]):
                raw_groups.append(items)
        ref_lps: list[list[Any]] = []
        if raw_groups and not same_ref:
            if ref_ad is not None:
                _attach_lora(model, rank=cfg.lora_rank, scale=2.0, seed=int(p["branch_seed"]), ad_dir=ref_ad)
            ref_lps = [[(mx.eval(rlp := _gold_lp(mx, model, inp, pl)), rlp)[1] for inp, pl, *_ in grp] for grp in raw_groups]
        mods = _attach_lora(model, rank=cfg.lora_rank, scale=2.0, seed=int(p["branch_seed"]), ad_dir=ad, reset=(ad is None))
        prepared = [[(inp, pl, olp := (mx.eval(o := _gold_lp(mx, model, inp, pl)), o)[1], olp if same_ref else ref_lps[g_i][m_i], mk, adv, dn, n_mk, n_fl) for m_i, (inp, pl, mk, adv, dn, n_mk, n_fl) in enumerate(grp)] for g_i, grp in enumerate(raw_groups)]
        del raw_groups, ref_lps
        _clear_cache(mx)
        ord_g = random.Random(int(p["branch_seed"])).sample(range(len(prepared)), len(prepared))
        chunks = [[prepared[j] for j in ord_g[i : i + ga]] for i in range(0, len(ord_g), ga)]
        opt, projs, init_b, pb, _ = _setup_arm_f(model, mods, tok, p["anchor_texts"] if chunks else [], cfg, float(cfg.lr), max(1, len(chunks)), pz_p=pz_p)
        _enable_grad_checkpoint(model)
        def _grpo_loss(m: Any, inp: Any, pl: int, olp: Any, rlp: Any, mk: Any, adv: float, dn: float, sc: float) -> tuple[Any, tuple[Any, Any, Any, Any]]:
            rat, lra = mx.exp(mx.clip((plp := _gold_lp(mx, m, inp, pl)) - olp, -4.0, 4.0)), mx.clip(dr := plp - rlp, -4.0, 4.0)
            pg_t, kl_t = -mx.sum(mx.minimum(rat * adv, mx.clip(rat, 0.8, 1.28) * adv) * mk) / dn, mx.mean(0.5 * lra * lra)
            return (pg_t + 0.01 * kl_t) / sc, (mx.stop_gradient(pg_t), mx.stop_gradient(kl_t), mx.stop_gradient(mx.sum(((rat > 1.28) if adv > 0.0 else (rat < 0.8)).astype(mx.float32) * mk)), mx.stop_gradient(mx.sum((mx.abs(dr) >= 4.0).astype(mx.float32))))
        vag, kls, s_kls, i_kls, s_losses, rets, pg_sum, cl_n, cl_d, kc_n, kc_d, pg_cnt = nn.value_and_grad(model, _grpo_loss), [], [], [], [], [], 0.0, 0.0, 0.0, 0.0, 0.0, 0
        for chunk in chunks:
            ag, sl, sc = None, 0.0, float(len(chunk) * gs)
            for grp in chunk:
                g_kl = 0.0
                for inp, pl, olp, rlp, mk, adv, dn, n_mk, n_fl in grp:
                    (val, (pg_v, kl_v, ct_v, kc_v)), g = vag(model, inp, pl, olp, rlp, mk, adv, dn, sc)
                    mx.eval(val, pg_v, kl_v, ct_v, kc_v, ag := g if ag is None else mxu.tree_map(lambda a, b: a + b, ag, g))
                    i_kls.append(ik := float(kl_v.item()))
                    sl, g_kl, pg_sum, pg_cnt, cl_n, cl_d, kc_n, kc_d = sl + float(val.item()), g_kl + ik, pg_sum + float(pg_v.item()), pg_cnt + 1, cl_n + float(ct_v.item()), cl_d + n_mk, kc_n + float(kc_v.item()), kc_d + n_fl
                kls.append(g_kl / float(len(grp)))
            s_kls.append(sum(kls[-len(chunk) :]) / float(len(chunk)))
            rets.append(_arm_f_step(model, mods, opt, ag, projs, pb))
            ag = g = None
            _clear_cache(mx)
            s_losses.append(sl)
        res = {"primitive": "dr_grpo", "prompts_sampled": len(prompts), "active_groups": len(prepared), "steps": len(chunks), "start_loss": round(s_losses[0], 4) if s_losses else 0.0, "end_loss": round(s_losses[-1], 4) if s_losses else 0.0, "mean_pg_loss": round(pg_sum / float(pg_cnt), 5) if pg_cnt else 0.0, "mean_grad_norm": _mean([r[2] for r in rets], 0.0, 5), "clip_frac": round(cl_n / cl_d, 5) if cl_d > 0.0 else 0.0, "start_kl": round(s_kls[0], 5) if s_kls else 0.0, "end_kl": round(s_kls[-1], 5) if s_kls else 0.0, "mean_kl": _mean(kls, 0.0, 5), "max_kl": round(max(i_kls), 5) if i_kls else 0.0, "kl_clamp_frac": round(kc_n / kc_d, 5) if kc_d > 0.0 else 0.0, "delta_b_l2": _lora_b_delta_l2(mx, mods, init_b), "total_b_l2": _lora_b_delta_l2(mx, mods, None), "arm_f_mean_grad_retained": _mean([r[0] for r in rets]), "arm_f_mean_retained": _mean([r[1] for r in rets])}
    else:
        raise ValueError(f"Unknown MLX train op: {op!r}")
    res.update({"adapter_sha256": _save_peft(mods, base_ref, ad_out, cfg.lora_rank, 2.0), "adapter_dir": str(ad_out), "merged_dir": str(p.get("merged_out_dir") or ad_out)})
    _clear_cache(mx)
    out_json.write_text(json.dumps(res, ensure_ascii=False, allow_nan=False), encoding="utf-8")
if __name__ == "__main__" and len(sys.argv) == 4:
    {"_mlx_gen_worker": _run_mlx_gen_worker, "_mlx_train_worker": _run_mlx_train_worker}[sys.argv[1]](Path(sys.argv[2]), Path(sys.argv[3]))
