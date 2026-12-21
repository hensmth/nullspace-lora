"""Pure PyTorch BF16 + Unmerged FP32 PEFT LoRA training primitives (0 monkeypatches, 0 4-bit)."""

from __future__ import annotations

import gc
import json
import math
import random
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from nullspace_lora.config import ArenaCoreConfig, format_lean_prompt, sha256_file
from nullspace_lora.eval_gate import _has_loop_collapse
from nullspace_lora.miner import ProofBank, _proof_bucket, generate_vllm_bf16, minimize_proof_stage_a
from nullspace_lora.verifier import LeanVerifierPool, make_provenance_record

LORA_TARGET_MODULES: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
def cosine_lr_multiplier(step: int, total_steps: int, *, warmup_frac: float = 0.10, min_lr_ratio: float = 0.50) -> float:
    """Cosine decay multiplier (`1.0 -> min_lr_ratio`) with `warmup_frac` linear warmup."""
    if (n_total := max(1, int(total_steps))) <= 1:
        return 1.0
    warmup = min(max(1, int(round(float(warmup_frac) * n_total))), n_total - 1)
    if (s := max(0, int(step))) < warmup:
        return float(s + 1) / float(warmup)
    progress = min(1.0, float(s - (warmup - 1)) / float(max(1, n_total - warmup)))
    return float(min_lr_ratio) + (1.0 - float(min_lr_ratio)) * 0.5 * (1.0 + math.cos(math.pi * progress))
def compute_dft_token_weights(token_logprobs: Any, *, gamma: float = 0.5, floor: float = 0.20) -> Any:
    """Floored tempered DFT token weights `clamp(sg(p)^gamma, floor, 1.0)`."""
    import torch
    return torch.clamp(torch.exp(token_logprobs.detach().to(torch.float32)).pow(float(gamma)), min=float(floor), max=1.0)
def compute_dr_grpo_advantages(rewards: Sequence[float]) -> list[float]:
    """Plain Dr.GRPO group-centered advantage `r_i - mean(r)` (zero std-division distortion)."""
    return [] if not rewards else [float(r) - (sum(rewards) / float(len(rewards))) for r in rewards]
def compute_dr_grpo_loss_terms(
    pol_lp: Any, old_lp: Any, ref_lp: Any, *, advantage: float, reward: float,
    has_trailing_eos: bool = False, beta_kl: float = 0.01, len_norm_cap: float = 0.0,
    clip_eps_low: float = 0.2, clip_eps_high: float = 0.28, clip_eps: float | None = None,
) -> tuple[Any, Any, float]:
    """DAPO-clipped asymmetric-denom Dr.GRPO PG loss (guarded `fail_eos_mask`) + unmasked k2 KL."""
    import torch
    if (full_n_tok := float(pol_lp.numel())) < 1.0:
        return (z := pol_lp.sum() * 0.0), z, 0.0
    mask = torch.ones_like(pol_lp)
    if float(reward) <= 0.0 and has_trailing_eos and mask.shape[-1] > 1:
        mask = mask.clone()
        mask[..., -1] = 0.0
    if (n_tok := float(mask.sum().item())) < 1.0:
        return (z := pol_lp.sum() * 0.0), z, 0.0
    cap, adv = float(len_norm_cap), float(advantage)
    denom = (max(cap, n_tok) if float(reward) > 0.0 else cap) if cap > 0.0 else (max(64.0, n_tok) if float(reward) > 0.0 else max(128.0, n_tok))
    eps_lo, eps_hi = (float(clip_eps), float(clip_eps)) if clip_eps is not None else (float(clip_eps_low), float(clip_eps_high))
    ratio = torch.exp((pol_lp - old_lp.detach()).clamp(-4.0, 4.0))
    pg_loss = -(torch.minimum(adv * ratio, adv * ratio.clamp(1.0 - eps_lo, 1.0 + eps_hi)) * mask).sum() / denom
    log_ratio = (pol_lp - ref_lp.detach()).clamp(-4.0, 4.0)
    mean_kl_t = (0.5 * log_ratio * log_ratio).sum() / full_n_tok
    return pg_loss, float(beta_kl) * mean_kl_t, float(mean_kl_t.detach().item())
def _select_dr_grpo_prompts(
    frontier_rows: Sequence[Mapping[str, Any]] | None, seed_rows: Sequence[Mapping[str, Any]],
    banked_entries: Mapping[str, Mapping[str, Any]] | set[str], target_count: int, rng: random.Random,
    *, cooldown_hashes: set[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """3-tier rolling frontier selector: current frontier -> bank frontier -> 50/30/20 unseen explore."""
    counts = {"frontier": 0, "bank_frontier": 0, "unseen": 0, "banked_remainder": 0}
    if target_count <= 0:
        return [], counts
    banked_hashes = set(banked_entries.keys()) if isinstance(banked_entries, Mapping) else set(banked_entries)
    cool, seen = set(cooldown_hashes or ()), set()
    def _dedup(rows: Sequence[Mapping[str, Any]] | None) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for r in rng.sample(list(rows), len(rows)) if rows else []:
            if (k := str(r.get("statement_hash") or r.get("theorem_header") or "")) and k not in seen:
                seen.add(k)
                out.append(dict(r))
        return out
    def _interleave(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        b_m = [r for r in rows if str(r.get("source") or "") == "mil-human-exercises"]
        b_h = [r for r in rows if str(r.get("source") or "") != "mil-human-exercises" and (str(r.get("source") or "") == "frenzymath-herald-lean4" or str(r.get("domain") or "") == "undergrad")]
        b_o = [r for r in rows if str(r.get("source") or "") not in ("mil-human-exercises", "frenzymath-herald-lean4") and str(r.get("domain") or "") != "undergrad"]
        bks, idx, out = {"O": rng.sample(b_o, len(b_o)), "H": rng.sample(b_h, len(b_h)), "M": rng.sample(b_m, len(b_m))}, {"O": 0, "H": 0, "M": 0}, []
        while len(out) < len(rows):
            for t in ("O", "H", "O", "M", "O", "H", "O", "M", "O", "H"):
                if idx[t] < len(bks[t]):
                    out.append(bks[t][idx[t]])
                    idx[t] += 1
        return out
    tier1 = _dedup(frontier_rows)
    tier2 = _dedup([{"statement_hash": str(sh), **dict(ent)} for sh, ent in (banked_entries.items() if isinstance(banked_entries, Mapping) else ()) if isinstance(ent, Mapping) and ent.get("mine_pass_rate") is not None and 0.05 <= float(ent["mine_pass_rate"]) <= 0.65])
    unseen_raw, cooled_raw, banked_raw = [], [], []
    for row in seed_rows:
        if (k := str(row.get("statement_hash") or row.get("theorem_header") or "")) and k not in seen:
            seen.add(k)
            (banked_raw if k in banked_hashes else (cooled_raw if k in cool else unseen_raw)).append(dict(row))
    unseen, cooled_unseen = _interleave(unseen_raw), _interleave(cooled_raw)
    banked_rem = rng.sample(banked_raw, len(banked_raw)) if banked_raw else []
    unseen_res = min(max(24, target_count // 2) if target_count >= 64 else min(12, target_count // 5), len(unseen))
    frontier_budget, chosen = max(0, target_count - unseen_res), []
    for name, pool, cap in (("frontier", tier1, frontier_budget), ("bank_frontier", tier2, frontier_budget), ("unseen", unseen, target_count), ("unseen", cooled_unseen, target_count), ("banked_remainder", banked_rem, target_count)):
        take = min(len(pool), max(0, cap - len(chosen)))
        chosen.extend(pool[:take])
        counts[name] += take
    return chosen, counts
def _run_train_subprocess(op: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Run a BF16 training op in a clean child process (MLX on Apple Silicon, CUDA otherwise)."""
    from nullspace_lora.backend_mlx import is_apple_silicon, run_mlx_train_subprocess
    if is_apple_silicon():
        return run_mlx_train_subprocess(op, payload)
    with tempfile.TemporaryDirectory(prefix=f"nullspace_lora_{op}_") as tmp:
        in_p, out_p = Path(tmp) / "in.json", Path(tmp) / "out.json"
        in_p.write_text(json.dumps({"op": op, "payload": payload}, ensure_ascii=False), encoding="utf-8")
        subprocess.run([sys.executable, "-m", "nullspace_lora.train", "_train_worker", str(in_p), str(out_p)], check=True)
        return json.loads(out_p.read_text(encoding="utf-8"))
def materialize_gen0_basis_and_pz(*, base_model_path: str, anchor_texts: Sequence[str], basis_adapter_dir: Path, pz_cache_path: Path, cfg: ArenaCoreConfig) -> dict[str, Any]:
    """Create immutable `gen_000_basis_adapter` (`B=0`, frozen `A_0`) and calibrate `gen-0` `P_z` once."""
    return _run_train_subprocess("init_basis_pz", {"base_model_path": base_model_path, "anchor_texts": list(anchor_texts), "basis_adapter_dir": str(basis_adapter_dir), "pz_cache_path": str(pz_cache_path), "cfg": cfg.to_dict()})
def train_bank_rest_em(*, base_model_path: str, bank_rows: Sequence[Mapping[str, Any]], anchor_texts: Sequence[str], adapter_out_dir: Path, cfg: ArenaCoreConfig, branch_seed: int, max_steps: int = 128, init_adapter_dir: Path | None = None, pz_cache_path: Path | None = None) -> dict[str, Any]:
    """Primitive 1: 1-epoch floored-DFT (or CE) `ReST^EM` + cached `gen-0` `Arm-F` on frozen `A_0`."""
    return _run_train_subprocess("bank_rest_em", {"base_model_path": base_model_path, "bank_rows": [dict(r) for r in bank_rows], "anchor_texts": list(anchor_texts), "adapter_out_dir": str(adapter_out_dir), "init_adapter_dir": str(init_adapter_dir) if init_adapter_dir else None, "pz_cache_path": str(pz_cache_path) if pz_cache_path else None, "cfg": cfg.to_dict(), "branch_seed": int(branch_seed), "max_steps": int(max_steps)})
def train_dr_grpo(
    *, base_model_path: str, init_adapter_dir: Path | None, init_adapter_sha256: str,
    seed_rows: Sequence[Mapping[str, Any]], anchor_texts: Sequence[str], bank: ProofBank,
    verifier: LeanVerifierPool, adapter_out_dir: Path, cfg: ArenaCoreConfig, round_index: int,
    branch_seed: int, generation: int, git_sha: str, config_sha256: str,
    frontier_rows: Sequence[Mapping[str, Any]] | None = None, ref_adapter_dir: Path | None = None,
    pz_cache_path: Path | None = None, cooldown_hashes: set[str] | None = None, lean_version: str = "",
    seed_sha256: str = "", holdout_manifest_sha256: str = "", anchor_sha256: str = "", minimize_for_sft: bool = False,
    round_id_tag: str | None = None,
) -> dict[str, Any]:
    """Primitive 2: 1-epoch online DAPO `Dr.GRPO` (`k2` KL `beta=0.01`, `ref_lp=gen-k`)."""
    rng, group_size = random.Random(branch_seed), max(2, int(cfg.mine_k_samples))
    eff_target = min(len(seed_rows), max(int(cfg.grpo_steps), 128)) if (len(bank) < 32 and int(cfg.grpo_steps) >= 64) else int(cfg.grpo_steps)
    chosen, tier_counts = _select_dr_grpo_prompts(frontier_rows, seed_rows, bank.entries, eff_target, rng, cooldown_hashes=cooldown_hashes)
    prompts = [format_lean_prompt(str(r["theorem_header"])) for r in chosen]
    rollouts = generate_vllm_bf16(model_path=base_model_path, lora_path=str(init_adapter_dir) if init_adapter_dir else None, prompts=prompts, n_samples=group_size, temperature=1.0, top_p=1.0, max_tokens=cfg.max_new_tokens, seed=branch_seed, max_lora_rank=cfg.lora_rank) if prompts else []
    pairs = [(str(chosen[p_i]["theorem_header"]), str(o["text"])) for p_i, outs in enumerate(rollouts) for o in outs]
    flat_idx = [(p_i, g_i) for p_i, outs in enumerate(rollouts) for g_i in range(len(outs))]
    grouped_rewards, best_per_prompt, fail_loops = [[0.0] * group_size for _ in range(len(chosen))], {}, 0
    for (p_i, g_i), vr in zip(flat_idx, verifier.verify_batch(pairs) if pairs else [], strict=True):
        if vr.passed:
            grouped_rewards[p_i][g_i] = 1.0
            if (prev := best_per_prompt.get(p_i)) is None or len(vr.proof_body) < len(prev[0]):
                best_per_prompt[p_i] = (vr.proof_body, vr.axioms)
        elif _has_loop_collapse(str(rollouts[p_i][g_i].get("text") or "")):
            fail_loops += 1
    prev_rates = {sh: float(ent["mine_pass_rate"]) for sh, ent in bank.entries.items() if ent.get("mine_pass_rate") is not None}
    harvested, harvested_recs, rid = 0, [], round_id_tag or f"round-{round_index:03d}-grpo"
    for p_i, (best_body, best_axioms) in sorted(best_per_prompt.items()):
        row, hdr = chosen[p_i], str(chosen[p_i]["theorem_header"])
        pass_rate = round(float(sum(grouped_rewards[p_i])) / float(max(1, group_size)), 6)
        if minimize_for_sft:
            res_min = minimize_proof_stage_a(hdr, best_body, verifier, max_checks=6, initial_axioms=best_axioms)
            min_body, min_ax = res_min if isinstance(res_min, tuple) else (res_min, best_axioms)
            min_body = str(min_body)
            min_ax = best_axioms if (min_ax is None or (min_body == best_body and not min_ax and best_axioms)) else min_ax
        else:
            min_body, min_ax = best_body, best_axioms
        rec = make_provenance_record(stmt_hash=str(row["statement_hash"]), theorem_header=hdr, proof_body=min_body, generation=generation, round_id=rid, adapter_sha256=init_adapter_sha256, git_sha=git_sha, config_sha256=config_sha256, axioms=min_ax, source=str(row.get("source") or "arena_seed_v1"), lean_version=lean_version, seed_sha256=seed_sha256, holdout_manifest_sha256=holdout_manifest_sha256, anchor_sha256=anchor_sha256, mine_pass_rate=pass_rate)
        if bank.add_verified(rec):
            harvested += 1
            harvested_recs.append(rec)
    bank_dirty, upd_fn = harvested > 0, getattr(bank, "update_mine_pass_rate", None)
    for p_i, row in enumerate(chosen):
        if (sh := str(row.get("statement_hash") or "")) and sh in bank.entries:
            obs_rate = float(sum(grouped_rewards[p_i])) / float(max(1, group_size))
            new_rate = round(max(0.01, 0.5 * prev_rates[sh] + 0.5 * obs_rate) if sh in prev_rates else obs_rate, 6)
            if callable(upd_fn):
                upd_fn(sh, new_rate)
                bank_dirty = True
            elif bank.entries[sh].get("mine_pass_rate") != new_rate:
                bank.entries[sh]["mine_pass_rate"] = new_rate
                bank_dirty = True
    if bank_dirty:
        bank.save()
    total_rollouts = sum(len(outs) for outs in rollouts)
    trunc_frac = round(sum(1 for outs in rollouts for o in outs if str(o.get("finish_reason") or "") == "length") / float(total_rollouts), 5) if total_rollouts else 0.0
    loop_frac = round(fail_loops / float(total_rollouts), 5) if total_rollouts else 0.0
    single_tactic_frac, multistep_count = (round(sum(1 for r in harvested_recs if _proof_bucket(r) == "trivial") / float(len(harvested_recs)), 4) if harvested_recs else 0.0), sum(1 for r in harvested_recs if int(r.get("proof_lines") or 0) >= 3)
    zero_solve_hashes = [sh for row, rw in zip(chosen, grouped_rewards, strict=True) if (sh := str(row.get("statement_hash") or "")) and sum(rw) <= 0.0]
    frontier_hashes = [sh for row, rw in zip(chosen, grouped_rewards, strict=True) if (sh := str(row.get("statement_hash") or "")) and 0.0 < sum(rw) < float(len(rw))]
    res = _run_train_subprocess("dr_grpo_update", {"base_model_path": base_model_path, "init_adapter_dir": str(init_adapter_dir) if init_adapter_dir else None, "ref_adapter_dir": str(ref_adapter_dir) if ref_adapter_dir else None, "pz_cache_path": str(pz_cache_path) if pz_cache_path else None, "prompts": prompts, "rollouts": rollouts, "grouped_rewards": grouped_rewards, "anchor_texts": list(anchor_texts), "adapter_out_dir": str(adapter_out_dir), "cfg": cfg.to_dict(), "branch_seed": int(branch_seed)})
    res.update({"frontier_prompts_used": int(tier_counts["frontier"]), "bank_frontier_used": int(tier_counts["bank_frontier"]), "unseen_prompts_used": int(tier_counts["unseen"]), "harvested_to_bank": harvested, "single_tactic_frac": single_tactic_frac, "multistep_count": multistep_count, "zero_solve_hashes": zero_solve_hashes, "frontier_hashes": frontier_hashes, "train_trunc_frac": trunc_frac, "train_loop_frac": loop_frac})
    return res
def eval_heldout_anchor_kl(*, base_model_path: str, adapter_dir: Path | str | None, anchor_texts: Sequence[str], cfg: ArenaCoreConfig) -> dict[str, Any]:
    """Measure exact full-vocab forward KL & NLL delta vs gen-0 on held-out pure-NL anchors."""
    clean, k_x = [s for s in anchor_texts if s and s.strip()], max(0, int(cfg.arm_f_k_x))
    held = clean[k_x : k_x + 64] or clean[: min(32, len(clean))]
    if adapter_dir is None or not str(adapter_dir).strip() or not held:
        return {"anchor_kl_vs_gen0": 0.0, "anchor_nll_delta": 0.0, "anchors_evaluated": 0, "per_anchor_kl": []}
    return _run_train_subprocess("eval_anchor_kl", {"base_model_path": base_model_path, "adapter_dir": str(adapter_dir), "anchor_texts": held, "cfg": cfg.to_dict()})
def _mean_or(vals: Sequence[float], default: float = 1.0, ndigits: int = 4) -> float:
    return round(sum(vals) / len(vals), ndigits) if vals else default
def _clear_cuda() -> None:
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
def _enable_training_mode(model: Any) -> None:
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
def _load_bf16_model_and_tokenizer(model_path: str, *, for_training: bool = True) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("NullSpace-LoRA training requires native CUDA BF16 (RTX 5090 / L4 / A100).")
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa", trust_remote_code=True)
    model.config.use_cache = False
    if for_training:
        _enable_training_mode(model)
    return model, tok
def _ensure_lora_fp32(peft_model: Any) -> None:
    import torch
    for name, param in peft_model.named_parameters():
        if ("lora_A" in name or "lora_B" in name) and param.dtype != torch.float32:
            param.data = param.data.to(dtype=torch.float32)
def _attach_or_load_lora(base_model: Any, *, rank: int, init_adapter_dir: Path | None = None, freeze_a: bool = True) -> Any:
    from peft import LoraConfig, PeftModel, get_peft_model

    from nullspace_lora.arm_f import freeze_lora_a
    peft_model = PeftModel.from_pretrained(base_model, str(init_adapter_dir), is_trainable=True) if init_adapter_dir is not None else get_peft_model(base_model, LoraConfig(r=int(rank), lora_alpha=int(rank) * 2, lora_dropout=0.0, target_modules=list(LORA_TARGET_MODULES), bias="none", task_type="CAUSAL_LM"))
    _ensure_lora_fp32(peft_model)
    if freeze_a:
        freeze_lora_a(peft_model)
    return peft_model
def _save_adapter_fp32(peft_model: Any, adapter_out_dir: Path) -> str:
    """Save unmerged FP32 PEFT LoRA adapter cleanly and return its `adapter_sha256`."""
    _ensure_lora_fp32(peft_model)
    adapter_out_dir.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(adapter_out_dir), safe_serialization=True)
    return sha256_file(w) if (w := adapter_out_dir / "adapter_model.safetensors").is_file() else "unknown"
def _lora_b_delta_l2(peft_model: Any, init_b: Mapping[str, Any] | None = None) -> float:
    import torch
    sq = sum(float(torch.sum((p.detach().to(device="cpu", dtype=torch.float32) - (init_b[n] if init_b is not None else 0.0)) ** 2).item()) for n, p in peft_model.named_parameters() if "lora_B" in n and (init_b is None or n in init_b))
    return round(math.sqrt(max(0.0, sq)), 6)
def _lora_b_l2_from_file(w_file: Path) -> float:
    import torch
    from safetensors import safe_open
    with safe_open(str(w_file), framework="pt", device="cpu") as sf:
        return round(math.sqrt(max(0.0, sum(float(torch.sum(sf.get_tensor(k).float() ** 2).item()) for k in list(sf.keys()) if "lora_B" in k))), 6)
def _make_adamw_cosine(trainable: Sequence[Any], *, lr: float, total_steps: int) -> tuple[Any, Any]:
    import torch
    n_steps = max(1, int(total_steps))
    opt = torch.optim.AdamW(trainable, lr=float(lr), weight_decay=0.0)
    return opt, torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda s: cosine_lr_multiplier(s, n_steps))
def _setup_arm_f(peft_model: Any, tokenizer: Any, anchor_texts: Sequence[str], cfg: ArenaCoreConfig, *, calibrate: bool = True, pz_cache_path: Path | None = None, init_b: Mapping[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any]]:
    from nullspace_lora.arm_f import calibrate_arm_f_projectors, snapshot_lora_b
    projectors, meta = {}, {"enabled": cfg.use_arm_f}
    snap = init_b if init_b is not None else (snapshot_lora_b(peft_model) if cfg.use_arm_f else None)
    prev_b = {k: v.clone() for k, v in snap.items()} if (cfg.use_arm_f and snap is not None) else None
    has_cache = bool(pz_cache_path is not None and pz_cache_path.is_file())
    if cfg.use_arm_f and calibrate and (has_cache or anchor_texts):
        projectors, cal = calibrate_arm_f_projectors(peft_model, tokenizer, anchor_texts, k_x=cfg.arm_f_k_x, cache_path=pz_cache_path if has_cache else None)
        meta.update(cal)
    return projectors, prev_b, meta
def _step_with_arm_f(peft_model: Any, trainable: Sequence[Any], optimizer: Any, scheduler: Any, projectors: Mapping[str, Any], prev_b: dict[str, Any] | None, cfg: ArenaCoreConfig, grad_rets: list[float], step_rets: list[float], grad_norms: list[float]) -> None:
    import torch

    from nullspace_lora.arm_f import project_lora_b_grads, project_lora_b_step
    if cfg.use_arm_f and projectors:
        grad_rets.append(project_lora_b_grads(peft_model, projectors))
    gn = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
    grad_norms.append(float(gn.item() if hasattr(gn, "item") else gn))
    optimizer.step()
    scheduler.step()
    if cfg.use_arm_f and projectors:
        step_rets.append(project_lora_b_step(peft_model, projectors, baseline_b=None, prev_b=prev_b))
def _encode_prompt_ids(tokenizer: Any, prompt_text: str) -> list[int]:
    p_ids = list(tokenizer.encode(prompt_text, add_special_tokens=True))
    if (bos_id := getattr(tokenizer, "bos_token_id", None)) is not None:
        p_ids = [int(bos_id), *p_ids] if (not p_ids or p_ids[0] != int(bos_id)) else p_ids
        p_ids = p_ids[1:] if (len(p_ids) >= 2 and p_ids[0] == p_ids[1] == int(bos_id)) else p_ids
    return p_ids
def _encode_sft_example(tokenizer: Any, prompt_text: str, completion_text: str, *, max_len: int = 2048) -> tuple[Any, int] | None:
    import torch
    p_ids, eos_id = _encode_prompt_ids(tokenizer, prompt_text), getattr(tokenizer, "eos_token_id", None)
    c_ids = list(tokenizer.encode(completion_text, add_special_tokens=False)) + ([int(eos_id)] if eos_id is not None else [])
    full_ids = (p_ids + c_ids)[:max_len]
    prompt_len = min(len(p_ids), len(full_ids))
    return (torch.tensor([full_ids], dtype=torch.long), prompt_len) if (p_ids and c_ids and prompt_len >= 1 and len(full_ids) - prompt_len >= 2) else None
def _encode_bank_rows(tokenizer: Any, rows: Sequence[Mapping[str, Any]], *, max_len: int) -> list[tuple[Any, int]]:
    return [enc for r in rows if (enc := _encode_sft_example(tokenizer, format_lean_prompt(str(r["theorem_header"])), "\n".join("  " + ln if ln.strip() else "" for ln in str(r["proof_body"]).splitlines()) + "\n```", max_len=max_len)) is not None]
def _completion_token_logprobs(model: Any, input_ids: Any, prompt_len: int) -> Any:
    import torch
    import torch.nn.functional as F
    logits, targets = model(input_ids=input_ids).logits[:, prompt_len - 1 : -1, :].to(dtype=torch.float32), input_ids[:, prompt_len:]
    return -F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none").reshape(targets.shape)
def _init_basis_pz_impl(p: dict[str, Any]) -> dict[str, Any]:
    import torch

    from nullspace_lora.arm_f import calibrate_arm_f_projectors, compute_lora_a_sha256
    cfg, basis_dir, pz_path = ArenaCoreConfig(**p["cfg"]), Path(p["basis_adapter_dir"]), Path(p["pz_cache_path"])
    existed = (basis_dir / "adapter_model.safetensors").is_file()
    torch.manual_seed(int(cfg.seed))
    model, tokenizer = _load_bf16_model_and_tokenizer(p["base_model_path"], for_training=False)
    peft_model = _attach_or_load_lora(model, rank=cfg.lora_rank, init_adapter_dir=basis_dir if existed else None, freeze_a=True)
    if existed:
        basis_sha = sha256_file(basis_dir / "adapter_model.safetensors")
    else:
        for name, param in peft_model.named_parameters():
            if "lora_B" in name:
                param.data.zero_()
        basis_sha = _save_adapter_fp32(peft_model, basis_dir)
        if pz_path.is_file():
            pz_path.unlink()
    a0_sha, arm_f_meta, pz_out_path, pz_sha = compute_lora_a_sha256(peft_model), {"enabled": cfg.use_arm_f}, None, ""
    if cfg.use_arm_f and p.get("anchor_texts"):
        _, cal = calibrate_arm_f_projectors(peft_model, tokenizer, p["anchor_texts"], k_x=cfg.arm_f_k_x, cache_path=pz_path)
        arm_f_meta.update(cal)
        if pz_path.is_file():
            pz_out_path, pz_sha = str(pz_path), sha256_file(pz_path)
    del peft_model, model
    _clear_cuda()
    return {"basis_adapter_dir": str(basis_dir), "basis_adapter_sha256": basis_sha, "a0_sha256": a0_sha, "arm_f_pz_path": pz_out_path, "arm_f_pz_sha256": pz_sha, "arm_f": arm_f_meta}
def _train_bank_rest_em_impl(p: dict[str, Any]) -> dict[str, Any]:
    import torch

    from nullspace_lora.arm_f import snapshot_lora_b
    cfg, branch_seed = ArenaCoreConfig(**p["cfg"]), int(p["branch_seed"])
    use_dft, rng = bool(getattr(cfg, "use_dft", cfg.ablation != "ce_sft")), random.Random(branch_seed)
    torch.manual_seed(branch_seed)
    if not (rows := list(p["bank_rows"])[:512]):
        raise RuntimeError("Cannot run train_bank_rest_em on empty ProofBank.")
    model, tokenizer = _load_bf16_model_and_tokenizer(p["base_model_path"], for_training=True)
    init_ad, pz_p = (Path(p["init_adapter_dir"]) if p.get("init_adapter_dir") else None), (Path(p["pz_cache_path"]) if p.get("pz_cache_path") else None)
    peft_model = _attach_or_load_lora(model, rank=cfg.lora_rank, init_adapter_dir=init_ad, freeze_a=True)
    if not (encoded_rows := _encode_bank_rows(tokenizer, rows, max_len=cfg.max_new_tokens + 512)):
        raise RuntimeError("No encodable proofs found for train_bank_rest_em.")
    init_b = snapshot_lora_b(peft_model)
    projectors, prev_b, arm_f_meta = _setup_arm_f(peft_model, tokenizer, p["anchor_texts"], cfg, pz_cache_path=pz_p, init_b=init_b)
    trainable, grad_accum = [param for param in peft_model.parameters() if param.requires_grad], 4
    eff_steps = min(int(p.get("max_steps", 128)), max(1 if len(encoded_rows) < 4 else 32, math.ceil(len(encoded_rows) / grad_accum)))
    optimizer, scheduler = _make_adamw_cosine(trainable, lr=float(cfg.lr) * 0.4, total_steps=eff_steps)
    peft_model.train()
    losses, grad_rets, step_rets, grad_norms, order, cursor = [], [], [], [], list(range(len(encoded_rows))), 0
    rng.shuffle(order)
    for _step in range(eff_steps):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            if cursor >= len(order):
                rng.shuffle(order)
                cursor = 0
            inp_cpu, p_len = encoded_rows[order[cursor]]
            cursor += 1
            gold_lp = _completion_token_logprobs(peft_model, inp_cpu.to("cuda"), p_len)
            loss = (-(compute_dft_token_weights(gold_lp, gamma=0.5, floor=0.20) * gold_lp).mean() if use_dft else -gold_lp.mean()) / float(grad_accum)
            loss.backward()
            step_loss += float(loss.item())
        _step_with_arm_f(peft_model, trainable, optimizer, scheduler, projectors, prev_b, cfg, grad_rets, step_rets, grad_norms)
        losses.append(step_loss)
    delta_b_l2, total_b_l2, adapter_out_dir = _lora_b_delta_l2(peft_model, init_b), _lora_b_delta_l2(peft_model, None), Path(p["adapter_out_dir"])
    adapter_sha = _save_adapter_fp32(peft_model, adapter_out_dir)
    del peft_model, model, optimizer, scheduler
    _clear_cuda()
    return {"primitive": "bank_rest_em", "use_dft": use_dft, "steps": len(losses), "start_loss": round(losses[0], 4) if losses else 0.0, "end_loss": round(losses[-1], 4) if losses else 0.0, "mean_loss": _mean_or(losses, 0.0), "mean_grad_norm": _mean_or(grad_norms, 0.0, ndigits=5), "delta_b_l2": delta_b_l2, "total_b_l2": total_b_l2, "arm_f_mean_grad_retained": _mean_or(grad_rets, 1.0), "arm_f_mean_retained": _mean_or(step_rets, 1.0), "arm_f": arm_f_meta, "adapter_sha256": adapter_sha, "adapter_dir": str(adapter_out_dir)}
def _train_dr_grpo_update_impl(p: dict[str, Any]) -> dict[str, Any]:
    import torch
    from peft import PeftModel

    from nullspace_lora.arm_f import snapshot_lora_b
    cfg = ArenaCoreConfig(**p["cfg"])
    torch.manual_seed(int(p["branch_seed"]))
    prompts, rollouts, grouped_rewards = p["prompts"], p["rollouts"], p["grouped_rewards"]
    group_size, adapter_out_dir = (len(grouped_rewards[0]) if grouped_rewards else 8), Path(p["adapter_out_dir"])
    init_ad, ref_ad, pz_p = (Path(p["init_adapter_dir"]) if p.get("init_adapter_dir") else None), (Path(p["ref_adapter_dir"]) if p.get("ref_adapter_dir") else None), (Path(p["pz_cache_path"]) if p.get("pz_cache_path") else None)
    active_groups = [i for i, rews in enumerate(grouped_rewards) if 0.0 < sum(rews) < float(len(rews))]
    if not active_groups and init_ad is not None and (init_ad / "adapter_model.safetensors").is_file():
        if adapter_out_dir.resolve() != init_ad.resolve():
            shutil.copytree(init_ad, adapter_out_dir, dirs_exist_ok=True)
        w_file = adapter_out_dir / "adapter_model.safetensors"
        return {"primitive": "dr_grpo", "prompts_sampled": len(prompts), "active_groups": 0, "steps": 0, "start_loss": 0.0, "end_loss": 0.0, "mean_pg_loss": 0.0, "mean_grad_norm": 0.0, "clip_frac": 0.0, "start_kl": 0.0, "end_kl": 0.0, "mean_kl": 0.0, "max_kl": 0.0, "kl_clamp_frac": 0.0, "delta_b_l2": 0.0, "total_b_l2": _lora_b_l2_from_file(w_file), "arm_f_mean_grad_retained": 1.0, "arm_f_mean_retained": 1.0, "adapter_sha256": sha256_file(w_file), "adapter_dir": str(adapter_out_dir)}
    model, tokenizer = _load_bf16_model_and_tokenizer(p["base_model_path"], for_training=False)
    max_seq, eos_id, raw_groups = cfg.max_new_tokens + 512, tokenizer.eos_token_id, []
    for p_i in active_groups:
        valid: list[tuple[list[int], float, bool]] = []
        for ro, rew in (zip(rollouts[p_i], grouped_rewards[p_i], strict=False) if (p_ids := _encode_prompt_ids(tokenizer, prompts[p_i])) else ()):
            add_eos = str(ro.get("finish_reason") or "") == "stop" and eos_id is not None
            c_ids = list(tokenizer.encode(str(ro["text"]), add_special_tokens=False)) + ([int(eos_id)] if add_eos else [])
            if (comp_len := len(full_ids := (p_ids + c_ids)[:max_seq]) - len(p_ids)) < 2:
                continue
            has_eos = bool(add_eos and eos_id is not None and full_ids[-1] == int(eos_id))
            if comp_len - int(float(rew) <= 0.0 and has_eos and comp_len > 1) >= 1:
                valid.append((full_ids, float(rew), has_eos))
        if (v_rews := [r for _, r, _ in valid]) and 0.0 < sum(v_rews) < float(len(v_rews)) and (members := [(torch.tensor([f_ids], dtype=torch.long), len(p_ids), float(adv), rew, has_eos) for (f_ids, rew, has_eos), adv in zip(valid, compute_dr_grpo_advantages(v_rews), strict=True) if abs(adv) >= 1e-8]):
            raw_groups.append(members)
    same_ref_init, ref_lps = (ref_ad is None and init_ad is None) or (ref_ad is not None and init_ad is not None and ref_ad.resolve() == init_ad.resolve()), []
    if raw_groups and not same_ref_init:
        ref_m = PeftModel.from_pretrained(model, str(ref_ad), is_trainable=False) if ref_ad is not None else model
        if ref_ad is not None:
            _ensure_lora_fp32(ref_m)
        ref_m.eval()
        with torch.no_grad():
            ref_lps = [[_completion_token_logprobs(ref_m, inp.to("cuda"), pl).detach().cpu() for inp, pl, *_ in grp] for grp in raw_groups]
        if ref_ad is not None:
            model = ref_m.unload()
            del ref_m
            _clear_cuda()
    _enable_training_mode(model)
    peft_model = _attach_or_load_lora(model, rank=cfg.lora_rank, init_adapter_dir=init_ad, freeze_a=True)
    init_b = snapshot_lora_b(peft_model)
    projectors, prev_b, _ = _setup_arm_f(peft_model, tokenizer, p["anchor_texts"], cfg, calibrate=bool(raw_groups), pz_cache_path=pz_p, init_b=init_b)
    peft_model.eval()
    with torch.no_grad():
        prepared_groups = [[(inp, pl, adv, rew, has_eos, olp := _completion_token_logprobs(peft_model, inp.to("cuda"), pl).detach().cpu(), olp if same_ref_init else ref_lps[g_idx][m_idx]) for m_idx, (inp, pl, adv, rew, has_eos) in enumerate(grp)] for g_idx, grp in enumerate(raw_groups)]
    grpo_grad_accum, ord_g = 4, random.Random(int(p["branch_seed"])).sample(range(len(prepared_groups)), len(prepared_groups))
    chunks = [[prepared_groups[j] for j in ord_g[i : i + grpo_grad_accum]] for i in range(0, len(ord_g), grpo_grad_accum)]
    trainable = [param for param in peft_model.parameters() if param.requires_grad]
    optimizer, scheduler = _make_adamw_cosine(trainable, lr=float(cfg.lr), total_steps=max(1, len(chunks)))
    peft_model.train()
    mean_kls, step_kls, item_kls, s_losses, grad_rets, step_rets, grad_norms = [], [], [], [], [], [], []
    pg_sum, clip_num, clip_den, kl_c_num, kl_c_den, pg_cnt = 0.0, 0.0, 0.0, 0.0, 0.0, 0
    for chunk in chunks:
        optimizer.zero_grad(set_to_none=True)
        chunk_scale, s_loss, c_kls = float(len(chunk) * group_size), 0.0, []
        for members in chunk:
            group_kl = 0.0
            for inp_cpu, p_len, adv, rew, has_eos, old_lp_cpu, ref_lp_cpu in members:
                old_lp, ref_lp = old_lp_cpu.to("cuda"), ref_lp_cpu.to("cuda")
                pol_lp = _completion_token_logprobs(peft_model, inp_cpu.to("cuda"), p_len)
                pg_loss, kl_loss, item_kl = compute_dr_grpo_loss_terms(pol_lp, old_lp, ref_lp, advantage=adv, reward=rew, has_trailing_eos=has_eos, beta_kl=0.01)
                loss = (pg_loss + kl_loss) / chunk_scale
                loss.backward()
                with torch.no_grad():
                    rat, act = torch.exp((pol_lp.detach() - old_lp).clamp(-4.0, 4.0)), torch.ones_like(pol_lp)
                    if rew <= 0.0 and has_eos and act.shape[-1] > 1:
                        act[..., -1] = 0.0
                    clip_num, clip_den = clip_num + float((((rat > 1.28) if adv > 0.0 else (rat < 0.8)) * act).sum().item()), clip_den + float(act.sum().item())
                    kl_c_num, kl_c_den = kl_c_num + float(((pol_lp.detach() - ref_lp).abs() >= 4.0).sum().item()), kl_c_den + float(pol_lp.numel())
                pg_sum, pg_cnt, s_loss, group_kl = pg_sum + float(pg_loss.detach().item()), pg_cnt + 1, s_loss + float(loss.item()), group_kl + item_kl
                item_kls.append(item_kl)
            mean_kls.append(g_mean := group_kl / float(len(members)))
            c_kls.append(g_mean)
        step_kls.append(sum(c_kls) / float(len(c_kls)))
        _step_with_arm_f(peft_model, trainable, optimizer, scheduler, projectors, prev_b, cfg, grad_rets, step_rets, grad_norms)
        s_losses.append(s_loss)
    delta_b_l2, total_b_l2, adapter_sha = _lora_b_delta_l2(peft_model, init_b), _lora_b_delta_l2(peft_model, None), _save_adapter_fp32(peft_model, adapter_out_dir)
    del peft_model, model, optimizer, scheduler
    _clear_cuda()
    return {"primitive": "dr_grpo", "prompts_sampled": len(prompts), "active_groups": len(raw_groups), "steps": len(chunks), "start_loss": round(s_losses[0], 4) if s_losses else 0.0, "end_loss": round(s_losses[-1], 4) if s_losses else 0.0, "mean_pg_loss": round(pg_sum / float(pg_cnt), 5) if pg_cnt else 0.0, "mean_grad_norm": _mean_or(grad_norms, 0.0, ndigits=5), "clip_frac": round(clip_num / clip_den, 5) if clip_den > 0.0 else 0.0, "start_kl": round(step_kls[0], 5) if step_kls else 0.0, "end_kl": round(step_kls[-1], 5) if step_kls else 0.0, "mean_kl": _mean_or(mean_kls, 0.0, ndigits=5), "max_kl": round(max(item_kls), 5) if item_kls else 0.0, "kl_clamp_frac": round(kl_c_num / kl_c_den, 5) if kl_c_den > 0.0 else 0.0, "delta_b_l2": delta_b_l2, "total_b_l2": total_b_l2, "arm_f_mean_grad_retained": _mean_or(grad_rets, 1.0), "arm_f_mean_retained": _mean_or(step_rets, 1.0), "adapter_sha256": adapter_sha, "adapter_dir": str(adapter_out_dir)}
def _eval_anchor_kl_impl(p: dict[str, Any]) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    cfg = ArenaCoreConfig(**p["cfg"])
    model, tok = _load_bf16_model_and_tokenizer(p["base_model_path"], for_training=False)
    peft_m = _attach_or_load_lora(model, rank=cfg.lora_rank, init_adapter_dir=Path(p["adapter_dir"]), freeze_a=True)
    peft_m.eval()
    kl_sum, nll0_sum, nll1_sum, tok_cnt, n_eval, per_anchor_kls = 0.0, 0.0, 0.0, 0, 0, []
    with torch.no_grad():
        for txt in p.get("anchor_texts") or []:
            if len(ids := _encode_prompt_ids(tok, str(txt))[:512]) < 2:
                continue
            inp = torch.tensor([ids], dtype=torch.long, device="cuda")
            tgt = inp[:, 1:].unsqueeze(-1)
            with peft_m.disable_adapter():
                lp0 = F.log_softmax(peft_m(input_ids=inp).logits[:, :-1, :].to(dtype=torch.float32), dim=-1)
            lp1 = F.log_softmax(peft_m(input_ids=inp).logits[:, :-1, :].to(dtype=torch.float32), dim=-1)
            a_kl, n_t = float((lp0.exp() * (lp0 - lp1)).sum().item()), len(ids) - 1
            per_anchor_kls.append(max(0.0, a_kl / float(n_t)))
            kl_sum, nll0_sum, nll1_sum, tok_cnt, n_eval = kl_sum + a_kl, nll0_sum + float(-lp0.gather(-1, tgt).sum().item()), nll1_sum + float(-lp1.gather(-1, tgt).sum().item()), tok_cnt + n_t, n_eval + 1
            del inp, tgt, lp0, lp1
    del peft_m, model
    _clear_cuda()
    return {"anchor_kl_vs_gen0": round(max(0.0, kl_sum / float(tok_cnt)) if tok_cnt else 0.0, 6), "anchor_nll_delta": round((nll1_sum - nll0_sum) / float(tok_cnt) if tok_cnt else 0.0, 6), "anchors_evaluated": n_eval, "per_anchor_kl": [round(x, 6) for x in per_anchor_kls]}
def _run_train_worker(in_json: Path, out_json: Path) -> None:
    req = json.loads(in_json.read_text(encoding="utf-8"))
    op, payload = str(req["op"]), dict(req["payload"])
    handlers = {"init_basis_pz": _init_basis_pz_impl, "bank_rest_em": _train_bank_rest_em_impl, "dr_grpo_update": _train_dr_grpo_update_impl, "eval_anchor_kl": _eval_anchor_kl_impl}
    if op not in handlers:
        raise ValueError(f"Unknown train worker op: {op!r}")
    out_json.write_text(json.dumps(handlers[op](payload), ensure_ascii=False, allow_nan=False), encoding="utf-8")
if __name__ == "__main__" and len(sys.argv) == 4 and sys.argv[1] == "_train_worker":
    _run_train_worker(Path(sys.argv[2]), Path(sys.argv[3]))
