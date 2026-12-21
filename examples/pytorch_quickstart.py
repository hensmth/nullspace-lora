"""Standalone PyTorch / PEFT NullSpace-LoRA drift-limiting quickstart (`--smoke` runs <2s offline on CPU)."""

from __future__ import annotations

import argparse
import copy
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

if str(_ROOT := Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from nullspace_lora import (  # noqa: E402
    calibrate_projectors,
    freeze_lora_a,
    project_lora_b_grads,
    project_lora_b_step,
    snapshot_lora_b,
)


class _ToyLoRALinear(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, rank: int = 16) -> None:
        super().__init__()
        self.base = nn.Linear(in_dim, out_dim, bias=False)
        self.base.weight.requires_grad_(False)
        self.lora_A = nn.Linear(in_dim, rank, bias=False)
        self.lora_B = nn.Linear(rank, out_dim, bias=False)
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + 2.0 * self.lora_B(self.lora_A(x))


class _ToyLM(nn.Module):
    def __init__(self, vocab: int = 32, dim: int = 48, rank: int = 16) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.emb.weight.requires_grad_(False)
        self.l1 = _ToyLoRALinear(dim, dim, rank=rank)
        self.l2 = _ToyLoRALinear(dim, vocab, rank=rank)

    def forward(self, input_ids: torch.Tensor) -> Any:
        return self.l2(F.gelu(self.l1(self.emb(input_ids))))


def _anchor_kl(base_logits: list[torch.Tensor], model: nn.Module, seqs: list[torch.Tensor]) -> float:
    model.eval()
    total = 0.0
    with torch.no_grad():
        for lp0, x in zip(base_logits, seqs, strict=True):
            lp1 = F.log_softmax(model(x), dim=-1)
            total += float((lp0.exp() * (lp0 - lp1)).sum(dim=-1).mean().item())
    return total / max(1, len(seqs))


def run_smoke() -> dict[str, Any]:
    torch.manual_seed(42)
    m_nsl = _ToyLM()
    with torch.no_grad():
        w = torch.zeros_like(m_nsl.emb.weight)
        w[:16, :4] = torch.randn(16, 4)
        w[16:, 4:] = torch.randn(16, 44)
        m_nsl.emb.weight.copy_(w)
    m_free = copy.deepcopy(m_nsl)
    freeze_lora_a(m_nsl)
    freeze_lora_a(m_free)

    class _CharTok:
        bos_token_id = None

        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            return [int(x) for x in text.split()]

    anchors = [" ".join(str((i + j) % 16) for j in range(12)) for i in range(16)]
    anchor_seqs = [torch.tensor([[int(x) for x in a.split()]], dtype=torch.long) for a in anchors]
    target_x = torch.randint(16, 32, (8, 12), dtype=torch.long)
    target_y = torch.randint(0, 32, (8, 12), dtype=torch.long)
    with torch.no_grad():
        base_lps = [F.log_softmax(m_nsl(s), dim=-1) for s in anchor_seqs]

    with tempfile.TemporaryDirectory() as tmp:
        projs, meta = calibrate_projectors(m_nsl, _CharTok(), anchors, k_x=16, cache_path=Path(tmp) / "nullspace_pz.safetensors")

    b0 = snapshot_lora_b(m_nsl)
    opt_nsl = torch.optim.AdamW([p for p in m_nsl.parameters() if p.requires_grad], lr=2e-2, weight_decay=0.0)
    opt_fr = torch.optim.AdamW([p for p in m_free.parameters() if p.requires_grad], lr=2e-2, weight_decay=0.0)
    for _ in range(25):
        opt_nsl.zero_grad(set_to_none=True)
        F.cross_entropy(m_nsl(target_x).reshape(-1, 32), target_y.reshape(-1)).backward()
        project_lora_b_grads(m_nsl, projs)
        torch.nn.utils.clip_grad_norm_([p for p in m_nsl.parameters() if p.requires_grad], 1.0)
        opt_nsl.step()
        project_lora_b_step(m_nsl, projs, baseline_b=b0)

        opt_fr.zero_grad(set_to_none=True)
        F.cross_entropy(m_free(target_x).reshape(-1, 32), target_y.reshape(-1)).backward()
        torch.nn.utils.clip_grad_norm_([p for p in m_free.parameters() if p.requires_grad], 1.0)
        opt_fr.step()

    kl_nsl, kl_fr = _anchor_kl(base_lps, m_nsl, anchor_seqs), _anchor_kl(base_lps, m_free, anchor_seqs)
    max_leak = max(float(torch.linalg.norm(m.lora_B.weight.detach() @ (torch.eye(projs[k].shape[0]) - projs[k])).item()) for k, m in (("l1", m_nsl.l1), ("l2", m_nsl.l2)))
    assert max_leak < 1e-5, f"Null-space leakage too high: {max_leak}"
    assert kl_nsl < 0.25 * kl_fr, f"Expected NullSpace-LoRA KL < 0.25x unconstrained ({kl_nsl} vs {kl_fr})"
    return {
        "ok": True,
        "kl_nullspace_lora": round(kl_nsl, 6),
        "kl_unconstrained": round(kl_fr, 6),
        "kl_ratio": round(kl_fr / max(kl_nsl, 1e-12), 2),
        "max_nullspace_leak_l2": round(max_leak, 8),
        "mean_null_frac": meta["mean_null_frac"],
    }


def run_hf_model(model_id: str, cache_path: Path) -> dict[str, Any]:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    try:
        base = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto")
    except TypeError:
        base = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")
    # Seed deterministically before LoRA init so cached nullspace_pz.safetensors a0_sha256 matches on re-runs
    torch.manual_seed(42)
    model = get_peft_model(base, LoraConfig(r=32, lora_alpha=64, target_modules="all-linear", task_type="CAUSAL_LM"))
    freeze_lora_a(model)
    # Production runs use k_x=64 diverse plain-text prompts representing the distribution to preserve
    anchors = [f"Explain topic {i} clearly in plain English with one concrete example." for i in range(64)]
    _, meta = calibrate_projectors(model, tok, anchors, k_x=64, cache_path=cache_path)
    return {"ok": True, "model": model_id, "cache_path": str(cache_path), "nullspace_lora": meta}


def main() -> None:
    ap = argparse.ArgumentParser(description="Standalone PyTorch/PEFT NullSpace-LoRA quickstart")
    ap.add_argument("--smoke", action="store_true", help="Run fast offline CPU smoke verification (<2s)")
    ap.add_argument("--model", type=str, default="", help="Optional HF model ID for PEFT calibration demo")
    ap.add_argument("--cache-path", type=Path, default=Path("nullspace_pz.safetensors"))
    args = ap.parse_args()
    out = run_smoke() if (args.smoke or not args.model) else run_hf_model(args.model, args.cache_path)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
