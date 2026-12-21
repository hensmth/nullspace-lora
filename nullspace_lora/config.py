"""NullSpace-LoRA configuration (<= 18 typed knobs), immutable SHA stamps, and generation state."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import re
import subprocess
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

AblationMode = Literal["full", "no_arm_f", "dft_sft"]
VALID_ABLATIONS: tuple[str, ...] = ("full", "no_arm_f", "dft_sft")
_HOST_SPECIFIC_CONFIG_KEYS: frozenset[str] = frozenset({"work_dir", "seed_path", "holdout_manifest_path", "anchor_path", "lean_project_dir", "lean_workers", "max_rounds"})

_TYPED_LEAN_FENCE_RE = re.compile(r"```lean4?[ \t]*(?:\n|[ \t]+)(.*?)```", re.DOTALL | re.IGNORECASE)
_LEAN_FENCE_RE = re.compile(r"```(?:lean4?)?[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_DOUBLE_BY_RE = re.compile(r"^(?::=\s*)?by(?:[ \t]*\r?\n|[ \t]+)")
_DECL_HEADER_LINE_RE = re.compile(r"(?m)^(?:@\[[^\]]*\]\s*)*(?:(?:private|protected|noncomputable|nonrec|unsafe|partial)\s+)*(?:theorem|lemma|example)\b")


@dataclass(frozen=True)
class ArenaCoreConfig:
    """18 typed hyperparameters (<= 18 cap) for reproducible, frozen-SHA NullSpace-LoRA runs."""

    base_model: str = "deepseek-ai/DeepSeek-Prover-V1.5-SFT"
    work_dir: str = ".nullspace_lora_runs/v1_3_full_seed42"
    seed_path: str = ".arena_cache/arena_core/arena_seed_v1.jsonl"
    holdout_manifest_path: str = ".arena_cache/arena_core/holdout_manifest_v1.json"
    anchor_path: str = ".arena_cache/arena_core/pure_nl_anchors_v1.jsonl"
    lean_project_dir: str = ""
    seed: int = 42
    max_rounds: int = 5
    mine_prompts_per_round: int = 320
    mine_k_samples: int = 8
    max_new_tokens: int = 1536
    lora_rank: int = 32
    lr: float = 6.0e-5
    arm_f_k_x: int = 64
    grpo_steps: int = 64
    e_gate_threshold: float = 6.0
    ablation: AblationMode = "full"
    lean_workers: int = 4

    def __post_init__(self) -> None:
        if len(dataclasses.fields(self)) > 18:
            raise ValueError("ArenaCoreConfig must stay <= 18 fields.")
        if self.ablation not in VALID_ABLATIONS:
            raise ValueError(f"ablation must be one of {VALID_ABLATIONS}, got {self.ablation!r}")
        if self.mine_prompts_per_round < 1 or self.mine_k_samples < 1:
            raise ValueError("mine_prompts_per_round and mine_k_samples must be >= 1.")
        if not math.isfinite(self.lr) or self.lr <= 0.0:
            raise ValueError(f"lr must be finite and > 0.0, got {self.lr!r}")
        if self.max_new_tokens < 64 or self.lora_rank < 1:
            raise ValueError("Invalid token budget or lora_rank.")
        if self.lean_workers < 1:
            raise ValueError("lean_workers must be >= 1.")
        if not math.isfinite(self.e_gate_threshold) or self.e_gate_threshold <= 1.0:
            raise ValueError(f"e_gate_threshold must be finite and > 1.0, got {self.e_gate_threshold!r}")

    @property
    def use_arm_f(self) -> bool:
        return self.ablation != "no_arm_f" and self.arm_f_k_x > 0

    @property
    def use_dft(self) -> bool:
        return True

    @property
    def use_dft_sft(self) -> bool:
        return self.ablation == "dft_sft"

    @property
    def reset_to_base(self) -> bool:
        return False

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def config_sha256(self) -> str:
        """Hash algorithmic hyperparameters only (host paths & worker counts excluded)."""
        algo = {k: v for k, v in self.to_dict().items() if k not in _HOST_SPECIFIC_CONFIG_KEYS}
        payload = json.dumps(algo, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def save_yaml(self, path: Path) -> None:
        atomic_write_text(path, yaml.safe_dump(self.to_dict(), sort_keys=False))

    @classmethod
    def from_yaml(cls, path: Path) -> ArenaCoreConfig:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"Expected YAML mapping in {path}")
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(raw) - known)
        if unknown:
            raise ValueError(f"Unknown ArenaCoreConfig keys in {path}: {unknown}")
        if "lean_project_dir" in raw and raw["lean_project_dir"] is None:
            raw["lean_project_dir"] = ""
        return cls(**raw)


def resolve_lean_project_dir(cfg: ArenaCoreConfig | str | Path | None = None) -> Path:
    """Resolve Lean 4 Mathlib dir: cfg -> NULLSPACE_LORA_LEAN_DIR/ARENA_LEAN_PROJECT_DIR -> ~/nullspace_lora_lean -> .arena_cache."""
    explicit = cfg.lean_project_dir if isinstance(cfg, ArenaCoreConfig) else (str(cfg) if cfg else "")
    if explicit and explicit.strip():
        p = Path(explicit.strip()).expanduser()
        return p.resolve() if p.is_dir() else p
    for var in ("NULLSPACE_LORA_LEAN_DIR", "ARENA_LEAN_PROJECT_DIR"):
        if env_dir := os.environ.get(var, "").strip():
            p = Path(env_dir).expanduser()
            return p.resolve() if p.is_dir() else p
    home_cand = Path.home() / "nullspace_lora_lean" / "mathlib_pinned"
    if home_cand.is_dir():
        return home_cand.resolve()
    cache_cand = Path(".arena_cache/lean_env/mathlib_pinned")
    return cache_cand.resolve() if cache_cand.is_dir() else home_cand


@dataclass
class GenState:
    """Minimal immutable-lineage generation tracker persisted between atomic rounds."""

    generation: int = 0
    round_index: int = 0
    mine_cursor: int = 0
    active_model_path: str = ""
    active_adapter_path: str | None = None
    active_adapter_sha256: str = "base"
    training_adapter_path: str | None = None
    training_adapter_sha256: str = ""
    git_sha: str = ""
    config_sha256: str = ""
    hf_model_revision: str = ""
    lean_version: str = ""
    seed_sha256: str = ""
    holdout_manifest_sha256: str = ""
    anchor_sha256: str = ""
    arm_f_pz_sha256: str = ""
    lineage_adapter_sha256s: list[str] = field(default_factory=lambda: ["base"])
    zero_cooldown: dict[str, int] = field(default_factory=dict)
    baseline_eval: dict[str, Any] = field(default_factory=dict)
    gen0_eval: dict[str, Any] = field(default_factory=dict)
    promoted_history: list[dict[str, Any]] = field(default_factory=list)

    def save(self, path: Path) -> None:
        atomic_write_text(path, json.dumps(dataclasses.asdict(self), indent=2, allow_nan=False) + "\n")

    @classmethod
    def load(cls, path: Path) -> GenState:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Expected JSON object in {path}")
        known = {f.name for f in dataclasses.fields(cls)}
        filtered = {k: v for k, v in raw.items() if k in known and (v is not None or k in ("active_adapter_path", "training_adapter_path"))}
        return cls(**filtered)


def atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(content, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def resolve_git_sha(repo_root: Path, *, require_clean: bool = False) -> tuple[str, bool]:
    """Return `(sha, is_dirty)`; checks full tracked working-tree cleanliness when frozen."""
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(repo_root), text=True, stderr=subprocess.DEVNULL).strip()
        dirty_out = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=str(repo_root), text=True, stderr=subprocess.DEVNULL).strip()
    except Exception as exc:
        if require_clean:
            raise RuntimeError(f"Unable to verify frozen git SHA in {repo_root}") from exc
        return "unknown", True
    is_dirty = bool(dirty_out)
    if require_clean and is_dirty:
        raise RuntimeError(f"Frozen-SHA guard refused dirty git working tree at {sha[:12]}:\n{dirty_out[:400]}")
    return sha, is_dirty


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def format_lean_prompt(theorem_header: str) -> str:
    """Format canonical open-fence Lean 4 completion prompt (100% train/rollout/eval parity)."""
    hdr = ensure_header_ends_with_by(theorem_header)
    return f"Complete the following Lean 4 code:\n\n```lean4\n{hdr}\n"


def ensure_header_ends_with_by(theorem_header: str) -> str:
    """Normalize a Lean 4 theorem header to end cleanly with `:= by` (no `sorry`)."""
    text = str(theorem_header or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    text = re.sub(r":=\s*by\s+sorry\s*$", ":= by", text)
    text = re.sub(r":=\s*sorry\s*$", ":= by", text)
    text = re.sub(r":=\s*$", ":= by", text)
    if not re.search(r":=\s*by\s*$", text):
        text = text.rstrip() + " := by"
    return text


_NEXT_TURN_STOP_RE = re.compile(r"(?:\n###\s*(?:Question|Instruction|Response|User)\s*:|<\|EOT\|>|<\|im_end\|>)")
_OPEN_FENCE_ONLY_RE = re.compile(r"^\s*```(?:lean4?)?[ \t]*\r?\n?", re.IGNORECASE)


def extract_lean_proof_body(completion: str, *, theorem_header: str = "") -> str:
    """Extract proof tactic body, preferring the last complete Lean block or open-fence body."""
    raw = str(completion or "").replace("\r\n", "\n").replace("\r", "\n")
    raw = re.sub(r"<[｜|](?:begin▁of▁sentence|end▁of▁sentence|endoftext|im_start|im_end)[｜|]>", "", raw)
    if "</think>" in raw:
        raw = raw.split("</think>")[-1]
    raw = _NEXT_TURN_STOP_RE.split(raw, maxsplit=1)[0]
    if typed_blocks := _TYPED_LEAN_FENCE_RE.findall(raw):
        body = typed_blocks[-1]
    elif fenced_blocks := _LEAN_FENCE_RE.findall(raw):
        body = fenced_blocks[-1]
    else:
        stripped_open = _OPEN_FENCE_ONLY_RE.sub("", raw, count=1)
        body = stripped_open.split("```", 1)[0] if "```" in stripped_open else stripped_open
    body = body.strip("\n")

    # Strip echoed top-level declaration header ONLY at column 0 (never indented inner `lemma`).
    decl_matches = list(_DECL_HEADER_LINE_RE.finditer(body))
    if decl_matches:
        after_decl = body[decl_matches[-1].start() :]
        m_by = re.search(r":=\s*by\b", after_decl)
        if m_by is not None:
            body = after_decl[m_by.end() :]

    hdr_ends_by = not theorem_header or bool(re.search(r":=\s*by\s*$", theorem_header.strip()))
    if hdr_ends_by:
        stripped_lead = body.lstrip()
        m = _DOUBLE_BY_RE.match(stripped_lead)
        if m is not None:
            body = textwrap.dedent(stripped_lead[m.end() :])
    return textwrap.dedent(body).strip()
