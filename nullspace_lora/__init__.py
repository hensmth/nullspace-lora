"""NullSpace-LoRA: 179-LOC drop-in LoRA null-space KL-drift limiter (PyTorch/PEFT & Apple MLX)."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from nullspace_lora.arm_f import (  # noqa: F401
        calibrate_arm_f_projectors,
        compute_col_norm_nullspace_projector,
        compute_lora_a_sha256,
        freeze_lora_a,
        load_arm_f_projectors,
        normalize_lora_module_key,
        project_lora_b_grads,
        project_lora_b_step,
        snapshot_lora_b,
    )
    from nullspace_lora.arm_f import calibrate_arm_f_projectors as calibrate_projectors  # noqa: F401
    from nullspace_lora.arm_f import load_arm_f_projectors as load_projectors  # noqa: F401
    from nullspace_lora.backend_mlx import compute_col_norm_projector_np  # noqa: F401
    from nullspace_lora.config import ArenaCoreConfig, GenState  # noqa: F401

_ARM_F = ("calibrate_arm_f_projectors", "compute_col_norm_nullspace_projector", "compute_lora_a_sha256", "freeze_lora_a", "load_arm_f_projectors", "normalize_lora_module_key", "project_lora_b_grads", "project_lora_b_step", "snapshot_lora_b")
_LAZY: dict[str, tuple[str, str]] = {
    **{k: ("nullspace_lora.arm_f", k) for k in _ARM_F},
    "calibrate_projectors": ("nullspace_lora.arm_f", "calibrate_arm_f_projectors"),
    "load_projectors": ("nullspace_lora.arm_f", "load_arm_f_projectors"),
    "compute_col_norm_projector_np": ("nullspace_lora.backend_mlx", "compute_col_norm_projector_np"),
    "ArenaCoreConfig": ("nullspace_lora.config", "ArenaCoreConfig"),
    "GenState": ("nullspace_lora.config", "GenState"),
}
__all__ = sorted(_LAZY)


def __getattr__(name: str) -> Any:
    if (target := _LAZY.get(name)) is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(target[0]), target[1])


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
