"""Hardware target lookup used by the frozen CUDA evaluation harness."""
from .rtx_pro_6000 import RTX_PRO_6000, HardwareTarget

TARGETS = {
    "RTX_PRO_6000": RTX_PRO_6000,
}


def get(name: str) -> HardwareTarget:
    """Resolve the frozen identifier from problem.yaml without reinterpreting it."""
    try:
        return TARGETS[name]
    except KeyError:
        raise KeyError(f"Unknown hardware target: {name}") from None


__all__ = ["get", "HardwareTarget", "RTX_PRO_6000"]
