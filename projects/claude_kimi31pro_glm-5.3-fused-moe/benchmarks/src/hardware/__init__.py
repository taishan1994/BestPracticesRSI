"""Hardware target registry used by the benchmark scripts."""
from .rtx_pro_6000 import HardwareTarget, RTX_PRO_6000

_TARGETS = {"RTX_PRO_6000": RTX_PRO_6000}


def get(name: str) -> HardwareTarget:
    try:
        return _TARGETS[name]
    except KeyError as error:
        raise ValueError(f"Unknown hardware target: {name}") from error


__all__ = ["HardwareTarget", "RTX_PRO_6000", "get"]
