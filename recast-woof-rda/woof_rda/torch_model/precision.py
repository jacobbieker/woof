"""Which device a torch-4dvar run uses and the arithmetic it carries there.

``--device auto`` takes CUDA, then MPS (Apple's Metal GPU), then the CPU. CUDA and the CPU keep float64 for the
control, the balanced B, the observation operators and the solver, as before. MPS has no float64, so there all of that
runs in float32 on the Metal GPU, and the gates (the Taylor / gradient check and the adjoint dot test) are judged at
float32 tolerances. The result is a :class:`Precision`, recorded in the receipt and printed by the command line; the
arithmetic is named and carried as one object instead of being tested for ``device.type == "mps"`` where it is used.

``ff64`` is emulated float64 on the device (double-float pairs of float32, ``ff``), opt-in on MPS: about 48 significant
bits for the parts ported to it; float32 stays the MPS default.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

#: The global check's centred-ratio tolerance on CUDA and the CPU (``fourdvar.GRADIENT_CHECK_RTOL``).
FLOAT64_TAYLOR_RTOL = 0.02


@dataclass(frozen=True)
class Precision:
    """The arithmetic of the control vector, B, the operators and the solver, and the tolerances its gates are judged at."""

    name: str                 # "float64" | "float32" | "ff64" (emulated float64: double-float pairs of float32)
    taylor_rtol: float        # a direction passes when its best centred ratio is within this of 1
    dot_rtol: float           # |<Bx,y> - <x,B^T y>| / (|<Bx,y>| + |<x,B^T y>|) of the adjoint dot test
    on_host: bool             # the control, B and operators live on the host in NumPy (CUDA and CPU), not on the device

    def torch_dtype(self):
        import torch

        if self.name == "ff64":
            from .ff import FF64

            return FF64
        return {"float64": torch.float64, "float32": torch.float32}[self.name]

    @property
    def emulated(self) -> bool:
        return self.name == "ff64"

    def describe(self, model_dtype: Optional[str] = None) -> Dict[str, Any]:
        out = {"model": model_dtype, "operators": self.name, "control_and_B": self.name,
               "solver": self.name, "taylor_rtol": self.taylor_rtol, "adjoint_dot_rtol": self.dot_rtol,
               "arithmetic": "host NumPy" if self.on_host else "on the device"}
        if self.emulated:
            out["arithmetic"] = "on the device, emulated float64 (double-float pairs of float32)"
            out["emulated_float64"] = {
                "double_float": "B and its adjoint, the observation operators and the Huber cost, their cotangents, "
                                "Jb and Jo, the control, the gradient (v + B^T g), the L-BFGS two-loop, its dot "
                                "products, norms, step caps and box clip",
                "model_precision": "the model's forward and its autograd backward, and the increment map into the "
                                   "model's state: the double-float increment is rounded to the model's dtype, and "
                                   "the cotangent the backward takes and the gradient it returns are in that dtype"}
        return out


PRECISIONS = {
    "float64": Precision("float64", FLOAT64_TAYLOR_RTOL, 1e-8, on_host=True),
    # MPS: float32 on the Metal GPU, everything on the device (user decision, 2026-12-20)
    "float32": Precision("float32", 0.05, 1e-4, on_host=False),
    # MPS opt-in (FU-S3b, 2026-12-20): emulated float64. The B dot test measures 4e-15..2e-14 (CPU and Metal), so
    # 1e-12 leaves two decades; the Taylor tolerance stays the float32 one while the model itself runs in float32.
    "ff64": Precision("ff64", 0.05, 1e-12, on_host=False),
}


def resolve_device(device: str = "auto") -> str:
    """``auto`` -> ``cuda`` if a card is there, else ``mps``, else ``cpu``; anything else is returned as given."""
    if device != "auto":
        return device
    import torch

    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def precision_for(device: Any) -> Precision:
    """The arithmetic a run on ``device`` (a name or a torch.device) carries: float32 on MPS, float64 elsewhere."""
    kind = getattr(device, "type", None) or str(device).split(":")[0]
    return PRECISIONS["float32" if kind == "mps" else "float64"]
