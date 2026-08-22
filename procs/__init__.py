"""ANCF rigid OCR–pantograph model with penalty contact (Chen 2024, Ch.2–3)."""

from procs.model import OCRParams, PantographParams, POCRSystem
from procs.solvers import simulate_fast, simulate_standard

__all__ = [
    "OCRParams",
    "PantographParams",
    "POCRSystem",
    "simulate_fast",
    "simulate_standard",
]
