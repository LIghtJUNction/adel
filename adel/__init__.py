"""Adel — Reference primitives for structured linear-time neural networks."""

from .fibers import (
    BilinearEllipticNet,
    ExactZeroDeltaMemory,
    FlatL1HolonomyFiber,
    OddBlockWeylFiber,
    PAdicFullBallAttention,
    SymplecticAdelFiber,
    UnitaryPolarTTT,
    build_b4_integer_reflections,
    build_elliptic_curve,
)
from .gated_delta import (
    GatedDeltaHouseholderMixer,
    verify_householder_contraction,
)

__all__ = [
    "OddBlockWeylFiber",
    "UnitaryPolarTTT",
    "SymplecticAdelFiber",
    "PAdicFullBallAttention",
    "FlatL1HolonomyFiber",
    "ExactZeroDeltaMemory",
    "BilinearEllipticNet",
    "GatedDeltaHouseholderMixer",
    "build_b4_integer_reflections",
    "build_elliptic_curve",
    "verify_householder_contraction",
]
