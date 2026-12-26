"""Adel — Core reference primitives of Arithmetic Tensor Geometry."""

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

__all__ = [
    "OddBlockWeylFiber",
    "UnitaryPolarTTT",
    "SymplecticAdelFiber",
    "PAdicFullBallAttention",
    "FlatL1HolonomyFiber",
    "ExactZeroDeltaMemory",
    "BilinearEllipticNet",
    "build_b4_integer_reflections",
    "build_elliptic_curve",
]
