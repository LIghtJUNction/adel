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
from .opt_lr import (
    AdelOptLR,
    AdelOptLRNumPy,
    compute_exact_optimal_lr,
    gershgorin_curvature,
    hutchinson_rownorm_curvature,
)
from .oneshot_lr import (
    AdelOneShotLR,
    compute_oneshot_batch_lr,
)
from .tangent_gram_lr import (
    AdelPrequentialGramLR,
    AdelTangentGramLR,
    assign_mup_groups,
    mp_bulk_median,
    solve_cech_tangent_gram,
    solve_tangent_gram,
    spectral_mp_shrink,
)
from .gated_delta import (
    GatedDeltaHouseholderMixer,
    verify_householder_contraction,
)

from .modular_fisher import (
    AdelModularFisherLR,
    zeropower_via_newtonschulz5,
)
from .cone_modular_fisher import (
    AdelConeModularFisherLR,
    assign_mup6_groups,
    solve_cone_cech_gram,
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
    "AdelOptLR",
    "AdelOptLRNumPy",
    "compute_exact_optimal_lr",
    "gershgorin_curvature",
    "hutchinson_rownorm_curvature",
    "AdelOneShotLR",
    "compute_oneshot_batch_lr",
    "AdelPrequentialGramLR",
    "AdelTangentGramLR",
    "assign_mup_groups",
    "mp_bulk_median",
    "solve_cech_tangent_gram",
    "solve_tangent_gram",
    "spectral_mp_shrink",
    "AdelModularFisherLR",
    "zeropower_via_newtonschulz5",
    "AdelConeModularFisherLR",
    "assign_mup6_groups",
    "solve_cone_cech_gram",
]
