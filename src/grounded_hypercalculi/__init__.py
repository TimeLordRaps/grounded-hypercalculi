"""Grounded Hypercalculi: A unified domain framework for extended computational and mathematical calculi."""

from __future__ import annotations

from .oracle_calculus import (
    ComputationalQuery,
    ConclusionAnalysis,
    HaltingStatus,
    Hyperoracle,
    LeapfrogComputation,
    OracleTower,
    TuringDegree,
)
from .language_calculus import (
    Alphabet,
    Grammar,
    MetamathDatabase,
    ProductionRule,
    QuotationNode,
    Symbol,
)
from .meta_calculus import (
    RewriteRule,
    RewriteSystem,
    shift_operator,
    trajectory_bisimilar,
)
from .hyper_calculus import (
    DerivationOperator,
    Permutation,
    PermutationGroup,
    commutator_bracket,
)
from .ordinal_calculus import (
    BoundedOrdinal,
    OMEGA,
    ONE,
    ZERO,
    VeblenHierarchy,
    ordinal_derivative,
    ordinal_difference,
)
from .real_calculus import (
    CauchySequence,
    DedekindCut,
    GroundedRational,
    Interval,
    SurrealGame,
    numerical_derivative,
    riemann_integral,
)
from .will_calculus import (
    TEMPORAL_CHAIN,
    WILL_COMPONENTS,
    WillState,
    WillTrajectory,
    accumulate,
    difference,
    evolve,
)
from .love_calculus import (
    LoveNetwork,
    LoveSystemError,
    ability_from_power,
    capacity_trajectory,
    gap_after,
    gap_induction_holds,
    global_share_under_power,
    integrate,
    lift_between,
    love_integral,
    offer_needed,
    orders_of_magnitude,
    power_after,
    predicted_lift,
    raised,
    reach_floor,
    reaches,
    received_per_round,
    rounds_to_exceed,
    separation_factor,
    separation_limit,
    solve_love_per_symbol,
    split_society,
    symbol_counts,
)

__version__ = "0.1.0"

__all__ = [
    # Oracle Calculus
    "ComputationalQuery",
    "ConclusionAnalysis",
    "HaltingStatus",
    "Hyperoracle",
    "LeapfrogComputation",
    "OracleTower",
    "TuringDegree",
    # Language Calculus
    "Alphabet",
    "Grammar",
    "MetamathDatabase",
    "ProductionRule",
    "QuotationNode",
    "Symbol",
    # Meta Calculus
    "RewriteRule",
    "RewriteSystem",
    "shift_operator",
    "trajectory_bisimilar",
    # Hyper Calculus
    "DerivationOperator",
    "Permutation",
    "PermutationGroup",
    "commutator_bracket",
    # Ordinal Calculus
    "BoundedOrdinal",
    "OMEGA",
    "ONE",
    "ZERO",
    "VeblenHierarchy",
    "ordinal_derivative",
    "ordinal_difference",
    # Real Calculus
    "CauchySequence",
    "DedekindCut",
    "GroundedRational",
    "Interval",
    "SurrealGame",
    "numerical_derivative",
    "riemann_integral",
    # Will Calculus (research addition)
    "TEMPORAL_CHAIN",
    "WILL_COMPONENTS",
    "WillState",
    "WillTrajectory",
    "accumulate",
    "difference",
    "evolve",
    # Love Calculus (research addition)
    "LoveNetwork",
    "LoveSystemError",
    "ability_from_power",
    "capacity_trajectory",
    "gap_after",
    "gap_induction_holds",
    "global_share_under_power",
    "integrate",
    "lift_between",
    "love_integral",
    "offer_needed",
    "orders_of_magnitude",
    "power_after",
    "predicted_lift",
    "raised",
    "reach_floor",
    "reaches",
    "received_per_round",
    "rounds_to_exceed",
    "separation_factor",
    "separation_limit",
    "solve_love_per_symbol",
    "split_society",
    "symbol_counts",
]

