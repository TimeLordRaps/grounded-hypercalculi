"""Will Calculus: difference and accumulation along a will's temporal chain.

A research addition, outside the six calculi of the preprint. It is the least
part of a will calculus that the Love Calculus needs to stand on, and it is not
a complete calculus of will.

The subject matter is cited, not defined here. `hyperethics.will` declares the
six components of a will (past, present, future, relational, invariant,
variable) and states that the temporal three are "the three derivatives of a
single accumulating quantity": given accumulated will, the present is its rate
of change and the future is the rate of change of that. This module makes that
one sentence executable on exact rationals:

- ``difference`` and ``accumulate`` are the two directions of the chain, and
  each undoes the other (``WillTrajectory`` holds them together).
- ``evolve`` steps a will forward under a caller-supplied law for its future.
  USER-DECLARED (Tyler Roost, 2026-12-04): "future will is already shaped from
  present and past will, variation, relational, and invariant will". The law is
  that shaping, and its form is not declared: the caller supplies it.

What is not here: any electrical reading of the components (that is the
combination field `metamathethicology.will_electrophysics`), any law of will,
and any measurement of a will. Neither package is imported; the component
names are held as strings.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence, Tuple

from .real_calculus import GroundedRational

#: The six components of a will, cited by name from ``hyperethics.will.Component``.
WILL_COMPONENTS: Tuple[str, ...] = ("past", "present", "future", "relational", "invariant", "variable")

#: The temporal three, in derivative order.
TEMPORAL_CHAIN: Tuple[str, ...] = ("past", "present", "future")


def _rationals(values: Sequence[GroundedRational], label: str) -> Tuple[GroundedRational, ...]:
    items = tuple(values)
    if any(not isinstance(value, GroundedRational) for value in items):
        raise TypeError(f"{label} must be GroundedRational values")
    return items


def difference(values: Sequence[GroundedRational]) -> Tuple[GroundedRational, ...]:
    """Forward differences: entry ``t`` is ``values[t + 1] - values[t]``.

    One entry shorter than its input. This is the step down the temporal
    chain: from accumulated will to present will, and from present to future.
    """
    items = _rationals(values, "values")
    return tuple(later - earlier for earlier, later in zip(items, items[1:]))


def accumulate(start: GroundedRational, rates: Sequence[GroundedRational]) -> Tuple[GroundedRational, ...]:
    """Partial sums from ``start``: the step up the temporal chain.

    One entry longer than ``rates``. ``difference(accumulate(start, rates))``
    is ``rates`` again, and ``accumulate(values[0], difference(values))`` is
    ``values`` again.
    """
    if not isinstance(start, GroundedRational):
        raise TypeError("start must be a GroundedRational")
    total = start
    sums = [total]
    for rate in _rationals(rates, "rates"):
        total = total + rate
        sums.append(total)
    return tuple(sums)


@dataclass(frozen=True)
class WillTrajectory:
    """Accumulated will at successive moments, with the two rates read off it."""

    past: Tuple[GroundedRational, ...]

    def __post_init__(self) -> None:
        items = _rationals(self.past, "past")
        if not items:
            raise ValueError("a trajectory needs at least one moment")
        object.__setattr__(self, "past", items)

    @classmethod
    def from_present(cls, start: GroundedRational, present: Sequence[GroundedRational]) -> WillTrajectory:
        """The trajectory that starts at ``start`` and whose present will is ``present``."""
        return cls(accumulate(start, present))

    def present(self) -> Tuple[GroundedRational, ...]:
        """Present will: the rate of change of accumulated will."""
        return difference(self.past)

    def future(self) -> Tuple[GroundedRational, ...]:
        """Future will: the rate of change of present will."""
        return difference(self.present())


@dataclass(frozen=True)
class WillState:
    """One moment of a will: the two temporal states a next moment is built from, and the three terms that are not temporal."""

    past: GroundedRational
    present: GroundedRational
    relational: GroundedRational
    invariant: GroundedRational
    variable: GroundedRational

    def __post_init__(self) -> None:
        _rationals((self.past, self.present, self.relational, self.invariant, self.variable), "a will state")


#: A law gives the future will of a state from its other five components.
WillLaw = Callable[[WillState], GroundedRational]


def evolve(state: WillState, law: WillLaw, steps: int) -> Tuple[WillState, ...]:
    """The will at ``steps`` further moments under ``law``.

    Each step adds present will to past will and adds the law's future will to
    present will. Relational, invariant and variable will are carried
    unchanged: this function moves the temporal chain only. A next state always
    exists; that is all the law's totality buys, and nothing about any real
    will follows from it.
    """
    if type(steps) is not int or steps < 0:
        raise ValueError("steps must be a nonnegative integer")
    states = [state]
    for _ in range(steps):
        current = states[-1]
        future = law(current)
        if not isinstance(future, GroundedRational):
            raise TypeError("a will law must return a GroundedRational")
        states.append(
            WillState(
                current.past + current.present,
                current.present + future,
                current.relational,
                current.invariant,
                current.variable,
            )
        )
    return tuple(states)
