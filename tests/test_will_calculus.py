"""The will calculus: difference and accumulation along the temporal chain."""

from __future__ import annotations

import pytest

from grounded_hypercalculi import (
    TEMPORAL_CHAIN,
    WILL_COMPONENTS,
    GroundedRational as Q,
    WillState,
    WillTrajectory,
    accumulate,
    difference,
    evolve,
)


def q(*values: int) -> tuple[Q, ...]:
    return tuple(Q(value) for value in values)


def test_the_temporal_chain_is_the_first_three_of_the_six_components() -> None:
    assert WILL_COMPONENTS == ("past", "present", "future", "relational", "invariant", "variable")
    assert TEMPORAL_CHAIN == WILL_COMPONENTS[:3]


def test_difference_and_accumulation_undo_each_other() -> None:
    values = q(2, 5, 4, 10)
    assert difference(values) == q(3, -1, 6)
    assert accumulate(values[0], difference(values)) == values
    rates = (Q(1, 2), Q(-3, 4), Q(5))
    assert difference(accumulate(Q(7, 3), rates)) == rates
    assert difference(q(4)) == ()
    assert accumulate(Q(4), ()) == q(4)


def test_present_is_the_rate_of_past_and_future_the_rate_of_present() -> None:
    trajectory = WillTrajectory(q(0, 1, 4, 9, 16))
    assert trajectory.present() == q(1, 3, 5, 7)
    assert trajectory.future() == q(2, 2, 2)
    assert WillTrajectory.from_present(Q(0), q(1, 3, 5, 7)) == trajectory


def test_a_will_evolves_from_its_other_five_components() -> None:
    start = WillState(past=Q(0), present=Q(1), relational=Q(0), invariant=Q(2), variable=Q(3))
    # A law that reads only the variable term: a constant future will of 3.
    states = evolve(start, lambda state: state.variable, 3)
    assert [state.present for state in states] == list(q(1, 4, 7, 10))
    assert [state.past for state in states] == list(q(0, 1, 5, 12))
    assert all(state.invariant == Q(2) and state.variable == Q(3) for state in states)
    assert evolve(start, lambda state: state.variable, 0) == (start,)


def test_malformed_input_is_refused() -> None:
    with pytest.raises(TypeError):
        difference([1, 2])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        accumulate(0, [])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        WillTrajectory(())
    start = WillState(Q(0), Q(1), Q(0), Q(0), Q(0))
    with pytest.raises(ValueError):
        evolve(start, lambda state: Q(0), -1)
    with pytest.raises(TypeError):
        evolve(start, lambda state: 0, 1)  # type: ignore[arg-type,return-value]
    with pytest.raises(TypeError):
        WillState(0, Q(1), Q(0), Q(0), Q(0))  # type: ignore[arg-type]
