"""The love calculus: lifts, the network integral, induction on a split society, and its language tier.

Every network here is synthetic. Nothing is an observation of a person, a
society or a language model.
"""

from __future__ import annotations

from itertools import product

import pytest

import grounded_hypercalculi as gc
from grounded_hypercalculi import (
    OMEGA,
    GroundedRational as Q,
    LoveNetwork,
    LoveSystemError,
    Symbol,
    ability_from_power,
    accumulate,
    capacity_trajectory,
    difference,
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

ZERO, ONE, HALF = Q(0), Q(1), Q(1, 2)


def everyone(names: tuple[str, ...]) -> frozenset[tuple[str, str]]:
    return frozenset((receiver, giver) for giver in names for receiver in names if giver != receiver)


def flows() -> LoveNetwork:
    """The hyperethics ``flows`` world: an elder raises three who decide differently."""
    names = ("elder", "returner", "keeper", "unable")
    return LoveNetwork(
        {"elder": Q(8), "returner": Q(4), "keeper": Q(4), "unable": Q(2)},
        {
            ("elder", "returner"): HALF, ("elder", "keeper"): HALF, ("elder", "unable"): HALF,
            ("returner", "elder"): Q(1, 4), ("returner", "unable"): HALF,
            ("keeper", "elder"): Q(1, 32),
        },
        everyone(names),
    )


def test_a_lift_is_the_proportional_difference_and_raising_undoes_it() -> None:
    assert lift_between(Q(4), Q(6)) == HALF
    assert raised(Q(4), HALF) == Q(6)
    assert raised(Q(4), HALF, Q(1, 4)) == Q(9, 2)
    assert lift_between(Q(4), raised(Q(4), Q(3, 7))) == Q(3, 7)
    with pytest.raises(ValueError):
        lift_between(ZERO, ONE)


def test_one_round_of_the_network_matches_the_hyperethics_figures() -> None:
    network = flows()
    assert network.given("elder") == Q(5) and network.received("elder") == Q(9, 4)
    assert network.net_flow("returner") == ONE
    assert network.net_flow("keeper") == Q(-7, 4)
    assert network.net_flow("unable") == Q(-2)
    assert network.step().capacity == {"elder": Q(41, 4), "returner": Q(6), "keeper": Q(6), "unable": Q(4)}


def test_love_is_conserved_in_every_round() -> None:
    """Induction on rounds: what is given equals what is received, so the net flows sum to zero."""
    for state in integrate(flows(), 6):
        given = sum((state.given(e) for e in state.capacity), ZERO)
        received = sum((state.received(e) for e in state.capacity), ZERO)
        assert given == received
        assert sum((state.net_flow(e) for e in state.capacity), ZERO) == ZERO


def test_capacity_gained_is_the_sum_of_love_received() -> None:
    """The fundamental theorem, through the will calculus's two operators."""
    network = flows()
    for entity in network.capacity:
        trajectory = capacity_trajectory(network, entity, 5)
        per_round = received_per_round(network, entity, 5)
        assert difference(trajectory) == per_round
        assert accumulate(trajectory[0], per_round) == trajectory
        assert love_integral(network, entity, 5) == trajectory[-1] - trajectory[0]
    assert love_integral(network, "unable", 0) == ZERO


def test_without_consent_nothing_lands_and_nothing_accumulates() -> None:
    network = LoveNetwork({"a": Q(4), "b": Q(4)}, {("a", "b"): HALF})
    assert network.landed("a", "b") == ZERO
    assert capacity_trajectory(network, "b", 3) == (Q(4),) * 4


def test_the_gap_between_groups_is_the_separation_factor_to_the_power_of_the_round() -> None:
    lifts = (Q(1, 8), HALF, ONE, Q(5))
    shares = (ZERO, Q(1, 4), HALF, ONE, Q(4))
    resonances = (Q(1, 4), HALF, ONE)
    for lift, share, resonance in product(lifts, shares, resonances):
        assert gap_induction_holds(lift, share, 6, resonance)
    assert separation_factor(HALF, ZERO) == Q(3, 2)
    assert gap_after(HALF, ZERO, 3) == Q(27, 8)
    state = integrate(split_society(HALF, ZERO), 3)[-1]
    assert state.capacity["insider"] == Q(27, 8) and state.capacity["outsider"] == ONE


def test_only_an_even_landing_holds_the_groups_together() -> None:
    assert separation_factor(HALF, ONE) == ONE
    assert gap_after(HALF, ONE, 50) == ONE
    assert rounds_to_exceed(HALF, ONE, Q(2)) is None
    # Any smaller share separates without bound.
    assert separation_factor(HALF, Q(9, 10)) > ONE
    # The factor is 30/29, and (30/29) ** 204 is the first power above 1000.
    assert rounds_to_exceed(HALF, Q(9, 10), Q(1000)) == 204
    assert rounds_to_exceed(HALF, ZERO, Q(3)) == 3
    assert rounds_to_exceed(HALF, ZERO, HALF) == 0
    with pytest.raises(ValueError):
        rounds_to_exceed(HALF, Q(9, 10), Q(1000), budget=10)


def test_an_even_offer_across_a_gap_in_resonance_still_separates() -> None:
    assert separation_factor(HALF, ONE, Q(1, 4)) == Q(4, 3)
    # Offering the out-group four times as much lands evenly, and takes four times the ability.
    assert separation_factor(HALF, Q(4), Q(1, 4)) == ONE
    assert offer_needed(HALF, Q(1, 4)) == Q(2)
    assert reaches(Q(2), HALF, Q(1, 4)) and not reaches(ONE, HALF, Q(1, 4))


def test_as_capacity_grows_only_the_choice_remains() -> None:
    """The factor rises toward 1 / share and never reaches it; at share zero it passes every bound."""
    for share in (Q(1, 4), HALF, Q(9, 10)):
        limit = separation_limit(share)
        assert limit == ONE / share
        factors = [separation_factor(Q(10**k), share) for k in range(7)]
        assert all(earlier < later < limit for earlier, later in zip(factors, factors[1:]))
        assert limit - factors[-1] < Q(1, 10**4)
    assert separation_limit(ONE) == ONE
    assert separation_limit(HALF, HALF) == Q(4)
    assert separation_limit(ZERO) == OMEGA
    assert separation_limit(ONE, ZERO) == OMEGA
    assert [separation_factor(Q(10**k), ZERO) for k in range(3)] == [Q(2), Q(11), Q(101)]


def test_no_offer_lands_at_resonance_zero_and_reach_never_gets_there() -> None:
    with pytest.raises(ValueError):
        offer_needed(HALF, ZERO)
    assert not reaches(Q(10**9), HALF, ZERO)
    floors = [reach_floor(Q(10**k), HALF) for k in range(6)]
    assert all(later < earlier for earlier, later in zip(floors, floors[1:]))
    assert all(floor > ZERO for floor in floors)
    assert reaches(Q(10**5), HALF, floors[-1]) and not reaches(Q(10**4), HALF, floors[-1])


def test_orders_of_magnitude_are_exact() -> None:
    cases = {Q(1): 0, Q(9): 0, Q(10): 1, Q(999): 2, Q(1000): 3, Q(1, 10): -1, Q(99, 1000): -2, Q(1, 3): -1,
             Q(10**30): 30, Q(10**30 - 1): 29}
    for amount, order in cases.items():
        assert orders_of_magnitude(amount) == order
    with pytest.raises(ValueError):
        orders_of_magnitude(ZERO)


def test_a_consistent_set_of_outputs_fixes_one_love_per_symbol() -> None:
    care, wait, harm = Symbol("care"), Symbol("wait"), Symbol("harm")
    observations = [
        ((care, care, wait), Q(5, 8)),
        ((care, wait), Q(3, 8)),
        ((wait, harm), Q(0)),
        ((care, care, harm), Q(3, 8)),
    ]
    solution = solve_love_per_symbol(observations)
    assert solution == {care: Q(1, 4), wait: Q(1, 8), harm: Q(-1, 8)}
    assert symbol_counts((care, care, wait)) == {care: 2, wait: 1}
    for utterance, observed in observations:
        assert predicted_lift(utterance, solution) == observed
    assert predicted_lift((), solution) == ZERO


def test_outputs_that_contradict_or_underdetermine_are_refused() -> None:
    care, wait = Symbol("care"), Symbol("wait")
    with pytest.raises(LoveSystemError, match="inconsistent"):
        solve_love_per_symbol([((care,), Q(1, 4)), ((care,), Q(1, 2))])
    with pytest.raises(LoveSystemError, match="underdetermined"):
        solve_love_per_symbol([((care, wait), Q(1, 4))])
    with pytest.raises(LoveSystemError, match="underdetermined"):
        solve_love_per_symbol([])
    with pytest.raises(LoveSystemError):
        predicted_lift((wait,), {care: Q(1, 4)})
    with pytest.raises(TypeError):
        symbol_counts(("care",))  # type: ignore[arg-type]


def test_the_declared_directions_of_love_and_power_hold_for_the_forms_given() -> None:
    powers = [Q(10**k) for k in range(5)]
    for exponent in (1, 2, 3):
        abilities = [ability_from_power(power, exponent) for power in powers[1:]]
        assert all(earlier < later for earlier, later in zip(abilities, abilities[1:]))
    assert ability_from_power(Q(7), 0) == ONE
    assert power_after(Q(4), HALF, HALF) == Q(5)
    assert power_after(Q(4), ONE, HALF) > power_after(Q(4), HALF, HALF)
    # A negative coefficient lowers the share offered to everyone, so the groups part faster.
    falling = [global_share_under_power(ONE, Q(-1, 4), power) for power in powers]
    assert falling == [ONE, Q(3, 4), HALF, Q(1, 4), ZERO]
    parting = [separation_factor(HALF, share) for share in falling]
    assert all(earlier < later for earlier, later in zip(parting, parting[1:]))
    # The other case the declaration allows: a positive coefficient.
    rising = [global_share_under_power(HALF, Q(1, 4), power) for power in powers]
    assert rising == [HALF, Q(3, 4), ONE, ONE, ONE]


def test_malformed_networks_and_arguments_are_refused() -> None:
    two = {"a": ONE, "b": ONE}
    with pytest.raises(ValueError):
        LoveNetwork({})
    with pytest.raises(ValueError):
        LoveNetwork({"a": ZERO})
    with pytest.raises(ValueError):
        LoveNetwork(two, {("a", "b"): Q(-1, 2)})
    with pytest.raises(ValueError):
        LoveNetwork(two, {("a", "a"): HALF})
    with pytest.raises(ValueError):
        LoveNetwork(two, {}, frozenset({("a", "ghost")}))
    with pytest.raises(ValueError):
        LoveNetwork(two, {}, frozenset(), {("a", "b"): Q(3, 2)})
    with pytest.raises(TypeError):
        LoveNetwork({"a": 1})  # type: ignore[dict-item]
    with pytest.raises(ValueError):
        integrate(LoveNetwork(two), -1)
    with pytest.raises(ValueError):
        separation_factor(HALF, ONE, Q(3, 2))
    with pytest.raises(ValueError):
        ability_from_power(Q(2), -1)
    with pytest.raises(ValueError):
        reach_floor(ZERO, HALF)


# --------------------------------------------------------------------------
# normalizing to one
# --------------------------------------------------------------------------

GROUPS = (
    {"small": Q(1), "middle": Q(2), "large": Q(4)},
    {"a": Q(3), "b": Q(3), "c": Q(3)},
    {"a": Q(1, 2), "b": Q(5), "c": Q(7, 3), "d": Q(9)},
)


def sign(value: Q) -> int:
    return (value > ZERO) - (value < ZERO)


def test_proportional_steps_spread_capacity_by_ratio_about_one() -> None:
    spread = gc.geometric_spread(ONE, 4)
    assert spread == {Q(1, 16): 1, Q(1, 4): 4, ONE: 6, Q(4): 4, Q(16): 1}
    histories = sum(spread.values())
    assert histories == 2**4
    # A capacity and its reciprocal are equally common, and nothing reaches zero.
    assert all(spread[ONE / capacity] == count for capacity, count in spread.items())
    assert min(spread) > ZERO
    # The middle is exactly 1; the average is above it: (5/4) ** 4.
    average = sum((capacity * Q(count) for capacity, count in spread.items()), ZERO) / Q(histories)
    assert average == Q(625, 256)
    assert gc.compare_to_geometric_mean({"low": Q(1, 4), "mid": ONE, "high": Q(4)}, "mid") == 0
    assert gc.compare_to_geometric_mean({"low": Q(1, 4), "mid": ONE, "high": Q(4)}, "high") == 1


def test_with_equal_use_a_source_is_whoever_holds_more_of_the_ability_than_of_the_capacity() -> None:
    for capacities, exponent in product(GROUPS, (0, 1, 2, 3)):
        scale = Q(1, 64)
        society = gc.uniform_society(capacities, exponent, scale=scale)
        total = sum(capacities.values(), ZERO)
        total_ability = sum((capacity_power(value, exponent) for value in capacities.values()), ZERO)
        for entity in capacities:
            gap = gc.ability_share(capacities, entity, exponent) - gc.capacity_share(capacities, entity)
            assert society.net_flow(entity) == scale * total * total_ability * gap


def capacity_power(value: Q, exponent: int) -> Q:
    result = ONE
    for _ in range(exponent):
        result = result * value
    return result


def test_what_a_capacity_above_the_group_means_depends_on_how_ability_rises_with_capacity() -> None:
    capacities = GROUPS[0]
    flat = gc.uniform_society(capacities, 0, scale=Q(1, 8))
    assert [flat.net_flow(e) for e in capacities] == [HALF, Q(1, 8), Q(-5, 8)]
    # Ability in step with capacity: size says nothing, everyone is even.
    level = gc.uniform_society(capacities, 1, scale=Q(1, 16))
    assert all(level.net_flow(e) == ZERO for e in capacities)
    steep = gc.uniform_society(capacities, 2, scale=Q(1, 64))
    assert [steep.net_flow(e) for e in capacities] == [Q(-7, 32), Q(-7, 32), Q(7, 16)]


def test_with_ability_in_step_with_capacity_a_source_uses_more_of_it_than_those_it_could_love() -> None:
    uses_by_group = (
        {"small": HALF, "middle": Q(1, 4), "large": Q(3, 4)},
        {"a": ONE, "b": ZERO, "c": HALF},
        {"a": Q(1, 3), "b": Q(1, 3), "c": Q(1, 3), "d": Q(2, 3)},
    )
    scale = Q(1, 16)
    for capacities, uses in zip(GROUPS, uses_by_group):
        society = gc.uniform_society(capacities, 1, uses, scale)
        total = sum(capacities.values(), ZERO)
        for entity, capacity in capacities.items():
            lead = uses[entity] - gc.reference_use(capacities, uses, entity)
            assert society.net_flow(entity) == scale * capacity * (total - capacity) * lead
            assert sign(society.net_flow(entity)) == sign(lead)


def test_the_same_entity_with_the_same_decision_is_a_source_in_one_group_and_a_sink_in_another() -> None:
    capacities = {"x": Q(2), "a": Q(2), "b": Q(4)}
    among_the_sparing = gc.uniform_society(capacities, 1, {"x": HALF, "a": Q(1, 4), "b": Q(1, 4)}, Q(1, 16))
    among_the_generous = gc.uniform_society(capacities, 1, {"x": HALF, "a": Q(3, 4), "b": Q(3, 4)}, Q(1, 16))
    assert among_the_sparing.net_flow("x") == Q(3, 16)
    assert among_the_generous.net_flow("x") == Q(-3, 16)


def test_a_measure_normalized_to_its_group_cannot_see_how_much_the_group_loves() -> None:
    capacities = {"x": Q(2), "a": Q(2), "b": Q(4)}
    barely = gc.uniform_society(capacities, 1, {e: Q(1, 10) for e in capacities}, Q(1, 16))
    fully = gc.uniform_society(capacities, 1, {e: ONE for e in capacities}, Q(1, 16))
    for society in (barely, fully):
        assert all(society.net_flow(e) == ZERO for e in capacities)
    assert gc.growth_rate(barely) == Q(1, 32)
    assert gc.growth_rate(fully) == Q(5, 16)


def test_capacity_records_being_loved_unless_love_is_multiplicative_and_then_it_records_giving() -> None:
    equal = {"generous": ONE, "middling": ONE, "sparing": ONE}
    uses = {"generous": ONE, "middling": HALF, "sparing": Q(1, 4)}
    plain = gc.uniform_society(equal, 0, uses, HALF)
    assert plain.step().capacity == {"generous": Q(11, 8), "middling": Q(13, 8), "sparing": Q(7, 4)}
    multiplied = gc.uniform_society(equal, 0, uses, HALF, multiplicative=True)
    assert multiplied.step().capacity == {"generous": Q(11, 8), "middling": Q(21, 16), "sparing": Q(19, 16)}
    for rounds in (1, 3, 6):
        after_plain = integrate(plain, rounds)[-1].capacity
        after_multiplied = integrate(multiplied, rounds)[-1].capacity
        # Plain: the one who gives most ends below the group. Multiplicative: above it.
        assert gc.compare_to_geometric_mean(after_plain, "generous") == -1
        assert gc.compare_to_geometric_mean(after_plain, "sparing") == 1
        assert gc.compare_to_geometric_mean(after_multiplied, "generous") == 1
        assert gc.compare_to_geometric_mean(after_multiplied, "sparing") == -1


def test_malformed_groups_are_refused() -> None:
    with pytest.raises(ValueError):
        gc.uniform_society({"only": ONE})
    with pytest.raises(ValueError):
        gc.uniform_society({"a": ONE, "b": ONE}, uses={"a": ONE})
    with pytest.raises(ValueError):
        gc.uniform_society({"a": ONE, "b": ONE}, uses={"a": ONE, "b": Q(3, 2)})
    with pytest.raises(ValueError):
        gc.uniform_society({"a": ONE, "b": ONE}, exponent=-1)
    with pytest.raises(ValueError):
        gc.geometric_spread(ZERO, 3)
    with pytest.raises(ValueError):
        gc.capacity_share({"a": ONE, "b": ZERO}, "a")
