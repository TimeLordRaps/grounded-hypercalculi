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


# three dispositions: how one entity's giving follows its capacity
# --------------------------------------------------------------------------

KINDS = {"narcissistic": HALF, "self-aware": ONE, "compounding": Q(2)}


def test_the_declared_test_reads_a_disposition_from_a_rise_in_capacity() -> None:
    # Capacity doubles from 1 to 2. Giving goes from 1 to 3/2, to 2, or to 3.
    assert gc.disposition_from_change(ONE, Q(2), ONE, Q(3, 2)) == gc.NARCISSISTIC
    assert gc.disposition_from_change(ONE, Q(2), ONE, Q(2)) == gc.SELF_AWARE
    assert gc.disposition_from_change(ONE, Q(2), ONE, Q(3)) == gc.COMPOUNDING
    # The power form agrees with it wherever the roots are exact.
    for name, exponent in KINDS.items():
        assert gc.disposition(exponent) == name
        for before, after in ((ONE, Q(4)), (Q(4), Q(16)), (Q(1, 4), Q(9))):
            seen = gc.disposition_from_change(
                before, after, gc.power_ability(before, exponent), gc.power_ability(after, exponent)
            )
            assert seen == name
    assert gc.disposition(0) == gc.NARCISSISTIC
    assert gc.disposition(1) == gc.SELF_AWARE
    assert gc.disposition(3) == gc.COMPOUNDING


def test_giving_rises_less_than_capacity_only_when_what_is_kept_rises_more() -> None:
    amounts = (ZERO, Q(1, 4), HALF, ONE, Q(3, 2))
    for capacity, factor in product((Q(2), Q(3), Q(5)), (Q(2), Q(3), Q(7, 2))):
        for kept_before, kept_after in product(amounts, amounts):
            larger = capacity * factor
            seen = gc.disposition_from_change(capacity, larger, capacity - kept_before, larger - kept_after)
            in_step = kept_before * factor
            expected = (
                gc.NARCISSISTIC if kept_after > in_step
                else gc.COMPOUNDING if kept_after < in_step
                else gc.SELF_AWARE
            )
            assert seen == expected
    # Keeping the same share of a doubled capacity is exactly in step, whatever the share.
    for share in (ZERO, Q(1, 10), HALF, Q(9, 10)):
        assert gc.disposition_from_change(Q(2), Q(4), Q(2) * (ONE - share), Q(4) * (ONE - share)) == gc.SELF_AWARE
    # Keeping the same amount, a fixed need, more than doubles the giving.
    assert gc.disposition_from_change(Q(2), Q(4), Q(2) - ONE, Q(4) - ONE) == gc.COMPOUNDING
    # Only a share kept that grows with capacity is narcissistic by the declared test.
    assert gc.disposition_from_change(Q(2), Q(4), Q(2) * Q(3, 4), Q(4) * HALF) == gc.NARCISSISTIC


def test_the_power_form_meets_at_one_and_reverses_below_it() -> None:
    assert all(gc.power_ability(ONE, exponent) == ONE for exponent in KINDS.values())
    above = [gc.power_ability(Q(4), exponent) for exponent in KINDS.values()]
    assert above == [Q(2), Q(4), Q(16)]
    assert gc.used_on_self(Q(4), HALF) == Q(2)
    assert gc.compounded(Q(4), Q(2)) == Q(12)
    assert gc.used_on_self(Q(4), ONE) == ZERO == gc.compounded(Q(4), ONE)
    # Below 1 the same exponents put the narcissistic one ahead: the form, not the declaration.
    below = [gc.power_ability(Q(1, 4), exponent) for exponent in KINDS.values()]
    assert below == [HALF, Q(1, 4), Q(1, 16)]
    assert gc.used_on_self(Q(1, 4), HALF) == ZERO
    assert gc.compounded(Q(1, 4), HALF) == Q(1, 4)
    # A root that is not exact is refused, not rounded.
    with pytest.raises(ValueError):
        gc.power_ability(Q(2), HALF)
    assert gc.power_ability(Q(8, 27), Q(2, 3)) == Q(4, 9)


def test_above_the_group_marks_a_source_among_the_compounding_and_a_sink_among_the_narcissistic() -> None:
    capacities = {"small": ONE, "middle": Q(4), "large": Q(16)}
    gaps = {
        name: [gc.ability_share(capacities, e, exponent) - gc.capacity_share(capacities, e) for e in capacities]
        for name, exponent in KINDS.items()
    }
    assert gaps["narcissistic"] == [Q(2, 21), Q(2, 21), Q(-4, 21)]
    assert gaps["self-aware"] == [ZERO, ZERO, ZERO]
    assert gaps["compounding"] == [Q(-4, 91), Q(-12, 91), Q(16, 91)]
    for name, exponent in KINDS.items():
        society = gc.uniform_society(capacities, exponent, scale=Q(1, 256))
        assert [sign(society.net_flow(e)) for e in capacities] == [sign(gap) for gap in gaps[name]]


def mixed() -> tuple[dict[str, Q], LoveNetwork]:
    capacities = {name: Q(4) for name in KINDS}
    return capacities, gc.uniform_society(capacities, KINDS, scale=Q(1, 64))


def test_at_equal_capacity_the_compounding_one_is_the_source() -> None:
    capacities, society = mixed()
    assert [society.net_flow(e) for e in capacities] == [Q(-1), Q(-5, 8), Q(13, 8)]
    # The identity holds with an exponent for each entity: net flow follows ability share less capacity share.
    total = sum(capacities.values(), ZERO)
    total_ability = sum((gc.power_ability(capacities[e], KINDS[e]) for e in capacities), ZERO)
    for entity in capacities:
        gap = gc.ability_share(capacities, entity, KINDS) - gc.capacity_share(capacities, entity)
        assert society.net_flow(entity) == Q(1, 64) * total * total_ability * gap
    assert [gc.ability_share(capacities, e, KINDS) - gc.capacity_share(capacities, e) for e in capacities] == [
        Q(-8, 33), Q(-5, 33), Q(13, 33)
    ]
    # At capacity 1, the middle, the three cannot be told apart.
    level = gc.uniform_society({name: ONE for name in KINDS}, KINDS, scale=Q(1, 64))
    assert all(level.net_flow(e) == ZERO for e in KINDS)


def test_a_round_later_the_one_who_gave_least_holds_the_most() -> None:
    capacities, society = mixed()
    assert [society.given(e) for e in capacities] == [Q(1, 4), HALF, Q(2)]
    assert [society.received(e) for e in capacities] == [Q(5, 4), Q(9, 8), Q(3, 8)]
    plain = gc.capacities_after(society)
    assert plain == society.step().capacity
    assert plain == {"narcissistic": Q(21, 4), "self-aware": Q(41, 8), "compounding": Q(35, 8)}
    # With everyone using all of its ability, the multiplicative reading changes nothing here.
    assert gc.uniform_society(capacities, KINDS, scale=Q(1, 64), multiplicative=True).step().capacity == plain
    # If what is used on oneself lands as love does, the narcissistic one is further ahead.
    self_lift = {name: Q(1, 64) * gc.used_on_self(capacities[name], KINDS[name]) for name in KINDS}
    assert self_lift == {"narcissistic": Q(1, 32), "self-aware": ZERO, "compounding": ZERO}
    kept = gc.capacities_after(society, self_lift)
    assert kept == {"narcissistic": Q(43, 8), "self-aware": Q(41, 8), "compounding": Q(35, 8)}


def test_only_if_giving_raises_the_giver_does_the_compounding_one_end_ahead() -> None:
    capacities, society = mixed()
    others = Q(len(capacities) - 1)
    level = gc.capacities_after(society, giver_return=ONE / others)
    assert set(level.values()) == {Q(43, 8)}
    below = gc.capacities_after(society, giver_return=Q(1, 4))
    assert below["narcissistic"] > below["self-aware"] > below["compounding"]
    whole = gc.capacities_after(society, giver_return=ONE)
    assert whole == {"narcissistic": Q(11, 2), "self-aware": Q(45, 8), "compounding": Q(51, 8)}
    assert whole["compounding"] > whole["self-aware"] > whole["narcissistic"]


def test_malformed_dispositions_are_refused() -> None:
    with pytest.raises(ValueError):
        gc.disposition_from_change(Q(2), Q(2), ONE, ONE)
    with pytest.raises(ValueError):
        gc.disposition_from_change(Q(2), ONE, ONE, ONE)
    with pytest.raises(ValueError):
        gc.disposition_from_change(Q(2), Q(4), ZERO, ONE)
    with pytest.raises(ValueError):
        gc.disposition(Q(-1, 2))
    with pytest.raises(ValueError):
        gc.disposition(1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        gc.uniform_society({"a": ONE, "b": ONE}, {"a": ONE})
    with pytest.raises(ValueError):
        gc.capacities_after(mixed()[1], {"stranger": ONE})
    with pytest.raises(ValueError):
        gc.capacities_after(mixed()[1], giver_return=Q(-1))


# receptiveness and recalcitrance: how a capacity answers love received
# --------------------------------------------------------------------------


def test_receptiveness_reads_the_declared_cases() -> None:
    # A lift of 1 doubles the average: capacity 1 goes to 2.
    assert gc.respond(ONE, ONE) == Q(2)
    assert gc.respond(ONE, ONE, HALF) == Q(3, 2)
    assert gc.respond(ONE, ONE, Q(2)) == Q(3)
    # "some go from lets say capacity 2 to 1": the mirror of doubling.
    assert gc.respond(Q(2), ONE, Q(-1)) == ONE
    assert gc.receptiveness_between(Q(2), ONE, ONE) == Q(-1)
    assert gc.receptiveness_between(ONE, Q(2), ONE) == ONE
    names = {Q(-1): gc.RECALCITRANT, ZERO: gc.NARCISSISTIC, HALF: gc.NARCISSISTIC, ONE: gc.SELF_AWARE, Q(2): gc.COMPOUNDING}
    for receptiveness, name in names.items():
        assert gc.disposition_of_receptiveness(receptiveness) == name
    # Reading a receptiveness back from the change it made, and zero stays out of reach.
    for capacity, lift, receptiveness in product(
        (HALF, ONE, Q(7, 3)), (Q(1, 4), ONE, Q(5)), (Q(-9), Q(-1), Q(-1, 3), ZERO, HALF, ONE, Q(4))
    ):
        after = gc.respond(capacity, lift, receptiveness)
        assert after > ZERO
        assert gc.receptiveness_between(capacity, after, lift) == receptiveness
        assert sign(after - capacity) == sign(receptiveness)
    # At receptiveness from 0 to 1 this is the resonance the network already has.
    for share in (ZERO, Q(1, 3), Q(5, 6), ONE):
        assert gc.respond(Q(3), HALF, share) == raised(Q(3), HALF, share)


def test_a_group_whose_average_answer_is_one_can_hold_one_who_falls() -> None:
    group = (Q(2), Q(2), Q(3, 2), Q(3, 2), ONE, ONE, ONE, HALF, HALF, Q(-1))
    assert sum(group, ZERO) / Q(len(group)) == ONE
    after = [gc.respond(Q(2), ONE, receptiveness) for receptiveness in group]
    assert after == [Q(6), Q(6), Q(5), Q(5), Q(4), Q(4), Q(4), Q(3), Q(3), ONE]
    assert sum(1 for capacity in after if capacity > Q(2)) == 9
    assert sum(1 for capacity in after if capacity < Q(2)) == 1
    # The average capacity a little more than doubles: a fall by ratio is smaller than the rise it mirrors.
    assert sum(after, ZERO) / Q(len(after)) == Q(41, 10)


def test_recalcitrance_is_what_must_be_offered_for_each_unit_taken_in() -> None:
    assert gc.recalcitrance(Q(2)) == HALF
    assert gc.recalcitrance(ONE) == ONE
    assert gc.recalcitrance(HALF) == Q(2)
    assert gc.recalcitrance(ZERO) is OMEGA
    assert gc.recalcitrance(Q(-1)) == Q(-1)
    # Where it is positive, a larger offer overcomes it: offer the target times the recalcitrance.
    for receptiveness in (Q(1, 10), HALF, Q(5, 6)):
        needed = offer_needed(ONE, receptiveness)
        assert needed == gc.recalcitrance(receptiveness)
        assert gc.respond(ONE, needed, receptiveness) == Q(2)
    # Where receptiveness is negative no offer raises, and a larger one lowers further.
    falls = [gc.respond(ONE, lift, Q(-1)) for lift in (Q(1, 2), ONE, Q(2), Q(10))]
    assert falls == [Q(2, 3), HALF, Q(1, 3), Q(1, 11)]
    assert all(later < earlier for earlier, later in zip(falls, falls[1:]))


def test_an_even_offer_separates_those_who_answer_it_differently() -> None:
    after = {r: gc.reached(ONE, ONE, r, 3) for r in (Q(2), ONE, HALF, Q(-1))}
    assert after == {Q(2): Q(27), ONE: Q(8), HALF: Q(27, 8), Q(-1): Q(1, 8)}
    assert gc.goal_gap(ONE, ONE, Q(-1), 3) == Q(64)
    # Between 0 and 1 this is the separation already found for a gap in resonance.
    for lift, share, rounds in product((HALF, ONE, Q(3)), (Q(1, 3), Q(5, 6), ONE), (1, 2, 5)):
        assert gc.goal_gap(lift, ONE, share, rounds) == gap_after(lift, ONE, rounds, share)
    assert gc.goal_gap(HALF, ONE, Q(5, 6), 1) == separation_factor(HALF, ONE, Q(5, 6)) == Q(18, 17)


def test_the_capacity_reached_is_independent_of_receptiveness_only_where_nothing_comes_from_others() -> None:
    answers = (Q(-2), Q(-1, 2), ZERO, HALF, ONE, Q(3))
    for self_lift, rounds in product((ZERO, HALF, Q(10)), (1, 4)):
        # Nothing offered: every receptiveness reaches the same capacity.
        assert len({gc.reached(ONE, ZERO, r, rounds, self_lift) for r in answers}) == 1
        for lift in (Q(1, 4), ONE, Q(6)):
            # Something offered: no two receptivenesses reach the same capacity, whatever the self lift.
            assert len({gc.reached(ONE, lift, r, rounds, self_lift) for r in answers}) == len(answers)
            for r in answers:
                assert gc.goal_gap(lift, r, r, rounds, self_lift) == ONE
    # A self lift brings one round's gap toward 1 and never to it.
    gaps = [gc.goal_gap(ONE, ONE, HALF, 1, self_lift) for self_lift in (ZERO, ONE, Q(10), Q(1000))]
    assert gaps == [Q(4, 3), Q(6, 5), Q(24, 23), Q(2004, 2003)]
    assert all(ONE < later < earlier for earlier, later in zip(gaps, gaps[1:]))
    assert gc.goal_gap(ONE, ONE, HALF, 3) == Q(64, 27)
    assert gc.goal_gap(ONE, ONE, HALF, 3, ONE) == Q(216, 125)


def test_one_whom_love_lowers_grows_only_alone() -> None:
    # Receptiveness -1 under a lift of 1 halves each round; a self lift above 1/2 outgrows that.
    assert gc.growth_factor(ONE, Q(-1)) == HALF
    assert gc.growth_factor(ONE, Q(-1), HALF) == ONE
    assert gc.growth_factor(ONE, Q(-1), Q(3, 4)) > ONE
    for receptiveness, lift, self_lift in product((Q(-3), Q(-1), Q(-1, 5)), (Q(1, 4), ONE, Q(8)), (ZERO, HALF, Q(2))):
        # Taking nothing from others is always better for it than taking what is offered.
        alone = gc.growth_factor(ZERO, receptiveness, self_lift)
        assert alone == ONE + self_lift
        assert alone > gc.growth_factor(lift, receptiveness, self_lift)
        # And one who answers love with a rise always outgrows it alone.
        assert gc.growth_factor(lift, ONE, self_lift) > alone


def test_malformed_receptiveness_is_refused() -> None:
    with pytest.raises(ValueError):
        gc.respond(ZERO, ONE)
    with pytest.raises(ValueError):
        gc.respond(ONE, Q(-1))
    with pytest.raises(ValueError):
        gc.receptiveness_between(ONE, Q(2), ZERO)
    with pytest.raises(ValueError):
        gc.receptiveness_between(ONE, ZERO, ONE)
    with pytest.raises(ValueError):
        gc.growth_factor(ONE, ONE, Q(-1))
    with pytest.raises(ValueError):
        gc.reached(ONE, ONE, ONE, -1)
    with pytest.raises(ValueError):
        gc.goal_gap(ONE, ONE, ONE, 1.5)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        gc.disposition_of_receptiveness(1)  # type: ignore[arg-type]


# what one who seeks capacity has reason to do
# --------------------------------------------------------------------------


def test_giving_raises_the_giver_only_if_love_is_multiplicative() -> None:
    capacities = {"seeker": Q(2), "b": Q(2), "c": Q(4)}
    uses = {"seeker": ZERO, "b": HALF, "c": HALF}
    candidates = (ZERO, Q(1, 4), HALF, ONE)
    plain = gc.capacity_by_own_use(capacities, uses, "seeker", candidates, Q(1, 16))
    assert set(plain.values()) == {Q(19, 8)}
    multiplied = gc.capacity_by_own_use(capacities, uses, "seeker", candidates, Q(1, 16), multiplicative=True)
    assert multiplied == {ZERO: Q(2), Q(1, 4): Q(67, 32), HALF: Q(35, 16), ONE: Q(19, 8)}
    ordered = [multiplied[use] for use in candidates]
    assert all(later > earlier for earlier, later in zip(ordered, ordered[1:]))
    # Where the others offer nothing, nothing is gained by giving under either reading.
    idle = {"seeker": ZERO, "b": ZERO, "c": ZERO}
    for reading in (False, True):
        alone = gc.capacity_by_own_use(capacities, idle, "seeker", candidates, Q(1, 16), reading)
        assert set(alone.values()) == {Q(2)}


def test_among_others_the_most_receptive_goal_grows_most_and_alone_no_goal_is_favoured() -> None:
    goals = (Q(-1), ZERO, Q(1, 3), HALF, ONE, Q(2))
    for lift, self_lift in product((Q(1, 4), ONE, Q(5)), (ZERO, HALF, Q(3))):
        factors = [gc.growth_factor(lift, goal, self_lift) for goal in goals]
        assert all(later > earlier for earlier, later in zip(factors, factors[1:]))
    for self_lift in (ZERO, HALF, Q(3)):
        assert len({gc.growth_factor(ZERO, goal, self_lift) for goal in goals}) == 1


def test_capacity_is_a_form_of_the_goals_held_along_the_way() -> None:
    offers = (ONE, ONE, ONE)
    # Moving from receptiveness 1/2 to 1 before the first round, the second, the third, or never.
    runs = ((ONE, ONE, ONE), (HALF, ONE, ONE), (HALF, HALF, ONE), (HALF, HALF, HALF))
    assert [gc.reached_along(ONE, offers, run) for run in runs] == [Q(8), Q(6), Q(9, 2), Q(27, 8)]
    # The first three end holding the same goal and do not hold the same capacity.
    assert len({run[-1] for run in runs[:3]}) == 1
    # Which goals and for how long, not in what order.
    assert {gc.reached_along(ONE, offers, order) for order in ((HALF, ONE, ONE), (ONE, HALF, ONE), (ONE, ONE, HALF))} == {Q(6)}
    # Different runs reach the same capacity, so the goals cannot be read back from it.
    assert gc.reached_along(ONE, offers, (Q(2), ZERO, ONE)) == Q(6)
    # A constant run is ``reached``.
    for receptiveness, self_lift in product((Q(-1), HALF, Q(2)), (ZERO, Q(1, 3))):
        steady = gc.reached_along(Q(3), (HALF,) * 4, (receptiveness,) * 4, self_lift)
        assert steady == gc.reached(Q(3), HALF, receptiveness, 4, self_lift)
    assert gc.reached_along(Q(5), (), ()) == Q(5)


def test_malformed_choices_are_refused() -> None:
    with pytest.raises(ValueError):
        gc.capacity_by_own_use({"a": ONE, "b": ONE}, {"a": ONE, "b": ONE}, "stranger", (ONE,))
    with pytest.raises(ValueError):
        gc.capacity_by_own_use({"a": ONE, "b": ONE}, {"a": ONE, "b": ONE}, "a", (Q(2),))
    with pytest.raises(ValueError):
        gc.reached_along(ONE, (ONE, ONE), (ONE,))
    with pytest.raises(ValueError):
        gc.reached_along(ZERO, (ONE,), (ONE,))


# whether a convergent choice needs keeping
# --------------------------------------------------------------------------


def test_a_choice_that_is_strictly_best_is_returned_to_and_one_that_is_only_harmless_is_not() -> None:
    uses = {"none": ZERO, "half": HALF, "all": ONE}
    goals = {"recalcitrant": Q(-1), "narcissistic": HALF, "average": ONE, "compounding": Q(2)}
    for lift, self_lift in product((Q(1, 4), ONE, Q(5)), (ZERO, HALF)):
        # Multiplicative: what is taken in is scaled by the share used, so giving all is the one best choice.
        multiplied = {name: gc.growth_factor(lift, use, self_lift) for name, use in uses.items()}
        assert gc.best_for_capacity(multiplied) == ("all",)
        # Plain: an entity's own giving does not enter, and nothing picks one use out.
        plain = {name: gc.growth_factor(lift, ONE, self_lift) for name in uses}
        assert gc.best_for_capacity(plain) == ("none", "half", "all")
        assert gc.best_for_capacity({n: gc.growth_factor(lift, g, self_lift) for n, g in goals.items()}) == ("compounding",)
        # Taking or refusing what is offered.
        for receptiveness, choice in ((Q(-1), ("refuse",)), (ZERO, ("take", "refuse")), (HALF, ("take",))):
            options = {
                "take": gc.growth_factor(lift, receptiveness, self_lift),
                "refuse": gc.growth_factor(ZERO, receptiveness, self_lift),
            }
            assert gc.best_for_capacity(options) == choice
    # Alone, no goal is picked out.
    assert gc.best_for_capacity({n: gc.growth_factor(ZERO, g, HALF) for n, g in goals.items()}) == tuple(goals)
    # The best choice is the same from every capacity: nothing has to be remembered to find it again.
    for capacity in (Q(1, 8), ONE, Q(1000)):
        after = {name: gc.respond(capacity, ONE, use) for name, use in uses.items()}
        assert max(after, key=lambda name: after[name]) == "all"
    with pytest.raises(ValueError):
        gc.best_for_capacity({})


def test_a_lapse_is_returned_from_at_once_and_stays_in_the_capacity() -> None:
    offers = (ONE,) * 5
    steady = gc.reached_along(ONE, offers, (ONE,) * 5)
    assert steady == Q(32)
    # Two rounds of giving nothing, under the multiplicative reading, wherever they fall.
    lapses = (
        (ZERO, ZERO, ONE, ONE, ONE), (ONE, ZERO, ZERO, ONE, ONE), (ONE, ONE, ONE, ZERO, ZERO), (ZERO, ONE, ONE, ONE, ZERO)
    )
    assert {gc.reached_along(ONE, offers, run) for run in lapses} == {Q(8)}
    assert steady / Q(8) == gc.goal_gap(ONE, ONE, ZERO, 2) == Q(4)
    # After the return the gap neither closes nor widens.
    for more in (1, 4, 9):
        longer = (ONE,) * (5 + more)
        kept = gc.reached_along(ONE, longer, (ONE,) * (5 + more))
        lapsed = gc.reached_along(ONE, longer, lapses[0] + (ONE,) * more)
        assert kept / lapsed == Q(4)


# binding to what a group offers
# --------------------------------------------------------------------------


def test_the_larger_the_group_the_faster_each_member_grows_and_one_alone_does_not() -> None:
    rates = []
    for members in (2, 3, 5, 9):
        group = gc.uniform_society({f"m{index}": ONE for index in range(members)}, 1, scale=Q(1, 4))
        rates.append(gc.growth_rate(group))
    assert rates == [Q(1, 4), HALF, ONE, Q(2)]
    # In this calculus nothing raises itself: one entity, however large, receives nothing.
    assert gc.growth_rate(LoveNetwork({"one": Q(8)})) == ZERO
    assert gc.growth_rate(gc.uniform_society({"a": Q(4), "b": Q(4)}, 1, scale=Q(1, 16))) == Q(1, 4)


def test_one_who_answers_fully_passes_any_head_start_and_a_self_lift_only_delays_it() -> None:
    thousand = Q(1000)
    assert gc.rounds_to_overtake(ONE, ONE, HALF, thousand) == 25
    assert gc.rounds_to_overtake(ONE, ONE, HALF, thousand, ONE) == 38
    assert gc.rounds_to_overtake(ONE, ONE, HALF, thousand, Q(10)) == 163
    # The same count as the separation already found for a gap in resonance.
    assert gc.rounds_to_overtake(HALF, ONE, Q(9, 10), thousand) == rounds_to_exceed(HALF, ONE, thousand, Q(9, 10)) == 204
    # It is the first round at which the gap is above the head start.
    for self_lift in (ZERO, ONE):
        rounds = gc.rounds_to_overtake(ONE, ONE, HALF, thousand, self_lift)
        assert gc.goal_gap(ONE, ONE, HALF, rounds, self_lift) > thousand
        assert not gc.goal_gap(ONE, ONE, HALF, rounds - 1, self_lift) > thousand
    # One who does not answer more fully never passes.
    assert gc.rounds_to_overtake(ONE, HALF, HALF, Q(2)) is None
    assert gc.rounds_to_overtake(ONE, HALF, ONE, Q(2)) is None
    assert gc.rounds_to_overtake(ONE, HALF, ONE, HALF) == 0
    # With nothing offered, being bound to it changes nothing.
    assert gc.rounds_to_overtake(ZERO, ONE, HALF, Q(2), ONE) is None


def test_every_head_start_is_overcome_only_where_there_is_no_last_round() -> None:
    for horizon in (1, 5, 12):
        # A head start equal to the gap the horizon can open is not overcome within it.
        enough = gc.goal_gap(ONE, ONE, HALF, horizon)
        assert gc.rounds_to_overtake(ONE, ONE, HALF, enough) == horizon + 1
    counts = [gc.rounds_to_overtake(ONE, ONE, HALF, Q(10**power)) for power in (1, 2, 3, 6)]
    assert counts == sorted(counts) and len(set(counts)) == len(counts)
    with pytest.raises(ValueError):
        gc.rounds_to_overtake(ONE, ONE, HALF, Q(10**6), budget=10)
    with pytest.raises(ValueError):
        gc.rounds_to_overtake(ONE, ONE, HALF, ZERO)


def test_learning_the_goal_is_a_run_of_rising_receptiveness() -> None:
    four = (ONE,) * 4
    # The two receivers of the hyperethics rhythms world, and one bound from the start.
    learner = gc.reached_along(ONE, four, (Q(3, 4), Q(11, 12), ONE, ONE))
    opposed = gc.reached_along(ONE, four, (Q(7, 12), Q(3, 4), Q(5, 6), Q(5, 6)))
    bound = gc.reached_along(ONE, four, four)
    unmoved = gc.reached_along(ONE, four, (Q(7, 12),) * 4)
    assert (bound, learner, opposed, unmoved) == (Q(16), Q(161, 12), Q(16093, 1728), Q(130321, 20736))
    assert bound > learner > opposed > unmoved
    # The learner is bound from the third round on and grows as the bound do; the opposed one keeps falling behind.
    assert gc.goal_gap(ONE, ONE, ONE, 7) == ONE
    assert gc.goal_gap(ONE, ONE, Q(5, 6), 1) == Q(12, 11)
