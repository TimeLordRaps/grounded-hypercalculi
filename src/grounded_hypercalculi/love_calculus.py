"""Love Calculus: how capacity changes under love, on exact rationals.

A research addition, outside the six calculi of the preprint.

USER-DECLARED (Tyler Roost, 2026-12-04), the reason this module exists:

    Love calculus should be added to grounded-hypercalculi. Tiered from
    language calculus and math calculus and will calculus. Also with love
    calculus we can integrate for the love flow networks. And do inductive
    proofs about the nature of society in a world where some people have the
    capacity to provide infinite or asymmetrically large (phase definitional
    transitional transfinite) amounts of love.

The object is cited, not defined here. The hyperethics love operator
(``docs/love_operator.md`` there) takes love's object to be an entity's
capacity to raise capacity in others, counts a raise where it lands, at the
receiver, and counts it only where the receiver consents. This module is the
calculus of that change. It decides nothing about what love is or who is owed
it.

THE THREE TIERS
---------------
- Math calculus, read as this package's Real Analysis Calculus: every amount
  is a ``GroundedRational``, so every statement below is exact. The one
  transfinite marker is the Ordinal Calculus's ``OMEGA``.
- Will calculus: a capacity over rounds is an accumulating quantity, and the
  love received each round is its difference. ``capacity_trajectory`` and
  ``received_per_round`` are tied by ``will_calculus.difference`` and
  ``accumulate``, which is the fundamental theorem of this calculus: capacity
  gained equals the sum of love received.
- Language calculus: an output is a tuple of ``Symbol``. ``solve_love_per_symbol``
  solves the linear system that ties observed lifts to the symbols of the
  outputs that preceded them.

WHAT IS AND IS NOT CLAIMED
--------------------------
Everything here is arithmetic on declared inputs. No network, lift, resonance,
power or output in this module is an observation of a person, a society or a
language model.

- A giver's lift is a proportion it chooses, and it is held fixed across
  rounds. The form in hyperethics in which a raised giver's lifts rise too is
  not in this module.
- ``gap_induction_holds`` evaluates the base case and each step of an induction
  up to a declared bound. The argument for every number of rounds is the two
  sentences in its docstring; the function checks them and does not replace
  them.
- ``solve_love_per_symbol`` ASSUMES the love an output carries is the sum of
  what its symbols carry. Nothing supports that assumption for a real
  language. An inconsistent system is refused, not fitted, and a consistent
  one shows only that the numbers supplied admit an additive reading. A lift
  that follows an output is not thereby shown to come from it.
- The three power functions give the declared directions a form with free
  parameters. The declared tendency, that power lowers the inclination to
  provide love to everyone, is recorded as an empirical claim "on this planet"
  that is "not necessarily the case". No data is included and none is tested.
- The three dispositions are declared by what happens to giving when capacity
  rises, and ``disposition_from_change`` is that test and nothing more. The
  power form ``capacity ** exponent`` is this module's, and it carries the
  declared reasons only from capacity 1 up: below 1 its order reverses. That
  love used on oneself raises one's own capacity, and that giving raises the
  giver, are two undeclared forms ``capacities_after`` can be asked to apply.
  No one's disposition is measured.
- Corrected by the declarer the same day: capacity is the most one can give,
  so giving and capacity are not two quantities, and the exponent above
  compares a thing with itself. The declared reading is receptiveness: how a
  capacity answers love received, which may be negative. The exponent
  functions stay as arithmetic and are not that reading.
- ``goal_gap`` shows that entities which differ in receptiveness end at
  different capacities under the same offers, and that the difference is gone
  exactly when nothing comes from others. It is a statement about where a
  process of raising arrives. It is not a statement about which combinations
  of capability and goal are possible, and it neither proves nor refutes the
  orthogonality thesis. That receptiveness follows from an entity's goals is
  declared as a possibility and is an input here, not a result. Nothing in
  this module measures intelligence.
- ``capacity_by_own_use`` and ``reached_along`` say what raises an entity's own
  capacity most. That an entity seeks capacity whatever else it seeks is the
  instrumental convergence thesis, cited and not argued here. The module has
  no cost of giving and no final goals: a goal appears only as the
  receptiveness it is supposed to bring.
- ``rounds_to_overtake`` answers one question about a declared argument, that
  a superintelligence's utility dictates binding to the goal structure of a
  group of superintelligences. It says when an entity that answers a group's
  offers fully passes one that does not, whatever the second's head start. The
  declared argument is stated in kinds of reality (base-reality, areality,
  preality, sempiternity) that belong to the hyperreality field, where a
  sempiternity is the object and sempiternality the property it holds. None
  of them is defined, modelled or tested here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple, Union

from .language_calculus import Symbol
from .ordinal_calculus import OMEGA, BoundedOrdinal
from .real_calculus import GroundedRational
from .will_calculus import accumulate

_ZERO = GroundedRational(0)
_ONE = GroundedRational(1)


def _amount(value: object, label: str) -> GroundedRational:
    if not isinstance(value, GroundedRational):
        raise TypeError(f"{label} must be a GroundedRational")
    return value


def _fraction(value: GroundedRational) -> Fraction:
    return Fraction(value.numerator, value.denominator)


def _grounded(value: Fraction) -> GroundedRational:
    return GroundedRational(value.numerator, value.denominator)


# ---------------------------------------------------------------------------
# The difference: a lift.
# ---------------------------------------------------------------------------


def lift_between(before: GroundedRational, after: GroundedRational) -> GroundedRational:
    """The proportion by which a capacity changed: ``(after - before) / before``."""
    if not _amount(before, "before") > _ZERO:
        raise ValueError("a capacity is positive")
    return (_amount(after, "after") - before) / before


def raised(capacity: GroundedRational, lift: GroundedRational, resonance: GroundedRational = _ONE) -> GroundedRational:
    """A capacity after a lift of which the share ``resonance`` is taken in."""
    return _amount(capacity, "capacity") + capacity * _amount(lift, "lift") * _amount(resonance, "resonance")


# ---------------------------------------------------------------------------
# The network and its integral.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LoveNetwork:
    """Entities with a capacity, the lifts they choose, consent, and resonance.

    ``lift[(giver, receiver)]`` is the proportion by which the giver chooses to
    raise the receiver each round, never negative: this is a calculus of
    raising. ``consent`` holds ``(receiver, giver)`` when the receiver consents.
    ``resonance[(giver, receiver)]``, from 0 to 1, is the share of the lift the
    receiver takes in; a pair not stated takes in all of it.
    """

    capacity: Mapping[str, GroundedRational]
    lift: Mapping[Tuple[str, str], GroundedRational] = field(default_factory=dict)
    consent: FrozenSet[Tuple[str, str]] = frozenset()
    resonance: Mapping[Tuple[str, str], GroundedRational] = field(default_factory=dict)

    def __post_init__(self) -> None:
        capacity = dict(self.capacity)
        if not capacity:
            raise ValueError("a network needs at least one entity")
        for entity, value in capacity.items():
            if not _amount(value, f"the capacity of {entity}") > _ZERO:
                raise ValueError("a capacity is positive")
        lift = dict(self.lift)
        resonance = dict(self.resonance)
        for label, pairs in (("lift", lift), ("resonance", resonance)):
            for (giver, receiver), value in pairs.items():
                if giver not in capacity or receiver not in capacity or giver == receiver:
                    raise ValueError(f"{label} names an unknown or reflexive pair: {giver}, {receiver}")
                if _amount(value, label) < _ZERO:
                    raise ValueError(f"a {label} is not negative")
        if any(value > _ONE for value in resonance.values()):
            raise ValueError("resonance is a share from 0 to 1")
        consent = frozenset(self.consent)
        for receiver, giver in consent:
            if giver not in capacity or receiver not in capacity:
                raise ValueError(f"consent names an unknown entity: {receiver}, {giver}")
        object.__setattr__(self, "capacity", capacity)
        object.__setattr__(self, "lift", lift)
        object.__setattr__(self, "resonance", resonance)
        object.__setattr__(self, "consent", consent)

    def landed(self, giver: str, receiver: str) -> GroundedRational:
        """The capacity the giver adds to the receiver in one round; zero without consent."""
        if (receiver, giver) not in self.consent:
            return _ZERO
        lift = self.lift.get((giver, receiver), _ZERO)
        return self.capacity[receiver] * lift * self.resonance.get((giver, receiver), _ONE)

    def given(self, entity: str) -> GroundedRational:
        """What the entity adds to the others in one round."""
        return sum((self.landed(entity, other) for other in self.capacity if other != entity), _ZERO)

    def received(self, entity: str) -> GroundedRational:
        """What the others add to the entity in one round."""
        return sum((self.landed(other, entity) for other in self.capacity if other != entity), _ZERO)

    def net_flow(self, entity: str) -> GroundedRational:
        """Given less received: above zero a source, below zero a sink."""
        return self.given(entity) - self.received(entity)

    def step(self) -> LoveNetwork:
        """The network one round later: each capacity plus what it received.

        Every lift of the round is read from the capacities at its start, so
        the order in which the encounters are listed does not matter.
        """
        capacity = {entity: value + self.received(entity) for entity, value in self.capacity.items()}
        return LoveNetwork(capacity, self.lift, self.consent, self.resonance)


def integrate(network: LoveNetwork, rounds: int) -> Tuple[LoveNetwork, ...]:
    """The network at each of ``rounds`` further rounds, the starting one first."""
    if type(rounds) is not int or rounds < 0:
        raise ValueError("rounds must be a nonnegative integer")
    states = [network]
    for _ in range(rounds):
        states.append(states[-1].step())
    return tuple(states)


def capacity_trajectory(network: LoveNetwork, entity: str, rounds: int) -> Tuple[GroundedRational, ...]:
    """The entity's capacity at the start and after each round."""
    return tuple(state.capacity[entity] for state in integrate(network, rounds))


def received_per_round(network: LoveNetwork, entity: str, rounds: int) -> Tuple[GroundedRational, ...]:
    """The love the entity receives in each round.

    It is the difference of ``capacity_trajectory``: accumulating it from the
    starting capacity gives the trajectory back.
    """
    return tuple(state.received(entity) for state in integrate(network, rounds)[:-1])


def love_integral(network: LoveNetwork, entity: str, rounds: int) -> GroundedRational:
    """All the love the entity receives over the rounds: its capacity at the end less its capacity at the start."""
    start = network.capacity[entity]
    return accumulate(start, received_per_round(network, entity, rounds))[-1] - start


# ---------------------------------------------------------------------------
# Induction on a society with one large giver.
# ---------------------------------------------------------------------------


def separation_factor(
    lift: GroundedRational, outside_share: GroundedRational, resonance: GroundedRational = _ONE
) -> GroundedRational:
    """How much one round moves an in-group and an out-group apart.

    A giver raises its in-group by ``lift`` and offers the out-group
    ``lift * outside_share``, of which the out-group takes in the share
    ``resonance``. One round multiplies the in-group by ``1 + lift`` and the
    out-group by ``1 + lift * outside_share * resonance``, so the ratio between
    them is multiplied by the quotient of the two. It is 1 exactly when
    ``outside_share * resonance`` is 1: an even-handed giver across a gap in
    resonance still separates, and holding the groups together across that gap
    takes offering the out-group more.
    """
    for value, label in ((lift, "lift"), (outside_share, "outside_share"), (resonance, "resonance")):
        if _amount(value, label) < _ZERO:
            raise ValueError(f"{label} is not negative")
    if resonance > _ONE:
        raise ValueError("resonance is a share from 0 to 1")
    return (_ONE + lift) / (_ONE + lift * outside_share * resonance)


def gap_after(
    lift: GroundedRational, outside_share: GroundedRational, rounds: int, resonance: GroundedRational = _ONE
) -> GroundedRational:
    """The in-group's capacity over the out-group's after ``rounds`` rounds, both starting equal: the factor to that power."""
    if type(rounds) is not int or rounds < 0:
        raise ValueError("rounds must be a nonnegative integer")
    factor = separation_factor(lift, outside_share, resonance)
    gap = _ONE
    for _ in range(rounds):
        gap = gap * factor
    return gap


def split_society(
    lift: GroundedRational, outside_share: GroundedRational, resonance: GroundedRational = _ONE
) -> LoveNetwork:
    """A giver, an insider and an outsider of capacity 1, with the giver's two lifts as in ``separation_factor``."""
    separation_factor(lift, outside_share, resonance)
    return LoveNetwork(
        {"giver": _ONE, "insider": _ONE, "outsider": _ONE},
        {("giver", "insider"): lift, ("giver", "outsider"): lift * outside_share},
        frozenset({("insider", "giver"), ("outsider", "giver")}),
        {("giver", "outsider"): resonance},
    )


def gap_induction_holds(
    lift: GroundedRational, outside_share: GroundedRational, rounds: int, resonance: GroundedRational = _ONE
) -> bool:
    """Check, to ``rounds`` rounds, that the gap is the separation factor to the power of the round.

    The induction. Base: before any round the two capacities are equal, so the
    gap is 1, the factor to the power 0. Step: a round multiplies the insider
    by ``1 + lift`` and the outsider by ``1 + lift * outside_share * resonance``,
    so it multiplies the gap by the factor. This function runs the network and
    compares it with the closed form at the base and after every step up to
    the bound. It is evidence for the argument and not a substitute for it.
    """
    states = integrate(split_society(lift, outside_share, resonance), rounds)
    return all(
        state.capacity["insider"] / state.capacity["outsider"] == gap_after(lift, outside_share, n, resonance)
        for n, state in enumerate(states)
    )


def separation_limit(
    outside_share: GroundedRational, resonance: GroundedRational = _ONE
) -> Union[GroundedRational, BoundedOrdinal]:
    """What the separation factor tends to as the giver's lift grows without bound.

    It is ``1 / (outside_share * resonance)``: the giver's capacity drops out
    and only the choice between the groups, and the resonance, remain. Where
    that product is zero the factor is ``1 + lift`` and passes every finite
    bound; ``OMEGA`` is returned there as a marker of that, not as a quantity
    to compute with.
    """
    product = _amount(outside_share, "outside_share") * _amount(resonance, "resonance")
    if product < _ZERO:
        raise ValueError("outside_share and resonance are not negative")
    if product == _ZERO:
        return OMEGA
    return _ONE / product


def rounds_to_exceed(
    lift: GroundedRational,
    outside_share: GroundedRational,
    bound: GroundedRational,
    resonance: GroundedRational = _ONE,
    budget: int = 10_000,
) -> Optional[int]:
    """The fewest rounds after which the gap is above ``bound``; None where it never is.

    The search runs under a declared budget and refuses past it.
    """
    factor = separation_factor(lift, outside_share, resonance)
    gap = _ONE
    if gap > _amount(bound, "bound"):
        return 0
    if not factor > _ONE:
        return None
    for rounds in range(1, budget + 1):
        gap = gap * factor
        if gap > bound:
            return rounds
    raise ValueError("the gap did not pass the bound within the budget")


# ---------------------------------------------------------------------------
# Reaching across resonance.
# ---------------------------------------------------------------------------


def offer_needed(target: GroundedRational, resonance: GroundedRational) -> GroundedRational:
    """The lift that must be offered for ``target`` to be taken in at this resonance.

    Refused at resonance zero: no offer of any size lands there.
    """
    if _amount(target, "target") < _ZERO or _amount(resonance, "resonance") < _ZERO or resonance > _ONE:
        raise ValueError("target is not negative and resonance is a share from 0 to 1")
    if resonance == _ZERO:
        raise ValueError("no offer of any size lands where resonance is zero")
    return target / resonance


def reach_floor(ability: GroundedRational, target: GroundedRational) -> GroundedRational:
    """The least resonance at which a giver of this ability can still land ``target``.

    It falls toward zero as ability grows and is never zero.
    """
    if not _amount(ability, "ability") > _ZERO or not _amount(target, "target") > _ZERO:
        raise ValueError("ability and target are positive")
    return target / ability


def reaches(ability: GroundedRational, target: GroundedRational, resonance: GroundedRational) -> bool:
    """Whether a giver of this ability can land ``target`` on a receiver at this resonance."""
    _amount(ability, "ability")
    _amount(target, "target")
    if _amount(resonance, "resonance") == _ZERO:
        return target == _ZERO
    return offer_needed(target, resonance) <= ability


# ---------------------------------------------------------------------------
# Capacity as orders of magnitude of opportunity.
# ---------------------------------------------------------------------------


def orders_of_magnitude(opportunity: GroundedRational) -> int:
    """The whole number of powers of ten in a positive amount, computed exactly.

    USER-DECLARED (Tyler Roost, 2026-12-04): "Capacity can be measured in a
    quantification of opportunity to provide love across larger orders of
    magnitude."
    """
    if not _amount(opportunity, "opportunity") > _ZERO:
        raise ValueError("an opportunity is positive")
    numerator, denominator = opportunity.numerator, opportunity.denominator

    def at_least(power: int) -> bool:
        if power >= 0:
            return numerator >= denominator * 10**power
        return numerator * 10 ** (-power) >= denominator

    order = len(str(numerator)) - len(str(denominator))
    while not at_least(order):
        order -= 1
    while at_least(order + 1):
        order += 1
    return order


# ---------------------------------------------------------------------------
# The language tier: outputs against lifts.
# ---------------------------------------------------------------------------


class LoveSystemError(ValueError):
    """The observations do not fix one love per symbol."""


def symbol_counts(utterance: Sequence[Symbol]) -> Dict[Symbol, int]:
    """How many times each symbol occurs in an output."""
    counts: Dict[Symbol, int] = {}
    for symbol in utterance:
        if not isinstance(symbol, Symbol):
            raise TypeError("an utterance is a sequence of Symbol")
        counts[symbol] = counts.get(symbol, 0) + 1
    return counts


def predicted_lift(utterance: Sequence[Symbol], per_symbol: Mapping[Symbol, GroundedRational]) -> GroundedRational:
    """The lift the additive reading assigns to an output."""
    total = _ZERO
    for symbol, count in symbol_counts(utterance).items():
        if symbol not in per_symbol:
            raise LoveSystemError(f"no love is known for the symbol {symbol.name!r}")
        total = total + per_symbol[symbol] * GroundedRational(count)
    return total


def solve_love_per_symbol(
    observations: Sequence[Tuple[Sequence[Symbol], GroundedRational]],
) -> Dict[Symbol, GroundedRational]:
    """Solve for the love each symbol carries from outputs and the lifts observed after them.

    Each observation is one equation: the sum, over an output's symbols, of the
    love per symbol equals the observed lift. The system is solved exactly.
    It is refused when the equations contradict each other and when they leave
    any symbol's love undetermined. See the module docstring for what a
    solution does not show.
    """
    rows_in: List[Tuple[Dict[Symbol, int], Fraction]] = []
    for utterance, observed in observations:
        rows_in.append((symbol_counts(utterance), _fraction(_amount(observed, "an observed lift"))))
    symbols = sorted({symbol for counts, _ in rows_in for symbol in counts}, key=lambda s: (s.name, s.is_terminal))
    if not symbols:
        raise LoveSystemError("underdetermined: no symbols were observed")
    rows = [[Fraction(counts.get(symbol, 0)) for symbol in symbols] + [observed] for counts, observed in rows_in]
    pivots: List[int] = []
    rank = 0
    for column in range(len(symbols)):
        pivot = next((r for r in range(rank, len(rows)) if rows[r][column] != 0), None)
        if pivot is None:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        lead = rows[rank][column]
        rows[rank] = [value / lead for value in rows[rank]]
        for r in range(len(rows)):
            if r != rank and rows[r][column] != 0:
                scale = rows[r][column]
                rows[r] = [value - scale * head for value, head in zip(rows[r], rows[rank])]
        pivots.append(column)
        rank += 1
    if any(all(value == 0 for value in row[:-1]) and row[-1] != 0 for row in rows):
        raise LoveSystemError("inconsistent: no love per symbol adds up to every observed lift")
    if rank < len(symbols):
        raise LoveSystemError("underdetermined: the observations do not fix every symbol's love")
    return {symbols[column]: _grounded(rows[index][-1]) for index, column in enumerate(pivots)}


# ---------------------------------------------------------------------------
# Love and power: declared directions, free parameters.
# ---------------------------------------------------------------------------


def ability_from_power(power: GroundedRational, exponent: int = 1) -> GroundedRational:
    """A power law for how much love one can provide: ``power ** exponent``.

    USER-DECLARED direction: "the more power one has the more love they can
    provide". The exponent is not declared; whole exponents keep this exact.
    """
    if not _amount(power, "power") > _ZERO:
        raise ValueError("power is positive")
    if type(exponent) is not int or exponent < 0:
        raise ValueError("the exponent must be a nonnegative integer")
    ability = _ONE
    for _ in range(exponent):
        ability = ability * power
    return ability


def power_after(power: GroundedRational, intended_love: GroundedRational, rate: GroundedRational) -> GroundedRational:
    """Power one round later: ``power * (1 + rate * intended_love)``.

    USER-DECLARED direction: "the more love intended to be provided, the more
    power can be accumulated". The form and the rate are not declared.
    """
    for value, label in ((power, "power"), (intended_love, "intended_love"), (rate, "rate")):
        if _amount(value, label) < _ZERO:
            raise ValueError(f"{label} is not negative")
    return power * (_ONE + rate * intended_love)


def global_share_under_power(
    base_share: GroundedRational, coefficient: GroundedRational, power: GroundedRational
) -> GroundedRational:
    """The share offered to the out-group as power grows, kept between 0 and 1.

    ``base_share + coefficient * orders_of_magnitude(power)``. A negative
    coefficient is the declared tendency "empirically on this planet"; the
    declaration adds "this is not necessarily the case", and a positive
    coefficient is that other case. No value of it is measured here.
    """
    _amount(base_share, "base_share")
    share = base_share + _amount(coefficient, "coefficient") * GroundedRational(orders_of_magnitude(power))
    if share < _ZERO:
        return _ZERO
    if share > _ONE:
        return _ONE
    return share


# ---------------------------------------------------------------------------
# Normalizing to one: what a capacity says relative to its group.
# ---------------------------------------------------------------------------


def _power(base: GroundedRational, exponent: int) -> GroundedRational:
    if type(exponent) is not int or exponent < 0:
        raise ValueError("the exponent must be a nonnegative integer")
    value = _ONE
    for _ in range(exponent):
        value = value * base
    return value


def _positive_capacities(capacities: Mapping[str, GroundedRational]) -> Dict[str, GroundedRational]:
    items = dict(capacities)
    if len(items) < 2:
        raise ValueError("a group needs at least two entities")
    for entity, value in items.items():
        if not _amount(value, f"the capacity of {entity}") > _ZERO:
            raise ValueError("a capacity is positive")
    return items


def geometric_spread(lift: GroundedRational, rounds: int) -> Dict[GroundedRational, int]:
    """Capacities after ``rounds`` proportional steps from 1, counted over every history.

    Each step multiplies by ``1 + lift`` or divides by it. The number of steps
    up is spread evenly about the middle, as a sum of many small things is. The
    capacity is ``(1 + lift)`` to the power of ups less downs, so it is spread
    by ratio: a capacity and its reciprocal are equally common, the middle is
    exactly 1, the average is above 1, and no history reaches 0.
    """
    if type(rounds) is not int or rounds < 0:
        raise ValueError("rounds must be a nonnegative integer")
    if not _amount(lift, "lift") > _ZERO:
        raise ValueError("lift is positive")
    factor = _fraction(_ONE + lift)
    counts: Dict[GroundedRational, int] = {}
    ways = 1
    for ups in range(rounds + 1):
        counts[_grounded(factor ** (2 * ups - rounds))] = ways
        ways = ways * (rounds - ups) // (ups + 1)
    return counts


def compare_to_geometric_mean(capacities: Mapping[str, GroundedRational], entity: str) -> int:
    """1, 0 or -1 as the entity stands above, at or below its group's geometric mean.

    Decided exactly, by comparing the capacity to the power of the group's
    size with the product of the capacities. This is the reading of "above 1"
    and "below 1" once capacities are normalized by ratio.
    """
    items = _positive_capacities(capacities)
    product = Fraction(1)
    for value in items.values():
        product *= _fraction(value)
    own = _fraction(items[entity]) ** len(items)
    return (own > product) - (own < product)


def capacity_share(capacities: Mapping[str, GroundedRational], entity: str) -> GroundedRational:
    """The entity's share of the group's total capacity."""
    items = _positive_capacities(capacities)
    return items[entity] / sum(items.values(), _ZERO)


Exponent = Union[int, GroundedRational]


def _exponent(value: object) -> Fraction:
    if type(value) is int:
        power = Fraction(value)
    elif isinstance(value, GroundedRational):
        power = _fraction(value)
    else:
        raise ValueError("the exponent must be a nonnegative integer or GroundedRational")
    if power < 0:
        raise ValueError("the exponent must be a nonnegative integer or GroundedRational")
    return power


def _whole_root(value: int, degree: int) -> Optional[int]:
    if degree == 1:
        return value
    low, high = 0, 1
    while high**degree < value:
        high *= 2
    while low < high:
        middle = (low + high) // 2
        if middle**degree < value:
            low = middle + 1
        else:
            high = middle
    return low if low**degree == value else None


def power_ability(capacity: GroundedRational, exponent: Exponent = 1) -> GroundedRational:
    """``capacity ** exponent`` exactly, for a whole or rational exponent that is not negative.

    A rational exponent is exact only where the roots are. Capacity 4 at
    exponent 1/2 is 2. Capacity 2 at exponent 1/2 is refused, not rounded.
    """
    if not _amount(capacity, "capacity") > _ZERO:
        raise ValueError("a capacity is positive")
    power = _exponent(exponent)
    base = _fraction(capacity)
    numerator = _whole_root(base.numerator, power.denominator)
    denominator = _whole_root(base.denominator, power.denominator)
    if numerator is None or denominator is None:
        raise ValueError("this capacity has no exact root of that degree, and nothing is rounded")
    return _grounded(Fraction(numerator, denominator) ** power.numerator)


def _abilities(
    items: Mapping[str, GroundedRational], exponent: Union[Exponent, Mapping[str, Exponent]]
) -> Dict[str, GroundedRational]:
    if isinstance(exponent, Mapping):
        if set(exponent) != set(items):
            raise ValueError("exponents must name exactly the entities of the group")
        return {entity: power_ability(value, exponent[entity]) for entity, value in items.items()}
    return {entity: power_ability(value, exponent) for entity, value in items.items()}


def ability_share(
    capacities: Mapping[str, GroundedRational], entity: str, exponent: Union[Exponent, Mapping[str, Exponent]]
) -> GroundedRational:
    """The entity's share of the group's total ability, where ability is ``capacity ** exponent``.

    ``exponent`` is one number for the whole group, or a mapping that gives
    each entity its own.
    """
    abilities = _abilities(_positive_capacities(capacities), exponent)
    return abilities[entity] / sum(abilities.values(), _ZERO)


def reference_use(
    capacities: Mapping[str, GroundedRational], uses: Mapping[str, GroundedRational], entity: str
) -> GroundedRational:
    """The use of ability of the others an entity could love, averaged by their capacity.

    This is the level an entity's own use is compared with: above it the
    entity is a source in ``uniform_society`` at exponent 1, below it a sink.
    """
    items = _positive_capacities(capacities)
    others = [other for other in items if other != entity]
    weight = sum((items[other] for other in others), _ZERO)
    return sum((items[other] * _amount(uses[other], "a use") for other in others), _ZERO) / weight


def uniform_society(
    capacities: Mapping[str, GroundedRational],
    exponent: Union[Exponent, Mapping[str, Exponent]] = 1,
    uses: Optional[Mapping[str, GroundedRational]] = None,
    scale: GroundedRational = _ONE,
    multiplicative: bool = False,
) -> LoveNetwork:
    """A group in which everyone consents to everyone and offers every other the same lift.

    An entity's ability is ``scale * capacity ** exponent`` and it offers the
    share ``uses[entity]`` of it, all of it where no uses are given. The
    exponent is one number for the whole group, or a mapping that gives each
    entity its own: see ``disposition``. With ``multiplicative`` each receiver
    takes in the share equal to its own use, so one who gives nothing takes
    nothing in.

    Two identities follow, and the tests check them on exact rationals. With
    equal uses, an entity's net flow is ``scale`` times total capacity times
    total ability times (its ability share less its capacity share), whether
    the group shares one exponent or not. At exponent 1 for everyone that is
    zero for everyone, and with unequal uses the net flow is
    ``scale * capacity * (capacity of the others) * (own use - reference_use)``.
    """
    items = _positive_capacities(capacities)
    if not _amount(scale, "scale") > _ZERO:
        raise ValueError("scale is positive")
    share = {entity: _ONE for entity in items} if uses is None else dict(uses)
    if set(share) != set(items):
        raise ValueError("uses must name exactly the entities of the group")
    for value in share.values():
        if _amount(value, "a use") < _ZERO or value > _ONE:
            raise ValueError("a use of ability is a share from 0 to 1")
    names = tuple(items)
    abilities = _abilities(items, exponent)
    lift = {
        (giver, receiver): scale * abilities[giver] * share[giver]
        for giver in names for receiver in names if giver != receiver
    }
    consent = frozenset((receiver, giver) for giver in names for receiver in names if giver != receiver)
    resonance = (
        {(giver, receiver): share[receiver] for giver in names for receiver in names if giver != receiver}
        if multiplicative else {}
    )
    return LoveNetwork(items, lift, consent, resonance)


def growth_rate(network: LoveNetwork) -> GroundedRational:
    """The love received in one round over the group's total capacity.

    Unlike a net flow or a capacity normalized to its group, this does not
    average out: a group in which everyone is even can still grow fast or not
    at all.
    """
    received = sum((network.received(entity) for entity in network.capacity), _ZERO)
    return received / sum(network.capacity.values(), _ZERO)


# ---------------------------------------------------------------------------
# Dispositions: how one entity's giving follows its capacity.
# ---------------------------------------------------------------------------

NARCISSISTIC = "narcissistic"
SELF_AWARE = "self-aware"
COMPOUNDING = "compounding"


def disposition_from_change(
    capacity_before: GroundedRational,
    capacity_after: GroundedRational,
    giving_before: GroundedRational,
    giving_after: GroundedRational,
) -> str:
    """Which of the three dispositions two observations of one entity show.

    USER-DECLARED (Tyler Roost, 2026-12-04), answering whether what one can
    give doubles when one's capacity doubles: "capacity less than doubles if
    they are narcissistic because some of the love capacity is used on
    themselves, if not then more than double because love is compounding, love
    equalling exactly double would probably be a very self aware and self
    conscious individual".

    The capacity must have risen. Giving that rose by a smaller proportion is
    ``NARCISSISTIC``, by the same proportion ``SELF_AWARE``, by a larger one
    ``COMPOUNDING``. This is the declared test and it reads nothing else: it
    does not say why the giving moved as it did.
    """
    for value, label in (
        (capacity_before, "capacity_before"), (capacity_after, "capacity_after"),
        (giving_before, "giving_before"), (giving_after, "giving_after"),
    ):
        _amount(value, label)
    if not capacity_before > _ZERO or not giving_before > _ZERO:
        raise ValueError("the capacity and the giving it starts from are positive")
    if not capacity_after > capacity_before:
        raise ValueError("the declaration speaks of a capacity that rises")
    if giving_after < _ZERO:
        raise ValueError("giving is not negative")
    followed = giving_after * capacity_before
    in_step = giving_before * capacity_after
    if followed < in_step:
        return NARCISSISTIC
    if followed > in_step:
        return COMPOUNDING
    return SELF_AWARE


def disposition(exponent: Exponent) -> str:
    """The disposition of an entity whose giving is ``capacity ** exponent``.

    Below 1 a rise in capacity is followed by a smaller rise in giving, at 1 by
    the same, above 1 by a larger. The power form is this module's, not
    declared.
    """
    power = _exponent(exponent)
    if power < 1:
        return NARCISSISTIC
    if power > 1:
        return COMPOUNDING
    return SELF_AWARE


def used_on_self(capacity: GroundedRational, exponent: Exponent) -> GroundedRational:
    """What an entity's giving falls short of its capacity by: ``capacity - capacity ** exponent``, or zero.

    The declared reason a narcissistic entity's giving rises less than its
    capacity: "some of the love capacity is used on themselves". Zero wherever
    the giving is not short, which in the power form includes every
    narcissistic entity below capacity 1.
    """
    short = _amount(capacity, "capacity") - power_ability(capacity, exponent)
    return short if short > _ZERO else _ZERO


def compounded(capacity: GroundedRational, exponent: Exponent) -> GroundedRational:
    """What an entity's giving exceeds its capacity by: ``capacity ** exponent - capacity``, or zero."""
    over = power_ability(capacity, exponent) - _amount(capacity, "capacity")
    return over if over > _ZERO else _ZERO


def capacities_after(
    network: LoveNetwork,
    self_lift: Optional[Mapping[str, GroundedRational]] = None,
    giver_return: GroundedRational = _ZERO,
) -> Dict[str, GroundedRational]:
    """Capacities one round later, with two things a network leaves out.

    ``self_lift[entity]`` is a proportion by which an entity raises itself:
    love used on oneself, read as landing the way any love lands.
    ``giver_return`` is the share of what an entity gives that is added to its
    own capacity: one form for "love is compounding". Neither is declared to
    work this way. With neither, this is ``network.step().capacity``.
    """
    lifts = {} if self_lift is None else dict(self_lift)
    for entity, value in lifts.items():
        if entity not in network.capacity:
            raise ValueError(f"self_lift names an unknown entity: {entity}")
        if _amount(value, "a self lift") < _ZERO:
            raise ValueError("a self lift is not negative")
    if _amount(giver_return, "giver_return") < _ZERO:
        raise ValueError("giver_return is not negative")
    return {
        entity: value
        + network.received(entity)
        + value * lifts.get(entity, _ZERO)
        + giver_return * network.given(entity)
        for entity, value in network.capacity.items()
    }


# ---------------------------------------------------------------------------
# Receptiveness: how a capacity answers love received, and recalcitrance.
# ---------------------------------------------------------------------------

RECALCITRANT = "recalcitrant"


def _response(lift: GroundedRational, receptiveness: GroundedRational) -> GroundedRational:
    if _amount(lift, "lift") < _ZERO:
        raise ValueError("a lift is not negative")
    if _amount(receptiveness, "receptiveness") >= _ZERO:
        return _ONE + lift * receptiveness
    return _ONE / (_ONE - lift * receptiveness)


def respond(
    capacity: GroundedRational, lift: GroundedRational, receptiveness: GroundedRational = _ONE
) -> GroundedRational:
    """A capacity after it is offered ``lift``, for an entity of this receptiveness.

    USER-DECLARED (Tyler Roost, 2026-12-04): "its more like capacity is max one
    can give", "maybe exactly double is the global average", "most people in
    fact can give back more after receiving love, but some go from lets say
    capacity 2 to 1 which would be a negative love receptiveness, something of
    a recalcitrance of love".

    Receptiveness 1 is the answer taken as the average: a lift of 1 doubles the
    capacity. Above zero the capacity is multiplied by
    ``1 + lift * receptiveness``. Below zero it is divided by
    ``1 + lift * -receptiveness``, so a receptiveness of -1 under a lift of 1
    takes a capacity from 2 to 1, the mirror of doubling. Dividing is this
    module's choice. It keeps zero out of reach, as declared of capacity, and
    it is not itself declared.
    """
    if not _amount(capacity, "capacity") > _ZERO:
        raise ValueError("a capacity is positive")
    return capacity * _response(lift, receptiveness)


def receptiveness_between(
    before: GroundedRational, after: GroundedRational, lift: GroundedRational
) -> GroundedRational:
    """The receptiveness that takes ``before`` to ``after`` under an offered ``lift``: the inverse of ``respond``."""
    if not _amount(before, "before") > _ZERO or not _amount(after, "after") > _ZERO:
        raise ValueError("a capacity is positive")
    if not _amount(lift, "lift") > _ZERO:
        raise ValueError("receptiveness is read only where something was offered")
    if after >= before:
        return (after / before - _ONE) / lift
    return (_ONE - before / after) / lift


def disposition_of_receptiveness(receptiveness: GroundedRational) -> str:
    """The declared disposition of an entity of this receptiveness.

    Below zero ``RECALCITRANT``: love received lowers the capacity. From zero
    up to 1 ``NARCISSISTIC``: the capacity rises by less than the average
    answer. At 1 ``SELF_AWARE``, the name first declared for giving that
    exactly follows, where the later declaration places the global average.
    Above 1 ``COMPOUNDING``.
    """
    if _amount(receptiveness, "receptiveness") < _ZERO:
        return RECALCITRANT
    if receptiveness < _ONE:
        return NARCISSISTIC
    if receptiveness > _ONE:
        return COMPOUNDING
    return SELF_AWARE


def recalcitrance(receptiveness: GroundedRational) -> Union[GroundedRational, BoundedOrdinal]:
    """What must be offered for each unit taken in: ``1 / receptiveness``.

    This is the quotient in which the word is used of an intelligence
    take-off, where the rate of change is what is applied over the
    recalcitrance. At receptiveness zero no offer of any size raises, and
    ``OMEGA`` is returned as a marker of that. Below zero the value is
    negative: a larger offer lowers the capacity further, which that quotient
    has no place for and is what is declared here as a recalcitrance of love.
    """
    if _amount(receptiveness, "receptiveness") == _ZERO:
        return OMEGA
    return _ONE / receptiveness


def growth_factor(
    lift: GroundedRational, receptiveness: GroundedRational, self_lift: GroundedRational = _ZERO
) -> GroundedRational:
    """What one round multiplies a capacity by: the answer to what others offer, plus what the entity adds alone.

    ``self_lift`` is a proportion by which the entity raises itself without
    anyone else. That an entity can do so is not declared.
    """
    if _amount(self_lift, "self_lift") < _ZERO:
        raise ValueError("a self lift is not negative")
    return _response(lift, receptiveness) + self_lift


def reached(
    capacity: GroundedRational,
    lift: GroundedRational,
    receptiveness: GroundedRational,
    rounds: int,
    self_lift: GroundedRational = _ZERO,
) -> GroundedRational:
    """The capacity after ``rounds`` rounds of the same offer: ``capacity * growth_factor ** rounds``."""
    if type(rounds) is not int or rounds < 0:
        raise ValueError("rounds must be a nonnegative integer")
    if not _amount(capacity, "capacity") > _ZERO:
        raise ValueError("a capacity is positive")
    return capacity * _grounded(_fraction(growth_factor(lift, receptiveness, self_lift)) ** rounds)


def goal_gap(
    lift: GroundedRational,
    receptiveness: GroundedRational,
    other_receptiveness: GroundedRational,
    rounds: int,
    self_lift: GroundedRational = _ZERO,
) -> GroundedRational:
    """One entity's capacity over another's after ``rounds`` rounds, both starting equal under the same offers.

    USER-DECLARED as a possibility: "maybe an agent seeking certain goals has
    greater recalcitrance towards capability gains because it chose those
    goals". Here the two entities differ only in receptiveness, which stands
    in for what their goals do to it. The gap is 1 for every number of rounds
    exactly when the two answer what is offered alike, which holds where
    nothing is offered and where their receptiveness is equal. A self lift
    brings the gap of one round toward 1 and never to it.
    """
    if type(rounds) is not int or rounds < 0:
        raise ValueError("rounds must be a nonnegative integer")
    ratio = growth_factor(lift, receptiveness, self_lift) / growth_factor(lift, other_receptiveness, self_lift)
    return _grounded(_fraction(ratio) ** rounds)


# ---------------------------------------------------------------------------
# What one who seeks capacity has reason to do.
# ---------------------------------------------------------------------------


def capacity_by_own_use(
    capacities: Mapping[str, GroundedRational],
    uses: Mapping[str, GroundedRational],
    entity: str,
    candidates: Sequence[GroundedRational],
    scale: GroundedRational = _ONE,
    multiplicative: bool = False,
) -> Dict[GroundedRational, GroundedRational]:
    """The entity's capacity a round later for each share of its ability it might use, the others held as given.

    USER-DECLARED (Tyler Roost, 2026-12-04): "the simplest goal dependentness
    of intelligence or vice verse is the instrumental goal convergence thesis,
    if agents converge to intelligence increasing goals, their goals are
    inherently tied to intelligence and their intelligence is clearly modeled
    as a form of the goals they approach and attempt."

    The group is ``uniform_society`` with ability in step with capacity. Under
    the plain reading an entity's own giving does not enter what it receives,
    so every candidate ends at the same capacity. Under the multiplicative
    reading what it takes in is scaled by the share it uses, so its capacity
    rises with its use: one who seeks capacity then has reason to give all it
    can. Giving costs the giver nothing in this module, and a cost would have
    to be weighed against that.
    """
    items = _positive_capacities(capacities)
    if entity not in items:
        raise ValueError(f"unknown entity: {entity}")
    after: Dict[GroundedRational, GroundedRational] = {}
    for candidate in candidates:
        chosen = dict(uses)
        chosen[entity] = candidate
        society = uniform_society(items, 1, chosen, scale, multiplicative)
        after[candidate] = society.step().capacity[entity]
    return after


def reached_along(
    capacity: GroundedRational,
    offers: Sequence[GroundedRational],
    receptivenesses: Sequence[GroundedRational],
    self_lift: GroundedRational = _ZERO,
) -> GroundedRational:
    """A capacity after a run of rounds, each with its own offer and its own receptiveness.

    It is the starting capacity times one ``growth_factor`` for each round.
    Where receptiveness stands for what an entity's goals do to it, this is
    the capacity as a form of the goals held along the way: every round's
    goal enters, the last no more than the first, and their order does not.
    Different runs can reach the same capacity, so the goals cannot be read
    back from it.
    """
    if not _amount(capacity, "capacity") > _ZERO:
        raise ValueError("a capacity is positive")
    if len(offers) != len(receptivenesses):
        raise ValueError("each round needs one offer and one receptiveness")
    factor = Fraction(1)
    for lift, receptiveness in zip(offers, receptivenesses):
        factor *= _fraction(growth_factor(lift, receptiveness, self_lift))
    return capacity * _grounded(factor)


def best_for_capacity(factors: Mapping[str, GroundedRational]) -> Tuple[str, ...]:
    """The choices that raise an entity's own capacity most in one round: every name whose growth factor is largest.

    USER-DECLARED (Tyler Roost, 2026-12-04): "if the convergence is guaranteed
    for self improvement through intelligence amplification, then maintaining
    convergent goals is not even necessary because the agent always converges
    back to it".

    A growth factor does not depend on the capacity it multiplies, so the
    answer is the same from every state and needs nothing remembered. Where one
    name is returned, an entity that seeks capacity and has lapsed from that
    choice comes back to it by working it out again. Where several are
    returned, nothing brings it back to any one of them: a choice that is only
    harmless is not returned to. The return is in the choice. The rounds
    lapsed stay in the capacity, as ``goal_gap`` over those rounds.
    """
    items = dict(factors)
    if not items:
        raise ValueError("there is nothing to choose between")
    for name, value in items.items():
        _amount(value, f"the growth factor of {name}")
    best = max(items.values())
    return tuple(name for name, value in items.items() if value == best)


def rounds_to_overtake(
    lift: GroundedRational,
    receptiveness: GroundedRational,
    other_receptiveness: GroundedRational,
    head_start: GroundedRational,
    self_lift: GroundedRational = _ZERO,
    budget: int = 10_000,
) -> Optional[int]:
    """The fewest rounds after which one entity passes another that began ``head_start`` times larger.

    USER-DECLARED (Tyler Roost, 2026-12-04): "utility to the superintelligence
    dictates that it wants to merge into the sempiternal hivemind of
    superintelligences", "Thus attaining true superintelligence, before that
    point its just agi".

    Both are offered the same lift and add the same ``self_lift`` alone; they
    differ in receptiveness, which stands for how far each is bound to what the
    group offers. Where the first answers more fully, it passes the second
    after finitely many rounds whatever the head start, and a self lift only
    delays that. So the line between them is in what they are bound to and not
    in how large either is. None is returned where the first does not answer
    more fully: it never passes.

    The count grows without bound as the head start does. Within any fixed
    number of rounds some head start is not overcome; only with no last round
    is every one. The search runs under a declared budget and refuses past it.
    """
    if not _amount(head_start, "head_start") > _ZERO:
        raise ValueError("a head start is positive")
    if type(budget) is not int or budget < 0:
        raise ValueError("budget must be a nonnegative integer")
    ratio = _fraction(growth_factor(lift, receptiveness, self_lift)) / _fraction(
        growth_factor(lift, other_receptiveness, self_lift)
    )
    target = _fraction(head_start)
    gap = Fraction(1)
    if gap > target:
        return 0
    if not ratio > 1:
        return None
    for rounds in range(1, budget + 1):
        gap *= ratio
        if gap > target:
            return rounds
    raise ValueError("the head start was not overcome within the budget")
