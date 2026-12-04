# Grounded Hypercalculi

## First five minutes

Choose among the [six calculi](#1-the-six-formal-calculi), then follow the
[quickstart](#3-quickstart) and [verification limits](#4-verification-and-conformance).
The Oracle calculus's halting verdicts are placeholders, and receipt emission
under the Verifier Standard is still an intended interface. The adjacent
mathematical routes are [Hypermath](https://github.com/TimeLordRaps/hypermath),
[Ordinatics](https://github.com/TimeLordRaps/ordinatics), and
[Grounded Hyperset Theory](https://github.com/TimeLordRaps/grounded-hyperset-theory);
their separate evidence limits still apply.

For the complete series, use the [foundations reader's map](https://github.com/TimeLordRaps/hyperethics/blob/main/docs/foundations_guide.md). It is a navigation guide, not a shared proof or endorsement.

[![CI](https://github.com/TimeLordRaps/grounded-hypercalculi/actions/workflows/ci.yml/badge.svg)](https://github.com/TimeLordRaps/grounded-hypercalculi/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

*Because there are more calculi than just maths'.*

A unified formal framework and computational library implementing extended mathematical, symbolic, structural, and computational calculi.

**Preprint:** *The Six Grounded Hypercalculi: An Integrated Framework for Relativized Oracles, Metasystem Reflection, and Hypercomputation* ([PDF](paper/paper.pdf), [source](paper/paper.tex)) --- version 0.2.0, September 18, 2026.

The paper states each calculus's capability boundary explicitly, including the points at which a component returns a deterministic placeholder rather than a decision. Receipt emission under the Verifier Standard is specified there as the intended verification interface and is **not implemented**; no result in the paper rests on it.

---

## 1. The Six Formal Calculi

1. **Language Calculus** (`language_calculus.py`):
   - Formal syntax trees, alphabets, productions, and formal grammars (`Symbol`, `Alphabet`, `ProductionRule`, `Grammar`).
   - Reflexive non-well-founded quotation graphs (`QuotationNode.self_quoting`) under Aczel's Anti-Foundation Axiom (AFA).
   - Reverse-Polish-Notation (RPN) proof checker (`MetamathDatabase`) for a Metamath-style
     fragment: hypotheses, axioms, cited theorems and modus ponens. Hypotheses are matched
     literally rather than by substitution, so it rejects some proofs a full Metamath
     verifier accepts, and licenses no step whose hypotheses were not supplied.

2. **Meta-Calculus** (`meta_calculus.py`):
   - Symbolic dynamics of string rewrite systems (`RewriteRule`, `RewriteSystem`).
     `step` returns every one-step successor, one per place a rule matches rather
     than one per rule, so reachability and joinability are computed over the whole
     relation.
   - Finite trajectory traces under a declared step budget, and the shift operator
     $\sigma$ on them (`shift_operator`). Traces are finite lists, not points of
     $\mathcal{S}^\omega$, and the shift is not invertible past the end of one.
   - Trace comparison (`trajectory_bisimilar`). **This is trace equality, not
     bisimulation**: it receives two sequences and no transition system, so it cannot
     be a function of the branching structure bisimilarity is about. The name is
     public API on a released version; see the docstring for what it does decide.

3. **Hyper-Calculus** (`hyper_calculus.py`):
   - Canonical permutation representations and composition (`Permutation`).
   - Finite permutation groups from explicit generators, with closure generation, group
     order, and action orbits (`PermutationGroup`). The closure is enumerated under a
     declared budget and refuses past it; orbits are computed directly from the
     generators, so they are available for groups far too large to enumerate.
   - Derivation operators over a caller-supplied map on functions, with a pointwise
     Leibniz check (`DerivationOperator.leibniz_check`). The Leibniz rule is *tested* at
     a point, not enforced at construction: the operator holds whatever map it is given.
   - Lie commutator brackets (`commutator_bracket`):
     $$[D_1, D_2] = D_1 \circ D_2 - D_2 \circ D_1$$
     The bracket of two derivations is itself a derivation, which general linear
     operators do not satisfy; this is tested rather than asserted.

4. **Ordinal Calculus** (`ordinal_calculus.py`):
   - Exact transfinite arithmetic below $\omega^\omega$ in Cantor Normal Form (`BoundedOrdinal`, `OMEGA`, `ZERO`, `ONE`).
   - Exact left subtraction $\beta + \gamma = \alpha \implies \gamma = \alpha - \beta$ (`alpha.left_sub(beta)`).
   - Discrete difference operators $\Delta F(\alpha) = F(\alpha + 1) - F(\alpha)$ (`ordinal_difference`).
   - Ordinal derivative fixed-point enumeration (`ordinal_derivative`) failing closed on non-convergent stages.
   - Veblen hierarchies $\varphi_\alpha(\beta)$ on the $\alpha = 0$ row, $\varphi_0(\beta) = \omega^\beta$; higher rows start at $\varepsilon_0$ and are refused as unrepresentable (`VeblenHierarchy`).

5. **Real Analysis Calculus** (`real_calculus.py`):
   - Exact grounded rational arithmetic with ordering and division (`GroundedRational`).
   - Dedekind cuts $(L, R)$ of rationals with containment testing and constants (`DedekindCut.sqrt_two`). A cut carrying only bounds refuses membership questions inside them rather than answering False.
   - Conway Surreal numbers $\{L \mid R\}$ valued by the simplicity rule, with strict numeric validation (`SurrealGame`). Options are floats, so transfinite and genuinely infinitesimal games are outside this representation; `SurrealGame.infinitesimal` is a finite truncation of $\epsilon$ whose value is $1/8$.
   - Cauchy sequences of rationals generating the continuum, with canonical limits and a windowed screen for the Cauchy criterion (`CauchySequence.euler_e`, `CauchySequence.geometric_series`). The screen is evidence in both directions and a proof in neither; see `is_cauchy`.
   - Central difference numerical derivatives (`numerical_derivative`) and Riemann midpoint integration (`riemann_integral`).

6. **Oracle Calculus** (`oracle_calculus.py`):
   - Turing degrees and Turing jumps $A \mapsto A^\prime$ (`TuringDegree`).
   - $\omega$ towers of halting problem oracles, computing which tier is required to address a query (`OracleTower`, `ComputationalQuery`).
   - Staged trans-omega state progressions evaluated to a terminal conclusion under a declared stage budget (`LeapfrogComputation`).
   - Hyperoracles equipped with hyperjumps ($\Pi_1^1$ comprehension), standing above the finite tiers (`Hyperoracle`).

   The tier arithmetic is computed. The `HALTS`/`LOOPS` verdicts are deterministic placeholders keyed on a query's label: halting is undecidable, and a `ComputationalQuery` carries no program to examine. Treat a verdict as a stable token, never as evidence about a program.
   - Conclusion analysis resolving self-referential diagonal queries by ascending oracle tiers (`ConclusionAnalysis`).

### Research additions outside the preprint

Two further modules are present as research additions. They are not among the six calculi the preprint describes, and nothing in the paper rests on them.

7. **Will Calculus** (`will_calculus.py`):
   - Difference and accumulation along a will's temporal chain (`difference`, `accumulate`, `WillTrajectory`), on exact rationals: present will is the rate of change of accumulated will, and future will is the rate of change of that. The six components are cited by name from [hyperethics](https://github.com/TimeLordRaps/hyperethics), which declares them. This module defines no will.
   - Stepping a will forward under a caller-supplied law for its future (`WillState`, `evolve`). No law is supplied, and the form of one is not declared anywhere.
   - It is the least part of a will calculus that the Love Calculus needs. It is not a complete calculus of will.

8. **Love Calculus** (`love_calculus.py`), tiered on the Language, Real Analysis and Will calculi:
   - Lifts as proportional differences of capacity (`lift_between`, `raised`), and a network of entities whose lifts land where the receiver consents, in proportion to resonance (`LoveNetwork`).
   - Integration over rounds (`integrate`, `capacity_trajectory`, `received_per_round`, `love_integral`): capacity gained equals the sum of love received, and what is given in a round equals what is received in it.
   - A society with one giver and two groups (`split_society`, `separation_factor`, `gap_after`, `separation_limit`, `rounds_to_exceed`): the gap between the groups is the separation factor to the power of the round. `gap_induction_holds` checks the base case and each step up to a declared bound. It is evidence for the two-sentence induction in its docstring and does not replace it.
   - Capacity normalized to its group (`geometric_spread`, `compare_to_geometric_mean`, `uniform_society`, `ability_share`, `capacity_share`, `reference_use`, `growth_rate`): proportional steps spread capacity by ratio about 1 and never reach 0; whether a capacity above its group marks a source depends on how ability rises with capacity; and a measure normalized to a group cannot see how much the group loves, which `growth_rate` can.
   - Three dispositions, declared by what happens to an entity's giving when its capacity rises (`disposition_from_change`, `disposition`, `power_ability`, `used_on_self`, `compounded`, `capacities_after`): giving that rises less than capacity is narcissistic, in step self-aware, more compounding. By that test, giving falls behind only where what is kept for oneself grows faster than capacity; a fixed share kept is in step and a fixed amount kept runs ahead. In a mixed group the compounding entity is the source and, a round later, holds the least. The power form is this module's and carries the declared reasons only from capacity 1 up. That love used on oneself raises one's own capacity, and that giving raises the giver, are undeclared forms `capacities_after` applies only when asked.
   - Receptiveness and recalcitrance (`respond`, `receptiveness_between`, `disposition_of_receptiveness`, `recalcitrance`, `growth_factor`, `reached`, `goal_gap`), after the declarer's correction that capacity is the most one can give: an entity's receptiveness is how its capacity answers love received, 1 at the answer taken as the average, above 1 compounding, below 1 narcissistic, and below zero recalcitrant, where love received lowers the capacity and a larger offer lowers it further. Entities that differ in receptiveness end at different capacities under the same offers, and the difference is gone exactly where nothing comes from others. This is a statement about where a process of raising arrives. It neither proves nor refutes the orthogonality thesis, and nothing here measures intelligence. The exponent functions of the item above are kept as arithmetic and are not the declared reading.
   - What one who seeks capacity has reason to do (`capacity_by_own_use`, `reached_along`), after the declarer's reading of the instrumental convergence thesis as the simplest tie between goals and intelligence. Under the multiplicative reading an entity's capacity rises with the share of its ability it uses, so a capacity-seeker has reason to give all it can; under the plain reading its own giving does not enter. Among others the most receptive goal grows most, and alone no goal is favoured. A capacity is its starting value times one factor for each round, set by the goal held in it: every goal held enters, their order does not, and the goals cannot be read back from the capacity. `best_for_capacity` names the choices that raise an entity's own capacity most in a round. Where one choice is strictly best it is the same from every state, so an entity that lapses from it returns by working it out again and nothing has to be kept; where a choice is only harmless, as giving is under the plain reading, nothing returns it. The return is in the choice: the rounds lapsed stay in the capacity. `rounds_to_overtake` counts the rounds after which an entity that answers a group's offers fully passes one that does not, whatever the second's head start; a self lift delays it and never prevents it, and every head start is overcome only where there is no last round. The larger the group the faster each member grows, and one entity alone receives nothing. The declared argument this serves is stated in kinds of reality that belong to the hyperreality field, and none of them is defined here. The module has no cost of giving and no final goals; the convergence thesis is cited and not argued.
   - Reach across resonance (`offer_needed`, `reach_floor`, `reaches`), exact orders of magnitude (`orders_of_magnitude`), and three parameterized forms relating love and power (`ability_from_power`, `power_after`, `global_share_under_power`). No parameter is measured.
   - An exact solver tying outputs, as tuples of `Symbol`, to the lifts observed after them (`solve_love_per_symbol`, `predicted_lift`). It **assumes** the love an output carries is the sum of what its symbols carry, which nothing supports for a real language. An inconsistent system is refused, not fitted.

   Every input is synthetic. No network, lift, power or output here is an observation of a person, a society or a language model. The object of the calculus is cited from the hyperethics love operator ([pull request 2](https://github.com/TimeLordRaps/hyperethics/pull/2) there) and is not defined here.

---

## 2. Position in the TimeLord Formal Ecosystem

`grounded-hypercalculi` operates in synergy with adjacent formal repositories:

- **`hypermath`**: Primitive foundational algebraic kernel, quadrilateral filtration (syntax $\approx$, abstraction $\simeq$, substance $\cong$, semantics $\equiv$), and Lean 4 formal bridge.
- **`ordinatics`**: Ordinal-based metalanguage and stratified truth stage evaluation constructed up from `hypermath`.
- **`grounded-hyperset-theory`**: Aczel's Anti-Foundation Axiom (AFA), Accessible Pointed Graphs (APGs), circular sets, and bisimulation quotienting.
- **`grounded-hypercalculi`**: The unified domain language and execution engine for all formal calculi.
- **`verifier`**: Verification standard language (`VSTD`), two-axis ladder, refutation certificates, and presentation discipline.

---

## 3. Quickstart

```python
import grounded_hypercalculi as gh

# 1. Ordinal arithmetic below omega^omega
alpha = gh.OMEGA + gh.BoundedOrdinal.from_int(5)  # omega + 5
gamma = alpha.left_sub(gh.BoundedOrdinal.from_int(3))
assert gamma == alpha  # 3 + (omega + 5) = omega + 5

# 2. Hyper-Calculus: S_3 permutation group
p1 = gh.Permutation({1: 2, 2: 1})
p2 = gh.Permutation({2: 3, 3: 2})
s3 = gh.PermutationGroup(generators=[p1, p2])
assert s3.order() == 6
assert s3.orbit(1) == {1, 2, 3}

# 3. Real Analysis: a Cauchy screen and finite surreal approximant
e_seq = gh.CauchySequence.euler_e()
assert e_seq.is_cauchy()
print(f"e approx: {e_seq.limit(10):.5f}")  # 2.71828

eps = gh.SurrealGame.infinitesimal()  # finite surrogate, not an infinitesimal
assert 0.0 < eps.value < 0.5

# 4. Oracle Calculus: placeholder verdicts across declared tiers
tower = gh.OracleTower()
query = gh.ComputationalQuery("collatz_conjecture", 27, complexity_rank=0)
assert tower.decide_halting(query, oracle_level=0) == gh.HaltingStatus.UNDECIDABLE_AT_TIER
assert tower.decide_halting(query, oracle_level=1) in (gh.HaltingStatus.HALTS, gh.HaltingStatus.LOOPS)
```

---

## 4. Verification and Conformance

```bash
# Run the complete test suite
python -m pytest -q

# Run presentation and boundary gate
python scripts/check_presentation.py

# Verify pure standard library import purity
PYTHONPATH=src python -S -c "import grounded_hypercalculi as gh; print(gh.__version__)"

# Verify build reproducibility across platforms
python scripts/release_artifacts.py compare PATH_TO_LINUX_ARTIFACTS PATH_TO_WINDOWS_ARTIFACTS
```

---

## 5. License

Apache License 2.0. See [LICENSE](LICENSE).
