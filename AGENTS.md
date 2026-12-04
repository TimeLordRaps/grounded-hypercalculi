# AGENTS.md

Working rules for automated contributors to Grounded Hypercalculi. Read this before editing anything.

## 0. Before you touch anything

High-risk couplings are enforced by CI and the conformance gate:

| If you are changing... | You must also... |
|---|---|
| the version, anywhere | bump all four: `pyproject.toml`, `src/grounded_hypercalculi/__init__.py`, `CITATION.cff`, `.zenodo.json`, and ensure a dated `## X.Y.Z - YYYY-MM-DD` heading exists in `CHANGELOG.md` |
| dependencies | keep `dependencies = []` in `pyproject.toml`; new tooling belongs only in optional extras (`test`, `release`, `dev`). Pure `python -S` stdlib smoke must always pass |
| boundary phrasing in `README.md` or specifications | verify against the presentation gate (`python scripts/check_presentation.py`) |
| release scripts | verify cross-platform reproducibility (`scripts/release_artifacts.py compare`) |

Before you propose a change:

```bash
python -m pytest -q
python scripts/check_presentation.py
PYTHONPATH=src python -S -c "import grounded_hypercalculi; print(grounded_hypercalculi.__version__)"
```

## 1. What this repository is

`grounded-hypercalculi` is the formal domain library and execution engine for extended mathematical, symbolic, and computational calculi. It standardizes six extended calculi:

1. **Language Calculus**: Formal syntax trees, alphabet specifications, context-free production rules, reflexive non-well-founded quotation graphs under Aczel's Anti-Foundation Axiom (AFA), and an RPN proof checker for a Metamath-style fragment (literal hypothesis matching, no substitution).
2. **Meta-Calculus**: Symbolic dynamics of string rewrite systems with the complete one-step successor relation, finite trajectory traces under a step budget, and the shift operator $\sigma$ on them. `trajectory_bisimilar` compares traces for equality and is not bisimulation, despite the name.
3. **Hyper-Calculus**: Finite permutation groups from explicit generators (budgeted closure, group order, action orbits), derivation operators with a pointwise Leibniz check, and Lie commutator brackets, whose bracket of two derivations is again a derivation.
4. **Ordinal Calculus**: Exact transfinite arithmetic below $\omega^\omega$, left subtraction, discrete difference operators $\Delta F$, normal functions, ordinal derivatives $F'$ enumerating fixed points in strictly increasing order, and the $\alpha = 0$ row of the Veblen hierarchy. Higher rows begin at $\varepsilon_0$ and are refused rather than approximated.
5. **Real Analysis Calculus**: Continuum constructions grounded in hyperset ordinals, Dedekind cuts, Cauchy rational sequences, and Conway Surreal numbers valued by the simplicity rule. Surreal options are floats, so transfinite and infinitesimal games are outside the representation; `is_cauchy` is a windowed screen rather than a convergence proof.
6. **Oracle Calculus**: Hypercomputation, staged trans-omega computations evaluated under a declared budget, $\omega$-towers of halting oracles $\mathcal{H}_\alpha$, hyperoracles, and conclusion analysis by rank ascent. The tier arithmetic is computed; the `HALTS`/`LOOPS` verdicts are deterministic placeholders keyed on a query label and are not decisions.

Two research additions sit beside the six and are outside the preprint. Keep them labelled that way.

- **Will Calculus** (`will_calculus.py`): difference and accumulation along a will's temporal chain on exact rationals. The six components are cited by name from `hyperethics`; this module defines no will and supplies no law of will.
- **Love Calculus** (`love_calculus.py`): tiered on the Language, Real Analysis and Will calculi. Lifts as proportional differences of capacity, integration over a love network, a bounded check of an induction on a split society, and an exact solver tying outputs to observed lifts under an **assumed** additive form. Every input is synthetic; do not describe any result as an observation of a person, a society or a language model.

### 1.1 The TimeLord Formal Ecosystem

`grounded-hypercalculi` operates in close synergy with adjacent repositories:

- `hypermath`: Primitive foundational algebraic kernel, quadrilateral filtration (syntax $\sim\sim$, abstraction $\sim=$, substance $=~$, semantics $==$), and Lean 4 formal bridge.
- `ordinatics`: Ordinal-based metalanguage and stratified truth stage evaluation constructed up from `hypermath`.
- `grounded-hyperset-theory`: Aczel's Anti-Foundation Axiom (AFA), Accessible Pointed Graphs (APGs), circular non-well-founded sets, and bisimulation quotienting.
- `grounded-hypercalculi`: The execution engine and domain calculus layer.
- `verifier`: The verification domain language (`VSTD`), two-axis ladder, refutation certificates, and presentation standard.

## 2. Prime directive

> Changes that strengthen a claim without stronger evidence are non-conforming.

Specifically, never:
- soften an uncomputable or looping result into an unjustified pass;
- introduce required third-party runtime dependencies on base import paths;
- bypass the isolated wheel smoke check;
- weaken assertions or remove tests to make a suite pass.

## 3. Environment and commands

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python scripts/check_presentation.py
python -m compileall -q src scripts
```

Stdlib-purity smoke (mirroring the `stdlib-smoke` CI job):

```bash
PYTHONPATH=src python -S -c "import grounded_hypercalculi; print(grounded_hypercalculi.__version__)"
```

Release artifact verification:

```bash
python scripts/release_artifacts.py build --ref HEAD --release 0.1.0 --output-dir dist
python scripts/release_artifacts.py verify dist/grounded-hypercalculi-0.1.0.manifest.json
python -m twine check dist/*.whl dist/*.tar.gz
python scripts/check_release_boundary.py dist/*.zip dist/*.whl dist/*.tar.gz
python scripts/check_installed_wheel.py --wheel-dir dist
```

Cross-platform release artifact comparison:

```bash
python scripts/release_artifacts.py compare PATH_TO_LINUX_ARTIFACTS PATH_TO_WINDOWS_ARTIFACTS
```

## 4. Invariants that must not be broken

1. **Zero required runtime dependencies**: `dependencies = []` is strictly enforced. The entire library runs on pure standard library Python 3.10+.
2. **LF line endings**: `.gitattributes` forces `eol=lf`. Build reproducibility fails if line endings diverge across platforms.
3. **Version parity**: `pyproject.toml`, `src/grounded_hypercalculi/__init__.py`, `CITATION.cff`, `.zenodo.json`, and `CHANGELOG.md` must agree exactly.
4. **Reproducible multi-platform builds**: Linux and Windows release builds generated by `scripts/release_artifacts.py` must be byte-identical.
5. **Private/public boundary**: Never commit local filesystem paths, drive roots, personal home directory references, secret tokens, private key blocks, or personal email addresses.

## 5. Conventions

- Python `>=3.10`.
- All modules open with `from __future__ import annotations`.
- Type annotations across all public functions and classes.
- Immutable/frozen dataclasses where applicable.
- Full docstrings describing mathematical and operational semantics.

## 6. Safety

Never commit private keys, tokens, or credential material. All test anchors are mock/emulator only.
Report vulnerabilities through private repository channels described in [`SECURITY.md`](SECURITY.md).

### Worktree hygiene

- Work in the primary checkout. Prefer a branch to a worktree; open a linked worktree only when two checkouts must exist at once.
- Create linked worktrees under `<repo>-worktrees/<task>`, never in temporary or scratch directories, so they stay discoverable.
- Removing your worktree is part of finishing the task: once its branch is merged, run `git worktree remove <path>` and `git branch -d <branch>`. Both refuse uncommitted or unmerged work; never force either.
- Run `git worktree prune` after removal to clear records of deleted folders.
- Never remove a worktree you did not create, or one that is dirty or unmerged, without the owner's approval.

## 7. Test skip disclosure and rubric classification

To prevent skip slippage, automated contributors and maintainers MUST disclose the
explicit rationale behind every skipped test or unrun check. Skips must clear a
standard checklist of rubricized definitional categories:

1. `OS_CAPABILITY_GUARD`: Underlying operating system capability absent.
2. `OPTIONAL_DEPENDENCY_ABSENT`: Non-core third-party dependency or optional extra not installed.
3. `EXTERNAL_SERVICE_BOUNDARY`: Live network service, external API, or daemon unavailable.
4. `ARCHITECTURAL_PLATFORM_UNSUPPORTED`: Processor architecture or endianness unsupported.
5. `HARDWARE_DEVICE_UNAVAILABLE`: Physical accelerator or specialized hardware absent.
6. `PRIVILEGE_OR_CREDENTIAL_BOUNDARY`: Elevated administrator/root privilege or secret keys absent.
7. `PERFORMANCE_OR_DURATION_EXCLUSION`: Long-running stress, soak, or intensive benchmark excluded.
8. `QUARANTINED_DEFECT`: Known tracked issue isolated under active quarantine.

An omitted or skipped test is never a pass. Pull requests and preflight checks must classify every skip against this rubric.
