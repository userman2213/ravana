# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**RAVANA** (Recursive Learning Model) is a cognitive architecture research project implementing pressure-driven self-organization as an alternative to gradient descent. Learning emerges from cognitive dissonance minimization: prediction errors accumulate as *free energy* (internal pressure), and the system self-organizes through Hebbian plasticity and sleep consolidation to reduce that pressure — no backpropagation.

Licensed under the Oxiverse Community License (OCL v1.0): source-available, non-commercial, privacy-by-design.

## Repository Structure

There are **three separate pip-installable packages** in this monorepo:

| Package | Path | Purpose |
|---|---|---|
| `ravana` | `ravana/` | Modular unified chat package (NEW, decoder-first) |
| `ravana-ml` | `ravana_ml/` | Shared ML framework (tensor, graph, plasticity) |
| `ravana-v2` | `ravana-v2/` | GRACE Cognitive Core (27-phase, research-grade) |

Tests live in `tests/` (shared) and `ravana-v2/tests/` (GRACE-specific). Experiments in `experiments/`, scripts in `scripts/`, docs in `docs/`.

## Commands

### Installation

```bash
pip install -e ravana/               # Modular chat package (NumPy only)
pip install -e ravana_ml/            # ML framework
pip install -e ravana-v2/            # GRACE cognitive core

# Optional dependencies
pip install tiktoken                          # BPE tokenizer
pip install requests sentence-transformers   # Web learning
pip install matplotlib networkx              # Visualization
```

### Running Tests

```bash
# Fast CI tests (runs in seconds)
python -m pytest tests/ci/ -v

# Run a single test file
python -m pytest tests/test_rlm_v2.py -v

# Run a single test by name
python -m pytest tests/test_rlm_v2.py -v -k "test_name_here"

# All tests, skip slow ones
python -m pytest tests/ -k "not slow" -v

# GRACE-specific tests
python -m pytest ravana-v2/tests/ -v

# Full suite (all packages)
python -m pytest tests/ ravana-v2/tests/ -v

# With coverage
python -m pytest tests/ --cov=ravana_ml --cov-report=term-missing
```

### Linting and Formatting

```bash
black --line-length 100 .
ruff check .
```

### Running the Chat Interface

```bash
python scripts/ravana_chat.py
```

## Architecture

### Dual-Architecture Design

There are two distinct cognitive architectures that must not be confused:

1. **RAVANA Modular (`ravana/`)** — Practical, decoder-first chat system. Eight composable engines (`CognitiveCore`, `GraphEngine`, `DecoderEngine`, `WebLearner`, `BootstrapManager`, etc.) that can be used independently. This is the active development focus.

2. **GRACE (`ravana-v2/`)** — Research-grade cognitive architecture with 27 processing phases (A–P). Emphasizes theoretical completeness and governor-regulated constraint satisfaction. Found in `ravana-v2/src/ravana_grace/`.

The shared ML primitives (tensors, graph, plasticity, spreading activation) live in `ravana_ml/` and are imported by both architectures.

### Core Concepts

**ConceptGraph** (`ravana_ml/graph.py`, ~3,700 lines) is the central data structure. It is a heterogeneous directed graph where:
- Nodes have: `label`, `active_vector`, `core_vector`, `genesis_vector`, `activation_level`, `confidence`
- Edges have: `weight`, `confidence`, `relation_type`, `relation_vector`, EWC importance, Bayesian posterior
- Relation types: `semantic`, `causal`, `temporal`, `analogical`, `contextual`, `inferred`, `inhibitory`

**Spreading Activation** (`ravana_ml/propagation.py`) is the sole inference mechanism — there are no dense attention weights. Activation propagates locally through graph edges, gated by the prefrontal workspace and modulated by emotion (VAD).

**Free Energy Accumulator** (`ravana_ml/free_energy.py`) tracks 5 channels of prediction error: semantic PE, linguistic PE, episodic PE, contradiction PE, abstraction PE. This drives learning and modulates motivation — it replaces loss functions entirely.

**RLMv2 — Triple Decomposition** (`ravana_ml/nn/rlm_v2.py`): Decomposes input into `(subject, relation_type, object)` triples. Uses GloVe embeddings (100D) projected via QR orthogonal decomposition. Verb-stem offset predictor: `offset(verb) = avg(target - subject)`.

**Sleep Consolidation** (`ravana-v2/src/ravana_grace/core/sleep.py`, `ravana/src/ravana/core/sleep.py`):
- **SWS**: Structural stabilization, homeostatic downscaling, edge pruning, hippocampal replay
- **REM**: Creative recombination (20% counterfactual reversals, 10% valence flipping)
- Eliminates catastrophic forgetting. This is a critical system — changes here require careful regression testing.

**Dual-Stream Memory**: Episodic (fast lr=0.20, high decay) and semantic (slow lr=0.03, no decay) streams with sleep-driven episodic→semantic consolidation.

**VAD Emotion Engine**: Valence/Arousal/Dominance state stored as `VADState` dataclass. High arousal drives exploration; valence modulates trust. This state threads through most of the cognitive pipeline.

**BeliefStore**: Multi-user belief tracking with contradiction detection and cross-user belief merging.

### Key Files by Component

| Component | Key File |
|---|---|
| ConceptGraph | `ravana_ml/src/ravana_ml/graph.py` |
| Free Energy | `ravana_ml/src/ravana_ml/free_energy.py` |
| Plasticity (Hebbian/Anti-Hebbian/Structural) | `ravana_ml/src/ravana_ml/plasticity.py` |
| Spreading Activation | `ravana_ml/src/ravana_ml/propagation.py` |
| RLMv2 (triple decomposition) | `ravana_ml/src/ravana_ml/nn/rlm_v2.py` |
| Cognitive currencies (dopamine, PE, etc.) | `ravana_ml/src/ravana_ml/currencies.py` |
| GloVe embeddings | `ravana_ml/src/ravana_ml/embedder.py` |
| GRACE Governor | `ravana-v2/src/ravana_grace/core/governor.py` |
| GRACE Sleep | `ravana-v2/src/ravana_grace/core/sleep.py` |
| GRACE Global Workspace | `ravana-v2/src/ravana_grace/core/global_workspace.py` |
| Chat CLI | `scripts/ravana_chat.py` |

## Code Conventions

- **NumPy-only core** — no PyTorch or other tensor frameworks in `ravana_ml/`. Vectorize with NumPy; use QR decomposition for orthogonal projections.
- **Dataclasses for state** — `VADState`, `IdentityState`, `CognitiveResponseContext`, etc. Never use plain dicts for structured cognitive state.
- **Engine pattern** — Major components (`GraphEngine`, `DecoderEngine`, `WebLearner`) are self-contained objects. Keep them composable and independently constructible.
- **Pluggable plasticity** — Plasticity rules (`HebbianPlasticity`, `AntiHebbianPlasticity`, `StructuralPlasticity`) are separate classes, not inlined logic.
- **Optional imports with graceful fallback** — Web learning, GloVe, tokenizers, and visualization are optional. Wrap them in try/except and degrade gracefully.
- **Private methods** via leading underscore (`_spread_activation`, `_walk_chain`). Constants in `UPPER_SNAKE_CASE`.
- **Black line length**: 100 characters.
- **Neuroscience references in comments** — When implementing cognitive mechanisms, cite the neuroscience basis (e.g., Bogacz 2017 for free energy, Collins & Loftus 1975 for spreading activation).

## CI Pipeline

Four-stage matrix (`.github/workflows/ci.yml`, Python 3.10):
1. **ci-critical** — Tests marked `@pytest.mark.ci` in `tests/ci/`. Runs on every push to `main`/`develop`. Must pass before other stages.
2. **unit-tests** — `tests/unit/`
3. **integration-tests** — `tests/integration/` (blocked by ci-critical failure)
4. **full-suite** — All tests; runs on PRs only

Mark new fast-path tests with `@pytest.mark.ci`. Mark long-running tests with `@pytest.mark.slow`.

## Development Data

- `data/glove/` — GloVe embeddings (downloaded on first run, not committed)
- `models/` — Saved model checkpoints
- `experiment_results/` — Output from benchmark runs

## Further Reading

Detailed documentation lives in `docs/`:
- `docs/ARCHITECTURE.md` — Complete architecture reference
- `docs/ML_FRAMEWORK.md` — `ravana_ml` deep dive
- `docs/COGNITIVE_CORE.md` — GRACE reference
- `docs/CONCEPTS.md` — Theoretical foundations (free energy, spreading activation, sleep)
- `docs/DEVELOPER_GUIDE.md` — Contributing standards
- `RAVANA_DEV_PLAN.md` — 17-phase development roadmap
