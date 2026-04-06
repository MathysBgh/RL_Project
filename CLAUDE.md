# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Report

The final deliverable is a **5-page LNCS-format PDF report** located at
`report/report_lncs.tex`.  It requires `llncs.cls` (download from Springer
or CTAN and place in the same directory) and compiles with:

```bash
pdflatex report_lncs.tex && pdflatex report_lncs.tex
```

Figures are referenced from `../results/` (relative to the report/ directory).
The main body is exactly 5 pages; additional figures are in an appendix.
When editing the report, keep the main body ≤ 5 pages and preserve the LNCS
class (`\documentclass[runningheads]{llncs}`).  Do not touch the appendix
page count — it is unconstrained.

## Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Run all tests
pytest tests/ -v

# Run a single test file
pytest tests/test_allocator.py -v

# Train toy environment (tabular Q-learning, fast)
python -m src.training.train_toy --config configs/toy.yaml

# Train main environment
python -m src.training.train_dqn --config configs/main.yaml
python -m src.training.train_ppo --config configs/main.yaml
python -m src.training.train_sarsa --config configs/main.yaml

# Evaluate all baselines
python scripts/run_baselines.py --n-episodes 30 --show

# Visualize training curves
python scripts/visualize_training.py
```

## Architecture

This is a two-module RL system for retail assortment and inventory optimization across multiple stores over a 12-week season.

### Two-Module Design

**Module A (AnalogScorer — `src/scoring/analog_scorer.py`):** Pre-season product scoring using K-NN analog matching on 8-dim feature vectors with cosine similarity. Scores are static within an episode (recomputed only at reset and mid-season product introduction). This allows the system to score new products before any sales data exists.

**Module B (RL Policy — `src/agents/`):** Learns high-level allocation decisions (width = how many products to carry, depth = stock depth, replenishment intensity, markdown flag) shared across all stores. The same network processes each store's observation independently.

**Deterministic Allocator (`src/allocator/deterministic.py`):** Translates the RL agent's discrete action into per-product order quantities. It selects top-K products by analog score, computes target stock from depth × expected demand, fills the gap with replenishment intensity, then clips proportionally to kg capacity. This keeps the RL action space tractable and ensures capacity constraints are always respected.

### Environment

**`src/environment/retail_env.py`** is the main Gym-style environment:
- 5 stores, 20 initial + 5 mid-season products, 12 weeks, 24 decision steps (Monday + Thursday)
- Per-store observation: 7 global/store features + 12 features per product (on-hand, recent sales, pipeline buckets, scores, etc.)
- Action space: 54 discrete (3 width × 3 depth × 3 replenishment × 2 markdown) or 27 without markdown
- Reward: gross margin minus stockout penalties, holding costs, and markdown discounts — scaled by 1/1000

**`src/environment/toy_env.py`** is a minimal 1-store, 5-product environment with 48 discrete states for tabular Q-learning.

Key sub-components: `demand.py` (log-normal demand), `inventory.py` (per-store stock tracking), `pipeline.py` (5-day replenishment pipeline).

### Agents

All agents live in `src/agents/`:
- **`dqn.py`:** Double DQN with target network, replay buffer, piecewise linear epsilon schedule (episode-based), and optional optimistic initialization (output bias) to encourage exploration early
- **`sarsa.py`:** Expected SARSA — more stable than DQN in stochastic environments
- **`ppo.py`:** PPO with shared MLP backbone, GAE advantage estimation, entropy bonus; on-policy (full episode before update)
- **`tabular_q.py`:** Simple Q-table for toy environment

### Config System

Three-level YAML config (`src/utils/config.py` deep-merges default + override):
- `configs/default.yaml` — all parameters documented
- `configs/toy.yaml` — overrides for fast toy experiments
- `configs/main.yaml` — production config with 5000 episodes, epsilon schedule, optimistic init

### Baselines (`src/baselines/`)

- `static_template.py` — order top-K once, never replenish
- `forecast_safety_stock.py` — (s,S) policy; **has privileged access to ground-truth per-(store, product) demand stats**, making it a strong but information-asymmetric benchmark
- `similarity_heuristic.py` — uses analog scores with fixed medium action

### Training Loop Pattern

Each training script (`src/training/`) follows the same pattern: step through `RetailEnv`, collect per-store transitions with local rewards (stores are independent in Phase 1), update agent every N steps, periodically evaluate and checkpoint the best model. Outputs go to `logs/{env}/` (CSV) and `checkpoints/{env}/` (model weights).

### Phase 1 Assumptions

- Warehouse stock is infinite (no supply depletion)
- Independent demand across stores/products (no substitution)
- Deterministic 5-day lead time
- No stockout censoring (true demand always revealed)
- Binary markdown with fixed 30% discount (no price elasticity)
