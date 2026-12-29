# CWM-DAG

Official code implementation for:

> **Roadside Cooperative Control via Intersection Right-of-Way Reconstruction: A Conformal World Model and Conflict Directed Acyclic Graph Approach**

## Overview

`CWM-DAG` is a roadside cooperative control framework for multi-lane mixed-traffic unsignalized intersections. It strictly preserves statutory priority and zero roadside commands for human-driven vehicles (HDVs) while dynamically reconstructing `ICV–ICV` microscopic right-of-way through four core components:

1. **Dual-Branch Split-Conformal World Model** (`src/control/hdv_occupancy_model.py`, `src/control/ncf_model.py`): Decouples swept-hull HDV occupancy window prediction (`Branch A`) from boundary-anchored ICV counterfactual passing-deadline estimation (`Branch B`), paired with an Exact-CRN latent RSSM ranker (`src/wmrl/counterfactual_passby_scorer.py`, `src/wmrl/rssm.py`).
2. **Core-Subgraph CP-DAG Scheduler, Two-Regime NRCE & Compatible Mini-Platoon** (`src/control/reciprocal_passby.py`, `src/control/precedence_graph.py`, `src/control/compatible_platoon.py`, `src/control/upstream_hold_certificate.py`): Solves bilateral advance–yield passing orders on the core conflict DAG, prevents near-conflict stall/oscillation via the Two-Regime Non-Degenerate Cooperative Envelope (NRCE), and eliminates high-flow left-turn starvation via pressure-triggered compatible mini-platoons (`B_max = 6`).
3. **Offline Causal-Trace Symbolic Weight Synthesizer (`CT-Eureka`)** (`src/control/llm_dynamic_row_synthesizer.py`, `src/control/policy_operators.py`, `scripts/stage12_operator_search.py`): Synthesizes AST-audited closed-form priority weight operators offline (`stage12_evidence/models/L12_opt.json`) with zero online LLM inference latency.
4. **Smooth Trajectory Guidance & Rigid Swept-Hull Safety Guardrail** (`src/control/conflict_gap_controller.py`, `src/control/smooth_trajectory.py`, `src/control/swept_footprint.py`, `src/control/live_swept_guard.py`, `src/control/safety_gate.py`): Enforces real-time 2D oriented swept-footprint safety clearance and kinematic feasibility.

## Repository Structure

```text
├── src/
│   ├── control/          # CWM-DAG main controller, CP-DAG/NRCE, conformal models, CT-Eureka, safety guardrails
│   ├── wmrl/             # Latent RSSM world model & Exact-CRN counterfactual scorer
│   ├── conflict/         # 16-lane movement conflict matrix & geometric conflict mapping
│   ├── baselines/        # Demand-tuned Signal-Control, Max-Pressure, VTL-Phase, FCFS-AIM, VP-DFST, PPO/MAPPO/SAC
│   ├── env/              # SUMO/libsumo interface, state reader & safety checker
│   ├── rules/            # Statutory right-of-way rules for ICV–HDV interactions
│   └── evaluation/       # Geometry-validated surrogate safety (TTC/PET/DRAC/Any-3) & trajectory metrics
├── scripts/              # Training, split-conformal calibration, operator search & benchmark runners
├── configs/              # Simulation and controller YAML configurations
├── data/                 # SUMO intersection networks & conflict metadata
├── stage12_evidence/     # Frozen calibrated conformal models (occ_wm_s12, ncf_s12) & CT-Eureka operator (L12_opt)
├── weights/              # Auxiliary pretrained checkpoints
├── tests/                # Unit and verification test suite
└── environment/          # Python environment specifications
```

## Quick Start

1. Install SUMO (`libsumo`) and Python dependencies:
   ```bash
   pip install -r requirements-hierarchical.txt
   ```
2. Run a quick smoke test or unit verification:
   ```bash
   pytest tests/
   ```
3. Run the frozen `CWM-DAG` benchmark or full 40-cell (80-scenario) feasible-domain evaluation:
   ```bash
   python scripts/stage12_benchmark.py --help
   python scripts/stage13_feasible80_runner.py --help
   ```

## License

This repository is released for academic research and reproducibility.
