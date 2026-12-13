# Cognitive-state guidance comparison on BBOB

This experiment compares the full CSM framework with a configuration that removes cognitive-state guidance. It supports the paper's analysis of how the three-library cognitive-state mechanism guides optimizer search.

## Experiment

The four landscapes are Step Ellipsoidal, Bent Cigar, Rastrigin, and Gallagher Gaussian 101-me Peaks (BBOB function identifiers 7, 12, 15, and 21). Each configuration uses the same 15 initial optimizers and their shared evaluation records. Searches use dimension 10, instances 1--15, seed 4201, a maximum of 10,000 function evaluations per instance, a 30-member algorithm library, and 30 generations after initialization. Each landscape and configuration has ten independent searches.

The endpoint error for each instance is capped below at $10^{-8}$. Candidate quality is the negative mean capped endpoint error across the 15 instances; higher scores are better. Equal quality is ordered by lower mean function evaluations. Parent selection, candidate admission, and final selection use this order. ECDF, target attainment, and evaluation counts remain available as additional records.

Full CSM forms one cognitive state at the beginning of each generation from the task context, algorithm descriptions, eliminated-algorithm descriptions, performance evidence, and recent search history. Crossover uses it to integrate two parent mechanisms; Mutation uses it to identify a task-relevant opportunity for an independent optimizer; Greedy directly revises the best optimizer after Crossover and Mutation have been evaluated.

The ablation removes the cognitive state.

## Reproduce the reported figure and table

The complete archived searches are in `../data/raw/bbob_cognitive_state_ablation/runs/bbob_five_cases/`. They contain four shared initializations, 80 completed search checkpoints, 80 selected optimizers, and the recorded model requests. The archive has 20,063 files; see [the archive notes](../data/README.md) for its location and availability. Each `completed.json` preserves the complete 30-generation history, candidate sources, descriptions, scores, and admission outcomes. `selected.json` records the final library winner. Active `state.json` copies are omitted because they duplicate completed checkpoints.

Install dependencies from `pyproject.toml`, then run from the release-package root:

```powershell
python -B bbob/paper_results.py
```

The script reads all 80 checkpoints and writes the four-landscape, two-panel figure as PDF and PNG, plus per-generation and final summary CSV files, under `outputs/bbob_cognitive_state_ablation/`. The plots show mean error above and sample standard deviation across the ten searches below. They display landscape names without BBOB function numbers. This command does not call the language model or rerun a search.

To start a new search, run one process for each landscape and configuration from this module's directory. Replace `7` and `full` as required; use `no_state` for the ablation. Each run-series command performs ten searches serially and writes under the specified run directory.

```powershell
python -B main.py suite --run-dir runs/reproduction --variant full --functions 7 --generations 30
```

The original configuration and archived results remain unchanged. Model credentials are read from `ALPHAEVOLVE_API_KEY`; model endpoint and settings are in `config/experiment.json`. The archived model is `deepseek-v4-flash`, with thinking disabled, temperature 0.2, top-p 0.75, and 16,384 maximum output tokens. Request and per-instance evaluation timeouts are 600 seconds; one local technical repair is allowed.
