# ReEvo in the ch150 comparison

This directory contains the adapted ReEvo implementation called by [run_reevo.py](../../run_reevo.py). ReEvo evolves an edge-heuristic program for a fixed ant-colony optimizer; it is evaluated through the experiment's shared TSP protocol.

The packaged implementation includes main.py, reevo.py, cfg/, problems/, prompts/ and utils/. Dependencies are declared in [pyproject.toml](pyproject.toml). The model, initialization, fixed seeds, evaluation budget and archived records are documented in the [comparison README](../../README.md) and [protocol](../../EXPERIMENT_PROTOCOL.md).

Upstream project: [ai4co/reevo](https://github.com/ai4co/reevo). This release includes local experiment adaptations. The MIT license is retained in [LICENSE](LICENSE).

Reference: Ye, H., et al. “ReEvo: Large Language Models as Hyper-Heuristics with Reflective Evolution.” Advances in Neural Information Processing Systems (2024). [arXiv](https://arxiv.org/abs/2402.01145).
