# LLaMEA in the ch150 comparison

This directory contains the adapted LLaMEA implementation called by [run_llamea.py](../../run_llamea.py). The launcher supplies the TSP task, initializes each search with its assigned five-program group, and evaluates generated solvers through the shared fixed-seed protocol.

The experiment settings, initialization order and archived records are defined in the [comparison README](../../README.md) and [protocol](../../EXPERIMENT_PROTOCOL.md). Package dependencies are declared in [pyproject.toml](pyproject.toml); the implementation is in llamea/.

Upstream project: [XAI-liacs/LLaMEA](https://github.com/XAI-liacs/LLaMEA). This release includes local experiment adaptations. The MIT license is retained in [LICENSE](LICENSE).

Reference: van Stein, N., and Bäck, T. “LLaMEA: A Large Language Model Evolutionary Algorithm for Automatically Generating Metaheuristics.” IEEE Transactions on Evolutionary Computation 29(2), 331–345 (2025). [DOI](https://doi.org/10.1109/TEVC.2024.3497793).
