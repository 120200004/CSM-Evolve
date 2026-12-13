# Comparison seeds: 16 points in two dimensions

Each program implements min_max_dist_dim2_16(). EoH, OpenEvolve and CodeEvolve use the same program for the same run number, selected through --run by their experiment entry points.

- run_01.py: smooth refinement; archived initial raw objective 13.3352326757.
- run_02.py: simulated annealing; archived initial raw objective 13.5305707161.
- run_03.py: CMA-ES; archived initial raw objective 14.2096243508.

The task minimizes (d_max/d_min)^2. These are initialization values from the comparison histories, not final search outcomes. The callable output and objective are assessed by the corresponding task evaluator.

All three comparison frameworks retain 30 search generations for each run. Histories are archived at data/raw/frameworks/search_history/<framework>/point16.json and native records at data/raw/frameworks/native/, relative to the release root. See the [shared protocol](../../experiment_protocol.md).
