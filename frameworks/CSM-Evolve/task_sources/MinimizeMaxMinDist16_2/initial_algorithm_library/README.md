# Initial algorithm library: 16 points in two dimensions

The 15 programs in algorithms/ form the task's initial algorithm library. [algorithm_sources.json](algorithm_sources.json) records their origins; problem_configurations.json specifies the task. The raw objective is (d_max/d_min)^2, with lower values preferred.

The entry point is ../system_code/main.py. Each search uses a separate working library, with generation 0 reserved for initialization. All three CSM-Evolve searches retain 30 subsequent search generations.

Relative to the release root, generation-0--30 checkpoints are under data/raw/frameworks/native/CSM-Evolve/task_sources/MinimizeMaxMinDist16_2/point_results/run_NN/. The four frameworks' histories are under data/raw/frameworks/search_history/<framework>/point16.json. Task-specific score transformations and exported raw objectives must be distinguished; see the [shared experiment protocol](../../../../experiment_protocol.md).
