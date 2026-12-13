# Nine-task framework-search protocol

The nine constrained continuous tasks are validation cases for CSM-Evolve's cognitive state-guided optimizer generation. This experiment compares framework search with EoH, OpenEvolve and CodeEvolve. The implementation named CodeEvolve is packaged in science-codeevolve/.

## Search and candidate evaluation

Each framework performs three independent searches per task, with initialization at generation 0 and 30 subsequent search generations. CSM-Evolve, EoH and OpenEvolve use seeds 4201, 4202 and 4203. CodeEvolve uses island seeds 4200 + 100r + i, where r is the run number (1--3) and i the island index (0--9). The configured model is DeepSeek-V4-Flash, with temperature 0.7, top-p 1.0 and an 8,192-token output limit.

Generated candidates are screened with three separate evaluator calls. Each call has a 600-second limit, giving a maximum cumulative evaluation budget of 1,800 seconds per candidate. Best is the best valid task objective across screening calls; Mean summarizes those calls. Selection and CSM-Evolve library updates use Best under the task's objective direction.

CSM-Evolve begins with a task-specific initial algorithm library. The three comparison frameworks receive corresponding task-specific programs from that library. The same run number uses the same selected program across those comparison frameworks. Initialization is separate from the search budget.

The implemented CSM-Evolve admission rules compare Crossover with the current worst member and Greedy with the current best member, requiring strict improvement. Mutation admits valid candidates when capacity remains and otherwise requires improvement over the current worst. Successful replacements preserve the replaced member's description and evaluation information in the eliminated algorithm description library. These are the general rules; the CEC2022 tie extension belongs to its separate task implementation.

## Task objectives and evaluator interfaces

Task definitions come from the packaged evaluators in science-codeevolve/problems/alphaevolve_math_problems/. Their README files are also read by the CodeEvolve launcher as task-prompt input, so these experiment inputs are preserved.

- Circle packing: maximize the radius sum for 21 circles in a rectangle with width + height at most 2, or for 26/32 circles in the unit square. The comparison interfaces are circle_packing21(), circle_packing26() and circle_packing32(), returning rows of (x, y, radius); the evaluators check containment and overlap.
- Hexagon packing: minimize the enclosing regular-hexagon side length for 11/12 unit regular hexagons. The interfaces hexagon_packing_11() and hexagon_packing_12() return inner and outer geometry plus the outer side length; the evaluators check containment and disjointness.
- Distance ratio: minimize (d_max/d_min)^2 for 16 points in two dimensions or 14 points in three dimensions. The interfaces min_max_dist_dim2_16() and min_max_dist_dim3_14() return the point sets. The comparison evaluator reports the reciprocal squared ratio internally.
- First autocorrelation inequality: search_for_best_sequence() returns a coefficient list. With full self-convolution b of a length-n sequence a, minimize C1 = 2n max(b)/(sum(a))^2. The evaluator clips coefficients into [0, 1000], requires their sum to be at least 0.01, and reports 1.5031/C1 as benchmark_ratio.
- Second autocorrelation inequality: construct_function() returns a sequence for maximizing C2 = ||f*f||_2^2/(||f*f||_1 ||f*f||_infinity), using the evaluator's zero-boundary piecewise-linear integration. It reports C2/0.962 as benchmark_ratio.

Feasibility tolerances and exact accepted return types are specified in each input/evaluate.py. Exported results use the raw task objectives; transformed benchmark_ratio values are not substituted for them.

## Implementation and records

Task-specific CSM-Evolve configurations, generation logic and library management are under CSM-Evolve/task_sources/<task>/system_code/. The comparison entry points are EoH/examples/continuous_optimization/run.py, openevolve/run_benchmark.py and science-codeevolve/run_benchmark.py. The circle21 and circle26 wrappers supply their task-specific initial-program adapters.

Existing histories are archived at data/raw/frameworks/search_history/<framework>/<task>.json relative to the release root. Each document contains three runs and identifies the raw objective and optimization direction. Referenced native records are under data/raw/frameworks/native/. The export and plotting programs are in experiment_logs/; exported objective values, rather than a framework's transformed internal score, support cross-framework reporting.

## Calculation of Supplementary Table S1

Each framework is configured for initialization followed by 30 search generations, and all reported searches complete that budget. For each CirclePackingRect search, identify the first generation whose unrounded incumbent objective equals that search's generation-30 final objective. The paper's mean-first-attainment-generation column is the arithmetic mean of these three cutoff generations. Count activity through the end of that generation, excluding initialization and later generations; those later generations are part of the completed search but do not further improve its final incumbent. Each framework uses its own final result as the target. Report activity totals and final objective as arithmetic means over the three independent searches, to two decimal places where applicable.

Count recorded LLM attempts, including failures, retries and resumed segments. Sum returned input and output tokens once; do not estimate missing usage. Count each candidate submission once, grouping its three screening executions, including failures and timeouts. Include all generation paths and CodeEvolve islands. Exclude connectivity probes, duplicates and unrelated activity. Include description-generation calls made during search even when labeled generation 0.

Inputs in run_01/run_02/run_03 order:

- CSM-Evolve: cutoff generations 30/19/16 (mean first attainment 21.67); 391/243/193 requests; 6,148,692/3,245,743/2,453,717 tokens; 120/82/62 candidate evaluations.
- EoH: cutoff generations 30/9/18 (mean first attainment 19.00); 91/27/54 requests; 1,017,279/320,103/523,371 tokens; 91/27/54 candidate evaluations.
- OpenEvolve: cutoff generations 29/1/23 (mean first attainment 17.67); 29/1/23 requests; 592,857/8,717/477,979 tokens; 29/1/23 candidate evaluations.
- CodeEvolve: cutoff generations 19/22/29 (mean first attainment 23.33); 310/345/459 requests; 2,918,273/4,081,190/5,549,451 tokens; 190/220/300 candidate evaluations.

The final-objective column remains the arithmetic mean of final_best_original_value across the three searches in data/raw/frameworks/search_history/<framework>/circle21.json, to nine decimal places. CSM-Evolve has the highest mean radius sum.

CSM-Evolve accounting uses native circle-evolution logs from the first generation-1 start through the cutoff generation: request-start events, returned input/output usage and candidate evaluation starts. Across the three CirclePackingRect searches, its phase0_diagnosis and phase1_selection stages together account for 7,433,737 of 11,848,152 retained tokens (62.7%); phase1_selection is the native label for strategy design.

EoH excludes explicit 1+1=? probes. Match generated code to sample records and retain requests through the last candidate submission in the cutoff generation, including retries. Retain all 30 generations when the cutoff is 30. A candidate evaluation is one submitted candidate program counted once, while its three screening executions are grouped under that submission.

OpenEvolve run_01 uses the original request log in project Git snapshot 7f2941feb, frameworks/openevolve/runs/formal/circle_packing_rect_21/run_01/llm.jsonl. Rows 6--35 correspond to the formal 30-generation search; retain rows 6--34 for cutoff 29. Runs 02/03 use formal-run logs. Match both prompt and response to checkpoint program records to distinguish repeated responses. Run_03's extra request occurs after cutoff 23.

CodeEvolve uses epoch markers and returned prompt/completion usage in all ten islands' native run logs, including interrupted segments omitted from later checkpoints. Count prompt/meta-prompt attempt starts and the first evaluation start of each candidate, grouping screening repetitions.

The native records used for these calculations are included under data/raw/search_activity/native/, preserving the original framework/run directory structure. Run python -B scripts/recompute_search_activity.py from the release root to reproduce all 21 search token totals, the seven table means and the two combined cognitive-stage percentages. The recovered historical OpenEvolve run_01 log is llm.jsonl; llm_current.jsonl preserves the later local copy.
