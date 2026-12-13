# ch150 framework-search protocol

This comparison uses the symmetric TSPLIB ch150 instance to evaluate CSM-Evolve's cognitive state-guided optimizer generation against LLaMEA and ReEvo. Each framework performs three independent searches, with initialization followed by 30 search generations. The frameworks retain their search operators, so a generation need not contain the same number of candidates or model requests.

## Initialization and model settings

All three search entry points use DeepSeek-V4-Flash with temperature 0.20, top-p 0.75 and a maximum output of 16,384 tokens.

CSM-Evolve starts with 15 TSP optimizers: particle swarm, artificial bee colony, genetic algorithm, simulated annealing, tabu search, ant colony optimization, firefly algorithm and eight additional designs. Generation 0 evaluates these programs once with seed 20261001. The resulting evaluations are reused by the other two CSM-Evolve searches.

LLaMEA reuses the same 15 evaluated programs. run_llamea.py ranks them by their initial scores and distributes them in alternating order into three disjoint groups of five; each group initializes one search. ReEvo evaluates its supplied inverse-distance edge heuristic and requests 15 initial heuristic candidates. Its search population size is five. Initialization precedes the 30 generations.

## Candidate evaluation and reporting

Candidates use seeds 20261001, 20261002 and 20261003. A valid score requires a valid tour for all three; evaluation may stop after a failed seed. Each seeded optimizer has a 600-second limit, giving 1,800 seconds across the three timeout limits before overhead.

The optimizer budget of 1,000 internal iterations is distinct from framework generations. CSM-Evolve receives it as an optimizer input; LLaMEA's task prompt specifies a maximum of 1,000 iterations and permits early stopping; ReEvo's fixed ant-colony solver executes 1,000 iterations. Tour lengths use rounded TSPLIB EUC_2D distances and include the closing edge. The evaluator independently validates each permutation and score.

Best is the shortest screening tour; Mean is the arithmetic mean of the three tour lengths. Candidate selection and incumbent or library updates use Best. CSM-Evolve applies the general strict-improvement admission rules, with free-capacity admission for Mutation. Failed evaluations remain failures rather than valid scores.

Completed-generation records retain the incumbent's Best and Mean. The final framework comparison averages the generation-30 incumbent Best values across the three independent searches. The 39-instance post-search optimizer assessment is defined separately in ../tsp/generated_algorithm_10run/experiment_protocol.json.

## Implementation and records

The launchers are run_csm.py, run_llamea.py and run_reevo.py. Shared constants, instance parsing and complete-seed validation are in protocol.py; candidate_worker.py and reevo_worker.py execute optimizer or heuristic candidates. CSM-Evolve's adapted configuration and admission implementation are under csm_evolve/system_code/.

Archived evidence is at data/raw/three_framework_comparison/evidence/search/ relative to the release root. CSM-Evolve uses generation_summary.csv; LLaMEA and ReEvo use search_checkpoint.json. ReEvo run.log also retains initialization and search events. Figure 4's data are under figures/, and scripts/verify_release.py at the release root reconstructs the curves from these records when called with --with-data.

## Calculation of Supplementary Table S2

Each framework is configured for initialization followed by 30 search generations, and all reported searches complete that budget. For each ch150 search, identify the first generation attaining its own unrounded generation-30 incumbent Best. The paper's mean-first-attainment-generation column is the arithmetic mean of these three cutoff generations. Count activity through the end of that generation, excluding initialization and later generations; those later generations are part of the completed search but do not further improve its final incumbent. Use the Table S1 definitions for requests, returned input/output tokens and candidate submissions. A candidate evaluation is one submitted candidate program counted once, while its three screening executions are grouped under that submission. Average the three truncated totals equally to two decimal places.

Inputs in ch150/ch150_run2/ch150_run3 order:

- CSM-Evolve: cutoff generations 26/22/29 (mean first attainment 25.67); 273/233/292 requests; 3,151,776/2,580,861/3,390,373 tokens; 92/74/117 candidate evaluations; final Best tour lengths 6533/6528/6528.
- LLaMEA: cutoff generations 22/14/7 (mean first attainment 14.33); 22/14/7 requests; 67,239/46,030/33,536 tokens; 22/14/7 candidate evaluations; final Best tour lengths 6599/6549/6639.
- ReEvo: cutoff generations 17/30/30 (mean first attainment 25.67); 231/402/401 requests; 564,598/991,653/991,758 tokens; 119/215/210 candidate evaluations; final Best tour lengths 6621/6580/6636.

For CSM-Evolve, truncate llm_request_summary.csv at the cutoff generation's completion timestamp in generation_summary.csv. Include description calls labeled generation 0 only within the retained search interval. Count successful attempt rows and failed transport-attempt rows, including the legacy tranport_try spelling; exclude aggregate failure summaries. Count Algorithm evaluation started events after initialization through the same timestamp.

For LLaMEA, chronologically ordered llm_requests/llamea/ records correspond to its generated candidates; the five initial programs are excluded. For ReEvo, Search generation markers in run.log align telemetry and Running Code submission events; count HTTP requests and retry events through the cutoff. Exclude the seed and 15 generated initialization candidates. Paired request/response files represent one attempt.

Final tour length is the arithmetic mean of the three searches' generation-30 incumbent Best values, reported to two decimal places. CSM-Evolve has the lowest mean final tour length. Across the three ch150 searches, cognitive diagnosis and strategy design together account for 6,161,614 of its 9,123,010 retained tokens (67.5%); these stages form the cognitive state and design strategies before implementation.

The native records used for these calculations are included under data/raw/search_activity/native/, preserving the original framework/run directory structure. Run python -B scripts/recompute_search_activity.py from the release root to reproduce all 21 search token totals, the seven table means and the two combined cognitive-stage percentages. The recovered historical OpenEvolve run_01 log is llm.jsonl; llm_current.jsonl preserves the later local copy.
