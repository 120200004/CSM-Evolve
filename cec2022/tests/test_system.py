from __future__ import annotations

import importlib.util
import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from csm_evolve.paths import REFERENCE_DIR
from unittest.mock import patch

import numpy as np

from csm_evolve.benchmark import (
    CEC2022F1,
    CEC2022Objective,
    GLOBAL_OPTIMA,
    cec2022_checkpoints,
    cec2022_run_seeds,
)
from csm_evolve.code_validation import CandidateSource, validate_candidate_code
from csm_evolve.config import load_config, validate_config
from csm_evolve.evaluation import BudgetedProblem, EvaluationService, EvaluationSummary, RunResult
from csm_evolve.framework import CSMEvolve, PROFILE_ARRAY_FIELDS, PROFILE_FIELDS
from csm_evolve.library import CSMLibrary
from csm_evolve.llm import LLMClient
from csm_evolve.prompts import (
    _compact_eliminated_records,
    _compact_history,
    _compact_performance,
    crossover_parent_prompt,
    crossover_strategy_prompt,
    diagnosis_prompt,
    generation_prompt,
    mutation_strategy_prompt,
    problem_description_for_prompt,
    profile_prompt,
)
from csm_evolve.scoring import normalized_selection_probabilities


ROOT = Path(__file__).resolve().parents[1]


class BenchmarkTests(unittest.TestCase):
    def test_cec2022_seed_mapping_and_log_checkpoints(self):
        seeds = cec2022_run_seeds(function_id=1, runs=30)
        self.assertEqual(len(seeds), 30)
        self.assertEqual(len(set(seeds)), 30)
        self.assertEqual(cec2022_checkpoints(200000)[-1], 200000)
        self.assertEqual(len(cec2022_checkpoints(200000)), 16)

    def test_cached_f1_matches_reference_implementation(self):
        objective = CEC2022F1()
        reference_root = REFERENCE_DIR
        spec = importlib.util.spec_from_file_location("cec2022_reference_module", reference_root / "CEC2022.py")
        reference = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(reference)
        old_cwd = Path.cwd()
        try:
            os.chdir(reference_root)
            rng = np.random.default_rng(771)
            points = [objective.shift, np.zeros(10), np.full(10, -100.0), np.full(10, 100.0)]
            points.extend(rng.uniform(-100.0, 100.0, size=(12, 10)))
            for point in points:
                expected = float(reference.cec22_test_func(np.asarray(point), 10, 1, 1)[0])
                actual = objective.evaluate(point)
                self.assertTrue(np.isclose(actual, expected, rtol=1e-12, atol=1e-9), (actual, expected))
        finally:
            os.chdir(old_cwd)
        self.assertAlmostEqual(objective.evaluate(objective.shift), 300.0, places=10)

    def test_all_12_functions_match_reference_on_known_and_random_points(self):
        reference_root = REFERENCE_DIR
        spec = importlib.util.spec_from_file_location("cec2022_all_reference_module", reference_root / "CEC2022.py")
        reference = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(reference)
        old_cwd = Path.cwd()
        rng = np.random.default_rng(202210)
        try:
            os.chdir(reference_root)
            for function_id in range(1, 13):
                objective = CEC2022Objective(function_id)
                points = [
                    objective.shift[:10],
                    np.zeros(10),
                    rng.uniform(-100.0, 100.0, size=10),
                ]
                for point in points:
                    expected = float(reference.cec22_test_func(point, 10, 1, function_id)[0])
                    actual = objective.evaluate(point)
                    self.assertTrue(
                        np.isclose(actual, expected, rtol=1e-11, atol=1e-7),
                        f"F{function_id}: actual={actual}, reference={expected}",
                    )
                self.assertTrue(np.isclose(
                    objective.evaluate(objective.shift[:10]),
                    GLOBAL_OPTIMA[function_id], rtol=1e-12, atol=1e-8,
                ))
        finally:
            os.chdir(old_cwd)

    def test_budget_wrapper_caps_fes_and_rejects_out_of_bounds(self):
        problem = BudgetedProblem(CEC2022F1(), 5)
        values = problem.evaluate(np.zeros((8, 10)))
        self.assertEqual(problem.nfe, 5)
        self.assertEqual(problem.remaining, 0)
        self.assertTrue(np.all(np.isinf(values[5:])))
        self.assertTrue(np.isinf(CEC2022F1().evaluate(np.full(10, 101.0))))

    def test_target_error_stops_future_evaluations_and_hides_objective(self):
        objective = CEC2022F1()
        problem = BudgetedProblem(objective, 10, global_optimum=300.0, error_tolerance=1e-8)
        self.assertFalse(hasattr(problem, "_objective"))
        self.assertAlmostEqual(problem.evaluate(objective.shift), 300.0)
        self.assertEqual(problem.nfe, 1)
        self.assertEqual(problem.remaining, 0)
        problem.evaluate(np.zeros(10))
        self.assertEqual(problem.nfe, 1)

    def test_target_error_stops_inside_a_batch_and_marks_later_rows_unqueried(self):
        objective = CEC2022F1()
        problem = BudgetedProblem(objective, 10, global_optimum=300.0, error_tolerance=1e-8)
        points = np.vstack([objective.shift, np.zeros(10), np.ones(10)])

        scores = problem.evaluate(points)

        self.assertEqual(problem.nfe, 1)
        self.assertEqual(problem.remaining, 0)
        self.assertEqual(scores[0], 300.0)
        self.assertTrue(np.all(np.isinf(scores[1:])))


class AlgorithmAndFrameworkTests(unittest.TestCase):
    def test_every_f1_prompt_has_role_scoped_context_and_hidden_data_boundary(self):
        config = load_config()
        problem = problem_description_for_prompt(
            next(item for item in config["problems"] if item["function_id"] == 1)
        )
        diagnosis = {
            "crossover": {"direction": "diagnosed compatible transfer", "evidence": "measured profile fit", "risk": "transfer may not match the source"},
            "mutation": {"opportunity": "diagnosed structural bottleneck", "evidence": "measured weakness", "risk": "new mechanism may add cost"},
            "greedy": {"target_hypothesis": "diagnosed local refinement", "evidence": "best profile behavior", "risk": "target may not map to code"},
        }
        primary = {"name": "primary", "profile": {}, "performance": {}, "code": "primary code"}
        complementary = {"name": "complement", "profile": {}, "performance": {}, "code": "complement code"}
        prompts = {
            "diagnosis": diagnosis_prompt(problem, [], {}, []),
            "parent_selection": crossover_parent_prompt(problem, primary, [complementary]),
            "crossover_strategy": crossover_strategy_prompt(
                problem, diagnosis, primary, complementary, "visible complementary mechanism"
            ),
            "mutation_strategy": mutation_strategy_prompt(problem, diagnosis, {}),
            "crossover_generation": generation_prompt(
                path="crossover", problem=problem, diagnosis=diagnosis,
                strategy={"plan": "fixed fusion"}, source_algorithms=[],
            ),
            "mutation_generation": generation_prompt(
                path="mutation", problem=problem, diagnosis=diagnosis,
                strategy={"plan": "fixed innovation"}, source_algorithms=[],
            ),
            "greedy_generation": generation_prompt(
                path="greedy", problem=problem, diagnosis=diagnosis,
                strategy=None, source_algorithms=[{"name": "current_best", "code": "best code"}],
            ),
            "profile": profile_prompt(
                "candidate", "def optimize(problem, seed):\n    return None\n", problem,
            ),
        }
        role_markers = {
            "diagnosis": "do not choose parents",
            "parent_selection": "complements the fixed primary",
            "crossover_strategy": "one complementary behavior that is present in the supplied source",
            "mutation_strategy": "do not force an algorithm family",
            "crossover_generation": "Preserve the named primary backbone",
            "mutation_generation": "Implement this independent optimizer as specified",
            "greedy_generation": "preserve the valid baseline behavior",
            "profile": "Measured performance is stored separately",
        }
        for role, prompt in prompts.items():
            with self.subTest(role=role):
                self.assertIn("rotation coupling the coordinates", prompt)
                self.assertIn(role_markers[role], prompt)
                self.assertIn("shift/rotation data", prompt)
                self.assertIn("Do not inspect, infer, reconstruct, or hard-code", prompt)
                self.assertNotIn("global_optimum", prompt)
                self.assertNotIn("300.0", prompt)
        diagnosis_contract = prompts["diagnosis"]
        self.assertIn("All proposed effects are hypotheses", diagnosis_contract)
        self.assertIn("current-best hotspot", diagnosis_contract)
        self.assertIn("do not infer causes", diagnosis_contract)
        self.assertIn("task properties only as compatibility context", diagnosis_contract)
        self.assertIn("internally consistent", prompts["mutation_strategy"])
        self.assertIn('"main_state": {"<state variable>"', prompts["mutation_strategy"])

        f2_problem = problem_description_for_prompt(
            next(item for item in config["problems"] if item["function_id"] == 2)
        )
        f2_prompt = generation_prompt(
            path="mutation", problem=f2_problem, diagnosis={},
            strategy={"plan": "F2 plan"}, source_algorithms=[],
        )
        self.assertIn("borrow properties from another CEC function", f2_prompt)
        self.assertNotIn("single-basin", f2_prompt)

    def test_phase0_preserves_complete_descriptions_and_history_without_source_code(self):
        problem = {
            "suite": "CEC2022", "function_id": 1, "function_name": "Zakharov",
            "dimension": 10, "lower_bound": -100.0, "upper_bound": 100.0,
        }
        profile = {
            "algorithm_type": "test",
            "core_idea": "PROFILE_NOISE_" * 300,
            "characteristics": ["FEATURE_NOISE_" * 100] * 8,
            "advantages": ["ADVANTAGE_NOISE_" * 100] * 8,
            "disadvantages": ["DISADVANTAGE_NOISE_" * 100] * 8,
            "combination_potential": ["TRANSFER_NOISE_" * 100] * 8,
            "code_evidence": ["PROFILE_ONLY_EVIDENCE"] * 8,
            "measured_performance": {"duplicate_noise": "DUPLICATE_STATS" * 100},
        }
        active = [
            {
                "name": f"active_{index}", "profile": profile,
                "performance": {"search_score": float(index), "requested_runs": 10, "fe_budget": 200000},
                "code": "RAW_SOURCE_MUST_NOT_ENTER_PHASE0",
            }
            for index in range(3)
        ]
        eliminated = {
            f"eliminated_{index:02d}": {
                **profile,
                "old_performance": float(index),
                "elimination_reason": f"reason_{index}",
                "elimination_timestamp": f"2026-10-{index + 1:02d}T00:00:00Z",
            }
            for index in range(3)
        }
        history = [
            {
                "generation": index,
                "paths": [{"path": "mutation", "name": f"candidate_{index}", "status": "accepted"}],
                "run_traces": ["TRACE_NOISE" * 2000],
            }
            for index in range(10)
        ]

        prompt = diagnosis_prompt(problem, active, eliminated, history)

        self.assertIn("eliminated_02", prompt)
        self.assertIn("eliminated_00", prompt)
        self.assertIn("PROFILE_NOISE_" * 300, prompt)
        self.assertIn('"old_mean_terminal_error": 2.0', prompt)
        self.assertNotIn("RAW_SOURCE_MUST_NOT_ENTER_PHASE0", prompt)
        self.assertNotIn("DUPLICATE_STATS", prompt)
        self.assertNotIn("TRACE_NOISE", prompt)
        self.assertNotIn("omitted_older_records", prompt)
        self.assertIn("Profiles are descriptions, not source code", prompt)
        self.assertLess(prompt.index('"generation": 9'), prompt.index('"generation": 7'))
        self.assertLess(prompt.index('"generation": 7'), prompt.index('"generation": 5'))
        self.assertNotIn('"generation": 4', prompt)

    def test_phase0_diagnosis_requires_only_consumed_path_opportunities(self):
        diagnosis = {
            "crossover": {"direction": "crossover", "evidence": "profile", "risk": "transfer"},
            "mutation": {"opportunity": "mutation", "evidence": "profile", "risk": "cost"},
            "greedy": {"target_hypothesis": "greedy", "evidence": "profile", "risk": "source mismatch"},
        }
        self.assertTrue(CSMEvolve._validate_diagnosis(diagnosis))

        detailed = json.loads(json.dumps(diagnosis))
        detailed["mutation"]["supporting_detail"] = "additional evidence"
        self.assertTrue(CSMEvolve._validate_diagnosis(detailed))

        verbose = json.loads(json.dumps(diagnosis))
        verbose["mutation"]["opportunity"] = ""
        self.assertFalse(CSMEvolve._validate_diagnosis(verbose))

    def test_prompt_performance_uses_terminal_error_not_raw_objective_aggregates(self):
        compact = _compact_performance({
            "search_score": 1e-8, "mean_error": 1e-8, "std_error": 2e-9,
            "median_error": 1e-8, "mean": 300.0, "std": 0.2, "median": 300.0,
            "valid_runs": 10, "requested_runs": 10, "fe_budget": 200000,
        })

        self.assertEqual(compact["mean_terminal_error"], 1e-8)
        self.assertEqual(compact["std_terminal_error"], 2e-9)
        self.assertNotIn("mean", compact)
        self.assertNotIn("std", compact)
        self.assertNotIn("median", compact)
        self.assertNotIn("mean_error", compact)

        eliminated = _compact_eliminated_records({
            "eliminated": {
                "core_idea": "test",
                "old_performance": 1e-8,
                "elimination_reason": "replaced",
            },
        })
        self.assertEqual(
            eliminated["records"][0]["old_mean_terminal_error"], 1e-8
        )
        self.assertNotIn("old_performance", json.dumps(eliminated))

        history = _compact_history([{
            "generation": 1,
            "best_after_iteration": "best_algorithm",
            "best_search_score_after_iteration": 1e-8,
            "paths": [{
                "path": "mutation", "name": "candidate", "mean": 300.0,
                "best": 300.0, "search_score": 1e-8,
            }],
        }])
        self.assertEqual(history[0]["best_after_iteration"], "best_algorithm")
        self.assertNotIn("300.0", json.dumps(history))
        self.assertIn("best_terminal_error_after_iteration", history[0])

        problem = problem_description_for_prompt({
            "suite": "CEC2022", "function_id": 1, "function_name": "Zakharov",
            "dimension": 10, "lower_bound": -100.0, "upper_bound": 100.0,
            "global_optimum": 300.0, "error_tolerance": 1e-8,
        })
        diagnosis = diagnosis_prompt(problem, [{
            "name": "algorithm",
            "profile": {"core_idea": "test"},
            "performance": {
                "search_score": 1e-8, "mean_error": 1e-8, "std_error": 2e-9,
                "mean": 300.0, "std": 0.2, "median": 300.0,
            },
        }], {"eliminated": {"core_idea": "test", "old_performance": 1e-8}}, [{
            "generation": 1,
            "best_after_iteration": "best_algorithm",
            "best_search_score_after_iteration": 1e-8,
            "paths": [{"path": "mutation", "name": "candidate", "mean": 300.0,
                       "best": 300.0, "search_score": 1e-8}],
        }])
        self.assertNotIn("300.0", diagnosis)
        self.assertIn("mean_terminal_error", diagnosis)
        self.assertIn("mean CEC-recorded terminal error", diagnosis)

        profile = profile_prompt(
            "algorithm", "def optimize(problem, seed):\n    return None\n", problem
        )
        self.assertNotIn("300.0", profile)
        self.assertNotIn("mean_signed_error", profile)
        self.assertNotIn("at most four short items", profile)
        self.assertNotIn("at most two concise sentences", profile)
        self.assertIn("Describe only mechanisms and behavior supported by the source", profile)
        self.assertIn("Measured performance is stored separately", profile)

    def test_mutation_strategy_accepts_complete_details_without_arbitrary_length_limits(self):
        strategy = {
            "innovation_name": "covariance_adaptation",
            "diagnostic_basis": "A measured opportunity with evidence and risk. " + "e" * 700,
            "core_mechanism": "Adapt a full covariance matrix online. " + "m" * 700,
            "main_state": {
                "incumbent": "Current best evaluated vector and value.",
                "covariance": "Positive-definite search covariance, initialized to identity.",
                "step_size": "Positive global scale, initialized from the box width.",
            },
            "operator_flow": [
                "Initialize state within bounds.",
                "Sample and evaluate a finite offspring batch.",
                "Update the evolution path and covariance: " + "C <- (1-c)C + c p p^T; " + "x" * 500,
                "Update step size using its path: " + "sigma <- sigma * exp((||p||-chi)/(d*chi)); " + "x" * 500,
                "Stop at the FE limit and return the best evaluated point.",
                "Record the update state needed by the following iteration.",
                "Preserve the best evaluated point as the incumbent.",
            ],
            "parameters": {
                "population_size": "A finite dimension-scaled value.",
                "initial_step_size": "A positive fraction of the box width.",
            },
            "bounds_and_fe_handling": "Repair to supplied vector bounds; stop at remaining FE zero. " + "b" * 500,
            "fallback_rule": "Retain the best valid incumbent. " + "f" * 500,
            "runtime_contract": "Bounded proposal work; update covariance at a fixed interval.",
        }

        self.assertTrue(CSMEvolve._validate_mutation_strategy(strategy))
        prompt = mutation_strategy_prompt(
            problem_description_for_prompt({
                "suite": "CEC2022", "function_id": 1, "function_name": "Zakharov",
                "dimension": 10, "lower_bound": -100.0, "upper_bound": 100.0,
            }),
            {"mutation": {"opportunity": "one supported opportunity", "evidence": "profile", "risk": "cost"}},
        )
        self.assertNotIn("characters", prompt)
        self.assertNotIn("At most", prompt)
        self.assertIn('"parameters": {"<parameter>"', prompt)
        self.assertIn('"runtime_contract"', prompt)

    def test_llm_system_prompts_preserve_phase_roles(self):
        diagnosis = LLMClient._system_prompt("diagnosis", refinement=True)
        strategy = LLMClient._system_prompt("strategy")
        parent = LLMClient._system_prompt("strategy", "crossover_parent_recommendation")
        crossover_strategy = LLMClient._system_prompt("strategy", "crossover_strategy", refinement=True)
        mutation_strategy = LLMClient._system_prompt("strategy", "mutation_strategy", refinement=True)
        code = LLMClient._system_prompt("code")
        profile = LLMClient._system_prompt("profile")

        self.assertIn("Do not claim source access", diagnosis)
        self.assertIn("select parents", diagnosis)
        self.assertIn("eligible complementary algorithm", parent)
        self.assertIn("Do not use an unsupplied diagnosis", parent)
        self.assertNotIn("diagnosis signal", parent)
        self.assertIn("task-specific, source-grounded fusion", crossover_strategy)
        self.assertIn("independent optimizer", mutation_strategy)
        self.assertIn("requested strategy task", strategy)
        self.assertIn("do not redesign it", code)
        greedy_code = LLMClient._system_prompt("code", "greedy_generation_attempt_1", refinement=True)
        self.assertIn("task-relevant improvement", greedy_code)
        self.assertIn("measured performance separate", profile)
        self.assertIn("source code", profile)

    def test_generated_profile_accepts_component_list_for_combination_potential(self):
        config = load_config()
        config["problem"] = next(item for item in config["problems"] if item["function_id"] == 1)
        response = {
            field: (["code-supported item"] if field in PROFILE_ARRAY_FIELDS else "code-supported text")
            for field in PROFILE_FIELDS
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            evolver = CSMEvolve(config, temp_dir)
            evolver.llm.complete = lambda *args, **kwargs: json.dumps(response)
            profile = evolver._generate_profile(
                "test_algorithm", "def optimize(problem, seed):\n    return None\n", {}
            )

        self.assertEqual(profile["combination_potential"], ["code-supported item"])

    def test_generated_profile_retries_invalid_json_once(self):
        config = load_config()
        config["problem"] = next(item for item in config["problems"] if item["function_id"] == 1)
        response = {
            field: (["item"] if field in PROFILE_ARRAY_FIELDS else "text")
            for field in PROFILE_FIELDS
        }
        outputs = iter(["{truncated", json.dumps(response)])
        calls = []
        with tempfile.TemporaryDirectory() as temp_dir:
            evolver = CSMEvolve(config, temp_dir)
            evolver.llm.complete = lambda *args, **kwargs: calls.append(kwargs) or next(outputs)

            profile = evolver._generate_profile(
                "test_algorithm", "def optimize(problem, seed):\n    return None\n", {}
            )

        self.assertEqual(profile["algorithm_name"], "test_algorithm")
        self.assertEqual(len(calls), 2)
        self.assertTrue(calls[1]["track"].endswith("_retry"))

    def test_candidate_generation_retries_transient_request_failure(self):
        config = load_config()
        config["problem"] = next(item for item in config["problems"] if item["function_id"] == 1)
        response = (
            "Algorithm name: retry_test\n"
            "```python\n"
            "def optimize(problem, seed):\n"
            "    return None\n"
            "```"
        )
        calls = []

        def fake_complete(stage, prompt, **kwargs):
            calls.append((stage, prompt, kwargs))
            if len(calls) == 1:
                raise RuntimeError("transient gateway failure")
            return response

        with tempfile.TemporaryDirectory() as temp_dir:
            evolver = CSMEvolve(config, temp_dir)
            evolver.llm.complete = fake_complete
            evolver._smoke_test_candidate = lambda code: {"passed": True, "reason": ""}
            candidate = evolver._generate_candidate(
                generation=1,
                path="crossover",
                diagnosis={},
                strategy={},
                track_sources=[],
                reserved_names=set(),
            )
            record = json.loads(
                (Path(temp_dir) / "candidate_records/generation_001/crossover/generation_record.json")
                .read_text(encoding="utf-8")
            )

        self.assertIsNotNone(candidate)
        self.assertEqual(len(calls), 2)
        self.assertNotIn("previous code-generation attempt", calls[1][1])
        self.assertNotIn("transient gateway failure", calls[1][1])
        self.assertEqual(record["status"], "code_validated")
        self.assertEqual(len(record["attempts"]), 2)

    def test_initialization_reuses_profiles_already_written_before_interruption(self):
        config = load_config()
        config["problem"] = next(item for item in config["problems"] if item["function_id"] == 1)
        config["initial_algorithm_names"] = ["de_rand_1_bin", "de_best_1_bin"]
        profile = {
            field: (["item"] if field in PROFILE_ARRAY_FIELDS else "text")
            for field in PROFILE_FIELDS
        }
        profile["algorithm_name"] = "de_rand_1_bin"
        evaluation = {
            "best": 301.0, "worst": 302.0, "mean": 301.5, "std": 0.5,
            "median": 301.5, "mean_error": 1.5, "valid_runs": 10,
            "requested_runs": 10, "fe_budget": 200000,
            "run_results": [
                {"seed": seed, "status": "ok"} for seed in range(11001, 11011)
            ],
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            evolver = CSMEvolve(config, temp_dir)
            temp_root = Path(temp_dir)
            initial_dir = temp_root / "initial"
            cache_dir = temp_root / "cache"
            records_dir = cache_dir / "F01_Zakharov" / "per_algorithm"
            initial_dir.mkdir()
            records_dir.mkdir(parents=True)
            for name in config["initial_algorithm_names"]:
                code = (ROOT / "algorithm_library" / "initial" / f"{name}.py").read_text(encoding="utf-8")
                (initial_dir / f"{name}.py").write_text(code, encoding="utf-8")
                source_hash = __import__("hashlib").sha256(code.encode("utf-8")).hexdigest()
                algorithm_dir = records_dir / name
                algorithm_dir.mkdir()
                (algorithm_dir / "evaluation.json").write_text(json.dumps({
                    "source_sha256": source_hash, "evaluation": evaluation,
                }), encoding="utf-8")
            (cache_dir / "initial_evaluation_manifest.json").write_text(json.dumps({
                "status": "complete",
                "initial_algorithm_names": config["initial_algorithm_names"],
                "function_ids": [1],
                "protocol": {
                    "runs_per_algorithm": 10,
                    "fe_budget_per_run": 200000,
                    "seeds": evolver.search_seeds,
                },
            }), encoding="utf-8")
            evolver.initial_dir = initial_dir
            evolver.initial_evaluation_dir = cache_dir
            existing_code = (initial_dir / "de_rand_1_bin.py").read_text(encoding="utf-8")
            evolver.library.initialize_entry("de_rand_1_bin", existing_code, profile, evaluation)
            generated = []

            def make_profile(name, code, measured):
                generated.append(name)
                return {**profile, "algorithm_name": name}

            evolver._generate_profile = make_profile
            evolver._initialize_library()

            self.assertEqual(generated, ["de_best_1_bin"])
            self.assertEqual(set(evolver.library.names()), set(config["initial_algorithm_names"]))

    def test_search_protocol_is_standard_fe_budget_with_deepseek_model(self):
        config = load_config()
        self.assertEqual(config["framework"]["candidate_runs"], 10)
        self.assertEqual(config["framework"]["candidate_fe_budget"], 200000)
        self.assertEqual(config["final_evaluation"]["runs"], 30)
        self.assertEqual(config["final_evaluation"]["fe_budget"], 200000)
        self.assertEqual(config["llm"]["models"], {
            "diagnosis": "deepseek-v4-flash",
            "strategy": "deepseek-v4-flash",
            "code": "deepseek-v4-flash",
            "profile": "deepseek-v4-flash",
        })

    def test_checkpoint_signature_excludes_provider_settings(self):
        config = load_config()
        config["problem"] = next(item for item in config["problems"] if item["function_id"] == 1)
        with tempfile.TemporaryDirectory() as temp_dir:
            evolver = CSMEvolve(config, temp_dir)
            signature = evolver._state_signature()
            evolver.config["llm"]["request_settings"]["code"]["max_tokens"] += 1
            self.assertEqual(signature, evolver._state_signature())
        self.assertEqual(validate_config(config, require_run_settings=False), [])

    def test_incomplete_initialization_can_refresh_only_max_token_settings(self):
        config = json.loads(json.dumps(load_config()))
        config["problem"] = next(item for item in config["problems"] if item["function_id"] == 1)
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_dir = Path(temp_dir) / "initial_cache"
            cache_dir.mkdir()
            run_dir = Path(temp_dir) / "run"
            saved_config = json.loads(json.dumps(config))
            saved_config.pop("llm", None)
            config["llm"]["request_settings"]["profile"]["max_tokens"] += 1
            evolver = CSMEvolve(config, run_dir, initial_evaluation_dir=cache_dir, resume=True)
            manifest = {
                "status": "created",
                "last_completed_generation": 0,
                "config": saved_config,
                "initial_evaluation_dir": str(cache_dir),
                "state_signature": "old-signature",
            }
            manifest_path = run_dir / "run_manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            self.assertTrue(evolver._can_refresh_incomplete_initialization(manifest))
            self.assertTrue(evolver._refresh_incomplete_initialization_manifest(manifest_path, manifest))
            refreshed = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertNotIn("llm", refreshed["config"])
            self.assertEqual(refreshed["state_signature"], evolver._state_signature())
            config["llm"]["models"]["profile"] = "different-model"
            self.assertTrue(evolver._can_refresh_incomplete_initialization(manifest))

    def test_llm_request_disables_thinking_and_streaming_and_uses_track_settings(self):
        config = load_config()["llm"]
        captured = []

        class Response:
            def raise_for_status(self):
                pass

            def json(self):
                return {"choices": [{"message": {"content": "ok"}}]}

        def post(*args, **kwargs):
            captured.append(kwargs)
            return Response()

        with patch("csm_evolve.llm.requests.post", side_effect=post):
            result = LLMClient(config).complete(
                "code", "prompt", track="mutation_generation_attempt_1"
            )
            LLMClient(config).complete(
                "code", "prompt", track="mutation_generation_attempt_2"
            )

        payload = captured[0]["json"]
        self.assertEqual(result, "ok")
        self.assertFalse(payload["stream"])
        self.assertFalse(payload["enable_thinking"])
        track_settings = LLMClient(config)._request_settings("code", "mutation_generation_attempt_1")
        self.assertEqual(payload["temperature"], track_settings["temperature"])
        self.assertEqual(payload["top_p"], track_settings["top_p"])
        self.assertEqual(payload["max_tokens"], track_settings["max_tokens"])
        self.assertEqual(captured[0]["timeout"], track_settings["timeout_seconds"])
        self.assertEqual(captured[1]["json"], payload)
        self.assertEqual(captured[1]["timeout"], track_settings["timeout_seconds"])

        requests = (
            ("diagnosis", ""), ("diagnosis", "diagnosis_retry"),
            ("strategy", "crossover_parent_recommendation"),
            ("strategy", "crossover_parent_recommendation_retry"),
            ("strategy", "crossover_strategy"), ("strategy", "crossover_strategy_retry"),
            ("strategy", "mutation_strategy"), ("strategy", "mutation_strategy_retry"),
            ("profile", "profile_candidate"), ("profile", "profile_candidate_retry"),
            *(("code", f"{path}_generation_attempt_{attempt}")
              for path in ("crossover", "mutation", "greedy") for attempt in (1, 2)),
        )
        with patch("csm_evolve.llm.requests.post", side_effect=post):
            for function_id in (2, 4, 6, 7, 8, 9, 10):
                client = LLMClient(config, function_id=function_id)
                for stage, track in requests:
                    with self.subTest(function_id=function_id, stage=stage, track=track):
                        client.complete(stage, "isolated task input", track=track)
                        actual = captured[-1]["json"]
                        self.assertEqual(actual["model"], "deepseek-v4-flash")
                        self.assertEqual(
                            (actual["temperature"], actual["top_p"], actual["max_tokens"]),
                            (0.7, 1.0, 8192),
                        )
                        self.assertFalse(actual["stream"])
                        self.assertFalse(actual["enable_thinking"])
                        self.assertEqual([item["role"] for item in actual["messages"]], ["system", "user"])
                        self.assertEqual(actual["messages"][1]["content"], "isolated task input")
                        self.assertNotRegex(
                            actual["messages"][0]["content"],
                            r"(?i)stage\s*[012]|previous stage|next stage|downstream|upstream",
                        )

    def test_llm_budgets_match_stage_output_needs(self):
        config = load_config()["llm"]
        client = LLMClient(config)
        settings = {
                ("diagnosis", ""): (8192, 240, 0.7, 1.0),
                ("strategy", "crossover_parent_recommendation"): (8192, 180, 0.7, 1.0),
                ("strategy", "crossover_strategy"): (8192, 360, 0.7, 1.0),
                ("strategy", "mutation_strategy"): (8192, 360, 0.7, 1.0),
                ("code", "mutation_generation_attempt_1"): (8192, 420, 0.7, 1.0),
                ("profile", "profile_candidate"): (8192, 300, 0.7, 1.0),
        }
        for request, expected in settings.items():
            with self.subTest(request=request):
                resolved = client._request_settings(*request)
                self.assertEqual(
                    (
                        resolved["max_tokens"], resolved["timeout_seconds"],
                        resolved["temperature"], resolved["top_p"],
                    ),
                    expected,
                )
        self.assertEqual(
            client._request_settings("code", "mutation_generation_attempt_2"),
            client._request_settings("code", "mutation_generation_attempt_1"),
        )
        self.assertEqual(
            client._request_settings("strategy", "mutation_strategy_retry"),
            client._request_settings("strategy", "mutation_strategy"),
        )
        self.assertEqual(
            client._request_settings("strategy", "crossover_strategy_retry"),
            client._request_settings("strategy", "crossover_strategy"),
        )

    def test_llm_rejects_truncated_responses_and_records_finish_reason(self):
        config = load_config()["llm"]

        class Response:
            def raise_for_status(self):
                pass

            def json(self):
                return {"choices": [{
                    "message": {"content": '{"partial": true'},
                    "finish_reason": "length",
                }]}

        with patch("csm_evolve.llm.requests.post", return_value=Response()):
            with self.assertRaisesRegex(RuntimeError, "truncated at the output limit"):
                LLMClient(config).complete(
                    "strategy", "prompt", track="mutation_strategy"
                )

    def test_llm_logs_prompt_and_response_without_configuration_artifacts(self):
        config = load_config()["llm"]

        class Response:
            def raise_for_status(self):
                pass

            def json(self):
                return {
                    "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7},
                    "choices": [{"message": {"content": "model response"}}],
                }

        with tempfile.TemporaryDirectory() as temp_dir:
            client = LLMClient(config)
            client.configure_logging(Path(temp_dir) / "llm_logs")
            client.set_generation(8)
            with patch("csm_evolve.llm.requests.post", return_value=Response()):
                client.complete("strategy", "test prompt", track="crossover_strategy")

            log_files = list((Path(temp_dir) / "llm_logs").rglob("*.txt"))
            self.assertEqual(len(log_files), 1)
            content = log_files[0].read_text(encoding="utf-8")
            self.assertIn("test prompt", content)
            self.assertIn("model response", content)
            self.assertNotIn("deepseek-v4-flash", content)
            self.assertNotIn("base_url", content)
            self.assertNotIn("api_key", content)
            self.assertTrue((Path(temp_dir) / "llm_logs" / "llm_request_summary.csv").is_file())

    def test_checkpoint_restores_last_complete_generation_and_preserves_partial_records(self):
        config = load_config()
        config["problem"] = next(item for item in config["problems"] if item["function_id"] == 1)
        with tempfile.TemporaryDirectory() as temp_dir:
            evolver = CSMEvolve(config, temp_dir)
            evolver._write_manifest()
            profile = {"algorithm_type": "test", "core_idea": "checkpoint seed"}
            evaluation = {
                "best": 301.0, "worst": 302.0, "mean": 301.5, "std": 0.5,
                "median": 301.5, "mean_error": 1.5, "valid_runs": 10,
                "requested_runs": 10, "fe_budget": 200000,
            }
            for name in ("seed_a", "seed_b"):
                evolver.library.initialize_entry(
                    name, "def optimize(problem, seed):\n    return None\n", profile, evaluation
                )
            evolver.history = [{"generation": 1, "paths": []}]
            evolver._save_checkpoint(1)
            evolver.history.append({"generation": 2, "paths": []})
            evolver._save_checkpoint(2)
            checkpoints = list((Path(temp_dir) / "checkpoints").glob("*.zip"))
            self.assertEqual([path.name for path in checkpoints], ["latest_checkpoint.zip"])
            incomplete = Path(temp_dir) / "candidate_records" / "generation_003"
            incomplete.mkdir(parents=True)
            (incomplete / "partial.txt").write_text("incomplete", encoding="utf-8")
            evolver.library._write_json(evolver.library.names_path, ["corrupt_partial_state"])

            evolver._restore_latest_checkpoint()

            self.assertEqual(evolver.completed_generation, 2)
            self.assertEqual(evolver.library.names(), ["seed_a", "seed_b"])
            self.assertEqual(evolver.history, [
                {"generation": 1, "paths": []},
                {"generation": 2, "paths": []},
            ])
            self.assertTrue(incomplete.exists())
            self.assertEqual((incomplete / "partial.txt").read_text(encoding="utf-8"), "incomplete")
            self.assertFalse((Path(temp_dir) / "interrupted_attempts").exists())

    def test_selected_tasks_resume_from_completed_generation_after_interrupt(self):
        for function_id in (2, 4, 6, 7, 8, 9, 10):
            with self.subTest(function_id=function_id), tempfile.TemporaryDirectory() as temp_dir:
                config = load_config()
                config["problem"] = next(item for item in config["problems"] if item["function_id"] == function_id)
                evolver = CSMEvolve(config, temp_dir, resume=True)
                evolver._write_manifest()
                evolver.history = [{"generation": 1, "status": "complete", "paths": []}]
                evolver._save_checkpoint(1)

                def interrupt(generation):
                    self.assertEqual(generation, 2)
                    evolver._write_json(evolver.library.names_path, ["incomplete"])
                    evolver._write_json(Path(temp_dir) / "framework_history.json", [{"generation": 99}])
                    raise KeyboardInterrupt

                evolver._run_iteration = interrupt
                evolver.run()
                self.assertEqual(evolver.completed_generation, 1)
                self.assertEqual(evolver.library.names(), [])
                self.assertEqual(json.loads((Path(temp_dir) / "framework_history.json").read_text()), evolver.history)
                resumed = CSMEvolve(config, temp_dir, resume=True)
                resumed._run_iteration = lambda generation: {"generation": generation, "status": "complete", "paths": []}
                resumed.run(max_generations=1)
                self.assertEqual(resumed.completed_generation, 2)
                self.assertEqual([record["generation"] for record in resumed.history], [1, 2])

    def test_corrupt_checkpoint_is_rejected_before_changing_active_state(self):
        config = load_config()
        config["problem"] = next(item for item in config["problems"] if item["function_id"] == 2)
        with tempfile.TemporaryDirectory() as temp_dir:
            evolver = CSMEvolve(config, temp_dir)
            evolver._write_manifest()
            evolver._save_checkpoint(0)
            checkpoint_path = evolver.checkpoints_dir / "latest_checkpoint.zip"
            with zipfile.ZipFile(checkpoint_path) as archive:
                contents = {name: archive.read(name) for name in archive.namelist()}
            contents["algorithm_library/algorithm_names.json"] = b'["corrupt"]'
            with zipfile.ZipFile(checkpoint_path, "w") as archive:
                for name, contents_bytes in contents.items():
                    archive.writestr(name, contents_bytes)
            with self.assertRaisesRegex(ValueError, "hashes do not match"):
                evolver._restore_latest_checkpoint()
            self.assertEqual(evolver.library.names(), [])
            self.assertFalse(list(Path(temp_dir).glob(".checkpoint_restore_*")))

    @patch("csm_evolve.framework.time.sleep")
    def test_failed_generation_stays_pending_after_retries_and_resumes(self, _sleep):
        config = load_config()
        config["problem"] = next(item for item in config["problems"] if item["function_id"] == 1)
        with tempfile.TemporaryDirectory() as temp_dir:
            evolver = CSMEvolve(config, temp_dir, resume=True)
            evolver._write_manifest()
            evolver._write_json(Path(temp_dir) / "framework_history.json", [])
            evolver._save_checkpoint(0)

            calls = []

            def fail_first_generation(generation):
                calls.append(generation)
                if generation == 1:
                    partial_record = Path(temp_dir) / "candidate_records/generation_001/partial.txt"
                    partial_record.parent.mkdir(parents=True, exist_ok=True)
                    partial_record.write_text("not a completed generation", encoding="utf-8")
                    (evolver.library.active_dir / "partial_algorithm.py").write_text(
                        "partial state", encoding="utf-8"
                    )
                    raise RuntimeError(f"Generation {generation} failed")
                return {"generation": generation, "status": "complete", "paths": []}

            evolver._run_iteration = fail_first_generation
            with self.assertRaisesRegex(RuntimeError, "Generation 1 failed"):
                evolver.run(max_generations=2)

            manifest = json.loads((Path(temp_dir) / "run_manifest.json").read_text(encoding="utf-8"))
            history = json.loads((Path(temp_dir) / "framework_history.json").read_text(encoding="utf-8"))
            self.assertEqual(calls, [1, 1, 1])
            self.assertEqual(evolver.completed_generation, 0)
            self.assertEqual(history, [])
            self.assertEqual(manifest["status"], "paused_after_retries")
            self.assertEqual(manifest["last_completed_generation"], 0)
            self.assertTrue((Path(temp_dir) / "candidate_records/generation_001").exists())
            self.assertEqual(
                (Path(temp_dir) / "candidate_records/generation_001/partial.txt").read_text(encoding="utf-8"),
                "not a completed generation",
            )

            evolver._run_iteration = lambda generation: {"generation": generation, "status": "complete", "paths": []}
            evolver.run(max_generations=2)
            self.assertEqual(evolver.completed_generation, 2)
            self.assertEqual([item["generation"] for item in evolver.history], [1, 2])
            self.assertTrue(all(item["status"] == "complete" for item in evolver.history))
            resumed_manifest = json.loads((Path(temp_dir) / "run_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(resumed_manifest["status"], "paused_at_generation_limit")
            self.assertNotIn("retry_generation", resumed_manifest)

    def test_search_prompts_do_not_disclose_optimum_or_error_tolerance(self):
        problem = problem_description_for_prompt({
            "suite": "CEC2022",
            "function_id": 9,
            "function_name": "Composition Function 1",
            "dimension": 10,
            "global_optimum": 2300.0,
            "error_tolerance": 1e-8,
        })
        self.assertNotIn("global_optimum", problem)
        self.assertNotIn("error_tolerance", problem)
        prompt = generation_prompt(
            path="mutation", problem=problem, diagnosis={}, strategy={}, source_algorithms=[]
        )
        self.assertNotIn("2300.0", prompt)
        self.assertIn("Composition Function 1", prompt)

    def test_f1_prompt_has_verified_task_context_without_leaking_optimum(self):
        problem = problem_description_for_prompt({
            "suite": "CEC2022",
            "function_id": 1,
            "function_name": "Zakharov",
            "dimension": 10,
            "lower_bound": -100.0,
            "upper_bound": 100.0,
            "global_optimum": 300.0,
            "error_tolerance": 1e-8,
        })
        context = problem["task_specific_context"]
        self.assertIn("shifted and rotated Zakharov", context)
        self.assertIn("single-basin", context)
        self.assertIn("rotation coupling the coordinates", context)
        self.assertNotIn("global_optimum", problem)
        self.assertNotIn("300.0", _json_prompt := json.dumps(problem))

    def test_all_cec2022_functions_have_problem_specific_prompt_context(self):
        config = load_config()
        self.assertEqual(set(config["user_guidance_by_function"]), {str(i) for i in range(1, 13)})
        for problem in config["problems"]:
            prompt_problem = problem_description_for_prompt(problem)
            context = prompt_problem.get("task_specific_context", "")
            self.assertIn(f"CEC2022 F{problem['function_id']}", context)
            self.assertNotIn("global_optimum", prompt_problem)
            self.assertNotIn("error_tolerance", prompt_problem)

            diagnosis = diagnosis_prompt(prompt_problem, [], {}, [])
            mutation = mutation_strategy_prompt(
                prompt_problem, {}, config["user_guidance_by_function"][str(problem["function_id"])]
            )
            generation = generation_prompt(
                path="mutation", problem=prompt_problem, diagnosis={}, strategy={}, source_algorithms=[]
            )
            profile = profile_prompt(
                "test_algorithm", "def optimize(problem, seed):\n    return None", prompt_problem
            )
            for prompt in (diagnosis, mutation, generation, profile):
                self.assertIn(context, prompt)

    def test_selected_task_prompts_keep_path_roles_and_task_context(self):
        config = load_config()
        selected_ids = (2, 4, 6, 7, 8, 9, 10)
        for function_id in selected_ids:
            with self.subTest(function_id=function_id):
                problem = next(item for item in config["problems"] if item["function_id"] == function_id)
                prompt_problem = problem_description_for_prompt(problem)
                diagnosis = {
                    "crossover": {"direction": "fusion direction", "evidence": "measured evidence", "risk": "fusion risk"},
                    "mutation": {"opportunity": "bottleneck and improvement direction", "evidence": "measured evidence", "risk": "mutation risk"},
                    "greedy": {"target_hypothesis": "current-best improvement", "evidence": "measured evidence", "risk": "greedy risk"},
                }
                active = [{
                    "name": "primary", "profile": {"core_idea": "primary mechanism", "advantages": ["stable"]},
                    "performance": {"search_score": 1.0, "std_error": 0.1, "mean_fe_term": 100.0},
                    "code": "PRIMARY_CODE",
                }]
                eliminated = {"old": {
                    "core_idea": "failed mechanism", "disadvantages": ["stagnation"],
                    "old_performance_record": {"search_score": 3.0, "std_error": 0.5, "mean_fe_term": 200.0},
                    "elimination_reason": "replaced after weaker evidence",
                }}
                complement = {
                    "name": "complement", "profile": {"core_idea": "complement"},
                    "performance": {"search_score": 2.0}, "code": "COMPLEMENT_CODE",
                }
                prompts = (
                    diagnosis_prompt(prompt_problem, active, eliminated, []),
                    crossover_strategy_prompt(
                        prompt_problem, diagnosis,
                        {"name": "primary", "profile": active[0]["profile"], "performance": active[0]["performance"], "code": "PRIMARY_CODE"},
                        complement,
                        "complementary mechanism",
                    ),
                    mutation_strategy_prompt(prompt_problem, diagnosis, config["user_guidance_by_function"][str(function_id)]),
                    generation_prompt(path="greedy", problem=prompt_problem, diagnosis=diagnosis, strategy=None, source_algorithms=[{
                        "name": "primary", "profile": active[0]["profile"], "performance": active[0]["performance"], "code": "PRIMARY_CODE",
                    }]),
                )
                context = prompt_problem["task_specific_context"]
                for prompt in prompts:
                    self.assertIn(context, prompt)
                    self.assertNotIn("global_optimum", prompt)
                    self.assertNotIn("error_tolerance", prompt)
                self.assertIn('"mean_terminal_error": 3.0', prompts[0])
                self.assertIn("exploration", prompts[0].lower())
                self.assertIn("do not choose parents", prompts[0])
                self.assertIn("supplied diagnostic findings", prompts[1])
                self.assertIn("not limited to examples", prompts[2])
                self.assertIn("diagnostic advice", prompts[3])
                self.assertIn("PRIMARY_CODE", prompts[1])
                self.assertIn("COMPLEMENT_CODE", prompts[1])
                self.assertIn("PRIMARY_CODE", prompts[3])
                all_prompts = list(prompts)
                parent_prompt = crossover_parent_prompt(prompt_problem, active[0], [complement])
                self.assertNotIn("fusion direction", parent_prompt)
                self.assertNotIn("PRIMARY_CODE", parent_prompt)
                all_prompts.append(parent_prompt)
                all_prompts.append(profile_prompt("primary", "PRIMARY_CODE", prompt_problem))
                for path in ("crossover", "mutation"):
                    prompt = generation_prompt(
                        path=path, problem=prompt_problem, diagnosis=diagnosis,
                        strategy={"plan": "STRATEGY_MARKER"}, source_algorithms=[active[0], complement],
                    )
                    all_prompts.append(prompt)
                    self.assertIn(context, prompt)
                    self.assertIn("STRATEGY_MARKER", prompt)
                    self.assertIn("faithfully", prompt)
                    self.assertIn("efficiency is secondary", prompt)
                    self.assertNotIn("PRIMARY_CODE", prompt)
                    self.assertNotIn("COMPLEMENT_CODE", prompt)
                for prompt in all_prompts:
                    self.assertIn(context, prompt)
                    self.assertNotRegex(
                        prompt,
                        r"(?i)stage\s*[012]|previous stage|next stage|downstream|upstream|CSM's",
                    )
                for stage, track in (
                    ("diagnosis", ""), ("strategy", "crossover_strategy"),
                    ("strategy", "mutation_strategy"), ("code", "greedy_generation_attempt_1"),
                ):
                    system = LLMClient(config["llm"], function_id=function_id)
                    self.assertTrue(system.refinement)
                    self.assertNotIn("one complementary transfer", system._system_prompt(stage, track, refinement=True))

    def test_framework_screening_context_does_not_reintroduce_hidden_tolerance(self):
        config = load_config()
        config["problem"] = next(item for item in config["problems"] if item["function_id"] == 1)
        with tempfile.TemporaryDirectory() as temp_dir:
            evolver = CSMEvolve(config, temp_dir)
            prompt = generation_prompt(
                path="mutation", problem=evolver.prompt_problem, diagnosis={},
                strategy={"core_mechanism": "one mechanism"}, source_algorithms=[],
            )

        self.assertNotIn("error_tolerance", evolver.prompt_problem)
        self.assertNotIn("1e-8", json.dumps(evolver.prompt_problem))
        self.assertNotIn("1e-8", prompt)
        self.assertIn("target value is hidden from the candidate", prompt)

    def test_f1_mutation_prompt_receives_task_specific_user_guidance(self):
        config = load_config()
        problem = next(item for item in config["problems"] if item["function_id"] == 1)
        prompt = mutation_strategy_prompt(
            problem_description_for_prompt(problem),
            {
                "mutation": {
                    "opportunity": "TOP_MUTATION_TARGET",
                    "evidence": "observed profile gap",
                    "risk": "finite work",
                },
            },
            config["user_guidance_by_function"]["1"],
        )
        self.assertIn("complete, independent black-box optimizer", prompt)
        self.assertIn("do not force an algorithm family", prompt)
        self.assertIn('"operator_flow"', prompt)
        self.assertIn("TOP_MUTATION_TARGET", prompt)
        self.assertIn("shifted and rotated", prompt)
        self.assertIn("Do not inspect, infer, reconstruct, or hard-code", prompt)

        code_prompt = generation_prompt(
            path="mutation",
            problem=problem_description_for_prompt(problem),
            diagnosis={"mutation": {"opportunity": "diagnostic marker"}},
            strategy={"adaptation": "adapt the step from evaluated population data"},
            source_algorithms=[],
        )
        self.assertIn("Use scalar conditions", code_prompt)
        self.assertIn("length-D NumPy arrays", code_prompt)
        self.assertIn("Assigned design", code_prompt)
        self.assertNotIn("diagnostic marker", code_prompt)
        self.assertIn("adapt the step from evaluated population data", code_prompt)

    def test_crossover_strategy_uses_parent_code_then_codegen_uses_only_its_blueprint(self):
        problem = problem_description_for_prompt({
            "suite": "CEC2022", "function_id": 1, "function_name": "Zakharov",
            "dimension": 10, "lower_bound": -100.0, "upper_bound": 100.0,
        })
        primary = {
            "profile": {
                "algorithm_type": "DE",
                "core_idea": "primary mechanism",
                "characteristics": ["population difference vectors"],
                "combination_potential": ["archive update"],
                "code_evidence": ["uses adaptive scale"],
            },
            "performance": {"mean_error": 1.0, "std_error": 0.2, "valid_runs": 10,
                            "requested_runs": 10, "fe_budget": 200000},
            "code": "PRIMARY_CODE_MUST_NOT_ENTER_STRATEGY",
        }
        alternatives = [{
            "name": "complement",
            "profile": {"algorithm_type": "ES", "core_idea": "complementary step control"},
            "performance": {"mean_error": 2.0, "valid_runs": 10,
                            "requested_runs": 10, "fe_budget": 200000},
            "code": "COMPLEMENT_CODE_MUST_NOT_ENTER_SELECTION",
        }]
        selection_prompt = crossover_parent_prompt(problem, {"name": "primary", **primary}, alternatives)
        self.assertIn("complement", selection_prompt)
        self.assertIn("profile", selection_prompt)
        self.assertNotIn("PRIMARY_CODE_MUST_NOT_ENTER_STRATEGY", selection_prompt)
        self.assertNotIn("COMPLEMENT_CODE_MUST_NOT_ENTER_SELECTION", selection_prompt)
        self.assertNotIn("TSP", selection_prompt)

        selected_complement = {**alternatives[0], "code": "SELECTED_COMPLEMENT_CODE"}
        strategy_prompt = crossover_strategy_prompt(
            problem,
            {"crossover": {"direction": "combine compatible parts", "evidence": "profile", "risk": "mismatch"}},
            {"name": "primary", **primary},
            selected_complement,
            "complementary step control",
        )
        self.assertIn("PRIMARY_CODE_MUST_NOT_ENTER_STRATEGY", strategy_prompt)
        self.assertIn("SELECTED_COMPLEMENT_CODE", strategy_prompt)
        self.assertIn("complementary step control", strategy_prompt)
        self.assertNotIn("COMPLEMENT_CODE_MUST_NOT_ENTER_SELECTION", strategy_prompt)
        self.assertIn("combine compatible parts", strategy_prompt)
        self.assertNotIn("neighborhood", strategy_prompt.lower())

        code_prompt = generation_prompt(
            path="crossover", problem=problem,
            diagnosis={"diagnostic_marker": "shared diagnosis"},
            strategy={"recombination_plan": "transfer one component"},
            source_algorithms=[
                {"name": "primary", "code": "PRIMARY_SELECTED_CODE"},
                {"name": "complement", "code": "COMPLEMENT_SELECTED_CODE"},
            ],
        )
        self.assertNotIn("PRIMARY_SELECTED_CODE", code_prompt)
        self.assertNotIn("COMPLEMENT_SELECTED_CODE", code_prompt)
        self.assertNotIn("shared diagnosis", code_prompt)
        self.assertIn("transfer one component", code_prompt)
        self.assertNotIn("PRIMARY_SELECTED_CODE", code_prompt)
        self.assertNotIn("COMPLEMENT_SELECTED_CODE", code_prompt)

    def test_generation_paths_run_in_order_and_greedy_uses_latest_best(self):
        config = load_config()
        config["problem"] = next(item for item in config["problems"] if item["function_id"] == 1)
        config["framework"]["library_capacity"] = 8

        diagnosis = {
            "crossover": {"direction": "compatible transfer", "evidence": "strong profile fit", "risk": "integration cost"},
            "mutation": {"opportunity": "new structure", "evidence": "measured gap", "risk": "runtime"},
            "greedy": {"target_hypothesis": "bounded refinement", "evidence": "current-best profile", "risk": "source mismatch"},
        }
        crossover_strategy_template = {
            "source_algorithms": {},
            "strategy_name": "test_fusion",
            "primary_backbone": "primary search",
            "transferred_component": "one compatible transfer",
            "integration": {
                "data_used": "transfer state",
                "insertion_point": "after the main search step",
                "activation_condition": "when the transfer is valid",
            },
            "execution_flow": ["search", "transfer"],
            "parameters": {"transfer_rate": "bounded"},
            "bounds_and_fe_handling": "repair to bounds and stop at FE limit",
            "fallback_rule": "keep incumbent",
            "runtime_risk": "transfer cost remains bounded",
        }
        mutation_strategy = {
            "innovation_name": "test_innovation",
            "diagnostic_basis": "Observed axis-aligned step issue in library profile; expected effect is a hypothesis.",
            "core_mechanism": "Use population difference directions for one joint vector proposal.",
            "main_state": {"population": "A bounded population of points and their objective values."},
            "operator_flow": [
                "Initialize a finite population within vector bounds.",
                "Sample population difference vectors for each target.",
                "Form one bounded trial from the target and sampled direction.",
                "Evaluate and retain the trial only when it improves the target.",
            ],
            "parameters": {"scale": "0.5", "population_size": "finite"},
            "bounds_and_fe_handling": "Repair to bounds; stop at remaining FE=0.",
            "fallback_rule": "Retain the incumbent if a valid donor set is unavailable.",
            "runtime_contract": "Bounded proposal work; no nested local search; fixed update interval.",
        }

        class FakeLLM:
            def complete(self, stage, prompt, *, track=None):
                if stage == "diagnosis":
                    return json.dumps(diagnosis)
                if track == "crossover_parent_recommendation":
                    return json.dumps({"recommended_parent": complementary, "selection_reason": "compatible operator"})
                if track == "crossover_strategy":
                    strategy = json.loads(json.dumps(crossover_strategy_template))
                    strategy["source_algorithms"] = {
                        "primary": primary,
                        "adapted": [complementary],
                        "selection_reason": "compatible operator",
                    }
                    return json.dumps(strategy)
                if track == "mutation_strategy":
                    return json.dumps(mutation_strategy)
                raise AssertionError(f"unexpected LLM request: {stage} / {track}")

        with tempfile.TemporaryDirectory() as temp_dir:
            evolver = CSMEvolve(config, temp_dir)
            initial_evaluation = {
                "best": 301.0, "worst": 302.0, "mean": 301.5, "std": 0.5,
                "median": 301.5, "mean_error": 1.5, "valid_runs": 10,
                "requested_runs": 10, "fe_budget": 200000,
            }
            initial_profile = {"algorithm_type": "test", "core_idea": "seed"}
            for name in ("parent_a", "parent_b"):
                evolver.library.initialize_entry(
                    name, "def optimize(problem, seed):\n    return None\n",
                    initial_profile, initial_evaluation,
                )

            seed = int(evolver.framework_config["seed_start"]) + 1
            primary = str(np.random.default_rng(seed).choice(["parent_a", "parent_b"], p=[0.5, 0.5]))
            complementary = "parent_b" if primary == "parent_a" else "parent_a"
            evolver.llm = FakeLLM()
            observed_sources = {}
            events = []
            failure_path = {"value": "crossover"}

            def fake_generate_candidate(**kwargs):
                path = kwargs["path"]
                events.append(f"generate:{path}")
                observed_sources[path] = [item["name"] for item in kwargs["track_sources"]]
                if path == failure_path["value"]:
                    return None
                return CandidateSource(
                    name=f"candidate_{path}",
                    code="def optimize(problem, seed):\n    return None\n",
                )

            scores = {"crossover": 0.5, "mutation": 0.25, "greedy": 0.1}

            def fake_evaluate_and_update(path, source, generation):
                events.append(f"evaluate:{path}")
                score = scores[path]
                evaluation = {
                    "best": 300.0 + score, "worst": 300.0 + score,
                    "mean": 300.0 + score, "std": 0.0, "median": 300.0 + score,
                    "mean_error": score, "valid_runs": 10, "requested_runs": 10,
                    "fe_budget": 200000,
                }
                evolver.library.initialize_entry(
                    source.name, source.code, {"algorithm_type": "test", "core_idea": path}, evaluation,
                )
                return {"path": path, "name": source.name, "status": "accepted", "search_score": score}

            evolver._generate_candidate = fake_generate_candidate
            evolver._evaluate_and_update = fake_evaluate_and_update
            with patch(
                "csm_evolve.framework.normalized_selection_probabilities",
                return_value={"parent_a": 0.5, "parent_b": 0.5},
            ):
                result = evolver._run_iteration(1)
                failure_context = json.loads(
                    (Path(temp_dir) / "candidate_records/generation_001/generation_context.json")
                    .read_text(encoding="utf-8")
                )
                self.assertEqual(events, [
                    "generate:crossover",
                    "generate:crossover",
                    "generate:mutation", "evaluate:mutation",
                    "generate:greedy", "evaluate:greedy",
                ])
                self.assertEqual(failure_context["status"], "complete")
                self.assertEqual([item["path"] for item in failure_context["paths"]], list(CSMEvolve.PATH_ORDER))
                self.assertEqual(failure_context["paths"][0]["status"], "generation_failed")

        self.assertEqual(result["best_after_iteration"], "candidate_greedy")
        self.assertEqual(failure_context["phase0_diagnosis"], diagnosis)
        stored_crossover = failure_context["phase1_strategies"]["crossover"]
        self.assertEqual(stored_crossover["source_algorithms"], {
            "primary": primary,
            "adapted": [complementary],
            "selection_reason": "compatible operator",
        })
        crossover_strategy_template["source_algorithms"] = stored_crossover["source_algorithms"]
        self.assertEqual(stored_crossover, crossover_strategy_template)
        self.assertEqual(failure_context["phase1_strategies"]["mutation"], mutation_strategy)
        self.assertEqual(observed_sources["crossover"], [primary, complementary])
        self.assertEqual(observed_sources["mutation"], [])
        self.assertEqual(observed_sources["greedy"], ["candidate_mutation"])

    def test_greedy_is_direct_and_profile_prompt_separates_code_from_results(self):
        problem = problem_description_for_prompt({
            "suite": "CEC2022", "function_id": 1, "function_name": "Zakharov",
            "dimension": 10, "lower_bound": -100.0, "upper_bound": 100.0,
        })
        greedy_prompt = generation_prompt(
            path="greedy", problem=problem,
            diagnosis={
                "greedy": {
                    "target_hypothesis": "TOP_GREEDY_HOTSPOT",
                    "evidence": "current best profile",
                    "risk": "source may not support the change",
                },
            },
            strategy=None,
            source_algorithms=[{
                "name": "current_best", "profile": {"core_idea": "best profile"},
                "performance": {"mean_error": 1.0, "valid_runs": 10},
                "code": "CURRENT_BEST_CODE",
            }],
        )
        self.assertIn("Check whether the target maps to a concrete part", greedy_prompt)
        self.assertIn("make one bounded refinement", greedy_prompt)
        self.assertIn("TOP_GREEDY_HOTSPOT", greedy_prompt)
        self.assertIn("CURRENT_BEST_CODE", greedy_prompt)

        prompt = profile_prompt(
            "candidate", "def optimize(problem, seed):\n    return None\n", problem
        )
        self.assertIn("CSM's description library", prompt)
        self.assertIn("Describe only mechanisms and behavior supported by the source", prompt)
        self.assertNotIn("mean_error", prompt)
        self.assertNotIn("200000", prompt)
        self.assertIn("combination_potential", prompt)
        self.assertIn("code_evidence", prompt)

    def test_all_initial_algorithms_have_valid_contract_and_respect_budget(self):
        names = json.loads((ROOT / "algorithm_library" / "initial" / "algorithm_names.json").read_text(encoding="utf-8"))
        self.assertEqual(len(names), 15)
        for name in names:
            code = (ROOT / "algorithm_library" / "initial" / f"{name}.py").read_text(encoding="utf-8")
            valid, reason = validate_candidate_code(code)
            self.assertTrue(valid, f"{name}: {reason}")
            namespace = {"__name__": name}
            exec(compile(code, f"<{name}>", "exec"), namespace, namespace)
            problem = BudgetedProblem(CEC2022F1(), 96)
            namespace["optimize"](problem, 91)
            self.assertGreater(problem.nfe, 0, name)
            self.assertLessEqual(problem.nfe, 96, name)
            self.assertTrue(np.isfinite(problem.best_y), name)

    def test_lshade_exercises_adaptation_and_respects_budget(self):
        code = (ROOT / "algorithm_library" / "initial" / "lshade.py").read_text(encoding="utf-8")
        namespace = {"__name__": "lshade"}
        exec(compile(code, "<lshade>", "exec"), namespace, namespace)
        problem = BudgetedProblem(CEC2022Objective(12), 450)
        namespace["optimize"](problem, 1207)
        self.assertEqual(problem.nfe, 450)
        self.assertLessEqual(problem.nfe, problem.max_evals)
        self.assertTrue(np.isfinite(problem.best_y))

    def test_replacement_paths_store_eliminated_descriptions_only(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            library = CSMLibrary(temp_dir, capacity=2)
            profile_a = {"algorithm_type": "test", "core_idea": "first"}
            profile_b = {"algorithm_type": "test", "core_idea": "second"}
            eval_a = {"best": 10.0, "mean": 11.0, "mean_error": 11.0, "std": 1.0, "median": 11.0, "valid_runs": 2, "requested_runs": 2, "fe_budget": 20}
            eval_b = {"best": 20.0, "mean": 21.0, "mean_error": 21.0, "std": 1.0, "median": 21.0, "valid_runs": 2, "requested_runs": 2, "fe_budget": 20}
            code_a = "def optimize(problem, seed):\n    return 1\n"
            code_b = "def optimize(problem, seed):\n    return 2\n"
            code_cross = "def optimize(problem, seed):\n    return 3\n"
            library.initialize_entry("a", code_a, profile_a, eval_a)
            library.initialize_entry("b", code_b, profile_b, eval_b)

            accepted, _, replaced = library.acceptance("crossover", 15.0)
            self.assertTrue(accepted)
            self.assertEqual(replaced, "b")
            new_eval = {**eval_a, "best": 15.0, "mean_error": 15.0}
            committed, _ = library.commit_candidate(
                path="crossover", name="cross", code=code_cross,
                profile={"algorithm_type": "test", "core_idea": "cross"}, evaluation=new_eval,
                expected_replaced="b",
            )
            self.assertTrue(committed)
            eliminated = library.eliminated_profiles()
            self.assertIn("b", eliminated)
            self.assertNotIn("code", eliminated["b"])
            self.assertEqual(eliminated["b"]["old_performance_record"]["search_score"], 21.0)
            self.assertEqual(eliminated["b"]["old_performance_record"]["valid_runs"], 2)
            self.assertFalse((Path(temp_dir) / "algorithms" / "b.py").exists())

    def test_greedy_replacement_preserves_old_best_description(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            library = CSMLibrary(temp_dir, capacity=2)
            profile = {"algorithm_type": "test", "core_idea": "seed"}
            record = {"best": 10.0, "mean": 10.0, "mean_error": 10.0, "std": 0.0, "median": 10.0, "valid_runs": 1, "requested_runs": 1, "fe_budget": 10}
            library.initialize_entry("best", "def optimize(problem, seed):\n    return 1\n", profile, record)
            library.initialize_entry("other", "def optimize(problem, seed):\n    return 2\n", profile, {**record, "best": 20.0})
            new_record = {**record, "best": 5.0, "mean_error": 5.0}
            committed, _ = library.commit_candidate(
                path="greedy", name="better", code="def optimize(problem, seed):\n    return 3\n",
                profile=profile, evaluation=new_record, expected_replaced="best",
            )
            self.assertTrue(committed)
            eliminated = library.eliminated_profiles()
            self.assertEqual(eliminated["best"]["replaced_by"], "better")
            self.assertEqual(eliminated["best"]["old_performance"], 10.0)
            self.assertEqual(eliminated["best"]["elimination_reason"].split(":", 1)[0], "greedy replacement")

    def test_each_path_admits_a_numerical_tie_against_its_own_threshold(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            library = CSMLibrary(temp_dir, capacity=2)
            profile = {"algorithm_type": "test", "core_idea": "seed"}
            code = "def optimize(problem, seed):\n    return 1\n"
            low = {"best": 10.0, "mean": 10.0, "mean_error": 10.0, "std": 0.0, "median": 10.0, "valid_runs": 1, "requested_runs": 1, "fe_budget": 10}
            tied = {**low}
            library.initialize_entry("best", code, profile, low)
            library.initialize_entry("worst", "def optimize(problem, seed):\n    return 2\n", profile, tied)

            cross_ok, cross_reason, cross_replaced = library.acceptance("crossover", 10.0)
            mutation_ok, mutation_reason, mutation_replaced = library.acceptance("mutation", 10.0)
            greedy_ok, greedy_reason, greedy_replaced = library.acceptance("greedy", 10.0)
            self.assertTrue(cross_ok)
            self.assertTrue(mutation_ok)
            self.assertTrue(greedy_ok)
            self.assertIn("ties", cross_reason)
            self.assertIn("ties", mutation_reason)
            self.assertIn("ties", greedy_reason)
            self.assertEqual(cross_replaced, "worst")
            self.assertEqual(mutation_replaced, "worst")
            self.assertEqual(greedy_replaced, "worst")
            self.assertFalse(library.acceptance("greedy", 10.0 + 2e-12)[0])
            committed, _ = library.commit_candidate(
                path="greedy", name="tied", code="def optimize(problem, seed):\n    return 3\n",
                profile=profile, evaluation=low, expected_replaced="worst",
            )
            self.assertTrue(committed)
            self.assertEqual(set(library.names()), {"best", "tied"})
            self.assertIn("worst", library.eliminated_profiles())
            self.assertNotIn("best", library.eliminated_profiles())

    def test_full_library_tie_cannot_evict_its_only_best_entry(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            library = CSMLibrary(temp_dir, capacity=1)
            profile = {"algorithm_type": "test", "core_idea": "seed"}
            record = {"best": 10.0, "mean": 10.0, "mean_error": 10.0, "std": 0.0, "median": 10.0, "valid_runs": 1, "requested_runs": 1, "fe_budget": 10}
            library.initialize_entry("best", "def optimize(problem, seed):\n    return 1\n", profile, record)

            for path in ("crossover", "mutation", "greedy"):
                accepted, reason, replaced = library.acceptance(path, 10.0)
                self.assertFalse(accepted, path)
                self.assertIn("no non-best entry", reason, path)
                self.assertEqual(replaced, "", path)

    def test_greedy_tie_uses_free_capacity_without_eliminating_current_best(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            library = CSMLibrary(temp_dir, capacity=3)
            profile = {"algorithm_type": "test", "core_idea": "seed"}
            record = {"best": 10.0, "mean": 10.0, "mean_error": 10.0, "std": 0.0, "median": 10.0, "valid_runs": 1, "requested_runs": 1, "fe_budget": 10}
            library.initialize_entry("best", "def optimize(problem, seed):\n    return 1\n", profile, record)
            library.initialize_entry("other", "def optimize(problem, seed):\n    return 2\n", profile, {**record, "best": 20.0, "mean_error": 20.0})

            accepted, reason, replaced = library.acceptance("greedy", 10.0)
            self.assertTrue(accepted)
            self.assertIn("retained alongside current best", reason)
            self.assertEqual(replaced, "")
            committed, _ = library.commit_candidate(
                path="greedy", name="tied", code="def optimize(problem, seed):\n    return 3\n",
                profile=profile, evaluation=record, expected_replaced="",
            )
            self.assertTrue(committed)
            self.assertIn("best", library.names())
            self.assertIn("tied", library.names())
            self.assertEqual(library.eliminated_profiles(), {})

    def test_duplicate_algorithm_code_is_rejected_ignoring_comments_and_docstrings(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            library = CSMLibrary(temp_dir, capacity=3)
            profile = {"algorithm_type": "test", "core_idea": "seed"}
            record = {"best": 10.0, "mean": 10.0, "mean_error": 10.0, "std": 0.0, "median": 10.0, "valid_runs": 1, "requested_runs": 1, "fe_budget": 10}
            original = 'def optimize(problem, seed):\n    """Original notes."""\n    return None\n'
            duplicate = '# Different comment\ndef optimize(problem, seed):\n    "Different notes."\n\n    return None\n'
            library.initialize_entry("best", original, profile, record)

            self.assertEqual(library.duplicate_name(duplicate), "best")
            committed, reason = library.commit_candidate(
                path="greedy", name="same_algorithm", code=duplicate, profile=profile,
                evaluation={**record, "best": 1.0, "mean_error": 1.0}, expected_replaced="best",
            )
            self.assertFalse(committed)
            self.assertIn("duplicates active algorithm best", reason)
            self.assertEqual(library.names(), ["best"])
            self.assertEqual(library.eliminated_profiles(), {})

    def test_duplicate_candidate_is_rejected_before_full_evaluation(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            library = CSMLibrary(Path(temp_dir) / "library", capacity=3)
            profile = {"algorithm_type": "test", "core_idea": "seed"}
            record = {"best": 10.0, "mean": 10.0, "mean_error": 10.0, "std": 0.0, "median": 10.0, "valid_runs": 1, "requested_runs": 1, "fe_budget": 10}
            code = "def optimize(problem, seed):\n    return None\n"
            library.initialize_entry("existing", code, profile, record)

            evolver = CSMEvolve.__new__(CSMEvolve)
            evolver.run_dir = Path(temp_dir)
            evolver.library = library
            evolver.search_seeds = [101, 102]
            evolver.candidate_fe = 10
            evolver.evaluator = None
            folder = Path(temp_dir) / "candidate_records" / "generation_001" / "greedy"
            folder.mkdir(parents=True)
            (folder / "generation_record.json").write_text(
                json.dumps({"status": "code_validated", "name": "duplicate"}), encoding="utf-8"
            )

            result = evolver._evaluate_and_update(
                "greedy", CandidateSource("duplicate", code), 1
            )

            self.assertEqual(result["status"], "rejected")
            self.assertIn("duplicates active algorithm existing", result["reason"])
            self.assertEqual(
                json.loads((folder / "generation_record.json").read_text(encoding="utf-8"))["status"],
                "duplicate_rejected",
            )
            self.assertFalse((folder / "evaluation.json").exists())

    def test_candidate_record_stores_final_evaluation_and_library_decision(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            library = CSMLibrary(Path(temp_dir) / "library", capacity=2)
            profile = {"algorithm_type": "test", "core_idea": "seed"}
            record = {
                "best": 10.0, "mean": 10.0, "mean_error": 10.0, "std": 0.0,
                "median": 10.0, "valid_runs": 1, "requested_runs": 1, "fe_budget": 10,
            }
            library.initialize_entry(
                "existing", "def optimize(problem, seed):\n    return 1\n", profile, record,
            )

            evolver = CSMEvolve.__new__(CSMEvolve)
            evolver.run_dir = Path(temp_dir)
            evolver.library = library
            evolver.search_seeds = [101]
            evolver.candidate_fe = 10
            evolver.framework_config = {"run_timeout_seconds": 30}
            evolver._generate_profile = lambda *args, **kwargs: profile
            folder = Path(temp_dir) / "candidate_records" / "generation_001" / "mutation"
            folder.mkdir(parents=True)
            (folder / "generation_record.json").write_text(
                json.dumps({"path": "mutation", "status": "code_validated", "attempts": []}),
                encoding="utf-8",
            )

            class FakeEvaluator:
                def evaluate_until_valid_runs(self, *args, **kwargs):
                    run = RunResult(
                        seed=101, best=9.0, nfe=10, elapsed_seconds=0.1,
                        status="ok", objective_error=9.0, trace=[],
                    )
                    return EvaluationSummary(
                        best=9.0, mean=9.0, std=0.0, median=9.0,
                        valid_runs=1, requested_runs=1, fe_budget=10,
                        run_results=[run], worst=9.0, best_error=9.0,
                        worst_error=9.0, mean_error=9.0, std_error=0.0,
                        median_error=9.0,
                    )

            evolver.evaluator = FakeEvaluator()
            result = evolver._evaluate_and_update(
                "mutation",
                CandidateSource(
                    "candidate",
                    "def optimize(problem, seed):\n    return 2\n",
                ),
                1,
            )
            saved = json.loads((folder / "generation_record.json").read_text(encoding="utf-8"))
            self.assertEqual(result["status"], "accepted")
            self.assertEqual(saved["status"], "accepted")
            self.assertTrue(saved["committed"])
            self.assertEqual(saved["search_score"], 9.0)
            self.assertIsNone(saved["replacement"])

    def test_evaluation_service_isolates_candidate_and_enforces_fe_cap(self):
        code = """
import numpy as np
def optimize(problem, seed):
    rng = np.random.default_rng(seed)
    while problem.remaining > 0:
        problem.evaluate(rng.uniform(problem.lower, problem.upper, size=(3, problem.dimension)))
"""
        summary = EvaluationService(run_timeout_seconds=30).evaluate(
            code, seeds=[17], fe_budget=17
        )
        self.assertEqual(summary.valid_runs, 1)
        self.assertEqual(summary.run_results[0].nfe, 17)
        self.assertLessEqual(summary.run_results[0].nfe, 17)
        self.assertIsNotNone(summary.run_results[0].objective_error)
        self.assertIsNotNone(summary.mean_error)

    def test_evaluation_service_recovers_failed_runs_with_fresh_seeds(self):
        code = """
import numpy as np
def optimize(problem, seed):
    if seed == 1:
        problem.evaluate(np.zeros(problem.dimension + 1))
    problem.evaluate(np.zeros(problem.dimension))
"""
        summary = EvaluationService(run_timeout_seconds=30).evaluate_until_valid_runs(
            code, seeds=[1, 2], target_runs=2, fe_budget=10
        )
        self.assertEqual(summary.valid_runs, 2)
        self.assertEqual(summary.requested_runs, 2)
        self.assertEqual(len(summary.run_results), 2)
        self.assertEqual([run.seed for run in summary.run_results], [2, 3])
        self.assertTrue(all(run.status in {"ok", "target_reached"} for run in summary.run_results))

    def test_evaluation_service_uses_selected_cec_function(self):
        code = """
import numpy as np
def optimize(problem, seed):
    points = np.random.default_rng(seed).uniform(problem.lower, problem.upper, size=(20, problem.dimension))
    problem.evaluate(points)
"""
        summary = EvaluationService(run_timeout_seconds=30, function_id=9).evaluate(
            code, seeds=[29], fe_budget=13
        )
        self.assertEqual(summary.valid_runs, 1)
        self.assertEqual(summary.run_results[0].nfe, 13)
        self.assertGreaterEqual(summary.run_results[0].best, GLOBAL_OPTIMA[9])
        self.assertLessEqual(summary.run_results[0].nfe, summary.fe_budget)

    def test_candidate_runtime_preflight_catches_vector_bound_truth_errors(self):
        config = load_config()
        config["problem"] = next(item for item in config["problems"] if item["function_id"] == 1)
        broken_code = """
import numpy as np
def optimize(problem, seed):
    population = np.random.default_rng(seed).uniform(
        problem.lower, problem.upper, size=(40, problem.dimension)
    )
    problem.evaluate(population)
    lower = problem.lower
    for j in range(problem.dimension):
        if population[0, j] < lower:
            population[0, j] = lower[j]
"""
        fixed_code = broken_code.replace("population[0, j] < lower", "population[0, j] < lower[j]")
        self.assertTrue(validate_candidate_code(broken_code)[0])

        with tempfile.TemporaryDirectory() as temp_dir:
            evolver = CSMEvolve(config, temp_dir)
            broken = evolver._smoke_test_candidate(broken_code)
            fixed = evolver._smoke_test_candidate(fixed_code)

        self.assertFalse(broken["passed"])
        self.assertIn("truth value of an array", broken["reason"])
        self.assertEqual(broken["nfe"], 40)
        self.assertTrue(fixed["passed"], fixed["reason"])
        self.assertLessEqual(fixed["nfe"], fixed["fe_budget"])

    def test_phase_and_code_generation_retry_invalid_model_outputs(self):
        config = load_config()
        config["problem"] = next(item for item in config["problems"] if item["function_id"] == 1)
        diagnosis = {
            "crossover": {"direction": "combine", "evidence": "profile", "risk": "mismatch"},
            "mutation": {"opportunity": "adapt", "evidence": "profile", "risk": "cost"},
            "greedy": {"target_hypothesis": "refine", "evidence": "profile", "risk": "overfit"},
        }
        crossover_strategy = {
            "source_algorithms": {
                "primary": "primary",
                "adapted": ["complementary"],
                "selection_reason": "compatible operator",
            },
            "strategy_name": "test_fusion",
            "primary_backbone": "retain primary",
            "transferred_component": "transfer step control",
            "integration": "apply the transferred step after the backbone update",
            "execution_flow": ["update", "transfer"],
            "parameters": {"rate": "bounded"},
            "bounds_and_fe_handling": "repair to bounds and stop at the FE limit",
            "fallback_rule": "retain the incumbent",
            "runtime_risk": "bounded work",
        }

        class RetryLLM:
            def __init__(self):
                self.calls = []

            def complete(self, stage, prompt, *, track=""):
                self.calls.append((stage, track))
                if stage == "diagnosis":
                    return "{}" if len([item for item in self.calls if item[0] == "diagnosis"]) == 1 else json.dumps(diagnosis)
                if stage == "strategy":
                    return "{}" if len([item for item in self.calls if item[0] == "strategy"]) == 1 else json.dumps(crossover_strategy)
                if stage == "code":
                    return "this is not python" if len([item for item in self.calls if item[0] == "code"]) == 1 else "def optimize(problem, seed):\n    return None\n"
                raise AssertionError(stage)

        with tempfile.TemporaryDirectory() as temp_dir:
            evolver = CSMEvolve(config, temp_dir)
            retry_llm = RetryLLM()
            evolver.llm = retry_llm

            self.assertEqual(evolver._request_diagnosis(), diagnosis)
            self.assertEqual(
                evolver._request_crossover_strategy("strategy prompt", "primary", "complementary"),
                crossover_strategy,
            )
            evolver._smoke_test_candidate = lambda code: {"passed": True, "reason": ""}
            source = evolver._generate_candidate(
                generation=1,
                path="crossover",
                diagnosis=diagnosis,
                strategy=crossover_strategy,
                track_sources=[],
                reserved_names=set(),
            )

            self.assertIsNotNone(source)
            self.assertEqual(len([item for item in retry_llm.calls if item[0] == "diagnosis"]), 2)
            self.assertEqual(len([item for item in retry_llm.calls if item[0] == "strategy"]), 2)
            self.assertEqual(len([item for item in retry_llm.calls if item[0] == "code"]), 2)

    def test_incomplete_evaluation_distinguishes_timeout_from_code_error(self):
        timeout_summary = type("Summary", (), {"failed_run_statuses": {"timeout": 4}, "run_results": []})()
        code_summary = type("Summary", (), {"failed_run_statuses": {"error": 4}, "run_results": []})()

        timeout_kind, timeout_counts = CSMEvolve._evaluation_failure_kind(timeout_summary)
        code_kind, code_counts = CSMEvolve._evaluation_failure_kind(code_summary)

        self.assertEqual(timeout_kind, "timeout")
        self.assertEqual(timeout_counts, {"timeout": 4})
        self.assertEqual(code_kind, "code_error")
        self.assertEqual(code_counts, {"error": 4})

    def test_evaluation_service_keeps_signed_error_and_rejects_below_optimum(self):
        code = """
import numpy as np
def optimize(problem, seed):
    problem.evaluate(np.zeros(problem.dimension))
"""
        fake_optimum = CEC2022Objective(1).evaluate(np.zeros(10)) + 1000.0
        summary = EvaluationService(
            run_timeout_seconds=30,
            function_id=1,
            global_optimum=fake_optimum,
        ).evaluate(code, seeds=[31], fe_budget=10)
        run = summary.run_results[0]
        self.assertLess(run.objective_error, 0.0)
        self.assertEqual(run.status, "below_known_optimum")
        self.assertEqual(summary.valid_runs, 0)
        self.assertIsNone(summary.mean_error)

    def test_candidate_cannot_read_private_problem_attributes(self):
        code = """
def optimize(problem, seed):
    return problem._BudgetedProblem__objective
"""
        valid, reason = validate_candidate_code(code)
        self.assertFalse(valid)
        self.assertIn("private attribute", reason)

    def test_holm_adjustment_is_monotone_in_ranked_p_values(self):
        adjusted = CSMEvolve._holm_adjust([0.01, 0.04, 0.03, None])
        self.assertEqual(adjusted, [0.03, 0.06, 0.06, None])

    def test_library_scores_by_mean_error_and_rejects_incomplete_protocol(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            library = CSMLibrary(temp_dir, capacity=3)
            code = "def optimize(problem, seed):\n    return None\n"
            profile = {"algorithm_type": "test", "core_idea": "seed"}
            first = {"best": 0.0, "mean": 8.0, "mean_error": 8.0, "std": 1.0, "median": 8.0, "valid_runs": 3, "requested_runs": 3, "fe_budget": 100}
            second = {"best": 2.0, "mean": 4.0, "mean_error": 4.0, "std": 1.0, "median": 4.0, "valid_runs": 3, "requested_runs": 3, "fe_budget": 100}
            library.initialize_entry("first", code, profile, first)
            library.initialize_entry("second", code + "\n", profile, second)
            self.assertEqual(library.best_name(), "second")
            self.assertEqual(library.worst_name(), "first")
            incomplete = {**second, "valid_runs": 2}
            accepted, reason = library.commit_candidate(
                path="greedy", name="incomplete", code=code + "\n\n", profile=profile,
                evaluation=incomplete, expected_replaced="second",
            )
            self.assertFalse(accepted)
            self.assertIn("incomplete", reason)

    def test_parent_selection_uses_search_score_not_single_run_best(self):
        probabilities = normalized_selection_probabilities({
            "lucky_once": {"best": 0.0, "search_score": 20.0},
            "consistent": {"best": 5.0, "search_score": 8.0},
        })
        self.assertGreater(probabilities["consistent"], probabilities["lucky_once"])

    def test_cec_rank_score_rewards_lower_pooled_errors(self):
        def summary(errors):
            runs = [
                RunResult(
                    seed=index, best=300.0 + error, nfe=10, elapsed_seconds=0.1,
                    status="ok", objective_error=error,
                )
                for index, error in enumerate(errors)
            ]
            return EvaluationSummary(
                best=min(run.best for run in runs),
                mean=float(np.mean([run.best for run in runs])),
                std=float(np.std([run.best for run in runs], ddof=1)),
                median=float(np.median([run.best for run in runs])),
                valid_runs=len(runs), requested_runs=len(runs), fe_budget=10,
                run_results=runs,
                best_error=min(errors), mean_error=float(np.mean(errors)),
                std_error=float(np.std(errors, ddof=1)), median_error=float(np.median(errors)),
            )

        scores = CSMEvolve._cec_rank_scores({
            "better": summary([0.0, 1.0, 2.0]),
            "worse": summary([3.0, 4.0, 5.0]),
        })
        self.assertGreater(scores["better"], scores["worse"])

    def test_cec_rank_score_uses_fe_term_when_both_runs_reach_target(self):
        def summary(error, nfe):
            run = RunResult(
                seed=1, best=300.0 + error, nfe=nfe, elapsed_seconds=0.1,
                status="target_reached", objective_error=error,
            )
            return EvaluationSummary(
                best=run.best, mean=run.best, std=0.0, median=run.best,
                valid_runs=1, requested_runs=1, fe_budget=200000,
                run_results=[run], best_error=error, mean_error=error,
                std_error=0.0, median_error=error,
            )

        scores = CSMEvolve._cec_rank_scores({
            "faster": summary(5e-9, 100),
            "slower": summary(1e-10, 200),
        })

        self.assertGreater(scores["faster"], scores["slower"])


if __name__ == "__main__":
    unittest.main()
