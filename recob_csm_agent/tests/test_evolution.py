import hashlib
import ast
import csv
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event, Lock
from types import SimpleNamespace
from unittest.mock import Mock, patch

from recob_csm_agent.agents import route_diagnosis, ImplementationError, CrossoverCodeAgent, CrossoverStrategyAgent, DiagnosisAgent, GreedyAgent, MutationCodeAgent, MutationStrategyAgent, ParentSelectionAgent, ProfileAgent
from recob_csm_agent.assets import CACHE_ROOT, OUTPUT_ROOT, ROOT
from recob_csm_agent.cli import _suite_lock
from recob_csm_agent.evaluator import EvaluationError, EvaluationTimeout, EvaluationInfrastructureError, optimizer_seed, run_trial, run_trial_local
from recob_csm_agent.library import CSMLibrary
from recob_csm_agent.llm import LLMClient, LLMError, LLMFatalError, parse_json_object
from recob_csm_agent.metrics import _verify_paired_initials, benchmark_metrics
from recob_csm_agent.optimizer import initial_pool, validate_candidate_source
from recob_csm_agent.runner import CSMRunner, RunnerError, framework_sha256, _recycle_paths
from recob_csm_agent.suite import SuiteError, SuiteRunner


class EvolutionTests(unittest.TestCase):
    def setUp(self):
        temp_root = OUTPUT_ROOT / '.cache' / 'tmp'
        temp_root.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=temp_root)
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)

    def library(self):
        library = CSMLibrary(self.folder, capacity=3)
        for i, item in enumerate(initial_pool("agnp_reaction_rate")[:3]):
            library.add_initial(item['name'], item['source'], item['profile'], {'score': float(i), 'trials': []})
        return library

    def test_parallel_asset_index_writes_preserve_all_models(self):
        from recob_csm_agent import assets

        index = self.folder / "asset_index.json"
        with patch.object(assets, "_LFS_CACHE", index), patch.object(assets, "_LFS_EXPECTATIONS", None):
            with ThreadPoolExecutor(max_workers=12) as pool:
                list(pool.map(lambda i: assets._save_lfs_expectation(
                    f"model_{i}", f"{i:064x}", i + 1), range(40)))
            saved = json.loads(index.read_text(encoding="utf-8"))
            self.assertEqual(saved["revision"], assets.REVISION)
            self.assertEqual(len(saved["assets"]), 40)
            for i in range(40):
                self.assertEqual(saved["assets"][f"model_{i}"],
                                 {"sha256": f"{i:064x}", "size": i + 1})
            self.assertFalse(index.with_suffix(".json.part").exists())

    def test_only_displaced_members_feed_retired_evidence(self):
        library = self.library()
        source = 'def suggest(problem, observations, seed):\n    return {}\n'
        initial_state = library.path.read_bytes()
        for path in ('crossover', 'mutation', 'greedy'):
            with self.subTest(path=path):
                accepted, _, replaced = library.accept(path=path, name='weak_' + path, source=source,
                    profile={'core_idea': 'weak test policy'}, performance={'score': 10}, generation=1)
                self.assertFalse(accepted)
                self.assertEqual(replaced, '')
                self.assertEqual(library.E, [])
                self.assertEqual(library.path.read_bytes(), initial_state)
        displaced = library.best_name()
        accepted, _, replaced = library.accept(path='greedy', name='better', source=source + '# improved\n',
            profile={}, performance={'score': -1}, generation=1)
        self.assertTrue(accepted)
        self.assertEqual(replaced, displaced)
        self.assertEqual(library.best_name(), 'better')
        self.assertNotIn(displaced, library.P)
        self.assertNotIn(displaced, library.R)
        library.load()
        self.assertEqual(len(library.E), 1)
        self.assertEqual(library.E[0]['name'], displaced)
        self.assertEqual(library.E[0]['replaced_by'], 'better')

    def test_full_retired_evidence_and_direct_greedy(self):
        guidance = {route: {field: 'evidence' for field in
            ('measured_evidence', 'bottlenecks', 'recommendations', 'risks', 'validation_plan')}
            for route in ('greedy', 'crossover', 'mutation')}
        diagnosis = {'reusable_experience': 'summary'}
        diagnosis['diagnostic_guidance'] = guidance
        llm = Mock()
        llm.complete.return_value = json.dumps(diagnosis)
        DiagnosisAgent(llm).run({}, [], [{'name': f'retired_{i}'} for i in range(30)])
        prompt = llm.complete.call_args.args[2]
        for i in range(30):
            self.assertIn(f'retired_{i}"', prompt)
        llm.complete.return_value = json.dumps({'name': 'refined', 'code': initial_pool("agnp_reaction_rate")[0]['source']})
        best = {'name': 'current_best', 'source': initial_pool("agnp_reaction_rate")[0]['source'], 'profile': {}}
        GreedyAgent(llm).improve({}, diagnosis, best)
        self.assertEqual(llm.complete.call_args.args[0], 'greedy_code')
        self.assertIn('current_best', llm.complete.call_args.args[2])
        self.assertNotIn('one bounded refinement', llm.complete.call_args.args[2])
        self.assertIn('reusable_experience', llm.complete.call_args.args[2])

    def test_code_routes_receive_only_explicit_json_context(self):
        llm = Mock()
        source = initial_pool("agnp_reaction_rate")[0]['source']
        llm.complete.return_value = json.dumps({'name': 'candidate', 'code': source})
        diagnosis = {'reusable_experience': 'measured lesson', 'diagnostic_guidance': {
            route: {'recommendations': route + ' guidance'} for route in ('greedy', 'crossover', 'mutation')}}
        parent = {'name': 'parent', 'source': source, 'profile': {'core_idea': 'explore'}}
        calls = (
            ('greedy_code', lambda: GreedyAgent(llm).improve({'objectives': []}, diagnosis, parent)),
            ('crossover_code', lambda: CrossoverCodeAgent(llm).generate(
                {'objectives': []}, diagnosis, {'mechanism': 'fusion'}, parent, parent)),
            ('mutation_code', lambda: MutationCodeAgent(llm).generate(
                {'objectives': []}, diagnosis, {'mechanism': 'novel search'})),
        )
        for role, action in calls:
            action()
            actual_role, system, user = llm.complete.call_args.args
            self.assertEqual(actual_role, role)
            self.assertNotIn('Stage ', system + user)
            self.assertIn('measured lesson', user)
            self.assertIn(role.split('_')[0] + ' guidance', user)
            if role == 'greedy_code':
                self.assertNotIn('Integration or mutation strategy:', user)
                self.assertIn('parent', user)
            else:
                self.assertIn('Integration or mutation strategy:', user)

    def test_each_request_receives_its_own_task_goal_and_domain(self):
        config = json.loads((CACHE_ROOT / 'configs/tasks.json').read_text(encoding='utf-8'))
        definitions = {t['task_id']: t for t in config['tasks']}
        diagnosis = {'reusable_experience': 'measured task evidence', 'diagnostic_guidance': {
            route: {field: 'task evidence' for field in
                    ('measured_evidence', 'bottlenecks', 'recommendations', 'risks', 'validation_plan')}
            for route in ('greedy', 'crossover', 'mutation')}}
        cross = {key: 'computable integration' for key in ('mechanism', 'component_roles',
                 'integration_steps', 'expected_effect', 'failure_fallback', 'validation_checks')}
        mutation = {key: 'computable change' for key in ('bottleneck', 'mechanism', 'update_rule',
                    'expected_effect', 'failure_fallback', 'validation_checks')}
        mutation['state_or_statistics'] = {}
        cases = {'opv_degradation': 'Minimize the OPV degradation',
                 'n_benzylation_impurity': 'Minimize impurity percentage'}
        for task_id, expected_goal in cases.items():
            spec = definitions[task_id]
            task = {'task_id': task_id, 'description': spec['display_name'],
                    'search_space': {'inputs': spec['input_specs'], 'constraints': spec['constraints']},
                    'objectives': spec.get('objectives', [{'name': spec.get('target'),
                                                         'direction': spec.get('objective_direction')}])}
            llm = Mock()
            source = initial_pool(task_id)[0]['source']
            parent = {'name': 'primary', 'source': source, 'profile': {}, 'performance': {'score': 1}}
            other = {**parent, 'name': 'other'}
            actions = [
                (diagnosis, lambda: DiagnosisAgent(llm).run(task, [parent], [])),
                ({'primary': 'primary', 'complementary': 'other', 'reason': 'evidence'},
                 lambda: ParentSelectionAgent(llm).select(task, [parent, other], {}, 'primary')),
                (cross, lambda: CrossoverStrategyAgent(llm).design(task, {}, parent, other, 'evidence')),
                (mutation, lambda: MutationStrategyAgent(llm).design(task, {}, [parent])),
                ({'name': 'test', 'code': source}, lambda: CrossoverCodeAgent(llm).generate(task, diagnosis, cross, parent, other)),
                ({'name': 'test', 'code': source}, lambda: MutationCodeAgent(llm).generate(task, diagnosis, mutation)),
                ({'name': 'test', 'code': source}, lambda: GreedyAgent(llm).improve(task, diagnosis, parent)),
            ]
            for response, action in actions:
                llm.complete.return_value = json.dumps(response)
                action()
                system, user = llm.complete.call_args.args[1:]
                self.assertIn(expected_goal, user)
                for name in spec['input_specs']:
                    self.assertIn(name, user)
                for objective in task['objectives']:
                    self.assertIn(objective['name'], user)
                    self.assertIn(objective['direction'], user)
                for phrase in ('next stage', 'previous stage', 'Stage 0', 'Stage 1', 'Stage 2'):
                    self.assertNotIn(phrase, system + user)

    def test_diagnosis_json_passes_only_validated_route_information(self):
        fields = ('measured_evidence', 'bottlenecks', 'recommendations', 'risks', 'validation_plan')
        result = {'reusable_experience': 'measured lesson', 'unrequested_commentary': 'irrelevant',
                  'diagnostic_guidance': {p: {**{k: 'supported guidance' for k in fields},
                                             'unrequested_stage_notes': 'irrelevant'}
                                         for p in ('greedy', 'crossover', 'mutation')}}
        llm = Mock()
        llm.complete.return_value = json.dumps(result)
        diagnosis = DiagnosisAgent(llm).run({}, [], [])
        self.assertEqual(set(diagnosis), {'reusable_experience', 'diagnostic_guidance'})
        routed = route_diagnosis(diagnosis, 'greedy')
        self.assertEqual(set(routed), {'reusable_experience', 'route_guidance'})
        self.assertEqual(set(routed['route_guidance']), set(fields))
        result['diagnostic_guidance']['mutation']['bottlenecks'] = ['wrong JSON type']
        llm.complete.return_value = json.dumps(result)
        with self.assertRaisesRegex(ValueError, 'mutation guidance'):
            DiagnosisAgent(llm).run({}, [], [])

    def test_profile_accepts_no_supported_risk_without_filler(self):
        llm = Mock()
        llm.complete.return_value = json.dumps({'algorithm_type': 'policy', 'core_idea': 'pool ranking',
            'mechanisms': ['ranking'], 'risks': [], 'combination_potential': [],
            'implementation_checks': ['schema and branches checked'], 'critical_issues': []})
        profile = ProfileAgent(llm).describe({}, 'candidate', 'source')
        self.assertEqual(profile['risks'], [])

    def test_parent_selection_requires_two_distinct_eligible_parents(self):
        llm = Mock()
        llm.complete.return_value = '{"primary":"a","complementary":"b","reason":"complementary"}'
        self.assertEqual(ParentSelectionAgent(llm).select({'task_id': 'test'}, [{'name': 'a'}, {'name': 'b'}], {}, 'a')[:2], ('a', 'b'))
        llm.complete.return_value = '{"primary":"a","complementary":"a","reason":"bad"}'
        with self.assertRaises(ValueError):
            ParentSelectionAgent(llm).select({'task_id': 'test'}, [{'name': 'a'}, {'name': 'b'}], {}, 'a')

    def test_profile_describes_source_without_review_verdict_or_design_input(self):
        llm = Mock()
        llm.complete.return_value = json.dumps({key: 'description' for key in
            ('algorithm_type', 'core_idea', 'mechanisms', 'risks', 'combination_potential', 'implementation_checks')}
            | {'critical_issues': ['core update missing']})
        result = ProfileAgent(llm).describe({}, 'candidate', 'source')
        self.assertNotIn('critical_issues', result)
        self.assertNotIn('implementation_checks', result)
        self.assertNotIn('Intended mechanism', llm.complete.call_args.args[2])

    def test_strategy_interfaces_preserve_structured_designs(self):
        llm = Mock()
        strategy = {'mechanism': 'fusion', 'component_roles': {'a': 'explore', 'b': 'refine'},
            'integration_steps': ['step'], 'expected_effect': 'hypothesis', 'failure_fallback': 'pool',
            'validation_checks': ['finite', 'feasible']}
        llm.complete.return_value = json.dumps(strategy)
        self.assertEqual(CrossoverStrategyAgent(llm).design({}, {}, {}, {}, 'reason'), strategy)
        mutation = {'bottleneck': 'scale', 'mechanism': {'normalize': 'per objective'},
            'state_or_statistics': {}, 'update_rule': ['recompute'], 'expected_effect': 'hypothesis',
            'failure_fallback': 'pool', 'validation_checks': ['constant values']}
        llm.complete.return_value = json.dumps(mutation)
        self.assertEqual(MutationStrategyAgent(llm).design({}, {}, []), mutation)

    def test_source_contract_and_shared_screening_random_stream(self):
        task_ids = (
            'agnp_reaction_rate', 'opv_degradation', 'mobile_hydrogen',
            'n_benzylation_impurity', 'p3ht_cnt_conductivity',
        )
        for task_id in task_ids:
            policies = initial_pool(task_id)
            self.assertEqual(len(policies), 15)
            self.assertEqual(len({item['name'] for item in policies}), 15)
            self.assertEqual(len({item['source'] for item in policies}), 15)
            for item in policies:
                tree = ast.parse(item['source'])
                self.assertFalse(any(isinstance(node, ast.Name) and node.id == 'mode'
                                     for node in ast.walk(tree)))
            self.assertTrue(all(validate_candidate_source(item['source'])[0] for item in policies))
        self.assertFalse(validate_candidate_source('def suggest(problem, observations, seed, *, extra):\n return {}')[0])
        self.assertTrue(validate_candidate_source('def helper(x):\n return dict(x)\ndef suggest(problem, observations, seed):\n return helper(problem["candidate_pool"][0])')[0])
        self.assertTrue(validate_candidate_source('def helper(x=1.0):\n return x\ndef suggest(problem, observations, seed):\n return {}')[0])

    def test_reference_validation_accepts_normal_python_and_numerical_libraries(self):
        source = '''from __future__ import annotations
from functools import lru_cache
from scipy.special import expit
import numpy.linalg as la
SCALE = 1.0
class Policy:
    @staticmethod
    def select(pool: list, index: int = 0) -> dict:
        return dict(pool[index])
@lru_cache(maxsize=8)
def helper(value: float = 0.0) -> float:
    return float(expit(value))
def suggest(problem, observations, seed):
    return Policy.select(problem['candidate_pool'])
'''
        self.assertEqual(validate_candidate_source(source), (True, ''))
        namespace = {'__name__': 'candidate'}
        exec(compile(source, '<candidate>', 'exec'), namespace, namespace)
        self.assertEqual(namespace['suggest']({'candidate_pool': [{'x': 1}]}, [], 0), {'x': 1})
        for fragment in ('import os', 'import subprocess', 'open("secret")', 'eval("1")'):
            self.assertFalse(validate_candidate_source(fragment + '\ndef suggest(problem, observations, seed):\n return {}')[0])

    def test_route_exhaustion_records_failure_and_continues_other_routes(self):
        runner = self.runner()
        runner.csm_config['code_retries'] = 1
        runner.agents['mutation_code'].generate.side_effect = ImplementationError(
            'invalid Python syntax', 'def broken(')
        result = runner._run_generation(1)
        self.assertEqual(result['status'], 'complete')
        self.assertEqual(runner.agents['mutation_code'].generate.call_count, 2)
        self.assertEqual(result['paths'][1]['status'], 'failed')
        self.assertNotIn('screening', result['paths'][1])
        runner.agents['greedy'].improve.assert_called_once()
        self.assertEqual(len(runner.history), 1)

    def test_resume_replays_failed_route_without_regeneration_or_library_entry(self):
        runner = self.runner()
        runner.csm_config['code_retries'] = 1
        runner.agents['mutation_code'].generate.side_effect = ImplementationError('syntax error', 'broken')
        runner.agents['greedy'].improve.side_effect = RuntimeError('process stopped')
        with self.assertRaisesRegex(RuntimeError, 'process stopped'):
            runner._run_generation(1)
        runner.agents['greedy'].improve.side_effect = None
        result = runner._run_generation(1)
        self.assertEqual(runner.agents['mutation_code'].generate.call_count, 2)
        self.assertEqual(result['paths'][1]['status'], 'failed')
        self.assertEqual(len(runner.library.E), 0)

    def test_invalid_code_responses_exhaust_route_without_blame_on_existing_code(self):
        runner = self.runner()
        runner.csm_config['code_retries'] = 1
        runner.agents['mutation_code'].generate.side_effect = LLMError('invalid JSON response')
        result = runner._run_generation(1)
        failed = result['paths'][1]
        self.assertEqual(runner.agents['mutation_code'].generate.call_count, 2)
        self.assertEqual([a['status'] for a in failed['attempts']], ['request_failed', 'request_failed'])
        self.assertNotIn('screening', failed)
        runner.agents['greedy'].improve.assert_called_once()

    def test_suite_does_not_indefinitely_reschedule_model_failures(self):
        config = {'csm': {'generations': 30}, 'benchmark': {'repository': 'r', 'revision': 'v'},
                  'llm': {'model': 'm', 'endpoint': 'e'}}
        suite = SuiteRunner(self.folder, config, ['test'])
        suite._search_task = Mock(side_effect=LLMError('planning response invalid'))
        suite._print_event = Mock()
        with self.assertRaisesRegex(SuiteError, 'Some tasks failed'):
            suite.run(lambda _: {})
        suite._search_task.assert_called_once()
        self.assertEqual(suite.manifest['tasks']['test']['status'], 'failed')

    def test_formal_selection_excludes_exhausted_routes_and_keeps_initial_winner(self):
        runner = self.runner()
        runner.verify_initialization = Mock()
        runner.protocol = {'formal_trials': 20}
        initial = {'optimizers': [runner.library.record(name, include_source=True) for name in runner.library.names()]}
        (self.folder / 'initial_library.json').write_text(json.dumps(initial), encoding='utf-8')
        runner.agents['mutation_code'].generate.side_effect = ImplementationError('syntax error', 'broken')
        result = runner._run_generation(1)
        with patch('recob_csm_agent.runner.RecobBenchmark', side_effect=RuntimeError('official validation')):
            with self.assertRaisesRegex(RuntimeError, 'official validation'):
                runner.run_formal_evaluation()
        frozen = json.loads((self.folder / 'formal_selection.json').read_text(encoding='utf-8'))
        self.assertEqual(frozen['selected_optimizer'], initial['optimizers'][0]['name'])
        result['paths'][1]['screening'] = {'score': -999}
        (self.folder / 'generations/generation_001.json').write_text(json.dumps(result), encoding='utf-8')
        with self.assertRaisesRegex(RunnerError, 'inconsistent evaluation evidence'):
            runner.run_formal_evaluation()
        self.assertEqual(optimizer_seed('task', 'screen_00', 'a', screening=True),
            optimizer_seed('task', 'screen_00', 'b', screening=True))
        self.assertNotEqual(optimizer_seed('task', 'screen_00', 'a', screening=True),
            optimizer_seed('task', 'screen_01', 'a', screening=True))
        with self.assertRaises(LLMError):
            parse_json_object('{"complete": true')

    def test_llm_calls_are_independent_and_truncation_is_rejected(self):
        client = LLMClient({'api_key_env': 'TEST_CSM_KEY', 'model': 'test',
                            'endpoint': 'https://example.invalid', 'timeout_seconds': 600})
        response = Mock()
        response.json.return_value = {'choices': [{'message': {'content': '{"ok":true}'},
                                                   'finish_reason': 'stop'}]}
        with patch.dict('os.environ', {'TEST_CSM_KEY': 'test-only'}), patch(
                'recob_csm_agent.llm.requests.post', return_value=response) as post:
            client.complete('diagnosis', 'system one', 'json one')
            client.complete('strategy', 'system two', 'json two')
            sent = post.call_args.kwargs['json']
            self.assertEqual(sent['messages'], [{'role': 'system', 'content': 'system two'},
                                                {'role': 'user', 'content': 'json two'}])
            self.assertEqual((sent['temperature'], sent['top_p'], sent['max_tokens']), (0.7, 1.0, 8192))
            response.json.return_value['choices'][0]['finish_reason'] = 'length'
            with self.assertRaisesRegex(LLMError, 'truncated'):
                client.complete('code', 'system', 'input')

    def test_initial_response_mismatch_blocks_without_modifying_raw_data(self):
        benchmark = SimpleNamespace(input_names=['x'], objective_names=['y'],
            official_initial_data=lambda trial: ([{'x': i} for i in range(10)], [{'y': i} for i in range(10)]))
        runs = {'baseline': {f'trial_{trial:02d}': [
            {'evaluation_index': i + 1, 'phase': 'initial' if i < 10 else 'optimization',
             'x': {'x': i}, 'y': {'y': i}} for i in range(110)] for trial in range(20)}}
        _verify_paired_initials(benchmark, runs)
        runs['baseline']['trial_05'][4]['y']['y'] = 99
        before = json.dumps(runs)
        with self.assertRaisesRegex(ValueError, 'comparison is blocked'):
            _verify_paired_initials(benchmark, runs)
        self.assertEqual(json.dumps(runs), before)

    def runner(self):
        runner = CSMRunner.__new__(CSMRunner)
        runner.task_id = 'test'
        runner.run_dir = self.folder
        runner.library = self.library()
        runner.history = []
        runner.history_path = self.folder / 'generations.json'
        runner.csm_config = {'code_retries': 0}
        runner.benchmark = SimpleNamespace(problem_payload=lambda: {})
        runner.llm = Mock()
        runner._write_manifest = Mock()
        runner._screen = Mock(return_value={'score': 100})
        runner.agents = {name: Mock() for name in ('diagnosis', 'parent', 'crossover_strategy',
            'mutation_strategy', 'crossover_code', 'mutation_code', 'greedy', 'profile')}
        runner.agents['diagnosis'].run.return_value = {'diagnostic_guidance': {p: {} for p in runner.PATH_ORDER}}
        runner.agents['parent'].select.side_effect = lambda task, records, diagnosis, primary: (primary, next(r['name'] for r in records if r['name'] != primary), 'complementary')
        runner._verified_screening_score = Mock(side_effect=lambda name, source, saved: saved['score'])
        for key in ('crossover_strategy', 'mutation_strategy'):
            runner.agents[key].design.return_value = {'mechanism': key}
        for key in ('crossover_code', 'mutation_code'):
            runner.agents[key].generate.return_value = (key, initial_pool("agnp_reaction_rate")[0]['source'] + f'# {key}\n')
        runner.agents['greedy'].improve.return_value = ('greedy', initial_pool("agnp_reaction_rate")[0]['source'] + '# greedy\n')
        runner.agents['profile'].describe.return_value = {'core_idea': 'test'}
        return runner

    def test_generation_executes_all_routes_without_greedy_stage1(self):
        runner = self.runner()
        result = runner._run_generation(1)
        self.assertEqual(result['status'], 'complete')
        self.assertEqual([p['path'] for p in result['paths']], list(runner.PATH_ORDER))
        self.assertEqual(len(runner.library.E), 0)
        runner.agents['greedy'].improve.assert_called_once()
        runner.agents['crossover_strategy'].design.assert_called_once()
        runner.agents['mutation_strategy'].design.assert_called_once()
        for record in result['paths']:
            self.assertEqual(hashlib.sha256((self.folder / record['source_file']).read_bytes()).hexdigest(), record['source_sha256'])
        self.assertFalse((self.folder / 'generation_checkpoints/generation_001.json').exists())

    def test_evaluation_precedes_description_and_greedy_uses_updated_best(self):
        runner = self.runner()
        events = []
        scores = iter((-1, -2, -3))
        def screen(name, source):
            events.append('screen')
            return {'score': next(scores)}
        def describe(*args):
            events.append('describe')
            return {'core_idea': 'actual implementation'}
        runner._screen.side_effect = screen
        runner.agents['profile'].describe.side_effect = describe
        result = runner._run_generation(1)
        self.assertEqual(events, ['screen', 'describe'] * 3)
        self.assertEqual(runner.agents['greedy'].improve.call_args.args[2]['name'], result['paths'][1]['name'])
        self.assertEqual(result['paths'][2]['screening']['score'], -3)

    def test_initialization_only_waits_for_all_futures_and_surfaces_failures(self):
        config = {'csm': {'generations': 20}, 'benchmark': {'repository': 'r', 'revision': 'v'},
                  'llm': {'model': 'm', 'endpoint': 'e'}}
        suite = SuiteRunner(self.folder, config, ['a', 'b'])
        fake = Mock(history=[])
        fake.verify_initialization.return_value = {'initial_algorithms_verified': 15, 'initial_trials_verified': 45}
        with patch('recob_csm_agent.suite.CSMRunner', return_value=fake):
            suite.initialize()
        fake.run_search.assert_not_called()
        fake.run_formal_evaluation.assert_not_called()
        self.assertEqual(fake.initialize.call_count, 2)
        self.assertFalse(suite.manifest['search_authorized'])
        self.assertEqual(suite.manifest['status'], 'initialized_waiting_for_user')
        fake.initialize.side_effect = RuntimeError('oracle failed')
        with patch('recob_csm_agent.suite.CSMRunner', return_value=fake):
            with self.assertRaisesRegex(SuiteError, 'Initialization failed'):
                suite.initialize()
        self.assertEqual(suite.manifest['status'], 'initialization_failed')
        self.assertTrue(all(item['status'] == 'initialization_failed' for item in suite.manifest['tasks'].values()))

    def test_next_task_waits_for_formal_comparison_to_finish(self):
        config = {'csm': {'generations': 30}, 'benchmark': {'repository': 'r', 'revision': 'v'},
                  'llm': {'model': 'm', 'endpoint': 'e'}}
        tasks = [f'task_{i}' for i in range(7)]
        suite = SuiteRunner(self.folder, config, tasks)
        started = []
        lock = Lock()
        six_started = Event()
        seventh_started = Event()
        formal_started = Event()
        release_formal = Event()

        def search(task_id, preflight):
            with lock:
                started.append(task_id)
                if len(started) == 6:
                    six_started.set()
                if task_id == tasks[6]:
                    seventh_started.set()
            return {'completed_generations': 30, 'preflight': preflight(task_id)}

        def formal(task_id):
            formal_started.set()
            if not release_formal.wait(5):
                raise RuntimeError('formal test gate timed out')
            return {'results_dir': f'tasks/{task_id}/results/example'}

        suite._search_task = search
        suite._formal_task = formal
        suite._aggregate = Mock(return_value=self.folder / 'results')
        suite._print_event = Mock()
        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(suite.run, lambda _: {})
                self.assertTrue(six_started.wait(5))
                self.assertTrue(formal_started.wait(5))
                self.assertFalse(seventh_started.wait(0.2))
                release_formal.set()
                self.assertEqual(future.result(timeout=5), self.folder / 'results')
        finally:
            release_formal.set()
        self.assertEqual(started, tasks)

    def screening_runner(self):
        runner = CSMRunner.__new__(CSMRunner)
        runner.task_id = 'agnp_reaction_rate'
        runner.run_dir = self.folder
        runner.protocol = {'initial_points': 10, 'per_run_timeout_seconds': 600}
        runner.screening_trials = 1
        runner.screening_evaluations = 100
        runner.benchmark = SimpleNamespace(input_names=['x'], objective_names=['y'],
            objectives=[{'name': 'y', 'direction': 'maximize'}])
        runner.screening_designs = [{'trial_id': 'screen_00', 'x': [{'x': i} for i in range(10)],
                                    'y': [{'y': i} for i in range(10)]}]
        return runner

    def trial_record(self, source):
        return {'task_id': 'agnp_reaction_rate', 'trial_id': 'screen_00', 'status': 'complete', 'evaluations': 110,
                'sequential_evaluations': 100, 'fallbacks': 0, 'wall_time_seconds': 1.0,
                'source_sha256': hashlib.sha256(source.encode()).hexdigest(),
                'seed': optimizer_seed('agnp_reaction_rate', 'screen_00', '', screening=True),
                'history': [{'evaluation_index': i + 1, 'phase': 'initial' if i < 10 else 'optimization',
                             'x': {'x': i}, 'y': {'y': i}, 'fallback': False} for i in range(110)]}

    def test_screening_resume_reuses_valid_trials_and_rejects_tampering(self):
        runner = self.screening_runner()
        source = initial_pool("agnp_reaction_rate")[0]['source']
        record = self.trial_record(source)
        with patch('recob_csm_agent.runner.run_trial', return_value=record) as trial:
            first = runner._screen('feature_space_filling', source)
            self.assertEqual(runner._screen('feature_space_filling', source), first)
            trial.assert_called_once()
        output = self.folder / 'screening_runs/feature_space_filling/screen_00.json'
        record['history'][0]['y']['y'] = 999
        output.write_text(json.dumps(record), encoding='utf-8')
        with patch('recob_csm_agent.runner.run_trial') as trial:
            with self.assertRaisesRegex(RunnerError, 'initial observations changed'):
                runner._screen('feature_space_filling', source)
            trial.assert_not_called()

    def test_formal_selection_recomputes_candidate_screening_without_new_trials(self):
        runner = self.screening_runner()
        source = initial_pool("agnp_reaction_rate")[0]['source']
        with patch('recob_csm_agent.runner.run_trial', return_value=self.trial_record(source)):
            performance = runner._screen('feature_space_filling', source)
        with patch('recob_csm_agent.runner.run_trial') as trial:
            self.assertEqual(runner._verified_screening_score('feature_space_filling', source, performance),
                             performance['score'])
            trial.assert_not_called()
        altered = dict(performance, score=performance['score'] + 1)
        with self.assertRaisesRegex(RunnerError, 'mean score differs from raw trials'):
            runner._verified_screening_score('feature_space_filling', source, altered)

    def test_initialization_verifies_all_raw_trials_without_rerunning_missing_evidence(self):
        runner = self.screening_runner()
        records = []
        for item in initial_pool("agnp_reaction_rate"):
            with patch('recob_csm_agent.runner.run_trial', return_value=self.trial_record(item['source'])):
                performance = runner._screen(item['name'], item['source'])
            records.append(item | {'source_sha256': hashlib.sha256(item['source'].encode()).hexdigest(),
                                   'performance': performance})
        (self.folder / 'initial_library.json').write_text(json.dumps({'optimizers': records}), encoding='utf-8')
        self.assertEqual(runner.verify_initialization()['initial_trials_verified'], 15)
        (self.folder / 'screening_runs/feature_space_filling/screen_00.json').unlink()
        with patch('recob_csm_agent.runner.run_trial') as trial:
            with self.assertRaisesRegex(RunnerError, 'missing raw trials'):
                runner.verify_initialization()
            trial.assert_not_called()

    def test_suite_incomplete_generation_uses_journal_status_not_checkpoint_presence(self):
        runner = SuiteRunner.__new__(SuiteRunner)
        runner.run_dir = self.folder / 'suite'
        task_dir = runner._task_dir('agnp_reaction_rate')
        checkpoints = task_dir / 'generation_checkpoints'
        checkpoints.mkdir(parents=True)
        (checkpoints / 'generation_001.json').write_text('{}', encoding='utf-8')
        self.assertTrue(runner._has_incomplete_generation('agnp_reaction_rate'))
        generations = task_dir / 'generations'
        generations.mkdir(parents=True)
        journal = generations / 'generation_001.json'
        journal.write_text(json.dumps({'generation': 1, 'status': 'complete'}), encoding='utf-8')
        self.assertFalse(runner._has_incomplete_generation('agnp_reaction_rate'))
        journal.write_text(json.dumps({'generation': 1, 'status': 'failed'}), encoding='utf-8')
        self.assertTrue(runner._has_incomplete_generation('agnp_reaction_rate'))

    def test_exhausted_route_finishes_generation_without_fabricated_score(self):
        runner = self.runner()
        runner.agents['greedy'].improve.side_effect = ImplementationError('broken code', 'broken')
        result = runner._run_generation(1)
        self.assertEqual(result['paths'][-1]['status'], 'failed')
        self.assertNotIn('screening', result['paths'][-1])
        self.assertEqual(len(runner.history), 1)
        self.assertFalse((self.folder / 'generation_checkpoints/generation_001.json').exists())
        self.assertEqual(len(runner.library.E), 0)

    def test_resume_preserves_successful_plans_routes_and_retired_library(self):
        runner = self.runner()
        runner._screen.side_effect = [{'score': -1}, {'score': -2}, {'score': -3}]
        runner.csm_config['code_retries'] = 1
        runner.agents['mutation_code'].generate.side_effect = RuntimeError('process stopped')
        with self.assertRaises(RuntimeError):
            runner._run_generation(1)
        self.assertEqual(runner.history, [])
        self.assertEqual(len(runner.library.E), 1)
        runner.agents['mutation_code'].generate.side_effect = None
        runner._run_generation(1)
        runner.agents['diagnosis'].run.assert_called_once()
        runner.agents['parent'].select.assert_called_once()
        runner.agents['crossover_strategy'].design.assert_called_once()
        runner.agents['mutation_strategy'].design.assert_called_once()
        runner.agents['crossover_code'].generate.assert_called_once()
        self.assertEqual(runner._screen.call_count, 3)
        self.assertEqual(len(runner.library.E), 3)

    def test_process_restart_discards_incomplete_generation_and_restores_start_library(self):
        runner = self.runner()
        initial = json.loads(json.dumps(runner.library.snapshot()))
        runner.agents['mutation_code'].generate.side_effect = RuntimeError('process stopped')
        with self.assertRaises(RuntimeError):
            runner._run_generation(1)
        detail_path = self.folder / 'generations/generation_001.json'
        detail = json.loads(detail_path.read_text(encoding='utf-8'))
        screening = self.folder / 'screening_runs' / detail['paths'][0]['name']
        screening.mkdir(parents=True)
        (screening / 'screen_00.json').write_text('{}', encoding='utf-8')
        kept_initial = self.folder / 'screening_runs/feature_space_filling'
        kept_initial.mkdir()
        (kept_initial / 'screen_00.json').write_text('initial evidence', encoding='utf-8')
        calls = self.folder / 'agent_calls.jsonl'
        calls.write_text('{"generation_id":null,"role":"initial"}\n'
                         '{"generation_id":1,"role":"diagnosis"}\n'
                         '{"generation_id":', encoding='utf-8')
        runner._discard_incomplete_generation()
        self.assertEqual(runner.library.snapshot(), initial)
        runner.library.load()
        self.assertEqual(runner.library.snapshot(), initial)
        self.assertFalse(detail_path.exists())
        self.assertFalse(screening.exists())
        self.assertFalse((self.folder / 'candidate_sources/generation_001').exists())
        self.assertFalse((self.folder / 'generation_checkpoints/generation_001.json').exists())
        self.assertEqual((kept_initial / 'screen_00.json').read_text(encoding='utf-8'), 'initial evidence')
        self.assertEqual(json.loads(calls.read_text(encoding='utf-8'))['role'], 'initial')
        self.assertEqual(runner.history, [])

    def test_process_restart_keeps_complete_generation_and_its_evidence(self):
        runner = self.runner()
        runner._run_generation(1)
        (self.folder / 'screening_runs').mkdir()
        committed = (self.folder / 'generations/generation_001.json').read_bytes()
        runner._discard_incomplete_generation()
        self.assertEqual((self.folder / 'generations/generation_001.json').read_bytes(), committed)
        self.assertEqual(len(runner.history), 1)

    def test_recycle_rejects_target_outside_task_before_native_delete(self):
        with self.assertRaisesRegex(RunnerError, 'outside the task'):
            _recycle_paths([ROOT / 'README.md'], self.folder)

    def test_interrupted_screening_reuses_source_and_profile(self):
        runner = self.runner()
        runner._screen.side_effect = RuntimeError('process interrupted')
        with self.assertRaisesRegex(RuntimeError, 'interrupted'):
            runner._run_generation(1)
        runner._screen.side_effect = None
        runner._run_generation(1)
        runner.agents['crossover_code'].generate.assert_called_once()
        self.assertEqual(runner.agents['profile'].describe.call_count, 3)
        self.assertEqual(len(runner.library.E), 0)

    def test_committed_route_recovers_crash_before_library_save(self):
        runner = self.runner()
        runner._screen.side_effect = [{'score': -1}, {'score': -2}, {'score': -3}]
        original = runner.library.accept
        runner.library.accept = Mock(side_effect=RuntimeError('crash before library save'))
        with self.assertRaisesRegex(RuntimeError, 'crash'):
            runner._run_generation(1)
        self.assertEqual(len(runner.library.E), 0)
        runner.library.accept = original
        runner._run_generation(1)
        self.assertEqual(len(runner.library.E), 3)
        runner.agents['crossover_code'].generate.assert_called_once()
        self.assertEqual(runner._screen.call_count, 3)

    def test_resume_rejects_tampered_pending_source(self):
        runner = self.runner()
        runner._screen.side_effect = RuntimeError('interrupted')
        with self.assertRaises(RuntimeError):
            runner._run_generation(1)
        detail = json.loads((self.folder / 'generations/generation_001.json').read_text(encoding='utf-8'))
        source_file = detail['route_work']['crossover']['record']['source_file']
        (self.folder / source_file).write_text('# tampered', encoding='utf-8')
        with self.assertRaisesRegex(RunnerError, 'hash mismatch'):
            runner._run_generation(1)
        self.assertEqual(runner.history, [])

    def test_planning_failure_preserves_diagnosis_and_fixed_primary(self):
        runner = self.runner()
        selector = runner.agents['parent'].select.side_effect
        runner.agents['parent'].select.side_effect = LLMError('invalid parent JSON')
        with self.assertRaises(LLMError):
            runner._run_generation(1)
        runner.agents['parent'].select.side_effect = selector
        runner._run_generation(1)
        runner.agents['diagnosis'].run.assert_called_once()
        self.assertEqual(runner.agents['parent'].select.call_count, 2)
        self.assertEqual(runner.history[0]['generation'], 1)

    def test_malformed_profile_does_not_retry_code_or_block_other_routes(self):
        runner = self.runner()
        runner.csm_config['code_retries'] = 1
        seen_feedback = []
        def describe(*args):
            seen_feedback.append(runner.llm.validation_feedback)
            if len(seen_feedback) == 1:
                raise LLMError('ProfileAgent omitted its description')
            return {'core_idea': 'described'}
        runner.agents['profile'].describe.side_effect = describe
        runner._run_generation(1)
        runner.agents['crossover_code'].generate.assert_called_once()
        self.assertEqual(runner.agents['profile'].describe.call_count, 3)
        self.assertEqual(seen_feedback, ['', '', ''])
        self.assertEqual(runner._screen.call_count, 3)
        self.assertEqual(runner.llm.validation_feedback, '')

    def test_implementation_repair_receives_failed_source_and_keeps_strategy(self):
        runner = self.runner()
        runner.csm_config['code_retries'] = 1
        defective_source = 'def suggest(problem, observations, seed):\n    return undefined_name\n'
        runner.agents['mutation_code'].generate.side_effect = [
            ImplementationError('undefined_name is not defined', defective_source),
            ('fixed', initial_pool('agnp_reaction_rate')[0]['source'] + '# fixed mutation')]
        runner._run_generation(1)
        calls = runner.agents['mutation_code'].generate.call_args_list
        self.assertEqual(calls[0].args[:3], calls[1].args[:3])
        evidence = json.loads(calls[1].args[-1])
        self.assertEqual(evidence['failed_source'], defective_source)
        self.assertIn('undefined_name', evidence['failure'])
        runner.agents['mutation_strategy'].design.assert_called_once()

    def test_profile_failure_preserves_evaluated_candidates_without_false_code_failure(self):
        runner = self.runner()
        runner.agents['profile'].describe.side_effect = LLMError('description response truncated')
        journal = runner._run_generation(1)
        self.assertEqual(journal['status'], 'complete')
        for record in journal['paths']:
            self.assertIn('screening', record)
            self.assertIn('truncated', record['profile_error'])
            self.assertEqual(record['attempts'][-1]['status'], 'complete')
            self.assertFalse(record['accepted'])
        self.assertEqual(len(runner.library.E), 0)
        runner.agents['crossover_code'].generate.assert_called_once()

    def test_measured_winner_with_failed_description_remains_eligible_for_freezing(self):
        runner = self.runner()
        runner.verify_initialization = Mock()
        runner.protocol = {'formal_trials': 20}
        initial = {'optimizers': [runner.library.record(name, include_source=True) for name in runner.library.names()]}
        (self.folder / 'initial_library.json').write_text(json.dumps(initial), encoding='utf-8')
        runner._screen.side_effect = [{'score': -1}, {'score': 100}, {'score': 100}]
        runner.agents['profile'].describe.side_effect = LLMError('description unavailable')
        result = runner._run_generation(1)
        with patch('recob_csm_agent.runner.RecobBenchmark', side_effect=RuntimeError('official validation')):
            with self.assertRaisesRegex(RuntimeError, 'official validation'):
                runner.run_formal_evaluation()
        selection = json.loads((self.folder / 'formal_selection.json').read_text(encoding='utf-8'))
        self.assertEqual(selection['selected_optimizer'], result['paths'][0]['name'])
        self.assertEqual(selection['screening_score'], -1)
        self.assertEqual(len(runner.library.E), 0)

    def test_invalid_profile_schema_is_not_a_code_defect(self):
        llm = Mock()
        llm.complete.return_value = '{}'
        with self.assertRaises(LLMError):
            ProfileAgent(llm).describe({}, 'candidate', 'source')

    def test_validation_feedback_is_explicit_and_call_scoped(self):
        client = LLMClient({'api_key_env': 'TEST_CSM_KEY', 'model': 'test',
                            'endpoint': 'https://example.invalid', 'timeout_seconds': 600})
        response = Mock()
        response.json.return_value = {'choices': [{'message': {'content': '{"ok":true}'}, 'finish_reason': 'stop'}]}
        with patch.dict('os.environ', {'TEST_CSM_KEY': 'test-only'}), patch(
                'recob_csm_agent.llm.requests.post', return_value=response) as post:
            client.validation_feedback = 'missing integration_steps'
            client.complete('strategy', 'system', 'input')
            self.assertIn('missing integration_steps', post.call_args.kwargs['json']['messages'][1]['content'])
            client.validation_feedback = ''
            client.complete('profile', 'system', 'other input')
            self.assertEqual(post.call_args.kwargs['json']['messages'][1]['content'], 'other input')

    def test_screening_timeout_retries_same_strategy_then_continues_other_routes(self):
        runner = self.runner()
        runner.csm_config['code_retries'] = 1
        runner._screen.side_effect = EvaluationTimeout('Trial screen_00 exceeded 600 seconds')
        result = runner._run_generation(1)
        self.assertEqual(runner.agents['crossover_code'].generate.call_count, 2)
        self.assertEqual(runner.agents['mutation_code'].generate.call_count, 2)
        self.assertEqual(runner.agents['greedy'].improve.call_count, 2)
        self.assertTrue(all(p['status'] == 'failed' for p in result['paths']))
        feedback = json.loads(runner.agents['crossover_code'].generate.call_args.args[-1])
        self.assertEqual(feedback['kind'], 'timeout')
        self.assertIn('600 seconds', feedback['failure'])
        runner.agents['crossover_strategy'].design.assert_called_once()

    def test_diagnosis_retries_twice_with_feedback_before_any_planning(self):
        runner = self.runner()
        diagnosis = runner.agents['diagnosis'].run.return_value
        feedback = []
        def diagnose(*args):
            feedback.append(runner.llm.validation_feedback)
            if len(feedback) == 1:
                raise ValueError('missing mutation recommendations')
            return diagnosis
        runner.agents['diagnosis'].run.side_effect = diagnose
        runner._run_generation(1)
        self.assertEqual(len(feedback), 2)
        self.assertEqual(feedback[0], '')
        self.assertIn('missing mutation recommendations', feedback[1])
        runner.agents['crossover_strategy'].design.assert_called_once()

    def test_exhausted_diagnosis_or_invalid_strategy_blocks_without_whole_generation_retry(self):
        for phase, method, requests in (('diagnosis', 'run', 2),
                                        ('crossover_strategy', 'design', 1),
                                        ('mutation_strategy', 'design', 1)):
            with self.subTest(phase=phase):
                runner = self.runner()
                action = getattr(runner.agents[phase], method)
                action.side_effect = LLMError('invalid structured output')
                with self.assertRaises(LLMError):
                    runner._run_generation(1)
                self.assertEqual(action.call_count, requests)
                runner.agents['crossover_code'].generate.assert_not_called()
                self.assertEqual(runner.history, [])
                # Each subcase represents an independent task, not a resume.
                (self.folder / 'generations/generation_001.json').unlink()
                (self.folder / 'generation_checkpoints/generation_001.json').unlink()

    def test_infrastructure_failure_does_not_regenerate_candidate(self):
        runner = self.runner()
        runner.csm_config['code_retries'] = 1
        runner._screen.side_effect = [EvaluationInfrastructureError('frozen model unavailable'),
                                      {'score': 100}, {'score': 100}]
        with self.assertRaisesRegex(EvaluationInfrastructureError, 'frozen model'):
            runner._run_generation(1)
        runner.agents['crossover_code'].generate.assert_called_once()
        runner.agents['mutation_code'].generate.assert_not_called()
        runner.agents['profile'].describe.assert_not_called()
        self.assertEqual(runner.history, [])

    def test_interrupted_profile_reuses_screening_and_checks_cached_evidence(self):
        runner = self.runner()
        runner.agents['profile'].describe.side_effect = RuntimeError('process stopped')
        with self.assertRaisesRegex(RuntimeError, 'process stopped'):
            runner._run_generation(1)
        runner.agents['profile'].describe.side_effect = None
        result = runner._run_generation(1)
        runner.agents['crossover_code'].generate.assert_called_once()
        self.assertEqual(runner._screen.call_count, 3)
        self.assertEqual(runner.agents['profile'].describe.call_count, 3)
        runner._verified_screening_score.assert_called_once()
        self.assertIn('interrupted', result['paths'][0]['profile_error'])

    def test_cached_screening_tampering_blocks_before_library_admission(self):
        runner = self.runner()
        runner.agents['profile'].describe.side_effect = RuntimeError('process stopped')
        with self.assertRaises(RuntimeError):
            runner._run_generation(1)
        runner._verified_screening_score.side_effect = RunnerError('mean score differs from raw trials')
        with self.assertRaisesRegex(RunnerError, 'mean score differs'):
            runner._run_generation(1)
        self.assertEqual(len(runner.library.E), 0)
        self.assertEqual(runner._screen.call_count, 1)

    def test_transport_retries_same_payload_twice_without_retrying_invalid_content(self):
        import requests
        client = LLMClient({'api_key_env': 'TEST_CSM_KEY', 'model': 'test',
                            'endpoint': 'https://example.invalid'})
        response = Mock()
        response.json.return_value = {'choices': [{'message': {'content': '{"ok":true}'}}]}
        with patch.dict('os.environ', {'TEST_CSM_KEY': 'test-only'}), patch(
                'recob_csm_agent.llm.requests.post', side_effect=[requests.Timeout(), response]) as post, patch(
                'recob_csm_agent.llm.time.sleep') as pause:
            self.assertEqual(client.complete('diagnosis', 'system', 'input'), '{"ok":true}')
            self.assertEqual(post.call_count, 2)
            self.assertEqual(post.call_args_list[0].kwargs['json'], post.call_args_list[1].kwargs['json'])
            pause.assert_called_once_with(2)
        response.json.return_value = {'choices': [{'message': {'content': ''}}]}
        with patch.dict('os.environ', {'TEST_CSM_KEY': 'test-only'}), patch(
                'recob_csm_agent.llm.requests.post', return_value=response) as post:
            with self.assertRaisesRegex(LLMError, 'empty response'):
                client.complete('code', 'system', 'input')
            post.assert_called_once()
        with patch.dict('os.environ', {'TEST_CSM_KEY': 'test-only'}), patch(
                'recob_csm_agent.llm.requests.post', side_effect=requests.ConnectionError()) as post, patch(
                'recob_csm_agent.llm.time.sleep'):
            with self.assertRaises(LLMError):
                client.complete('code', 'system', 'input')
            self.assertEqual(post.call_count, 2)

    def test_worker_failure_classification_does_not_turn_infrastructure_into_code_repair(self):
        source = initial_pool('agnp_reaction_rate')[0]['source']
        kwargs = dict(task_id='test', candidate_source=source, trial_id='screen_00',
                      initial_x=[{}] * 10, initial_y=[{}] * 10, sequential_evaluations=1,
                      timeout_seconds=600, seed=1)
        for result, expected in ((SimpleNamespace(returncode=1, stdout='{"error_kind":"candidate","error":"bad point"}'), EvaluationError),
                                 (SimpleNamespace(returncode=1, stdout='{"error_kind":"infrastructure","error":"model"}'), EvaluationInfrastructureError),
                                 (SimpleNamespace(returncode=1, stdout='not JSON'), EvaluationInfrastructureError),
                                 (SimpleNamespace(returncode=0, stdout='[]'), EvaluationInfrastructureError)):
            with self.subTest(result=result), patch('recob_csm_agent.evaluator.subprocess.run', return_value=result):
                with self.assertRaises(expected):
                    run_trial(**kwargs)

    def test_invalid_or_duplicate_suggestion_fails_without_random_rescue(self):
        benchmark = SimpleNamespace(task_id='fake', task=None, space={}, input_names=['x'], objectives=[],
            problem_payload=lambda: {}, feasible=lambda x: x['x'] >= 0, evaluate=Mock(return_value={'y': 20}))
        payload = {'task_id': 'fake', 'trial_id': 'screen_00', 'seed': 1,             'initial_x': [{'x': i} for i in range(10)], 'initial_y': [{'y': i} for i in range(10)],
            'sequential_evaluations': 1}
        for expression in ('{}', '{"x": -1}', '{"x": 0}', '1 / 0'):
            payload['candidate_source'] = f'def suggest(problem, observations, seed):\n return {expression}\n'
            with self.subTest(expression=expression), patch(
                    'recob_csm_agent.evaluator.RecobBenchmark', return_value=benchmark), patch(
                    'recob_csm_agent.evaluator.build_candidate_pool', return_value=[{'x': 20}]):
                with self.assertRaises(EvaluationError):
                    run_trial_local(payload)
        benchmark.evaluate.assert_not_called()

    def test_library_uses_measured_route_rules_without_source_similarity_gate(self):
        library = self.library()
        library.capacity = 4
        source = library.P[library.best_name()]['source']
        accepted, _, _ = library.accept(path='mutation', name='same_source', source=source,
            profile={'core_idea': 'same measured mechanism'}, performance={'score': 100}, generation=1)
        self.assertTrue(accepted)
        self.assertTrue(validate_candidate_source('def unused_hook():\n pass\ndef suggest(problem, observations, seed):\n return {}')[0])

    def test_missing_key_fails_without_network_request(self):
        client = LLMClient({'api_key_env': 'TEST_CSM_KEY', 'model': 'test', 'endpoint': 'https://example.invalid'})
        with patch.dict('os.environ', {'TEST_CSM_KEY': ''}), patch('recob_csm_agent.llm.requests.post') as post:
            with self.assertRaises(LLMFatalError):
                client.complete('code', 'system', 'input')
            post.assert_not_called()

    def test_permanent_request_failure_is_not_automatically_retried(self):
        import requests
        client = LLMClient({'api_key_env': 'TEST_CSM_KEY', 'model': 'test', 'endpoint': 'https://example.invalid'})
        response = Mock(status_code=401)
        response.raise_for_status.side_effect = requests.HTTPError(response=response)
        with patch.dict('os.environ', {'TEST_CSM_KEY': 'test-only'}), patch(
                'recob_csm_agent.llm.requests.post', return_value=response) as post:
            with self.assertRaises(LLMFatalError):
                client.complete('code', 'system', 'input')
            post.assert_called_once()

    def test_primary_probability_matches_reference_for_negative_scores(self):
        runner = self.runner()
        names = runner.library.names()
        for name, score in zip(names, [-10, -5, 0]):
            runner.library.P[name]['score'] = score
        selected = runner._select_primary(1)
        weights = selected['probabilities']
        self.assertAlmostEqual(sum(weights.values()), 1)
        self.assertAlmostEqual(weights[names[0]] / weights[names[-1]], 11)
        self.assertEqual(selected, runner._select_primary(1))

    def test_formal_selection_audits_all_candidates_and_detects_source_tampering(self):
        runner = self.runner()
        runner.verify_initialization = Mock()
        runner._verified_screening_score = Mock(side_effect=lambda name, source, saved: saved['score'])
        runner.protocol = {'formal_trials': 20}
        initial = {'optimizers': [runner.library.record(name, include_source=True) for name in runner.library.names()]}
        (self.folder / 'initial_library.json').write_text(json.dumps(initial), encoding='utf-8')
        result = runner._run_generation(1)
        with patch('recob_csm_agent.runner.RecobBenchmark', side_effect=RuntimeError('stop at official validation')):
            with self.assertRaisesRegex(RuntimeError, 'official validation'):
                runner.run_formal_evaluation()
        selection = json.loads((self.folder / 'formal_selection.json').read_text(encoding='utf-8'))
        self.assertEqual(selection['screened_candidates_verified'], 6)
        self.assertEqual(selection['selected_optimizer'], 'feature_space_filling')
        self.assertEqual(hashlib.sha256((self.folder / 'selected_optimizer.py').read_bytes()).hexdigest(), selection['source_sha256'])
        (self.folder / result['paths'][0]['source_file']).write_bytes(b'# tampered')
        with self.assertRaisesRegex(RunnerError, 'source hash mismatch'):
            runner.run_formal_evaluation()

    def test_code_repair_has_no_extra_wait_and_receives_failure_feedback(self):
        runner = self.runner()
        runner.csm_config['code_retries'] = 1
        runner.agents['greedy'].improve.side_effect = [ImplementationError('concrete code defect', 'broken'),
            ('repaired', initial_pool("agnp_reaction_rate")[0]['source'] + '# repaired\n')]
        with patch('recob_csm_agent.runner.time.sleep') as pause:
            result = runner._run_generation(1)
        pause.assert_not_called()
        self.assertEqual(result['status'], 'complete')
        self.assertIn('concrete code defect', runner.agents['greedy'].improve.call_args.args[-1])

    def test_incompatible_resume_and_global_suite_lock(self):
        runner = SuiteRunner.__new__(SuiteRunner)
        runner.config = {'benchmark': {'repository': 'repo', 'revision': 'rev'}, 'llm': {'model': 'm', 'endpoint': 'e'}}
        runner.task_order, runner.categories, runner.generations = ['t'], {'t': 'single_objective'}, 20
        runner.manifest = {'harness_protocol_version': 2, 'repository': 'repo', 'revision': 'rev',
            'framework_sha256': framework_sha256(), 'config': runner.config,
            'model': 'm', 'endpoint': 'e', 'parallel_task_limit': 5, 'parallel_formal_limit': 3,
            'task_order': ['t'], 'tasks': {'t': {}}, 'generations_per_task': 10}
        with self.assertRaises(SuiteError):
            runner._validate_manifest()
        with _suite_lock():
            with self.assertRaisesRegex(RuntimeError, 'already running'):
                with _suite_lock():
                    pass

    def test_runtime_failures_surface_and_candidate_cannot_mutate_history(self):
        benchmark = SimpleNamespace(task_id='fake', task=None, space={}, input_names=['x'], objectives=[],
            problem_payload=lambda: {}, feasible=lambda x: True, evaluate=lambda x: {'y': x['x']})
        payload = {'task_id': 'fake', 'trial_id': 'screen_00', 'seed': 1,             'initial_x': [{'x': i} for i in range(10)], 'initial_y': [{'y': i} for i in range(10)],
            'sequential_evaluations': 1,
            'candidate_source': 'def suggest(problem, observations, seed):\n observations[0]["x"]["x"] = -999\n return {"x": 20}\n'}
        with patch('recob_csm_agent.evaluator.RecobBenchmark', return_value=benchmark), patch(
            'recob_csm_agent.evaluator.build_candidate_pool', return_value=[{'x': 20}]):
            result = run_trial_local(payload)
            self.assertEqual(result['history'][0]['x']['x'], 0)
            payload['candidate_source'] = '''from __future__ import annotations
from dataclasses import dataclass
from scipy.special import expit
from functools import lru_cache
SCALE = 20
@dataclass
class Policy:
    value: int = SCALE
    def select(self) -> dict:
        return {'x': self.value}
@lru_cache(maxsize=8)
def helper(value: float = 0.0) -> float:
    return float(expit(value))
def suggest(problem, observations, seed):
    helper()
    return Policy().select()
'''
            self.assertEqual(run_trial_local(payload)['history'][-1]['x'], {'x': 20})
            payload['candidate_source'] = 'def suggest(problem, observations, seed):\n return 1 / 0\n'
            with self.assertRaisesRegex(EvaluationError, 'ZeroDivisionError'):
                run_trial_local(payload)

    def test_equal_paired_results_have_finite_neutral_pvalue(self):
        benchmark = SimpleNamespace(task_id='fake', input_names=['x'], objective_names=['y'],
            objectives=[{'name': 'y', 'direction': 'maximize'}],
            official_initial_data=lambda trial: ([{'x': i} for i in range(10)], [{'y': i} for i in range(10)]))
        trials = {f'trial_{trial:02d}': [
            {'evaluation_index': i + 1, 'phase': 'initial' if i < 10 else 'optimization',
             'x': {'x': i}, 'y': {'y': i}} for i in range(110)] for trial in range(20)}
        with patch('recob_csm_agent.metrics._single_objective_reference', return_value=(
            {'objective_direction': 'maximize', 'reference_value': 100},
            {'baseline_algorithms': ['baseline'], 'default_tie_tolerance_score_points': 1.0},
        )):
            _, _, metadata = benchmark_metrics(benchmark, {'baseline': trials, 'csm_evolve': trials})
        self.assertEqual(metadata['paired_tests'][0]['paired_p_value'], 1)
        self.assertEqual(metadata['paired_tests'][0]['holm_p_value'], 1)
        self.assertEqual(metadata['paired_tests'][0]['ties'], 20)
        json.dumps(metadata, allow_nan=False)

    def test_official_anytime_score_uses_frozen_reference_and_paired_trials(self):
        benchmark = SimpleNamespace(task_id='fake', input_names=['x'], objective_names=['y'],
            objectives=[{'name': 'y', 'direction': 'maximize'}],
            official_initial_data=lambda trial: ([{'x': i} for i in range(10)], [{'y': i} for i in range(10)]))

        def trials(offset):
            return {f'trial_{trial:02d}': [
                {'evaluation_index': i + 1, 'phase': 'initial' if i < 10 else 'optimization',
                 'x': {'x': i}, 'y': {'y': i if i < 10 else i + offset}}
                for i in range(110)] for trial in range(20)}

        with patch('recob_csm_agent.metrics._single_objective_reference', return_value=(
            {'objective_direction': 'maximize', 'reference_value': 100},
            {'baseline_algorithms': ['baseline'], 'default_tie_tolerance_score_points': 1.0},
        )):
            per_trial, summary, metadata = benchmark_metrics(benchmark, {
                'baseline': trials(0), 'csm_evolve': trials(10),
            })
        baseline_final = float(per_trial.query("algorithm == 'baseline'").iloc[0]['final_score'])
        self.assertAlmostEqual(baseline_final, 100 * (109 - 9) / (100 - 9))
        self.assertGreater(baseline_final, 100)  # Official scores are not clipped.
        self.assertGreater(summary.set_index('algorithm').loc['csm_evolve', 'anytime_score_mean'],
                           summary.set_index('algorithm').loc['baseline', 'anytime_score_mean'])
        comparison = metadata['paired_tests'][0]
        self.assertEqual((comparison['wins'], comparison['ties'], comparison['losses']), (20, 0, 0))
        self.assertAlmostEqual(comparison['paired_p_value'], 2 / 2**20)
        self.assertEqual(metadata['primary_metric'], 'anytime_score')

    def test_suite_report_keeps_all_algorithms_and_joint_correction(self):
        suite = SuiteRunner.__new__(SuiteRunner)
        suite.run_dir = self.folder
        suite.categories = {'single_task': 'single_objective', 'second_task': 'single_objective'}
        suite.task_order = list(suite.categories)
        suite.generations = 30
        suite.config = {'protocol': {'formal_trials': 20, 'initial_points': 10, 'sequential_evaluations': 100}}
        suite.manifest = {'tasks': {}}
        for task_id, category, csm_value, baseline_value in (
            ('single_task', 'single_objective', 75.0, 60.0),
            ('second_task', 'single_objective', 30.0, 20.0),
        ):
            baselines = [('baseline', baseline_value)]
            baselines.append(('other_baseline', baseline_value - 10.0))
            relative = f'tasks/{task_id}/results/fakehash'
            folder = self.folder / relative
            folder.mkdir(parents=True)
            suite.manifest['tasks'][task_id] = {'status': 'complete', 'results_dir': relative,
                'preflight': {'official_baseline_algorithms': [name for name, _ in baselines]}}
            fieldnames = ['algorithm', 'anytime_score_mean', 'anytime_score_std',
                          'final_score_mean', 'final_score_std', 'mean_rank']
            with (folder / 'task_summary.csv').open('w', newline='', encoding='utf-8') as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                for rank, (name, value) in enumerate([('csm_evolve', csm_value), *baselines], start=1):
                    writer.writerow({'algorithm': name, 'anytime_score_mean': value,
                                     'anytime_score_std': 0, 'final_score_mean': value,
                                     'final_score_std': 0, 'mean_rank': rank})
            with (folder / 'per_trial_metrics.csv').open('w', newline='', encoding='utf-8') as handle:
                writer = csv.DictWriter(handle, fieldnames=['algorithm', 'trial_id', 'anytime_score',
                                                           'final_score'])
                writer.writeheader()
                for name, value in [('csm_evolve', csm_value), *baselines]:
                    for trial in range(20):
                        writer.writerow({'algorithm': name, 'trial_id': f'trial_{trial:02d}',
                                         'anytime_score': value, 'final_score': value})
            primary = 'anytime_score'
            (folder / 'paired_tests.json').write_text(json.dumps({'primary_metric': primary, 'paired_tests': [
                {'candidate': 'csm_evolve', 'baseline': name, 'metric': primary,
                 'wins': 20, 'ties': 0, 'losses': 0, 'tie_tolerance': 1.0,
                 'paired_p_value': 2 / 2**20, 'holm_p_value': len(baselines) * 2 / 2**20,
                 'mean_paired_difference': csm_value - value}
                for name, value in baselines]}), encoding='utf-8')
            (folder / 'report.md').write_text('# task\n', encoding='utf-8')
            task_folder = self.folder / 'tasks' / task_id
            source = b'def suggest(): pass\n'
            source_hash = hashlib.sha256(source).hexdigest()
            (task_folder / 'selected_optimizer.py').write_bytes(source)
            (task_folder / 'formal_selection.json').write_text(json.dumps({
                'selected_optimizer': 'selected', 'source_sha256': source_hash,
            }), encoding='utf-8')
            formal = task_folder / 'formal_runs'
            formal.mkdir()
            completed = []
            for trial in range(20):
                trial_id = f'trial_{trial:02d}'
                raw = json.dumps({'trial_id': trial_id, 'selected_optimizer': 'selected',
                                  'source_sha256': source_hash, 'status': 'complete',
                                  'history': [{'evaluation_index': i} for i in range(1, 111)]}).encode()
                (formal / f'{trial_id}.json').write_bytes(raw)
                completed.append({'trial_id': trial_id, 'record_sha256': hashlib.sha256(raw).hexdigest()})
            (task_folder / 'formal_progress.json').write_text(json.dumps({
                'status': 'complete', 'completed_trials': completed,
            }), encoding='utf-8')
        result = suite._aggregate()
        report = (result / 'suite_report.md').read_text(encoding='utf-8')
        self.assertIn('| 任务 | csm_evolve | baseline | other_baseline |', report)
        self.assertIn('Anytime Score', report)
        self.assertIn('75 ± 0', report)
        self.assertIn('30 ± 0', report)
        self.assertIn('本次联合 Holm 校正项数：4', report)
        self.assertIn('联合 Holm p | 校正后显著', report)
        self.assertNotIn('任务 Holm p |', report)
        self.assertEqual(report.count('7.629e-06 | 是'), 2)
        self.assertTrue((result / 'suite_summary.csv').is_file())
        suite.categories = {'single_task': 'single_objective'}
        subset_report = (suite._aggregate() / 'suite_report.md').read_text(encoding='utf-8')
        self.assertIn('本次联合 Holm 校正项数：2', subset_report)
        self.assertIn('3.815e-06 | 是', subset_report)
        suite.categories = {'single_task': 'single_objective', 'second_task': 'single_objective'}
        trial_file = self.folder / 'tasks/single_task/formal_runs/trial_00.json'
        original_trial = trial_file.read_bytes()
        trial_file.write_text('{}', encoding='utf-8')
        with self.assertRaisesRegex(SuiteError, 'evidence is incomplete or changed'):
            suite._aggregate()
        trial_file.write_bytes(original_trial)
        paired_file = self.folder / 'tasks/single_task/results/fakehash/paired_tests.json'
        paired = json.loads(paired_file.read_text(encoding='utf-8'))
        paired['paired_tests'][0]['paired_p_value'] = 0.5
        paired_file.write_text(json.dumps(paired), encoding='utf-8')
        with self.assertRaisesRegex(SuiteError, 'Paired comparison disagrees'):
            suite._aggregate()


if __name__ == '__main__':
    unittest.main()
