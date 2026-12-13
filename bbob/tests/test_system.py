import copy
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from bbob_csm_agent.benchmark import FUNCTIONS,Problem,validate,summarize
from bbob_csm_agent.cli import validate_config
from bbob_csm_agent.library import Library
from bbob_csm_agent.prompts import request, INPUT_FIELDS, ABLATION_FIELDS, CONTRACT, DATA_RULE, ABLATION_BOUNDARY, OUTPUTS, COGNITIVE_ROUTES, TASK_CONTEXT_FIELDS
from bbob_csm_agent.runner import Runner,initialization_signature,validate_initialization
from bbob_csm_agent.llm import Client,parse_response,ModelError
from bbob_csm_agent.storage import write_json
from bbob_csm_agent.seeds import SEEDS
from bbob_csm_agent.storage import digest,read_json
ROOT=Path(__file__).resolve().parents[1]

def sample_evidence(role,full=True):
    fields=INPUT_FIELDS[role] if full else ABLATION_FIELDS[role]
    values=dict(library=[dict(name="b")],eliminated=[],best="a",history=[],
                primary=dict(name="a"),catalog={n:["recorded mechanism"] for n in ("a","b")},experience=dict(task_context={k:"task "+k for k in TASK_CONTEXT_FIELDS}),guidance={},
                reason="complementarity",strategy=dict(mechanism="test",steps=["update"]),
                parents=[dict(source="source A"),dict(source="source B")],current_best=dict(source="best source"),source="test source")
    result={k:copy.deepcopy(values[k]) for k in fields}
    if full and role in ("crossover_strategy","crossover_code"):
        result["parents"]=[dict(name=n,source="source "+n,profile=dict(idea="parent facts",mechanisms=["sampling"],limitations=[])) for n in ("a","b")]
    if full and role=="greedy_code":result["current_best"].update(name="a",profile=dict(idea="best facts",mechanisms=["sampling"],limitations=[]))
    if role=="diagnosis":
        result["library"]=[dict(name="b",profile=dict(idea="sampling",mechanisms=["sampling"],limitations=[]),performance=dict(score=.1))]
        result["best"]="b"
    return result


class FakeClient:
    def __init__(self,stop_profile=False):self.calls=[];self.stop_profile=stop_profile
    def ask(self,key,role,task,data):
        if key.startswith("init_") and role=="profile":
            return dict(idea="source description",mechanisms=["sampling"],limitations=[])
        self.calls.append((role,copy.deepcopy(data)))
        if role=="diagnosis":return dict(catalog={r["name"]:[str(i) for i in range(len(r["profile"]["mechanisms"]))] for r in data["library"]},experience=dict(task_context={k:task.get(k,"task "+k) for k in TASK_CONTEXT_FIELDS}),**{p:dict(evidence={data["library"][0]["name"]:["0"]},hypothesis="a task-related limitation is possible",direction="test a relevant behavioral change") for p in COGNITIVE_ROUTES.values()})
        if role=="parent":
            secondary=next(x["name"] for x in data["library"] if x["name"]!=data["primary"]["name"])
            return dict(complementary=secondary,reason=data["primary"]["name"]+" and "+secondary+" complement the supplied mechanisms")
        if role.endswith("strategy"):
            value=dict(mechanism="test",steps=["step"])
            return value
        if role=="profile":
            if self.stop_profile:self.stop_profile=False;raise RuntimeError("simulated interruption")
            return dict(idea="source description",mechanisms=["sampling"],limitations=[])
        if role.endswith("code"):
            n={"crossover_code":4,"mutation_code":3,"greedy_code":2}[role]
            code=SEEDS["random_search"]+f"\n# measured_fake_score={n}\n"
            return dict(name=role,code=code)
        raise ValueError(role)

def fake_eval(source,fid,dim,instance,seed,budget,timeout):
    score=10.
    if "measured_fake_score=" in source:score=float(source.split("measured_fake_score=")[1].split()[0])
    return dict(function_id=fid,dimension=dim,instance=instance,seed=seed,max_fes=budget,status="ok",endpoint_error=10**score,feterm=budget,target_fes=[min(budget,int(10**(score/2)))]*51,source_sha256=digest(source))

class SystemTests(unittest.TestCase):
    def cfg(self):
        c=read_json(ROOT/"config/experiment.json");c.update(generations=1,screening_instances=[1],screening_seeds=[4201]);return c
    def tmp(self):return tempfile.TemporaryDirectory(dir=ROOT/".cache")
    def test_general_library_rules_and_replaced_evidence(self):
        l=Library(3)
        for n,v in [("best",3.),("worst",1.)]:l.add(n,n,{},dict(score=v,mean_feterm=100))
        self.assertFalse(l.admit("crossover","tie","tie",{},dict(score=1.,mean_feterm=100))["accepted"])
        self.assertEqual(l.E,[])
        self.assertTrue(l.admit("mutation","poor","poor",{},dict(score=0.,mean_feterm=100))["accepted"])
        self.assertFalse(l.admit("mutation","tied","tied",{},dict(score=0.,mean_feterm=100))["accepted"])
        self.assertTrue(l.admit("greedy","newbest","newbest",{},dict(score=4.,mean_feterm=100))["accepted"])
        self.assertEqual(l.best(),"newbest");self.assertEqual(l.E[0]["name"],"best")
        self.assertNotIn("tie",[x["name"] for x in l.E])

    def test_ecdf_area_and_ert_have_analytical_values(self):
        def row(hits):
            return dict(status="ok",target_fes=hits,max_fes=10000,feterm=10000,endpoint_error=1.)
        fast=summarize([row([100]*51)])
        slow=summarize([row([1000]*51)])
        self.assertAlmostEqual(fast["ecdf_area"],.5)
        self.assertAlmostEqual(slow["ecdf_area"],.25)
        mixed=summarize([row([100]*51),row([None]*51)])
        self.assertAlmostEqual(mixed["ecdf_area"],.25)
        self.assertEqual(mixed["ert_by_target"][0]["ert"],10100)
        missing=summarize([row([None]*51)])
        self.assertEqual(missing["ecdf_area"],0.)
        self.assertIsNone(missing["ert_by_target"][0]["ert"])
        self.assertEqual(summarize([row([1]*51)])["ecdf_area"],1.)
        self.assertEqual(summarize([row([10000]*51)])["ecdf_area"],0.)

    def test_final_quality_precedes_anytime_area_and_equal_quality_uses_fe(self):
        from bbob_csm_agent.benchmark import TARGET_ERROR
        from bbob_csm_agent.library import performance_key
        def row(error,fe,hits):
            return dict(status="target_reached" if error<=TARGET_ERROR else "ok",
                        endpoint_error=error,feterm=fe,max_fes=10000,target_fes=hits)
        precise=summarize([row(8e-9,8000,[8000]*51)])
        quick=summarize([row(.01,10000,[100]*20+[None]*31)])
        self.assertGreater(quick["ecdf_area"],precise["ecdf_area"])
        self.assertLess(performance_key(precise),performance_key(quick))
        faster=summarize([row(9e-9,6000,[6000]*51)])
        self.assertEqual(faster["score"],precise["score"])
        self.assertLess(performance_key(faster),performance_key(precise))
        lib=Library(3)
        lib.add("precise","precise",{},precise)
        self.assertFalse(lib.admit("greedy","quick","quick",{},quick)["accepted"])
        self.assertTrue(lib.admit("greedy","faster","faster",{},faster)["accepted"])

    def test_impossible_progress_is_rejected_without_repair_in_both_groups(self):
        from bbob_csm_agent.benchmark import DesignError
        broken="def optimize(problem, seed):\n    best_y=1.\n    prev_best=best_y\n    if best_y < prev_best-1e-12:best_y=0.\n    return problem.best_x\n"
        with self.assertRaises(DesignError):validate(broken)
        evaluated="def optimize(problem, seed):\n    values=[]\n    values.append(problem.evaluate(problem.lower))\n    if values[0]<problem.best_y:return problem.best_x\n    return problem.best_x\n"
        with self.assertRaises(DesignError):validate(evaluated)
        records="def optimize(problem, seed):\n    offspring=[]\n    f=problem.evaluate(problem.lower)\n    offspring.append((problem.lower,f))\n    selected=offspring[:1]\n    F=np.array([t[1] for t in selected])\n    if F[0]<problem.best_y:return problem.best_x\n    return problem.best_x\n"
        with self.assertRaises(DesignError):validate(records)
        valid="def optimize(problem, seed):\n    previous=problem.best_y\n    value=problem.evaluate(problem.lower)\n    if value < previous:return problem.best_x\n    return problem.best_x\n"
        validate(valid)
        prediction="def optimize(problem, seed):\n    f=problem.evaluate(problem.lower)\n    f=f-1\n    if f<problem.best_y:return problem.best_x\n    return problem.best_x\n"
        validate(prediction)
        class BrokenClient(FakeClient):
            def ask(self,key,role,task,data):
                if role.endswith("code"):
                    self.calls.append((role,copy.deepcopy(data)))
                    return dict(name="broken",code=broken)
                return super().ask(key,role,task,data)
        for variant in ("full","no_state"):
            with self.tmp() as folder:
                client=BrokenClient();r=Runner(self.cfg(),folder,7,variant,1,client,fake_eval);r.run()
                self.assertTrue(all(p["status"]=="failed_candidate" for p in r.state["history"][0]["paths"]))
                self.assertFalse(any("repair" in data for role,data in client.calls))
                self.assertFalse(any(k.endswith("code1") for k in r.state["actions"]))

    def test_diagnosis_allows_mechanism_references_without_binding_greedy_target(self):
        from bbob_csm_agent.llm import check_reply
        data=sample_evidence("diagnosis");base=FakeClient().ask("key","diagnosis",{},data)
        for prose in ("Mechanisms 0 and 1 may interact differently on this task.", "The recorded sigma=0.1 is an implementation fact, not a proposed setting."):
            bad=copy.deepcopy(base);bad["direct_revision"]["direction"]=prose
            check_reply("diagnosis",bad,data)
        check_reply("diagnosis",base,data)

    def test_profile_quotes_preserve_actual_integer_conversions(self):
        from bbob_csm_agent.llm import check_reply
        source="import numpy as np\ndef optimize(problem, seed):\n    d=problem.dimension\n    threshold=max(20,50*int(np.log(d+1)))\n    return problem.best_x\n"
        evidence=dict(source=source)
        good=dict(idea="Threshold-controlled search",mechanisms=["Uses `max(20,50*int(np.log(d+1)))` as threshold."],limitations=[])
        check_reply("profile",good,evidence)
        for fact in ("Uses `max(20,50*np.log(d+1))` as threshold.",):
            with self.assertRaises(ValueError):check_reply("profile",dict(good,mechanisms=[fact]),evidence)
        check_reply("profile",dict(good,mechanisms=["Uses a dimension-dependent threshold with integer conversion."]),evidence)

    def test_greedy_uses_updated_best_profile_with_fixed_library_level_experience(self):
        class ProfileClient(FakeClient):
            def ask(self,key,role,task,data):
                result=super().ask(key,role,task,data)
                if role=="profile":result["idea"]=digest(data["source"])
                return result
        with self.tmp() as folder:
            client=ProfileClient();r=Runner(self.cfg(),folder,7,"full",1,client,fake_eval);r.run()
            diagnosis_data=next(d for role,d in client.calls if role=="diagnosis")
            greedy=next(d for role,d in client.calls if role=="greedy_code")
            mutation=r.state["history"][0]["paths"][1]
            self.assertNotEqual(greedy["current_best"]["name"],diagnosis_data["best"])
            self.assertEqual(greedy["current_best"]["name"],mutation["name"])
            self.assertEqual(greedy["current_best"]["profile"]["idea"],digest(mutation["source"]))
            self.assertEqual(greedy["guidance"]["hypothesis"],r.state["actions"]["g001_diagnosis"]["direct_revision"]["hypothesis"])
            self.assertEqual(sum(role=="diagnosis" for role,_ in client.calls),1)
            self.assertFalse(any(role=="greedy_strategy" for role,_ in client.calls))

    def test_alias_modified_into_prediction_is_not_rejected(self):
        source="def optimize(problem, seed):\n    values=[problem.evaluate(problem.lower)]\n    alias=values\n    alias[0]=alias[0]-1\n    if values[0]<problem.best_y:return problem.best_x\n    return problem.best_x\n"
        validate(source)

    def test_monitor_marks_dead_registered_process_stopped(self):
        from bbob_csm_agent.monitor import progress
        with self.tmp() as folder:
            root=Path(folder)
            write_json(root/"suite_status_full.json",dict(series={"f007_full":dict(status="running",repeat=1)}))
            write_json(root/"launch_full.json",dict(pid=123))
            write_json(root/"f007/full/repeat_01/state.json",dict(current_action="g002_mutation_code0"))
            with patch("bbob_csm_agent.monitor.process_running",return_value=False):result=progress(self.cfg(),root)
            row=result["rows"][0];self.assertEqual(row["status"],"stopped");self.assertIsNone(row["current_action"])

    def test_target_hits_record_exact_first_evaluation(self):
        from bbob_csm_agent.benchmark import TARGETS
        class Function:
            dimension=2
            def best_value(self):return 0.
            def __call__(self,x):return x[0]
        p=Problem(Function(),100)
        p.evaluate([50,0]);p.evaluate([.01,0]);p.evaluate([0,0])
        self.assertEqual(p._target_fes[0],1)
        i=TARGETS.index(.01)
        self.assertEqual(p._target_fes[i],2)
        self.assertEqual(p._target_fes[-1],3)
    def test_full_route_order_and_current_best_after_mutation(self):
        with self.tmp() as folder:
            client=FakeClient();r=Runner(self.cfg(),folder,7,"full",1,client,fake_eval);r.run()
            roles=[x[0] for x in client.calls]
            self.assertEqual(roles,["diagnosis","parent","crossover_strategy","mutation_strategy","crossover_code","profile","mutation_code","profile","greedy_code","profile"])
            greedy=next(data for role,data in client.calls if role=="greedy_code")
            self.assertIn("measured_fake_score=3",greedy["current_best"]["source"])
            self.assertEqual(len(r.lib.E),1)
            # A removed initial optimizer must not trigger reinitialization on resume.
            before=len(client.calls);r.run();self.assertEqual(len(client.calls),before)
            selected=read_json(Path(folder)/"selected.json")
            self.assertEqual(selected["name"],r.lib.best());self.assertEqual(selected["source"],r.lib.P[r.lib.best()])
            self.assertEqual(r.state["baseline"]["generation"],0)
            self.assertEqual(r.state["history"][0]["search_trials"],3)
    def test_no_state_retains_local_evaluation_and_update_paths(self):
        with self.tmp() as folder:
            client=FakeClient();r=Runner(self.cfg(),folder,7,"no_state",1,client,fake_eval);r.run()
            self.assertNotIn("diagnosis",[role for role,data in client.calls])
            self.assertEqual([p["path"] for p in r.state["history"][0]["paths"]],["crossover","mutation","greedy"])
            for role,data in client.calls:
                self.assertNotIn("guidance",data);self.assertNotIn("experience",data)
    def test_resume_discards_incomplete_generation_and_runs_once(self):
        with self.tmp() as folder:
            client=FakeClient(stop_profile=True);r=Runner(self.cfg(),folder,7,"full",1,client,fake_eval)
            with self.assertRaises(RuntimeError):r.run()
            old_roles=[role for role,_ in client.calls];self.assertEqual(old_roles.count("crossover_code"),1)
            r=Runner(self.cfg(),folder,7,"full",1,client,fake_eval);r.run()
            roles=[role for role,_ in client.calls]
            self.assertEqual(roles.count("diagnosis"),2);self.assertEqual(roles.count("crossover_code"),2)
            self.assertEqual(len(r.state["history"]),1)
    def test_fixed_cases_and_protocol_validation(self):
        c=read_json(ROOT/"config/experiment.json");validate_config(c)
        self.assertEqual(c["screening_instances"],list(range(1,16)))
        self.assertEqual(c["screening_seeds"],[4201])
        self.assertFalse(any(k.startswith("test_") for k in c))
        c["screening_instances"]=[1,1]
        with self.assertRaises(ValueError):validate_config(c)
        with self.assertRaises(ValueError):summarize([dict(status="timeout")])
    def test_interface_validation_and_budget(self):
        for source in SEEDS.values():validate(source)
        with self.assertRaises(ValueError):validate('import os\ndef optimize(problem, seed):return None')
        import cocoex
        p=Problem(cocoex.BareProblem("bbob",1,10,1),2)
        p.evaluate([0.]*10);p.evaluate([1.]*10)
        self.assertEqual(p.nfe,2);self.assertEqual(p.remaining,0)
        with self.assertRaises(Exception):p.evaluate([0.]*10)
    def test_official_values_and_known_optimum(self):
        import cocoex,numpy as np
        for fid in FUNCTIONS:
            fn=cocoex.BareProblem("bbob",fid,10,1);s=cocoex.Suite("bbob","instances: 1",f"dimensions: 10 function_indices: {fid}");official=s[0]
            x=np.zeros(10);self.assertAlmostEqual(fn(x),official(x),places=7)
            self.assertAlmostEqual(fn(fn.best_parameter()),fn.best_value(),places=7);official.free()
    def test_prompts_have_no_wrong_task_or_greedy_strategy(self):
        for role in ("diagnosis","parent","crossover_strategy","mutation_strategy","crossover_code","mutation_code","greedy_code","profile"):
            system,user=request(role,dict(name="Sphere",dimension=10),sample_evidence(role));user=system+user
            for wrong in ("circle","RECOB","suggest(problem"):
                self.assertNotIn(wrong,user)
        self.assertNotIn("greedy_strategy",INPUT_FIELDS)
    def test_runtime_failure_is_explicit_and_repair_uses_failed_source(self):
        class RepairClient(FakeClient):
            def ask(self,key,role,task,data):
                if role=="crossover_code" and key.endswith("code0"):
                    self.calls.append((role,copy.deepcopy(data)))
                    return dict(name="broken",code="def optimize(problem, seed):\n    return missing_variable\n")
                return super().ask(key,role,task,data)
        def fail_bad(source,*args):
            if "missing_variable" in source:return dict(status="failed",error="NameError",source_sha256=digest(source))
            return fake_eval(source,*args)
        with self.tmp() as folder:
            client=RepairClient();r=Runner(self.cfg(),folder,7,"full",1,client,fail_bad);r.run()
            calls=[data for role,data in client.calls if role=="crossover_code"]
            self.assertEqual(len(calls),2);self.assertIn("missing_variable",calls[1]["repair"]["failed_source"])

    def test_ablation_keeps_libraries_local_and_sends_sources_only(self):
        with self.tmp() as folder:
            client=FakeClient();r=Runner(self.cfg(),folder,7,"no_state",1,client,fake_eval);r.run()
            self.assertEqual([role for role,_ in client.calls],["crossover_strategy","mutation_strategy","crossover_code","profile","mutation_code","profile","greedy_code","profile"])
            for role,data in client.calls:
                self.assertEqual(set(data),ABLATION_FIELDS[role])
                if "parents" in data:
                    self.assertEqual(len(data["parents"]),2)
                    self.assertTrue(all(set(x)=={"source"} for x in data["parents"]))
                    self.assertNotEqual(data["parents"][0]["source"],data["parents"][1]["source"])
                if role=="greedy_code":self.assertEqual(set(data["current_best"]),{"source"})
                request(role,{},data,cognitive_state=False)
            self.assertTrue(all(x["profile"] is not None for x in r.lib.R.values()))
            self.assertTrue(r.lib.E)
            self.assertNotIn("g001_parent",r.state["actions"])
        for role in ("diagnosis","parent"):
            with self.assertRaises(ValueError):request(role,{},{},cognitive_state=False)

    def test_full_information_flow_implements_paper_responsibilities(self):
        class CheckedClient(FakeClient):
            def ask(self,key,role,task,data):
                request(role,task,data,cognitive_state=True)
                return super().ask(key,role,task,data)
        with self.tmp() as folder:
            client=CheckedClient();runner=Runner(self.cfg(),folder,7,"full",1,client,fake_eval);runner.run()
            calls={role:data for role,data in client.calls if role!="profile"}
            diagnosis=runner.state["actions"]["g001_diagnosis"]
            self.assertEqual(set(calls["diagnosis"]),{"library","eliminated","best","history"})
            self.assertTrue(all("source" not in r for r in calls["diagnosis"]["library"]))
            parent=calls["parent"]
            self.assertNotIn(parent["primary"]["name"],{r["name"] for r in parent["library"]})
            self.assertEqual(calls["crossover_strategy"]["reason"],runner.state["actions"]["g001_parent"]["reason"])
            for role,path in (("parent","crossover"),("crossover_strategy","crossover"),("mutation_strategy","mutation"),("greedy_code","greedy")):
                self.assertEqual(calls[role]["experience"],diagnosis["experience"])
                expected=copy.deepcopy(diagnosis[COGNITIVE_ROUTES[path]])
                expected["evidence"]={n:[calls["diagnosis"]["library"][next(i for i,r in enumerate(calls["diagnosis"]["library"]) if r["name"]==n)]["profile"]["mechanisms"][int(i)] for i in ids] for n,ids in expected["evidence"].items()}
                self.assertEqual(calls[role]["guidance"],expected)
            self.assertEqual(set(calls["mutation_strategy"]),{"experience","guidance"})
            self.assertEqual(set(calls["crossover_code"]),{"parents","strategy"})
            self.assertTrue(all(set(p)=={"name","source","profile"} for p in calls["crossover_code"]["parents"]))
            self.assertEqual(set(calls["mutation_code"]),{"strategy"})
            for role,key in (("crossover_code","g001_cross_strategy"),("mutation_code","g001_mut_strategy")):
                self.assertEqual(calls[role]["strategy"],dict(runner.state["actions"][key],task_context=diagnosis["experience"]["task_context"]))
            self.assertIn("measured_fake_score=3",calls["greedy_code"]["current_best"]["source"])
            self.assertFalse(any(role=="greedy_strategy" for role,_ in client.calls))

    def test_ablation_new_descriptions_remain_local_in_subsequent_generations(self):
        class CheckedClient(FakeClient):
            def ask(client,key,role,task,data):
                self.assertEqual(task,{})
                self.assertNotIn(role,("diagnosis","parent"))
                request(role,task,data,cognitive_state=False)
                return super().ask(key,role,task,data)
        with self.tmp() as folder:
            c=self.cfg();c["generations"]=2;client=CheckedClient()
            runner=Runner(c,folder,7,"no_state",1,client,fake_eval);runner.run()
            self.assertEqual(len(runner.state["history"]),2)
            self.assertTrue(any(n not in SEEDS for n in runner.lib.R))
            for role,data in client.calls:
                self.assertFalse(set(data)&{"library","profile","performance","reason","experience","guidance","history","eliminated"})

    def test_common_prompts_do_not_prescribe_algorithmic_mechanisms(self):
        for phrase in ("covariance", "log space", "regulariz", "restart", "rank", "exploration", "CMA-ES", "differential evolution", "stage", "CSM"):
            self.assertNotIn(phrase.lower(),(DATA_RULE+CONTRACT).lower())
        for phrase in ("improvement opportunities", "mechanism preferences", "parameter advice",
                       "use the supplied experience", "bottleneck", "consider runtime efficiency"):
            self.assertNotIn(phrase,(DATA_RULE+CONTRACT).lower())
        for role in ("crossover_code","mutation_code"):
            full=request(role,{},sample_evidence(role),cognitive_state=True)
            ablated=request(role,{},sample_evidence(role,False),cognitive_state=False)
            self.assertEqual(full[0],ablated[0].replace("\n"+ABLATION_BOUNDARY,""))
            self.assertEqual(full[1].split("Input JSON:\n",1)[0],ablated[1].split("Input JSON:\n",1)[0])
        for role in ("diagnosis","parent","profile"):
            system,text=request(role,{},sample_evidence(role));text=system+text
            self.assertNotIn(CONTRACT,text)
        for role in ABLATION_FIELDS:
            system,text=request(role,{},sample_evidence(role,False),cognitive_state=False);text=system+text
            self.assertNotIn("Use the supplied experience",text)
            self.assertNotIn("do not substitute a familiar",text)

    def test_both_variants_send_configured_sampling_parameters_without_role_override(self):
        import json
        class Response:
            def __init__(self,value):self.value=value
            def raise_for_status(self):pass
            def json(self):return dict(choices=[dict(message=dict(content=json.dumps(self.value)),finish_reason="stop")])
        cfg=read_json(ROOT/"config/experiment.json")["llm"]
        for full in (True,False):
            for role in (INPUT_FIELDS if full else ABLATION_FIELDS):
                data=sample_evidence(role,full)
                value=FakeClient().ask("key",role,{},data)
                with self.tmp() as folder,patch.dict("os.environ",{"BBOB_TEST_KEY":"test-value"}),patch("bbob_csm_agent.llm.requests.post",return_value=Response(value)) as post:
                    Client(dict(cfg,api_key_env="BBOB_TEST_KEY"),Path(folder),cognitive_state=full).ask("key",role,{},data)
                    sent=post.call_args.kwargs["json"]
                    fields=("model","thinking","temperature","top_p","max_tokens")
                    self.assertEqual({k:sent[k] for k in fields},{k:cfg[k] for k in fields})
                    self.assertNotIn("reasoning_effort",sent)
                    self.assertEqual(sent["thinking"],{"type":"disabled"})
                    self.assertEqual(post.call_args.kwargs["timeout"],cfg["timeout_seconds"])
                    log=read_json(next(Path(folder).glob("*.json")))
                    self.assertEqual(log["request_parameters"],{k:v for k,v in sent.items() if k!="messages"})
        repair=dict(failed_source="def optimize(problem, seed):return missing",error="NameError",failed_trials=[])
        for full in (True,False):
            for role in ("crossover_code","mutation_code","greedy_code"):
                with self.tmp() as folder,patch.dict("os.environ",{"BBOB_TEST_KEY":"test-value"}),patch("bbob_csm_agent.llm.requests.post",return_value=Response(dict(name="fixed",code="def optimize(problem, seed):return problem.best_x"))) as post:
                    Client(dict(cfg,api_key_env="BBOB_TEST_KEY"),Path(folder),cognitive_state=full).ask("repair",role,{},dict(repair=repair))
                    sent=post.call_args.kwargs["json"]
                    self.assertEqual({k:sent[k] for k in fields},{k:cfg[k] for k in fields})
                    self.assertNotIn("reasoning_effort",sent)
                    self.assertEqual(sent["thinking"],{"type":"disabled"})

    def test_only_diagnosis_receives_task_background_and_local_protocol_stays_hidden(self):
        import json
        c=read_json(ROOT/"config/experiment.json")
        with self.tmp() as folder:
            backgrounds=[]
            for fid in c["functions"]:
                r=Runner(c,Path(folder)/str(fid),fid,"full",1,FakeClient(),fake_eval)
                backgrounds.append(r.task["background"])
                for full in (True,False):
                    for role in (INPUT_FIELDS if full else ABLATION_FIELDS):
                        system,text=request(role,r.task,sample_evidence(role,full),cognitive_state=full);text=system+text
                        payload=json.loads(text.split("Input JSON:\n",1)[1])
                        if role=="diagnosis":self.assertEqual(payload["task"],r.task)
                        else:self.assertNotIn("task",payload);self.assertNotIn(r.task["background"],text)
                        for key in ("solver_seeds","precision_targets","score_formula","4201","4202","4203"):
                            self.assertNotIn(key,text)
            self.assertEqual(len(set(backgrounds)),4)

    def test_actual_search_messages_hide_protocol_but_preserve_local_results(self):
        import json
        forbidden={"instances","instance","solver_seeds","seed","evaluation_runs","max_fes",
                   "score_formula","precision_targets","screening","target_error","target_fes",
                   "ert_by_target","trials","records","mean_feterm","feterm","elapsed_seconds",
                   "best_mean_feterm"}
        def inspect(value):
            if isinstance(value,dict):
                self.assertFalse(set(value)&forbidden)
                for item in value.values():inspect(item)
            elif isinstance(value,list):
                for item in value:inspect(item)
        class CheckedClient(FakeClient):
            def ask(client,key,role,task,data):
                _,text=request(role,task,data,cognitive_state=client.full)
                inspect(json.loads(text.split("Input JSON:\n",1)[1]))
                return super().ask(key,role,task,data)
        for variant in ("full","no_state"):
            with self.tmp() as folder:
                c=self.cfg();c["generations"]=2
                client=CheckedClient();client.full=variant=="full"
                runner=Runner(c,folder,7,variant,1,client,fake_eval);runner.run()
                self.assertEqual(len(runner.state["history"]),2)
                self.assertTrue(all("seed" in r and "target_fes" in r for r in runner.state["trials"].values()))
                self.assertTrue(all("records" in r["performance"] for r in runner.lib.R.values()))
                selected=read_json(Path(folder)/"selected.json")
                self.assertIn("records",selected["performance"])
                self.assertIn("seed",selected["performance"]["records"][0])

    def test_ablation_role_boundary_is_explicit_and_does_not_replace_the_role(self):
        for role in ABLATION_FIELDS:
            system,text=request(role,{"name":"Sphere"},sample_evidence(role,False),cognitive_state=False);text=system+text
            self.assertEqual(text.count(ABLATION_BOUNDARY),0 if role=="profile" else 1)
            system,full=request(role,{"name":"Sphere"},sample_evidence(role),cognitive_state=True);full=system+full
            self.assertNotIn(ABLATION_BOUNDARY,full)
        repair=dict(error="NameError",failed_source="source",failed_trials=[])
        system,text=request("mutation_code",{},dict(repair=repair),cognitive_state=False);text=system+text
        self.assertNotIn(ABLATION_BOUNDARY,text)

    def test_ablation_extra_diagnostic_output_is_rejected_and_format_retried(self):
        import json
        class Response:
            def __init__(self,value):self.value=value
            def raise_for_status(self):pass
            def json(self):return dict(choices=[dict(message=dict(content=json.dumps(self.value)),finish_reason="stop")])
        strategy=sample_evidence("mutation_code",False)["strategy"]
        extended=dict(strategy,algorithm_description="Forbidden source profile",diagnosis="Forbidden diagnostic advice")
        with self.tmp() as folder,patch.dict("os.environ",{"BBOB_TEST_KEY":"test-value"}),patch("bbob_csm_agent.llm.time.sleep"),patch("bbob_csm_agent.llm.requests.post",side_effect=[Response(extended),Response(strategy)]) as post:
            client=Client(dict(self.cfg()["llm"],api_key_env="BBOB_TEST_KEY"),Path(folder),cognitive_state=False)
            result=client.ask("g001_mut_strategy","mutation_strategy",dict(name="Sphere"),{})
            self.assertEqual(result,strategy);self.assertEqual(post.call_count,2)
            messages=post.call_args_list[0].kwargs["json"]["messages"]
            self.assertEqual(len(messages),2);self.assertIn(ABLATION_BOUNDARY,messages[0]["content"])
            second=post.call_args_list[1].kwargs["json"]["messages"][1]["content"]
            self.assertTrue(second.startswith(messages[1]["content"]))
            self.assertIn("Required fields: mechanism, steps",second)

    def test_profiles_scores_and_pair_reasons_are_rejected_at_ablation_boundary(self):
        for role in ABLATION_FIELDS:
            for field in ("library","profile","performance","reason","experience","guidance","history","eliminated"):
                data=sample_evidence(role,False);data[field]="SENTINEL"
                with self.assertRaises(ValueError):request(role,{},data,cognitive_state=False)
        for role in ("crossover_strategy","crossover_code"):
            for field in ("name","profile","performance"):
                data=sample_evidence(role,False);data["parents"][0][field]="SENTINEL"
                with self.assertRaises(ValueError):request(role,{},data,cognitive_state=False)

    def test_all_roles_reject_extra_output_responsibilities(self):
        from bbob_csm_agent.llm import check_reply
        client=FakeClient()
        for role in INPUT_FIELDS:
            evidence=sample_evidence(role)
            value=client.ask("key",role,{},evidence)
            check_reply(role,value,evidence)
            with self.assertRaises(ValueError):check_reply(role,dict(value,unrequested_diagnosis="extra"),evidence)
        diagnosis=client.ask("key","diagnosis",{},sample_evidence("diagnosis"))
        diagnosis["mechanism_integration"]["strategy"]="unrequested algorithm plan"
        with self.assertRaises(ValueError):check_reply("diagnosis",diagnosis,{})

    def test_ablation_removes_diagnosis_without_prescribing_weaker_designs(self):
        for role in ("crossover_strategy","mutation_strategy","greedy_code"):
            system,text=request(role,{},sample_evidence(role,False),cognitive_state=False);text=system+text
            for restriction in ("one compatible transfer","return the program unchanged","Retain the primary parent's control flow"):
                self.assertNotIn(restriction,text)
            self.assertIn("Do not reconstruct or invent",text)

    def test_paired_variants_keep_evaluation_and_admission_equal_for_same_candidates(self):
        with self.tmp() as folder:
            c=self.cfg();c["generations"]=2
            original=Runner(c,Path(folder)/"initial",7,"full",1,FakeClient(),fake_eval)
            original.initialize()
            initial=dict(function_id=7,config=c,framework_sha256=original.state["identity"]["framework_sha256"],
                         evaluation_sha256=initialization_signature(c),library=copy.deepcopy(original.lib.state()))
            saved=copy.deepcopy(initial);results=[];clients=[]
            for variant in ("full","no_state"):
                client=FakeClient()
                runner=Runner(c,Path(folder)/variant,7,variant,1,client,fake_eval,initialization=initial)
                runner.run();results.append(runner);clients.append(client)
            self.assertEqual(initial,saved)
            self.assertEqual(results[0].state["trials"],results[1].state["trials"])
            for a,b in zip(results[0].state["history"],results[1].state["history"]):
                self.assertEqual({k:v for k,v in a.items() if k!="selection"},{k:v for k,v in b.items() if k!="selection"})
            self.assertEqual(results[0].lib.state(),results[1].lib.state())
            self.assertEqual(sum(role=="diagnosis" for role,_ in clients[0].calls),2)
            self.assertFalse(any(role=="diagnosis" for role,_ in clients[1].calls))
            for role,data in clients[1].calls:
                self.assertFalse(set(data)&{"experience","guidance","history","eliminated"})

    def test_ablation_boundary_rejects_diagnosis_and_limits_evidence_to_its_role(self):
        for role in ABLATION_FIELDS:
            for key in ("library","eliminated","history","experience","guidance"):
                if key in ABLATION_FIELDS[role]:continue
                data=sample_evidence(role,False);data[key]="forbidden evidence"
                with self.assertRaises(ValueError):request(role,{},data,cognitive_state=False)
        data=sample_evidence("crossover_strategy",False);data["parents"][0]["diagnosis"]={}
        with self.assertRaises(ValueError):request("crossover_strategy",{},data,cognitive_state=False)
        data=sample_evidence("greedy_code",False);data["current_best"]["profile"]={}
        with self.assertRaises(ValueError):request("greedy_code",{},data,cognitive_state=False)
        for role in ("crossover_code","mutation_code"):
            data=sample_evidence(role);data["guidance"]={}
            with self.assertRaises(ValueError):request(role,{},data)

    def test_parent_weights_use_score_distance_in_paper_formula(self):
        lib=Library(3)
        for name,score in (("low",.1),("middle",.2),("high",.9)):lib.add(name,name,{},dict(score=score,mean_feterm=100))
        _,weights=lib.primary(2)
        raw={"low":.1,"middle":.225,"high":1.1};total=sum(raw.values())
        for name,value in raw.items():self.assertAlmostEqual(weights[name],value/total)
        second,conditional=lib.primary(2,exclude=("high",))
        self.assertNotEqual(second,"high");self.assertNotIn("high",conditional)
        self.assertAlmostEqual(sum(conditional.values()),1.)
        tied=Library(2)
        for name in ("a","b"):tied.add(name,name,{},dict(score=.2,mean_feterm=100))
        self.assertEqual(tied.primary(2)[1],{"a":.5,"b":.5})

    def test_invalid_parent_is_not_cached(self):
        class BadParent(FakeClient):
            def ask(self,key,role,task,data):
                if role=="parent":return dict(complementary=data["primary"]["name"],reason="invalid same parent")
                return super().ask(key,role,task,data)
        with self.tmp() as folder:
            r=Runner(self.cfg(),folder,7,"full",1,BadParent(),fake_eval)
            with self.assertRaises(ModelError):r.run()
            self.assertNotIn("g001_parent",r.state["actions"])
    def test_model_payload_error_is_not_candidate_repair(self):
        class Response:
            def raise_for_status(self):pass
            def json(self):return {"choices":[{"message":{"content":"invalid JSON"},"finish_reason":"stop"}]}
        with self.tmp() as folder,patch.dict("os.environ",{"BBOB_TEST_KEY":"test-value"}),patch("bbob_csm_agent.llm.requests.post",return_value=Response()) as post,patch("bbob_csm_agent.llm.time.sleep"):
            cfg=dict(self.cfg()["llm"],api_key_env="BBOB_TEST_KEY")
            client=Client(cfg,Path(folder),cognitive_state=False)
            with self.assertRaises(ModelError) as raised:client.ask("key","mutation_code",{},dict(strategy={}))
            self.assertFalse(raised.exception.retryable)
            log=read_json(next(Path(folder).glob('*.json')))
            self.assertNotIn("test-value",str(log));self.assertEqual(log["status"],"failed")
            self.assertEqual(post.call_count,3);self.assertEqual(len(list(Path(folder).glob("*.json"))),3)
    def test_response_envelope_preserves_source_and_rejects_incomplete_json(self):
        import json
        source="def optimize(problem, seed):\n    return problem.best_x\n"
        value=dict(name="test",code=source)
        self.assertEqual(parse_response("```json\n"+json.dumps(value)+"\n```"),value)
        self.assertEqual(parse_response(json.dumps(value)),value)
        self.assertEqual(parse_response(json.dumps(value)[:-1]),value)
        for broken in ('{"code": "incomplete', '{"code": "x', '{"code":{"x":1', 'thinking </think>{"code":"x"}'):
            with self.assertRaises(ValueError):parse_response(broken)

    def test_response_retry_preserves_evidence_adds_format_feedback_and_logs_attempts(self):
        class Response:
            def __init__(self,text):self.text=text
            def raise_for_status(self):pass
            def json(self):return {"choices":[{"message":{"content":self.text},"finish_reason":"stop"}]}
        valid='{"idea":"sampling","mechanisms":["random"],"limitations":[]}'
        with self.tmp() as folder,patch.dict("os.environ",{"BBOB_TEST_KEY":"test-value"}),patch("bbob_csm_agent.llm.time.sleep"),patch("bbob_csm_agent.llm.requests.post",side_effect=[Response("bad"),Response(valid)]) as post:
            cfg=dict(self.cfg()["llm"],api_key_env="BBOB_TEST_KEY")
            self.assertEqual(Client(cfg,Path(folder)).ask("key","profile",{},dict(source="test source")),parse_response(valid))
            first=post.call_args_list[0].kwargs["json"]["messages"];second=post.call_args_list[1].kwargs["json"]["messages"]
            self.assertEqual(len(first),2);self.assertEqual(len(second),2)
            self.assertEqual(first[0],second[0]);self.assertTrue(second[1]["content"].startswith(first[1]["content"]))
            self.assertIn("Output correction",second[1]["content"])
            logs=[read_json(p) for p in Path(folder).glob("*.json")]
            self.assertEqual(sorted(x["status"] for x in logs),["failed","received"])

    def test_evidence_is_compact_without_changing_raw_records(self):
        l=Library(3);perf=dict(score=1.,mean_endpoint_error=.1,trials=15,target_hits=3,mean_feterm=100,
            ert_by_target=[dict(target=.1,ert=100)],records=[dict(instance=1,seed=1,endpoint_error=.1,feterm=100,status="ok",trace=[[1,10],[100,.1]],best=12.)])
        l.add("a","a",{},perf);r=l.records()[0]
        self.assertEqual(r["performance"],dict(score=1.,mean_evaluations=100,target_fraction=.2,rank=1))
        self.assertIn("trace",l.R["a"]["performance"]["records"][0])
        self.assertEqual(l.R["a"]["performance"],perf)
        self.assertEqual(l.evidence(dict(name="retired",profile={},performance=perf))["performance"],{k:v for k,v in r["performance"].items() if k!="rank"})

    def test_missing_fields_are_retried_within_one_request(self):
        import json
        class Response:
            def __init__(self,value):self.value=value
            def raise_for_status(self):pass
            def json(self):return dict(choices=[dict(message=dict(content=json.dumps(self.value)),finish_reason="stop")])
        good=dict(idea="sampling",mechanisms=["uniform"],limitations=[])
        with self.tmp() as folder,patch.dict("os.environ",{"BBOB_TEST_KEY":"test-value"}),patch("bbob_csm_agent.llm.time.sleep"),patch("bbob_csm_agent.llm.requests.post",side_effect=[Response(dict(idea="missing fields")),Response(good)]) as post:
            cfg=dict(self.cfg()["llm"],api_key_env="BBOB_TEST_KEY")
            self.assertEqual(Client(cfg,Path(folder)).ask("key","profile",{},dict(source="test source")),good)
            self.assertEqual(post.call_count,2)
            self.assertIn("mechanisms",post.call_args.kwargs["json"]["messages"][1]["content"])

    def test_invalid_parent_is_retried_without_discarding_other_actions(self):
        import json
        class Response:
            def __init__(self,parent):self.parent=parent
            def raise_for_status(self):pass
            def json(self):return dict(choices=[dict(message=dict(content=json.dumps(dict(complementary=self.parent,reason="a and b have compatible mechanisms"))),finish_reason="stop")])
        with self.tmp() as folder,patch.dict("os.environ",{"BBOB_TEST_KEY":"test-value"}),patch("bbob_csm_agent.llm.time.sleep"),patch("bbob_csm_agent.llm.requests.post",side_effect=[Response("a"),Response("b")]) as post:
            cfg=dict(self.cfg()["llm"],api_key_env="BBOB_TEST_KEY")
            value=Client(cfg,Path(folder)).ask("key","parent",{},dict(primary=dict(name="a"),library=[dict(name="b")],catalog=dict(a="mechanism A",b="mechanism B"),experience="e",guidance={}))
            self.assertEqual(value["complementary"],"b");self.assertEqual(post.call_count,2)

    def test_first_failed_evaluation_stops_candidate_without_incomplete_score(self):
        c=read_json(ROOT/"config/experiment.json");seen=[]
        def failed(source,*args):
            seen.append(args);return dict(status="failed",error="unstable update",feterm=7,source_sha256=digest(source))
        with self.tmp() as folder:
            r=Runner(c,folder,7,"full",1,FakeClient(),failed)
            from bbob_csm_agent.benchmark import ScreeningError
            with self.assertRaises(ScreeningError):r.screen("candidate",SEEDS["random_search"])
            self.assertEqual(len(seen),1);self.assertEqual(len(r.state["trials"]),1)
            self.assertEqual(r.state["accounting"]["recorded_search_fes"],7)

    def test_compile_errors_are_detected_before_evaluation(self):
        with self.assertRaises(SyntaxError):validate("return 1\ndef optimize(problem, seed):return problem.best_x\n")

    def test_json_checkpoint_retries_a_temporary_windows_replace_conflict(self):
        import os
        with self.tmp() as folder:
            path=Path(folder)/"state.json"
            replace=os.replace;calls=[]
            def transient(source,destination):
                calls.append((source,destination))
                if len(calls)==1:raise PermissionError("temporary sharing conflict")
                return replace(source,destination)
            with patch("bbob_csm_agent.storage.os.replace",side_effect=transient),patch("bbob_csm_agent.storage.time.sleep"):
                write_json(path,{"value":1})
            self.assertEqual(len(calls),2)
            self.assertEqual(read_json(path),{"value":1})
            self.assertEqual(list(Path(folder).glob("*.part")),[])
    def test_budget_counters_and_best_are_read_only(self):
        import cocoex
        p=Problem(cocoex.BareProblem("bbob",1,10,1),2);p.evaluate([0.]*10)
        for k in ("nfe","remaining","best_y","dimension"):
            with self.assertRaises(AttributeError):setattr(p,k,0)
        original=p.best_x.copy();p.best_x[:]=123
        self.assertEqual(p.best_x.tolist(),original.tolist())
    def test_candidate_helpers_allowed_without_exposing_benchmark_internals(self):
        validate("class Solver:\n    def _step(self):return 1\n    def run(self):return self._step()\ndef optimize(problem, seed):return problem.best_x\n")
        for expression in ("problem._fn", "problem._optimum", "np.__dict__", "problem.__class__"):
            with self.assertRaises(ValueError):validate("def optimize(problem, seed):return "+expression)
        with self.assertRaises(ValueError):
            validate("class Solver:\n    def run(self):return self._unknown()\ndef optimize(problem, seed):return problem.best_x\n")

    def test_repair_prompt_is_the_same_technical_contract_for_both_variants(self):
        import json
        repair=dict(error="array shape failure",failed_source="previous_source",failed_trials=[])
        reference=None
        for variant in (True,False):
            for role in ("crossover_code","mutation_code","greedy_code"):
                prompt=request(role,dict(name="TASK_SENTINEL",screening="SCORE_SENTINEL"),dict(repair=repair),cognitive_state=variant)
                if reference is None:reference=prompt
                self.assertEqual(prompt,reference)
                system,text=prompt;text=system+text
                self.assertIn("Correct repair.failed_source",text)
                self.assertIn("Do not optimize solution quality or execution speed",text)
                self.assertIn("Make only changes necessary",text)
                self.assertNotIn("higher task scores",text)
                self.assertNotIn("TASK_SENTINEL",text);self.assertNotIn("SCORE_SENTINEL",text)
                payload=json.loads(text.split("Input JSON:\n",1)[1])
                self.assertEqual(payload,{"evidence":{"repair":repair}})
        for extra in ("strategy","experience","guidance","library","parents","current_best"):
            with self.assertRaises(ValueError):request("mutation_code",{},{"repair":repair,extra:{}})
        bad=copy.deepcopy(repair);bad["failed_trials"]=[dict(error="bad",instance=1,endpoint_error=.1)]
        with self.assertRaises(ValueError):request("mutation_code",{},dict(repair=bad))

    def test_actual_repair_messages_exclude_task_strategy_and_state(self):
        import json
        class Response:
            def raise_for_status(self):pass
            def json(self):return dict(choices=[dict(message=dict(content=json.dumps(dict(name="fixed",code=SEEDS["random_search"]))),finish_reason="stop")])
        repair=dict(failed_source="def optimize(problem, seed): return missing_variable",error="NameError",failed_trials=[])
        messages=[]
        for full in (True,False):
            with self.tmp() as folder,patch.dict("os.environ",{"BBOB_TEST_KEY":"test-value"}),patch("bbob_csm_agent.llm.requests.post",return_value=Response()) as post:
                client=Client(dict(self.cfg()["llm"],api_key_env="BBOB_TEST_KEY"),Path(folder),cognitive_state=full)
                client.ask("g001_mutation_code1","mutation_code",dict(name="TASK_SENTINEL",screening="SCORE_SENTINEL"),dict(repair=repair))
                sent=post.call_args.kwargs["json"]["messages"];messages.append(sent)
                self.assertEqual(len(sent),2)
                payload=json.loads(sent[1]["content"].split("Input JSON:\n",1)[1])
                self.assertEqual(payload,{"evidence":{"repair":repair}})
                self.assertNotIn("TASK_SENTINEL",str(sent));self.assertNotIn("SCORE_SENTINEL",str(sent))
                log=read_json(next((Path(folder)/"g001/requests").glob("*.json")))
                self.assertEqual(log["user"],sent[1]["content"])
        self.assertEqual(messages[0],messages[1])

    def test_runner_repair_call_has_no_task_or_design_context(self):
        class BrokenClient(FakeClient):
            def ask(self,key,role,task,data):
                if "repair" in data:
                    if task!={} or set(data)!={"repair"}:raise AssertionError("Repair received design context")
                    request(role,task,data,cognitive_state=self.full)
                if role=="mutation_code" and key.endswith("code0"):
                    self.calls.append((role,copy.deepcopy(data)))
                    return dict(name="broken",code="def optimize(problem, seed): return missing_variable")
                return super().ask(key,role,task,data)
        def evaluator(source,*args):
            if "missing_variable" in source:
                return dict(status="failed",error="NameError",feterm=0,source_sha256=digest(source),instance=1,seed=4201,endpoint_error=100)
            return fake_eval(source,*args)
        for variant in ("full","no_state"):
            with self.tmp() as folder:
                client=BrokenClient();client.full=variant=="full"
                runner=Runner(self.cfg(),folder,7,variant,1,client,evaluator);runner.run()
                repairs=[data for _,data in client.calls if "repair" in data]
                self.assertEqual(len(repairs),1)
                self.assertEqual(repairs[0]["repair"]["failed_trials"],[{"error":"NameError"}])

    def test_unchanged_failed_repair_is_not_evaluated_twice(self):
        source="def optimize(problem, seed):\n    return missing_variable\n"
        class SameRepair(FakeClient):
            def ask(self,key,role,task,data):
                if role=="crossover_code":
                    self.calls.append((role,copy.deepcopy(data)))
                    return dict(name="broken",code=source)
                return super().ask(key,role,task,data)
        seen=[]
        def reject_bad(code,*args):
            if code==source:
                seen.append(code)
                return dict(status="failed",error="NameError",source_sha256=digest(code),feterm=0,max_fes=10,remaining=10,candidate_traceback=[dict(line=2,function="optimize",source_line="return missing_variable")])
            return fake_eval(code,*args)
        with self.tmp() as folder:
            client=SameRepair();r=Runner(self.cfg(),folder,7,"full",1,client,reject_bad);r.run()
            self.assertEqual(len(seen),1)
            repair=next(data["repair"] for role,data in client.calls if role=="crossover_code" and "repair" in data)
            self.assertEqual(set(repair["failed_trials"][0]),{"error","candidate_traceback"})
            self.assertEqual(repair["failed_trials"][0]["candidate_traceback"][0]["line"],2)
            self.assertIn("unchanged",r.state["history"][0]["paths"][0]["error"])

    def test_repair_limit_cannot_exceed_one(self):
        for count in (0,1):
            c=self.cfg();c["code_repairs"]=count;validate_config(c)
        for count in (-1,2,3,True):
            c=self.cfg();c["code_repairs"]=count
            with self.assertRaises(ValueError):validate_config(c)

    def test_local_repair_accepts_scalar_index_fix_but_rejects_retuning(self):
        from bbob_csm_agent.runner import validate_repair,CandidateError
        source="def optimize(problem, seed):\n    span=problem.upper-problem.lower\n    coord=0\n    step=min(span[coord], span)\n    return problem.best_x\n"
        failure=dict(failed_source=source,error="ValueError: ambiguous array",failed_trials=[dict(candidate_traceback=[dict(line=4)])])
        validate_repair(source.replace("min(span[coord], span)","min(span[coord], span[coord])"),failure)
        with self.assertRaises(CandidateError):
            validate_repair(source.replace("min(span[coord], span)","min(span[coord], 0.5)"),failure)

    def test_local_repair_rejects_completion_and_unrelated_changes(self):
        from bbob_csm_agent.runner import validate_repair,CandidateError
        source="def optimize(problem, seed):\n    x=problem.best_x\n    return x\n"
        failure=dict(failed_source=source,error="returned before target or FE budget",failed_trials=[])
        completion="def optimize(problem, seed):\n    while problem.remaining:problem.evaluate(problem.lower)\n    return problem.best_x\n"
        with self.assertRaises(CandidateError):validate_repair(completion,failure)
        failure["failed_trials"]=[dict(candidate_traceback=[dict(line=2)])]
        with self.assertRaises(CandidateError):validate_repair(completion,failure)
        with self.assertRaises(CandidateError):validate_repair(source.replace("return x","return problem.best_x"),failure)
        with self.assertRaises(CandidateError):validate_repair(source.replace("    x=", "    missing=0\n    x="),failure)

    def test_local_syntax_repair_does_not_add_missing_operations(self):
        from bbob_csm_agent.runner import validate_repair,CandidateError
        source="def optimize(problem, seed)\n    return problem.best_x\n"
        failure=dict(failed_source=source,error="expected colon at line 1",failed_trials=[])
        validate_repair(source.replace("seed)","seed):"),failure)
        with self.assertRaises(CandidateError):
            validate_repair("def optimize(problem, seed):\n    return problem.evaluate(problem.lower)\n",failure)

    def test_repair_completion_is_rejected_before_second_evaluation_in_both_groups(self):
        source="def optimize(problem, seed):\n    return problem.lower\n"
        class CompletingRepair(FakeClient):
            def ask(self,key,role,task,data):
                if role=="mutation_code":
                    self.calls.append((role,copy.deepcopy(data)))
                    return dict(name="incomplete",code=SEEDS["random_search"] if "repair" in data else source)
                return super().ask(key,role,task,data)
        for variant in ("full","no_state"):
            with self.tmp() as folder:
                seen=[]
                def evaluator(code,*args):
                    seen.append(code)
                    if code==source:return dict(status="failed",error="Optimizer returned before target or FE budget",source_sha256=digest(code),feterm=0)
                    return fake_eval(code,*args)
                r=Runner(self.cfg(),folder,7,variant,1,CompletingRepair(),evaluator);r.run()
                result=r.state["history"][0]["paths"][1]
                self.assertEqual(result["status"],"failed_candidate");self.assertFalse(result["accepted"])
                self.assertIn("reported error location",result["error"])
                self.assertEqual(seen.count(source),1)
                self.assertFalse(any(k.startswith("g001_mutation_attempt1") for k in r.state["trials"]))

    def test_twice_failed_mutation_preserves_library_and_continues_to_greedy(self):
        class BrokenMutation(FakeClient):
            def ask(self,key,role,task,data):
                if role=="mutation_code":
                    self.calls.append((role,copy.deepcopy(data)))
                    return dict(name="broken",code="def optimize(problem, seed):\n    return missing_variable\n# "+key)
                return super().ask(key,role,task,data)
        def evaluator(source,*args):
            if "missing_variable" in source:return dict(status="failed",error="NameError",source_sha256=digest(source),feterm=0)
            return fake_eval(source,*args)
        for variant in ("full","no_state"):
            with self.tmp() as folder:
                client=BrokenMutation();r=Runner(self.cfg(),folder,7,variant,1,client,evaluator);r.run()
                paths=r.state["history"][0]["paths"]
                self.assertEqual([x["path"] for x in paths],["crossover","mutation","greedy"])
                self.assertEqual(len([role for role,_ in client.calls if role=="mutation_code"]),2)
                self.assertEqual(paths[1]["status"],"failed_candidate");self.assertFalse(paths[1]["accepted"])
                greedy=next(data for role,data in client.calls if role=="greedy_code")
                self.assertEqual(greedy["current_best"]["source"],paths[0]["source"])
                self.assertFalse(any("broken" in name for name in r.lib.P))
                self.assertFalse(any("broken" in x["name"] for x in r.lib.E))
                self.assertEqual(len(r.state["history"]),1)

    def test_evaluator_system_error_is_not_repaired_as_candidate_failure(self):
        def broken(source,*args):
            if "measured_fake_score=" in source:raise ValueError("evaluation infrastructure fault")
            return fake_eval(source,*args)
        with self.tmp() as folder:
            client=FakeClient();r=Runner(self.cfg(),folder,7,"full",1,client,broken)
            with self.assertRaisesRegex(ValueError,"infrastructure fault"):r.run()
            self.assertEqual(len([role for role,_ in client.calls if role=="crossover_code"]),1)
            self.assertEqual(r.state["history"],[])
            self.assertEqual(r.state["pending"]["paths"],[])

    def test_interrupted_repair_restarts_from_complete_generation(self):
        class InvalidSource(FakeClient):
            def __init__(self):super().__init__();self.interrupt=True
            def ask(self,key,role,task,data):
                if role=="crossover_code" and key.endswith("code0"):
                    self.calls.append((role,copy.deepcopy(data)))
                    return dict(name="broken",code="def optimize(problem, seed):\n    return (\n")
                if role=="crossover_code" and key.endswith("code1") and self.interrupt:
                    self.interrupt=False;raise RuntimeError("response interrupted")
                return super().ask(key,role,task,data)
        with self.tmp() as folder:
            client=InvalidSource();c=self.cfg();r=Runner(c,folder,7,"full",1,client,fake_eval)
            with self.assertRaisesRegex(RuntimeError,"response interrupted"):r.run()
            Runner(c,folder,7,"full",1,client,fake_eval).run()
            original=[data for role,data in client.calls if role=="crossover_code" and "repair" not in data]
            self.assertEqual(len(original),2)
            self.assertEqual(len(read_json(Path(folder)/"state.json")["history"]),1)

    def test_single_case_entry_loads_batch_checkpoint_and_initialization(self):
        import sys
        from bbob_csm_agent.cli import main as cli_main
        with self.tmp() as folder:
            root=Path(folder);case=root/"f007";target=case/"full"/"repeat_01"
            payload=dict(shared="unchanged")
            write_json(case/"initialization"/"initialization.json",payload)
            with patch.object(sys,"argv",["main.py","search","--function","7","--variant","full","--run-dir",str(target),"--generations","1"]),patch("bbob_csm_agent.cli.Runner") as constructor:
                cli_main()
            self.assertEqual(constructor.call_args.kwargs["initialization"],payload)
            self.assertEqual(constructor.call_args.args[1],target)
            constructor.return_value.run.assert_called_once_with(1)

    def test_incomplete_generation_logs_deleted_and_complete_history_preserved(self):
        with self.tmp() as folder:
            folder=Path(folder);c=self.cfg();c["generations"]=2
            r=Runner(c,folder,7,"full",1,FakeClient(),fake_eval);r.run(1)
            history=copy.deepcopy(r.state["history"])
            kept=folder/"generations/g001/requests/valid.json";write_json(kept,{"keep":True})
            dropped=folder/"generations/g002/requests/error.json";write_json(dropped,{"drop":True})
            client=FakeClient(stop_profile=True);r=Runner(c,folder,7,"full",1,client,fake_eval)
            with self.assertRaises(RuntimeError):r.run(2)
            r.restore_complete()
            self.assertFalse(dropped.parent.parent.exists());self.assertTrue(kept.exists())
            self.assertEqual(r.state["history"],history)
            self.assertFalse(any(k.startswith("g002_") for k in r.state["actions"]))
            self.assertFalse(any(k.startswith("g002_") for k in r.state["trials"]))
            Runner(c,folder,7,"full",1,FakeClient(),fake_eval).run(2)
            final=read_json(folder/"state.json")
            self.assertEqual([h["generation"] for h in final["history"]],[1,2])
            self.assertEqual(final["history"][0],history[0])
            self.assertFalse((folder/"events.jsonl").exists())

    def test_recycle_preserves_unrelated_paths_and_rejects_outside_targets(self):
        from bbob_csm_agent.storage import recycle
        with self.tmp() as folder:
            root=Path(folder);active=root/"active";active.mkdir()
            keep=root/"keep.json";write_json(keep,{"keep":True})
            target=active/"unfinished";write_json(target/"request.json",{"unfinished":True})
            with self.assertRaises(ValueError):recycle(keep,active)
            with self.assertRaises(ValueError):recycle(active,active)
            recycle(target,active)
            self.assertFalse(target.exists());self.assertEqual(read_json(keep),{"keep":True})

    def test_requests_are_standalone_json_without_stage_narration(self):
        import json
        for variant in (True,False):
            roles=INPUT_FIELDS if variant else ABLATION_FIELDS
            for role in roles:
                system,text=request(role,{"name":"Sphere"},sample_evidence(role,variant),cognitive_state=variant);text=system+text
                for term in ("Stage 0","Stage 1","Stage 2","next stage","previous stage","will receive"):
                    self.assertNotIn(term,text)
                payload=json.loads(text.split("Input JSON:\n",1)[1])
                if role=="diagnosis":self.assertEqual(payload["task"],{"name":"Sphere"})
                else:self.assertNotIn("task",payload)
                expected=sample_evidence(role,variant)
                if role=="diagnosis":
                    for key in ("library","eliminated"):
                        for row in expected[key]:
                            row["profile"]["mechanisms"]=[dict(index=str(i),behavior=behavior) for i,behavior in enumerate(row["profile"]["mechanisms"])]
                self.assertEqual(payload["evidence"],expected)

    def test_request_logs_for_discarded_generation_are_removed(self):
        import json
        class Response:
            def raise_for_status(self):pass
            def json(self):return {"choices":[{"message":{"content":'{"idea":"sampling","mechanisms":["random"],"limitations":[]}'},"finish_reason":"stop"}]}
        with self.tmp() as folder,patch.dict("os.environ",{"BBOB_TEST_KEY":"test-value"}),patch("bbob_csm_agent.llm.requests.post",return_value=Response()):
            folder=Path(folder);c=self.cfg()
            r=Runner(c,folder,7,"full",1,FakeClient(),fake_eval);r.initialize();r.checkpoint()
            client=Client(dict(c["llm"],api_key_env="BBOB_TEST_KEY"),folder/"generations")
            client.ask("g001_profile","profile",{},dict(source="test source"))
            self.assertEqual(len(list((folder/"generations/g001/requests").glob("*.json"))),1)
            r.state["pending"]={"generation":1,"paths":[]};r.save();r.restore_complete()
            self.assertFalse((folder/"generations/g001").exists())
            self.assertEqual(r.state["history"],[])

    def test_suite_retries_only_after_discarding_partial_generation(self):
        from bbob_csm_agent.suite import search_series
        from concurrent.futures import Future
        initial=Future();initial.set_result({})
        calls=[]
        class Stub:
            failed=False
            def __init__(self,*args,**kwargs):pass
            def run(self,generations):
                calls.append("run")
                if not self.failed:
                    Stub.failed=True;raise ModelError("connection failure")
            def restore_complete(self):calls.append("discard")
        with self.tmp() as folder,patch("bbob_csm_agent.suite.Runner",Stub),patch("bbob_csm_agent.suite.time.sleep"):
            search_series(self.cfg(),folder,7,"full",initial,0)
        self.assertEqual(calls,["run","discard","run"])

    def test_monitor_uses_only_complete_scores_and_same_repeat_delta(self):
        from bbob_csm_agent.monitor import progress
        with self.tmp() as folder:
            folder=Path(folder);c=self.cfg();c["generations"]=30
            target=folder/"f007/full/repeat_01"
            write_json(target/"completed.json",dict(history=[dict(best_score=1.5)]))
            write_json(target/"state.json",dict(history=[dict(best_score=-8)],current_action="g002_mutation_code0"))
            first=progress(c,folder,True);self.assertEqual(first["rows"][0]["best_score"],1.5)
            write_json(target/"completed.json",dict(history=[dict(best_score=1.5),dict(best_score=1.)]))
            second=progress(c,folder,True)
            self.assertEqual(second["rows"][0]["improvement_since_previous"],-.5)
            self.assertEqual(second["rows"][0]["completed_generations"],2)
            self.assertEqual(len(second["rows"]),8)

    def test_thirty_generations_have_exactly_one_record_each(self):
        with self.tmp() as folder:
            c=self.cfg();c["generations"]=30
            r=Runner(c,folder,7,"no_state",1,FakeClient(),fake_eval);r.run(30)
            self.assertEqual([h["generation"] for h in r.state["history"]],list(range(1,31)))
            r.run(30)
            self.assertEqual(len(r.state["history"]),30)
            self.assertEqual(read_json(Path(folder)/"completed.json")["history"],r.state["history"])

    def test_score_order_is_shared_by_selection_admission_and_parent_weights(self):
        lib=Library(3)
        for name,score in (("best",.8),("worst",.2)):
            lib.add(name,name,{},dict(score=score,mean_feterm=100))
        self.assertEqual(lib.best(),"best");self.assertEqual(lib.worst(),"worst")
        self.assertFalse(lib.admit("greedy","equal","c",{},dict(score=.8,mean_feterm=100))["accepted"])
        self.assertTrue(lib.admit("greedy","better","d",{},dict(score=.9,mean_feterm=100))["accepted"])
        _,weights=lib.primary(1)
        self.assertGreater(weights["better"],weights["worst"])

    def test_fifteen_search_trials_and_mean_fe_are_evaluated(self):
        c=read_json(ROOT/"config/experiment.json")
        seen=[]
        def track(source,fid,dim,instance,seed,budget,timeout):
            seen.append((instance,seed));return fake_eval(source,fid,dim,instance,seed,budget,timeout)
        with self.tmp() as folder:
            runner=Runner(c,folder,7,"full",1,FakeClient(),track)
            performance=runner.screen("candidate",SEEDS["random_search"])
            self.assertEqual(len(seen),15);self.assertEqual(len(set(seen)),15)
            self.assertEqual(performance["trials"],15);self.assertEqual(performance["mean_feterm"],10000.)

    def test_fifteen_distinct_initial_optimizers(self):
        self.assertEqual(len(SEEDS),15)
        self.assertEqual(len({digest(code) for code in SEEDS.values()}),15)
        for code in SEEDS.values():validate(code)
    def test_initialization_reuse_is_case_specific_and_independent(self):
        with self.tmp() as folder:
            c=self.cfg();root=Path(folder)
            original=Runner(c,root/"initial",7,"full",1,FakeClient(),fake_eval);original.initialize()
            payload=dict(function_id=7,config=c,framework_sha256=original.state["identity"]["framework_sha256"],evaluation_sha256=initialization_signature(c),library=copy.deepcopy(original.lib.state()))
            def no_evaluation(*args):raise AssertionError("Shared initialization was evaluated again")
            for variant in ("full","no_state"):
                for repeat in (1,2,3):
                    r=Runner(c,root/variant/str(repeat),7,variant,repeat,FakeClient(),no_evaluation,initialization=payload)
                    r.initialize();self.assertTrue(r.state["initialization_reused"]);self.assertEqual(len(r.lib.P),15)
                    r.lib.P.pop(next(iter(r.lib.P)))
            self.assertEqual(len(payload["library"]["P"]),15)
            wrong=Runner(c,root/"wrong",12,"full",1,FakeClient(),no_evaluation,initialization=payload)
            with self.assertRaises(ValueError):wrong.initialize()
    def test_initialization_reuse_validates_raw_data_without_rewriting_provenance(self):
        with self.tmp() as folder:
            c=self.cfg();r=Runner(c,Path(folder)/"initial",7,"full",1,FakeClient(),fake_eval);r.initialize()
            payload=dict(function_id=7,config=c,framework_sha256="original-source-version",
                         evaluation_sha256=initialization_signature(c),library=copy.deepcopy(r.lib.state()))
            self.assertEqual(len(validate_initialization(c,payload,7).P),15)
            self.assertEqual(payload["framework_sha256"],"original-source-version")
            changed_model=copy.deepcopy(c)
            changed_model["llm"].update(temperature=.7,top_p=1.,max_tokens=8192)
            before=copy.deepcopy(payload)
            self.assertEqual(len(validate_initialization(changed_model,payload,7).P),15)
            self.assertEqual(payload,before)
            first=next(iter(payload["library"]["R"]))
            bad=copy.deepcopy(payload);bad["library"]["R"][first]["performance"]["score"]+=.1
            with self.assertRaises(ValueError):validate_initialization(c,bad,7)
            bad=copy.deepcopy(payload);bad["library"]["R"][first]["performance"]["records"][0]["seed"]+=1
            with self.assertRaises(ValueError):validate_initialization(c,bad,7)
            bad=copy.deepcopy(payload);bad["evaluation_sha256"]="different-evaluator"
            with self.assertRaises(ValueError):validate_initialization(c,bad,7)
            changed=copy.deepcopy(c);changed["screening_fes_per_dimension"]+=1
            self.assertNotEqual(initialization_signature(c),initialization_signature(changed))

    def test_concurrent_initialization_has_one_writer_and_one_evaluation_set(self):
        import threading
        from concurrent.futures import ThreadPoolExecutor
        from bbob_csm_agent.suite import prepare_initialization
        with self.tmp() as folder:
            c=self.cfg();constructed=[];evaluations=[];guard=threading.Lock()
            def evaluator(source,*args):
                with guard:evaluations.append(digest(source))
                return fake_eval(source,*args)
            def constructor(*args):
                with guard:constructed.append(1)
                return Runner(*args,client=FakeClient(),evaluator=evaluator)
            with patch("bbob_csm_agent.suite.Runner",side_effect=constructor),ThreadPoolExecutor(max_workers=2) as pool:
                futures=[pool.submit(prepare_initialization,c,folder,7) for _ in range(2)]
                payloads=[f.result(timeout=15) for f in futures]
            self.assertEqual(payloads[0],payloads[1]);self.assertEqual(len(constructed),1)
            self.assertEqual(len(evaluations),15)

    def test_profiles_are_source_facts_without_task_background_or_seed_labels(self):
        class RecordedProfiles(FakeClient):
            def __init__(self):super().__init__();self.initial_requests=[]
            def ask(self,key,role,task,data):
                if key.startswith("init_") and role=="profile":
                    self.initial_requests.append((copy.deepcopy(task),copy.deepcopy(data)))
                    return dict(idea="source facts",mechanisms=["source-backed mechanism"],limitations=[])
                return super().ask(key,role,task,data)
        with self.tmp() as folder:
            client=RecordedProfiles();runner=Runner(self.cfg(),folder,7,"full",1,client,fake_eval)
            runner.initialize();self.assertEqual(len(client.initial_requests),15)
            self.assertEqual({r[1]["source"] for r in client.initial_requests},{s for s in SEEDS.values()})
            self.assertTrue(all(r[0]=={} and set(r[1])=={"source"} for r in client.initial_requests))

    def test_rejected_candidates_do_not_request_descriptions(self):
        class RejectedClient(FakeClient):
            def ask(self,key,role,task,data):
                if role.endswith("code"):
                    self.calls.append((role,copy.deepcopy(data)))
                    return dict(name="duplicate",code=SEEDS["random_search"])
                if role=="profile" and not key.startswith("init_"):raise AssertionError("Rejected candidate must not request a description")
                return super().ask(key,role,task,data)
        with self.tmp() as folder:
            client=RejectedClient();r=Runner(self.cfg(),folder,7,"full",1,client,fake_eval);r.run()
            self.assertFalse(any(x["accepted"] for x in r.state["history"][0]["paths"]))
            self.assertNotIn("profile",[role for role,_ in client.calls])
            self.assertEqual(len(r.lib.P),15);self.assertEqual(r.lib.E,[])

    def test_monitor_does_not_compare_framework_versions_or_show_paused_action(self):
        from bbob_csm_agent.monitor import progress
        with self.tmp() as folder:
            root=Path(folder);c=self.cfg();run=root/"f007/full/repeat_01"
            write_json(run/"completed.json",dict(identity=dict(framework_sha256="old"),history=[dict(best_score=.1)]))
            write_json(run/"state.json",dict(current_action="g002_diagnosis"))
            write_json(root/"suite_status_full.json",dict(series={"f007_full":dict(status="paused_by_user",error=None)}))
            first=progress(c,root,True)
            self.assertIsNone(first["rows"][0]["current_action"])
            write_json(run/"completed.json",dict(identity=dict(framework_sha256="new"),history=[dict(best_score=.2)]))
            second=progress(c,root,True)
            self.assertIsNone(second["rows"][0]["improvement_since_previous"])
            self.assertEqual(second["rows"][0]["framework_sha256"],"new")

    def test_variant_suites_have_independent_locks_and_status(self):
        from concurrent.futures import ThreadPoolExecutor
        import threading
        from bbob_csm_agent.suite import run_suite
        from bbob_csm_agent.monitor import progress
        with self.tmp() as folder:
            root=Path(folder);c=self.cfg();c['functions']=[7]
            started={v:threading.Event() for v in ('full','no_state')}
            release=threading.Event()
            def series(config,path,fid,variant,initial,generations,on_status):
                initial.result()
                on_status(fid,variant,dict(status='running',repeat=1,error=None))
                started[variant].set()
                if not release.wait(10):raise RuntimeError('Concurrent suite test timed out')
            with patch('bbob_csm_agent.suite.prepare_initialization',return_value={}),patch('bbob_csm_agent.suite.search_series',side_effect=series),ThreadPoolExecutor(max_workers=2) as pool:
                futures=[pool.submit(run_suite,c,root,1,v) for v in started]
                try:
                    self.assertTrue(all(e.wait(5) for e in started.values()))
                    for v in started:
                        self.assertEqual(read_json(root/f'launch_{v}.json')['variant'],v)
                        self.assertEqual(set(read_json(root/f'suite_status_{v}.json')['series']),{f'f007_{v}'})
                        with self.assertRaises((RuntimeError,OSError)):run_suite(c,root,1,v)
                    snapshot=progress(c,root)
                    self.assertEqual([r['status'] for r in snapshot['rows']],['running','running'])
                finally:release.set()
                for f in futures:f.result(timeout=10)
            self.assertEqual([r['status'] for r in progress(c,root)['rows']],['complete','complete'])
            self.assertFalse((root/'suite_status.json').exists())
            self.assertFalse((root/'launch.json').exists())

    def test_prepared_initialization_is_read_only_when_reused(self):
        from bbob_csm_agent.suite import prepare_initialization
        with self.tmp() as folder:
            root=Path(folder);c=self.cfg();initial=root/'f007/initialization'
            r=Runner(c,initial,7,'full',1,FakeClient(),fake_eval);r.initialize()
            payload=dict(function_id=7,config=c,framework_sha256=r.state['identity']['framework_sha256'],evaluation_sha256=initialization_signature(c),library=r.lib.state())
            write_json(initial/'initialization.json',payload)
            before={p.name:p.read_bytes() for p in initial.iterdir() if p.is_file()}
            with patch('bbob_csm_agent.suite.write_json',side_effect=AssertionError('Shared initialization must not be written')),patch('bbob_csm_agent.runner.write_json',side_effect=AssertionError('Shared initialization must not be written')):
                loaded=prepare_initialization(c,root,7)
            self.assertEqual(loaded,payload)
            self.assertEqual(before,{p.name:p.read_bytes() for p in initial.iterdir() if p.is_file()})

    def test_suite_stops_at_generation_one_before_repeat_two(self):
        from bbob_csm_agent.suite import search_series
        from concurrent.futures import Future
        with self.tmp() as folder:
            c=self.cfg();c["generations"]=30
            init=Future();init.set_result({"shared":True})
            calls=[]
            class Stub:
                def __init__(self,config,path,fid,variant,repeat,initialization):calls.append((fid,variant,repeat,initialization))
                def run(self,generations):calls.append(("limit",generations))
            with patch("bbob_csm_agent.suite.Runner",Stub):search_series(c,folder,7,"full",init,1)
            self.assertEqual([x[2] for x in calls if len(x)==4],[1])
            calls.clear()
            with patch("bbob_csm_agent.suite.Runner",Stub):search_series(c,folder,7,"full",init,30)
            self.assertEqual([x[2] for x in calls if len(x)==4],list(range(1,c["search_repeats"]+1)))


    def test_task_background_is_absent_at_client_boundary_except_diagnosis(self):
        class CapturedClient(FakeClient):
            def ask(client,key,role,task,data):
                if role=="diagnosis":
                    self.assertIn("background",task)
                    self.assertTrue(all(set(row)=={"name","profile","performance"} for row in data["library"]))
                else:self.assertEqual(task,{})
                return super().ask(key,role,task,data)
        for variant in ("full","no_state"):
            with self.tmp() as folder:
                r=Runner(self.cfg(),folder,15,variant,1,CapturedClient(),fake_eval);r.run()
                a,b=r.state["history"][0]["selection"]["parents"]
                self.assertNotEqual(a,b)
                if variant=="no_state":self.assertNotIn("g001_parent",r.state["actions"])

    def test_required_diagnosis_template_lists_actual_eligible_names(self):
        import json
        data=sample_evidence("diagnosis")
        data["library"]=[dict(name=n,profile=dict(idea="implemented",mechanisms=["source fact"],limitations=[])) for n in SEEDS]
        _,text=request("diagnosis",{},data)
        template=json.loads(text.split("Required JSON structure (replace placeholders with substantive content):\n",1)[1].split("\nInput JSON:",1)[0])
        self.assertEqual(set(template["catalog"]),set(SEEDS))
        self.assertEqual(set(template),set(OUTPUTS["diagnosis"]))
        self.assertNotIn("<each current library name>",text)
        self.assertEqual(request("profile",{},dict(source="source")),
                         request("profile",{},dict(source="source"),cognitive_state=False))

    def test_cognitive_catalog_is_complete_and_identity_mapping_stays_out_of_ablation(self):
        from bbob_csm_agent.llm import check_reply
        evidence=sample_evidence("diagnosis");reply=FakeClient().ask("key","diagnosis",{},evidence)
        check_reply("diagnosis",reply,evidence)
        for catalog in ({},{"unknown":"invented mechanism"}):
            with self.assertRaises(ValueError):check_reply("diagnosis",dict(reply,catalog=catalog),evidence)
        for variant in ("full","no_state"):
            with self.tmp() as folder:
                client=FakeClient();r=Runner(self.cfg(),folder,7,variant,1,client,fake_eval);r.run()
                cross=next(data for role,data in client.calls if role=="crossover_strategy")
                expected={"name","source","profile"} if variant=="full" else {"source"}
                self.assertTrue(all(set(p)==expected for p in cross["parents"]))
                if variant=="full":
                    parent=next(data for role,data in client.calls if role=="parent")
                    self.assertEqual(set(parent["catalog"]),set(r.state["actions"]["g001_diagnosis"]["catalog"]))
                else:
                    for role,data in client.calls:
                        self.assertNotIn("catalog",data)
        with self.assertRaisesRegex(ValueError,"Duplicate JSON field"):
            parse_response('{"experience":"one","experience":"two"}')

    def test_diagnosis_rejects_unknown_evidence_and_mixed_fact_fields(self):
        from bbob_csm_agent.llm import check_reply
        evidence=sample_evidence("diagnosis")
        reply=FakeClient().ask("key","diagnosis",{},evidence)
        for bad in ("invented_algorithm", "no supplied measurements"):
            value=copy.deepcopy(reply);value["mechanism_integration"]["evidence"]={bad:["0"]}
            with self.assertRaisesRegex(ValueError,"mechanisms index strings"):
                check_reply("diagnosis",value,evidence)
        for key in ("experience","catalog"):
            value=copy.deepcopy(reply)
            if key=="experience":value[key]="facts mixed with claims"
            else:value[key]["b"]="facts mixed with claims"
            with self.assertRaises(ValueError):check_reply("diagnosis",value,evidence)
        evidence["eliminated"]=[dict(name="replaced",profile=dict(mechanisms=["preserved replaced behavior"]))]
        reply["mechanism_integration"]["evidence"]={"replaced":["0"]}
        check_reply("diagnosis",reply,evidence)

    def test_grounded_diagnosis_rejects_changed_task_and_invalid_fact_references(self):
        from bbob_csm_agent.llm import check_reply
        data=sample_evidence("diagnosis")
        data["library"].append(dict(name="c",profile=dict(idea="other behavior",mechanisms=["step rule"],limitations=[]),performance=dict(score=.2,mean_feterm=100)))
        task={k:"supplied "+k for k in TASK_CONTEXT_FIELDS}
        value=FakeClient().ask("key","diagnosis",task,data)
        check_reply("diagnosis",value,data,task)
        for edit in ("task","mechanism","unknown_fact"):
            bad=copy.deepcopy(value)
            if edit=="task":bad["experience"]["task_context"]["background"]="inferred landscape"
            elif edit=="mechanism":bad["catalog"]["b"]=["99"]
            else:bad["experience"]["observations"]=[["c","unknown"]]
            with self.assertRaises(ValueError):check_reply("diagnosis",bad,data,task)
        data["library"][1]["performance"]["score"]=.1
        check_reply("diagnosis",value,data,task)

    def test_actual_full_task_context_reaches_both_implementations_and_greedy(self):
        from bbob_csm_agent.llm import check_reply
        with self.tmp() as folder:
            r=Runner(self.cfg(),folder,15,"full",1,FakeClient(),fake_eval);r.run()
            context={k:r.task[k] for k in TASK_CONTEXT_FIELDS}
            for role,data in r.client.calls:
                if role in ("crossover_strategy","mutation_strategy","greedy_code"):
                    self.assertEqual(data["experience"]["task_context"],context)
                elif role in ("crossover_code","mutation_code"):
                    self.assertEqual(data["strategy"]["task_context"],context)
            data=sample_evidence("mutation_strategy")
            value=FakeClient().ask("key","mutation_strategy",{},data)
            value["task_context"]=data["experience"]["task_context"]
            with self.assertRaisesRegex(ValueError,"extra: task_context"):
                check_reply("mutation_strategy",value,data)

    def test_fact_references_are_resolved_from_the_diagnosed_snapshot(self):
        with self.tmp() as folder:
            r=Runner(self.cfg(),folder,7,"full",1,FakeClient(),fake_eval);r.run()
            diagnosis=r.state["actions"]["g001_diagnosis"]
            self.assertEqual(diagnosis["catalog"]["random_search"],["0"])
            for role,data in r.client.calls:
                if role=="parent":self.assertEqual(data["catalog"]["random_search"],["sampling"])
                if role in ("parent","crossover_strategy","mutation_strategy","greedy_code"):
                    self.assertEqual(set(data["experience"]),{"task_context"})
                    self.assertEqual(data["guidance"]["evidence"],{"random_search":["sampling"]})
                    self.assertEqual(set(data["guidance"]),{"evidence","hypothesis","direction"})

    def test_diagnostic_indices_are_explicit_and_pair_reason_allows_normal_wording(self):
        import json
        from bbob_csm_agent.llm import check_reply
        data=sample_evidence("diagnosis")
        _,user=request("diagnosis",{},data)
        model_data=json.loads(user.split("Input JSON:\n",1)[1])["evidence"]
        self.assertEqual(model_data["library"][0]["profile"]["mechanisms"],[dict(index="0",behavior="sampling")])
        self.assertEqual(data["library"][0]["profile"]["mechanisms"],["sampling"])
        pair=sample_evidence("parent")
        check_reply("parent",dict(complementary="b",reason="The primary's adaptive scalar steps complement the second parent's direction-set search; the interaction is untested."),pair)
        check_reply("parent",dict(complementary="b",reason="a and b have compatible implemented mechanisms"),pair)

    def test_cognitive_catalog_preserves_capabilities_while_ordering_relevance(self):
        import json
        from bbob_csm_agent.llm import check_reply
        data=sample_evidence("diagnosis")
        data["library"][0]["profile"]["mechanisms"].append("success-dependent scale adaptation")
        _,user=request("diagnosis",{},data)
        template=json.loads(user.split("Required JSON structure (replace placeholders with substantive content):\n",1)[1].split("\n\nInput JSON:",1)[0])
        self.assertEqual(template["catalog"]["b"],["0","1"])
        value=FakeClient().ask("key","diagnosis",{},data)
        value["catalog"]["b"]=["1","0"]
        check_reply("diagnosis",value,data)
        value["catalog"]["b"]=["0"]
        with self.assertRaisesRegex(ValueError,"retain every implemented mechanism"):
            check_reply("diagnosis",value,data)

    def test_route_facts_include_replaced_mechanisms_without_raw_library_leak(self):
        from bbob_csm_agent.llm import check_reply
        evidence=sample_evidence("diagnosis")
        evidence["eliminated"]=[dict(name="old",profile=dict(mechanisms=["old actual behavior"]))]
        value=FakeClient().ask("key","diagnosis",{},evidence)
        value["independent_optimizer"]["evidence"]={"old":["0"]}
        check_reply("diagnosis",value,evidence)
        for indices in (["1"],["0","0"],[0],[]):
            bad=copy.deepcopy(value);bad["independent_optimizer"]["evidence"]={"old":indices}
            with self.assertRaises(ValueError):check_reply("diagnosis",bad,evidence)
        value["experience"]["observations"]=[["b","old"]]
        with self.assertRaises(ValueError):check_reply("diagnosis",value,evidence)

    def test_old_initialization_protocol_is_rejected_without_evaluation(self):
        from bbob_csm_agent.suite import prepare_initialization
        with self.tmp() as folder:
            c=self.cfg();root=Path(folder);initial=root/"f007/initialization"
            r=Runner(c,initial,7,"full",1,FakeClient(),fake_eval);r.initialize()
            payload=dict(function_id=7,config=c,evaluation_sha256=initialization_signature(c),library=copy.deepcopy(r.lib.state()))
            write_json(initial/"initialization.json",payload)
            changed=copy.deepcopy(c);changed["screening_instances"]=[1,2]
            with patch("bbob_csm_agent.suite.Runner",side_effect=AssertionError("must not rebuild")):
                with self.assertRaises(ValueError):prepare_initialization(changed,root,7)
            self.assertEqual(read_json(initial/"initialization.json"),payload)

    def test_monitor_hides_old_initialization_score_until_new_protocol_is_complete(self):
        from bbob_csm_agent.monitor import progress
        with self.tmp() as folder:
            root=Path(folder);c=self.cfg();c["screening_instances"]=[1,2]
            initial=root/"f007/initialization"
            old=copy.deepcopy(c);old["screening_instances"]=[1]
            write_json(initial/"initialization.json",dict(config=old,library=dict(R={"a":dict(performance=dict(score=.9,mean_feterm=10))})))
            write_json(initial/"state.json",dict(trials={"valid":dict(instance=1,seed=4201),"wrong_seed":dict(instance=1,seed=4202)}))
            snapshot=progress(c,root)
            self.assertIsNone(snapshot["rows"][0]["best_score"])
            self.assertEqual(snapshot["rows"][0]["initialization_trials"],1)
            write_json(initial/"initialization.json",dict(config=c,library=dict(R={"a":dict(performance=dict(score=.5,mean_feterm=20))})))
            self.assertEqual(progress(c,root)["rows"][0]["best_score"],.5)

    def test_shadowed_builtin_direction_is_allowed_but_introspection_is_not(self):
        validate("def optimize(problem, seed):\n    dir=problem.lower\n    while problem.remaining:problem.evaluate(dir)\n    return problem.best_x\n")
        with self.assertRaisesRegex(ValueError,"Unsupported builtin"):
            validate("def optimize(problem, seed):\n    return dir(problem)\n")

    def test_second_budget_loop_is_unreachable_unless_the_first_can_break(self):
        from bbob_csm_agent.benchmark import DesignError
        source="def optimize(problem, seed):\n    while problem.remaining:\n        problem.evaluate(problem.lower)\n    while problem.remaining > 0:\n        problem.evaluate(problem.upper)\n    return problem.best_x\n"
        with self.assertRaisesRegex(DesignError,"Unreachable budget loop"):validate(source)
        validate(source.replace("problem.evaluate(problem.lower)","problem.evaluate(problem.lower)\n        if problem.nfe>5:break"))

    def test_curves_use_complete_checkpoints_and_quality_errors(self):
        from bbob_csm_agent.monitor import convergence_series,plot_convergence
        with self.tmp() as folder:
            c=self.cfg();c["functions"]=[7];root=Path(folder)
            for variant in ("full","no_state"):
                run=Runner(c,root/f"f007/{variant}/repeat_01",7,variant,1,FakeClient(),fake_eval);run.run()
                # Active, unfinished data cannot become a curve point.
                active=copy.deepcopy(run.state);active["history"].append(dict(generation=2,best_score=0))
                write_json(run.file,active)
            rows=convergence_series(c,root)
            self.assertEqual(len(rows),2)
            self.assertEqual(rows[0]["generations"],[0,1])
            self.assertEqual(rows[0]["errors"],[-read_json(root/"f007/full/repeat_01/completed.json")["baseline"]["best_score"],100.])
            self.assertTrue(all(r["complete"] for r in rows))
            image_path=root/"curve.png";self.assertEqual(plot_convergence(c,root,image_path),rows)
            self.assertGreater((root/"curve_f007_mean_sd_panels.png").stat().st_size,10000)
            invalid=read_json(root/"f007/full/repeat_01/completed.json");invalid["identity"]["framework_sha256"]="old"
            write_json(root/"f007/full/repeat_01/completed.json",invalid)
            self.assertEqual(convergence_series(c,root)[0]["framework_sha256"],"old")

    def test_monitor_recomputes_raw_initial_trials_without_overwriting(self):
        from bbob_csm_agent.monitor import progress
        with self.tmp() as folder:
            c=self.cfg();root=Path(folder)
            initial=Runner(c,root/"f007/initialization",7,"full",1,FakeClient(),fake_eval);initial.initialize()
            payload=dict(config=c,library=copy.deepcopy(initial.lib.state()))
            for record in payload["library"]["R"].values():record["performance"]["score"]=.5
            path=root/"f007/initialization/initialization.json";write_json(path,payload)
            before=path.read_bytes();rows=progress(c,root)["rows"]
            self.assertEqual(rows[0]["best_score"],-1e10)
            self.assertEqual(path.read_bytes(),before)

    def test_scope_repair_restores_only_reported_enclosing_variable(self):
        from bbob_csm_agent.runner import validate_repair,CandidateError
        source="def optimize(problem, seed):\n    count=0\n    other=0\n    def step():\n        count+=1\n    while problem.remaining:\n        step()\n        problem.evaluate(problem.lower)\n    return problem.best_x\n"
        fixed=source.replace("    def step():\n","    def step():\n        nonlocal count\n")
        failure=dict(failed_source=source,error="UnboundLocalError: cannot access local variable 'count' where it is not associated with a value",failed_trials=[])
        validate_repair(fixed,failure)
        with self.assertRaises(CandidateError):validate_repair(fixed.replace("nonlocal count","nonlocal other"),failure)
        with self.assertRaises(CandidateError):validate_repair(fixed.replace("count+=1","count+=2"),failure)

    def test_selected_suite_keeps_full_config_and_separate_runtime_files(self):
        from bbob_csm_agent.suite import run_suite
        with self.tmp() as folder:
            root=Path(folder);cfg=self.cfg();seen=[]
            def run(config,root,fid,variant,initial_future,generations,on_status):
                self.assertEqual(config['functions'],cfg['functions']);initial_future.result();seen.append(fid)
            with patch('bbob_csm_agent.suite.prepare_initialization',return_value={}),patch('bbob_csm_agent.suite.search_series',side_effect=run):
                run_suite(cfg,root,1,'full',functions=[7,12])
            self.assertEqual(set(seen),{7,12})
            self.assertTrue((root/'suite_status_full_f007_f012.json').exists())
            self.assertFalse((root/'suite_status_full.json').exists())

if __name__=="__main__":unittest.main()
