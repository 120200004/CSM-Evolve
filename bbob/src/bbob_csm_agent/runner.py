"""Sequential paths with per-action and per-trial durable checkpoints."""
import copy
import ast
import difflib
import json
import re
from pathlib import Path
from .benchmark import task_payload,validate,evaluate,summarize,ScreeningError,SELECTION_CRITERION,DesignError
from .library import Library
from .llm import Client,ModelError,check_reply
from .prompts import COGNITIVE_ROUTES
from .seeds import SEEDS
from .storage import digest,read_json,write_json,recycle

PATHS=("crossover","mutation","greedy")
# This exact former evaluator's raw initialization trials were independently replayed.
LEGACY_ECDF_INITIALIZATION="049661c1191d83944fd971f03a53d8b5a3742c816204c7ecdf953b470673c598"
# Same raw evaluator before allowing harmless local names that shadow builtins.
LEGACY_QUALITY_INITIALIZATION="626ac0b48f91e018c58ef76fb8062fc9dfa63c95a994bb23eeb55f422d6ac7a8"
TASK_BACKGROUND={
    7:"Deterministic, non-separable Step Ellipsoidal landscape with hidden rotations, unequal directional scales and discretized plateaus. Equal observed values can represent different positions on a plateau; fine-scale progress differs from a smooth quadratic. Instance transformations and optimum remain hidden.",
    12:"Deterministic, unimodal, non-separable Bent Cigar landscape with very high conditioning, a narrow ridge and strongly unequal directional curvature. Hidden rotations and an asymmetric transformation alter the coordinate geometry. Instance transformations and optimum remain hidden.",
    15:"Deterministic, non-separable, highly multimodal transformed Rastrigin landscape with many local basins and adequate global structure. Transformations reduce the symmetry and regularity of the textbook separable Rastrigin. Instance transformation and optimum remain hidden.",
    21:"Deterministic, non-separable Gallagher landscape with 101 Gaussian peaks and weak global structure. Peak locations and heights are unrelated, with differing local scales. Peak locations, transformations and optimum remain hidden.",
}

def initialization_signature(config):
    protocol={k:config[k] for k in ("dimension","screening_instances","screening_seeds","screening_fes_per_dimension","timeout_seconds")}
    return digest(json.dumps(dict(protocol=protocol,evaluator=Path(__file__).with_name("benchmark.py").read_text(encoding="utf-8"),
                                  sources={name:source for name,source in SEEDS.items()}),sort_keys=True))


def validate_initialization(config,payload,fid):
    protocol=("dimension","screening_instances","screening_seeds","screening_fes_per_dimension","timeout_seconds")
    if (payload["function_id"]!=fid
            or any(payload["config"][k]!=config[k] for k in protocol)
            or payload.get("evaluation_sha256") not in (initialization_signature(config),LEGACY_ECDF_INITIALIZATION,LEGACY_QUALITY_INITIALIZATION)):
        raise ValueError("Shared initialization belongs to a different evaluation protocol")
    lib=Library(config["library_capacity"],copy.deepcopy(payload["library"]))
    if set(lib.P)!=set(SEEDS) or lib.E:raise ValueError("Shared initialization is not the original 15-member library")
    expected={(i,s) for i in config["screening_instances"] for s in config["screening_seeds"]}
    budget=config["dimension"]*config["screening_fes_per_dimension"]
    for name,source in SEEDS.items():
        if lib.P[name]!=source:raise ValueError("Initial optimizer source mismatch")
        perf=lib.R[name]["performance"];rows=perf["records"]
        if len(rows)!=len(expected) or {(r["instance"],r["seed"]) for r in rows}!=expected:
            raise ValueError("Incomplete initial optimizer evaluation")
        if any(r["source_sha256"]!=digest(source) or r["function_id"]!=fid
               or r["dimension"]!=config["dimension"] or r["max_fes"]!=budget for r in rows):
            raise ValueError("Initial evaluation identity mismatch")
        current=summarize(rows)
        expected_performance=copy.deepcopy(current)
        if payload["evaluation_sha256"]==LEGACY_ECDF_INITIALIZATION:
            expected_performance["score"]=expected_performance.pop("ecdf_area")
        if expected_performance!=perf:raise ValueError("Initial performance differs from raw evaluations")
        # Reinterpret raw trials in memory; never rewrite historical experiment results.
        lib.R[name]["performance"]=current
    return lib


class CandidateError(ValueError):
    def __init__(self,message,source):
        super().__init__(message);self.source=source


def validate_repair(source,failure):
    """Accept local expression corrections, never completion of an algorithm."""
    failed=failure["failed_source"]
    if failed==source:raise CandidateError("Repair returned the unchanged failing source",source)
    # A scope declaration fixes Python binding, without creating optimizer state.
    if "UnboundLocalError" in str(failure.get("error"))+str(failure.get("failed_trials")):
        original=ast.parse(failed);repaired=ast.parse(source)
        inserted=[n for n in ast.walk(repaired) if isinstance(n,ast.Nonlocal)]
        existing=[n for n in ast.walk(original) if isinstance(n,ast.Nonlocal)]
        error_text=str(failure.get("error"))+str(failure.get("failed_trials"))
        missing=set(re.findall(r"cannot access local variable ['\"]([A-Za-z_]\w*)['\"]",error_text))
        old_names={name for n in existing for name in n.names}
        new_names={name for n in inserted for name in n.names}
        if old_names<=new_names and new_names-old_names and new_names-old_names<=missing:
            def strip(tree):
                for n in ast.walk(tree):
                    for key,value in ast.iter_fields(n):
                        if isinstance(value,list):setattr(n,key,[x for x in value if not isinstance(x,ast.Nonlocal)])
                return ast.dump(tree,include_attributes=False)
            if strip(ast.parse(failed))==strip(ast.parse(source)):
                compile(source,"<optimizer>","exec")
                return
    frames=[frame for row in failure["failed_trials"] for frame in row.get("candidate_traceback",[])]
    locations=([frames[-1]["line"]] if frames else
               [int(n) for n in re.findall(r"\bline (\d+)\b",failure["error"])])
    before=failed.splitlines();after=source.splitlines()
    edits=[(i,j,a,b) for tag,i,j,a,b in difflib.SequenceMatcher(a=before,b=after,autojunk=False).get_opcodes() if tag!="equal"]
    if (not locations or len(before)!=len(after) or not edits
            or any(j-i!=b-a or i==j or any(line+1 not in locations for line in range(i,j)) for i,j,a,b in edits)):
        raise CandidateError("Repair exceeds the reported error location",source)
    try:old=ast.parse(failed)
    except SyntaxError:
        # A punctuation-only syntax correction cannot add missing algorithm rules.
        tokens=lambda text:re.findall(r"[\"'][^\n]*?[\"']|[A-Za-z_]\w*|\d+(?:\.\d+)?",text)
        if tokens(failed)!=tokens(source):raise CandidateError("Repair adds logic to a syntax failure",source)
        return
    new=ast.parse(source)
    statements=lambda tree:[type(n).__name__ for n in ast.walk(tree) if isinstance(n,ast.stmt)]
    constants=lambda tree:[ast.dump(n) for n in ast.walk(tree) if isinstance(n,ast.Constant)]
    calls=lambda tree:[ast.dump(n.func) for n in ast.walk(tree) if isinstance(n,ast.Call)]
    if statements(old)!=statements(new) or constants(old)!=constants(new) or calls(old)!=calls(new):
        raise CandidateError("Repair changes algorithm structure, calls or parameter values",source)


class Runner:
    def __init__(self,config,run_dir,fid,variant,repeat,client=None,evaluator=None,initialization=None):
        self.cfg=copy.deepcopy(config);self.dir=Path(run_dir);self.dir.mkdir(parents=True,exist_ok=True)
        self.file=self.dir/"state.json";self.fid=fid;self.variant=variant;self.repeat=repeat
        if variant not in ("full","no_state") or fid not in config["functions"] or repeat not in range(1,config["search_repeats"]+1):raise ValueError("Invalid search identity")
        code_hash=digest(''.join(p.read_text(encoding="utf-8") for p in sorted(Path(__file__).parent.glob('*.py'))))
        self.initialization=initialization
        identity=dict(function_id=fid,variant=variant,repeat=repeat,config=config,framework_sha256=code_hash,
                      initialization_sha256=None if initialization is None else digest(json.dumps(initialization,sort_keys=True,allow_nan=False)))
        if self.file.exists():
            self.state=read_json(self.file)
            if self.state["identity"]!=identity:raise ValueError("Run identity, configuration or framework changed; do not mix search versions")
        else:self.state=dict(identity=identity,library=dict(P={},R={},E=[]),actions={},trials={},history=[])
        self.lib=Library(config["library_capacity"],self.state["library"])
        self.client=client if client is not None else Client(config["llm"],self.dir/"generations",cognitive_state=variant=="full")
        self.evaluator=evaluator or evaluate
        task=task_payload(fid,config["dimension"],config["dimension"]*config["screening_fes_per_dimension"])
        self.task={k:task[k] for k in ("task_id","name","function_group","dimension","direction",
                                       "initialization_region","domain","observation")}
        self.task["goal"]=("Find better final solutions for this task. score is negative mean final error "
            "relative to the hidden optimum, with errors within the accuracy target treated equally; higher is better. "
            "Equal scores use lower mean_evaluations. rank follows this order, best first; target_fraction reports "
            "accuracy attainment. Evaluations stop only on accuracy attainment or budget exhaustion; "
            "lower mean_evaluations can reflect successful target hits, not premature stopping. "
            "Final quality takes priority over evaluation effort.")
        self.task["background"]=TASK_BACKGROUND[fid]
    def checkpoint(self):
        self.save();write_json(self.dir/"completed.json",self.state)
    def restore_complete(self):
        path=self.dir/"completed.json"
        if not path.exists():
            if self.state.get("pending"):raise RuntimeError("No complete initialization checkpoint")
            return
        completed=read_json(path)
        if completed["identity"]!=self.state["identity"]:raise RuntimeError("Complete checkpoint identity mismatch")
        last=len(completed["history"])
        generations=self.dir/"generations"
        if generations.exists():
            for folder in generations.iterdir():
                if re.fullmatch(r"g[0-9]{3}",folder.name) and int(folder.name[1:])>last:
                    if folder.is_symlink() or folder.resolve().parent!=generations.resolve():raise RuntimeError("Unexpected generation cleanup path")
                    recycle(folder,generations)
        self.state=completed;self.lib=Library(self.cfg["library_capacity"],self.state["library"])
        self.save()
        for partial in self.dir.glob("*.part"):recycle(partial,self.dir)
    def save(self):
        init=[r for k,r in self.state["trials"].items() if k.startswith("init_")]
        search=[r for k,r in self.state["trials"].items() if not k.startswith("init_")]
        self.state["accounting"]=dict(initial_trials=len(init),search_trials=len(search),
            recorded_search_fes=sum(r.get("feterm",0) for r in search),
            unknown_search_fe_counts=sum("feterm" not in r for r in search))
        self.state["library"]=self.lib.state();write_json(self.file,self.state)
    def ask(self,key,role,evidence):
        if key in self.state["actions"]:
            result=self.state["actions"][key]
        else:
            self.state["current_action"]=key;self.save()
            result=self.client.ask(key,role,self.task if role=="diagnosis" else {},evidence)
        try:
            check_reply(role,result,evidence,self.task if role=="diagnosis" else {})
            if role.endswith("code"):validate(result["code"])
        except DesignError:
            self.state["actions"][key]=result;self.save();raise
        except (ValueError,SyntaxError) as exc:
            if role.endswith("code"):
                self.state["actions"][key]=result;self.save()
                message=str(exc)
                if isinstance(exc,SyntaxError) and exc.text:message+="; source: "+exc.text.strip()
                raise CandidateError(message,result.get("code") if isinstance(result,dict) else None) from exc
            raise ModelError("Invalid "+role+" response: "+str(exc)) from exc
        self.state["actions"][key]=result;self.save();return result
    def screen(self,key,source):
        rows=[];dim=self.cfg["dimension"];budget=self.cfg["screening_fes_per_dimension"]*dim
        for instance in self.cfg["screening_instances"]:
            for seed in self.cfg["screening_seeds"]:
                # Same solver seeds/instances for paired framework configurations and all candidates.
                trial=f"{key}_i{instance}_s{seed}"
                if trial not in self.state["trials"]:
                    row=self.evaluator(source,self.fid,dim,instance,seed,budget,self.cfg["timeout_seconds"])
                    self.state["trials"][trial]=row;self.save()
                row=self.state["trials"][trial]
                if row["source_sha256"]!=digest(source):raise RuntimeError("Trial source mismatch")
                rows.append(row)
                if row["status"] not in ("ok","target_reached"):raise ScreeningError([row])
        return summarize(rows)
    def initialize(self):
        if self.state.get("initialized"):
            return
        if self.initialization is not None:
            if self.lib.P or self.state["history"]:raise ValueError("Cannot import initialization over an existing library")
            self.lib=validate_initialization(self.cfg,self.initialization,self.fid)
            self.state["initialization_reused"]=True
            self.state["initialized"]=True;self.save();return
        for name,source in SEEDS.items():
            if self.state["history"]:raise ValueError("Cannot rebuild initial library after search")
            perf=self.screen("init_"+name,source)
            profile=self.ask("init_"+name+"_profile","profile",dict(source=source))
            if name in self.lib.P:
                if self.lib.P[name]!=source:raise ValueError("Initial source changed")
                self.lib.R[name]["performance"]=perf
            else:self.lib.add(name,source,copy.deepcopy(profile),perf)
            self.save()
        self.state["initialized"]=True;self.save()
    def route_guidance(self,diagnosis,path):
        return {} if diagnosis is None else dict(experience=diagnosis["experience"],guidance=diagnosis[COGNITIVE_ROUTES[path]])
    def generation(self,g):
        key=f"g{g:03d}"
        if g<=len(self.state["history"]):return
        if g!=len(self.state["history"])+1:raise ValueError("Only next unfinished generation can run")
        pending=self.state.setdefault("pending",dict(generation=g,paths=[]))
        if pending["generation"]!=g:raise ValueError("Pending generation mismatch")
        if self.variant=="full" and "start" not in pending:
            pending["start"]=copy.deepcopy(dict(library=self.lib.records(),eliminated=[self.lib.evidence(r) for r in self.lib.E],best=self.lib.best(),history=[dict(generation=h["generation"],best_score=h["best_score"],paths=[dict(path=r["path"],status=r["status"],accepted=r.get("accepted"),score=r.get("performance",{}).get("score")) for r in h["paths"]]) for h in self.state["history"][-5:]]));self.save()
        evidence=pending.get("start")
        diagnosis=None
        if self.variant=="full":
            diagnosis=copy.deepcopy(self.ask(key+"_diagnosis","diagnosis",evidence))
            records={r["name"]:r for r in evidence["library"]+evidence["eliminated"]}
            diagnosis["catalog"]={name:[records[name]["profile"]["mechanisms"][int(i)] for i in indices]
                                  for name,indices in diagnosis["catalog"].items()}
            for route in COGNITIVE_ROUTES.values():
                diagnosis[route]["evidence"]={name:[records[name]["profile"]["mechanisms"][int(i)] for i in indices]
                                             for name,indices in diagnosis[route]["evidence"].items()}
        if "primary" not in pending:
            seed=int(digest(f"{self.repeat}:{self.fid}:{g}")[:8],16)
            primary,prob=self.lib.primary(seed);pending.update(primary=primary,probabilities=prob);self.save()
        primary=pending["primary"]
        if "parents" not in pending:
            if self.variant=="full":
                selected=self.ask(key+"_parent","parent",dict(primary=dict(name=primary),library=[dict(name=n) for n in self.lib.P if n!=primary],catalog=diagnosis["catalog"],**self.route_guidance(diagnosis,"crossover")))
                secondary=selected["complementary"];pending["reason"]=selected["reason"]
            else:
                secondary,prob=self.lib.primary(int(digest(f"secondary:{self.repeat}:{self.fid}:{g}")[:8],16),exclude=(primary,))
                pending["secondary_probabilities"]=prob
            pending["parents"]=[primary,secondary];self.save()
        parents=[dict(name=n,source=self.lib.P[n],profile=copy.deepcopy(self.lib.R[n]["profile"]))
                 if self.variant=="full" else dict(source=self.lib.P[n]) for n in pending["parents"]]
        cross_data=dict(parents=parents,**self.route_guidance(diagnosis,"crossover"))
        if self.variant=="full":cross_data["reason"]=pending["reason"]
        mutation_data=self.route_guidance(diagnosis,"mutation")
        cross=self.ask(key+"_cross_strategy","crossover_strategy",cross_data)
        mutation=self.ask(key+"_mut_strategy","mutation_strategy",mutation_data)
        if diagnosis is not None:
            # Transport the diagnosed task unchanged; the model designs rules,
            # rather than copying an immutable context into its response.
            cross=dict(cross,task_context=copy.deepcopy(diagnosis["experience"]["task_context"]))
            mutation=dict(mutation,task_context=copy.deepcopy(diagnosis["experience"]["task_context"]))
        for path in PATHS:
            if any(r["path"]==path for r in pending["paths"]):continue
            route_key=key+"_"+path
            if path=="crossover":data=dict(strategy=cross,parents=parents)
            elif path=="mutation":data=dict(strategy=mutation)
            else:
                best=self.lib.best()
                current=dict(source=self.lib.P[best])
                if self.variant=="full":
                    current.update(name=best,profile=copy.deepcopy(self.lib.R[best]["profile"]))
                data=dict(current_best=current,**self.route_guidance(diagnosis,path))
            result=None
            for attempt in range(self.cfg["code_repairs"]+1):
                candidate=None
                try:
                    candidate=self.ask(route_key+f"_code{attempt}",path+"_code",data)
                    source=candidate["code"]
                    if "repair" in data:validate_repair(source,data["repair"])
                    perf=self.screen(route_key+f"_attempt{attempt}",source)
                except DesignError as exc:
                    result=dict(path=path,status="failed_candidate",error=str(exc),
                                source=self.state["actions"].get(route_key+f"_code{attempt}",{}).get("code"),accepted=False)
                    break
                except (CandidateError,ScreeningError) as exc:
                    failed_source=candidate["code"] if candidate else getattr(exc,"source",None)
                    data=dict(repair=dict(error=str(exc),failed_source=failed_source,
                        failed_trials=[{k:r[k] for k in ("error","candidate_traceback") if k in r}
                                       for r in getattr(exc,"failures",[])]))
                    result=dict(path=path,status="failed_candidate",error=str(exc),source=failed_source,accepted=False)
                    continue
                name=re.sub('[^a-zA-Z0-9_-]','_',candidate["name"])[:48]+f"_{g}_{path}"
                accepted=self.lib.admission(path,source,perf)["accepted"]
                profile=(self.ask(route_key+f"_profile{attempt}","profile",dict(source=source))
                         if accepted else None)
                result=dict(path=path,name=name,source=source,status="evaluated",performance=perf,
                    **self.lib.admit(path,name,source,profile,perf))
                break
            pending["paths"].append(result);self.save()
        self.state["history"].append(dict(generation=g,best_name=self.lib.best(),best_score=self.lib.R[self.lib.best()]["performance"]["score"],best_mean_feterm=self.lib.R[self.lib.best()]["performance"].get("mean_feterm"),search_fes=self.state["accounting"]["recorded_search_fes"],search_trials=self.state["accounting"]["search_trials"],paths=copy.deepcopy(pending["paths"])))
        self.state["history"][-1]["selection"]=dict(parents=pending["parents"],primary_probabilities=pending["probabilities"],secondary_probabilities=pending.get("secondary_probabilities"))
        del self.state["pending"];self.state.pop("current_action",None);self.checkpoint()
    def run(self,iterations=None):
        self.initialize()
        if not (self.dir/"completed.json").exists():
            best=self.lib.best();performance=self.lib.R[best]["performance"]
            self.state["baseline"]=dict(generation=0,best_name=best,best_score=performance["score"],best_mean_feterm=performance["mean_feterm"],search_fes=0,search_trials=0)
            self.checkpoint()
        self.restore_complete()
        limit=self.cfg["generations"] if iterations is None else min(iterations,self.cfg["generations"])
        for g in range(len(self.state["history"])+1,limit+1):
            self.generation(g);print(f"F{self.fid} {self.variant} repeat={self.repeat} generation={g} score={self.lib.R[self.lib.best()]['performance']['score']:.6g}",flush=True)
        if len(self.state["history"])==self.cfg["generations"]:
            best=self.lib.best();record=dict(name=best,source=self.lib.P[best],**copy.deepcopy(self.lib.R[best]))
            record.update(identity=self.state["identity"],selected_by=SELECTION_CRITERION)
            write_json(self.dir/"selected.json",record)
        return self.state
