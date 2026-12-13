import argparse
import json
from pathlib import Path
from .benchmark import FUNCTIONS,evaluate
from .runner import Runner
from .suite import run_suite
from .monitor import progress,plot_convergence
from .seeds import SEEDS
from .storage import read_json,write_json

ROOT=Path(__file__).resolve().parents[2]

def validate_config(c):
    if c["functions"]!=list(FUNCTIONS):raise ValueError("Use the four configured BBOB functions")
    for key in ("screening_instances","screening_seeds"):
        if (not isinstance(c[key],list) or not c[key] or len(set(c[key]))!=len(c[key])
                or any(type(v) is not int or v < (1 if "instances" in key else 0) for v in c[key])):
            raise ValueError("Invalid "+key)
    for key in ("dimension","screening_fes_per_dimension","generations","search_repeats","library_capacity","timeout_seconds"):
        if type(c[key]) is not int or c[key]<1:raise ValueError("Invalid "+key)
    if len(SEEDS)!=15:raise ValueError("Exactly 15 distinct initial optimizers are required")
    if c["library_capacity"]<len(SEEDS):raise ValueError("Library cannot hold initialization")
    if type(c["code_repairs"]) is not int or c["code_repairs"] not in (0,1):raise ValueError("Invalid repair count")
    return c

def local_path(raw):
    p=Path(raw);p=p if p.is_absolute() else ROOT/p;p=p.resolve()
    if not p.is_relative_to(ROOT):raise ValueError("Outputs must stay within this project")
    return p

def main():
    parser=argparse.ArgumentParser(description="Four-case BBOB cognitive-state experiment")
    parser.add_argument("--config",default=str(ROOT/"config/experiment.json"))
    sub=parser.add_subparsers(dest="command",required=True)
    sub.add_parser("plan")
    status=sub.add_parser("status");status.add_argument("--run-dir",default="runs/bbob_five_cases");status.add_argument("--record",action="store_true")
    plot=sub.add_parser("plot");plot.add_argument("--run-dir",default="runs/bbob_five_cases");plot.add_argument("--output",default="runs/bbob_five_cases/convergence.png")
    suite=sub.add_parser("suite");suite.add_argument("--run-dir",default="runs/bbob_five_cases");suite.add_argument("--generations",type=int,required=True)
    suite.add_argument("--variant",choices=("full","no_state"),required=True)
    suite.add_argument("--functions",type=int,nargs="+",choices=FUNCTIONS)
    smoke=sub.add_parser("smoke");smoke.add_argument("--output",default=".cache/smoke.json")
    p=sub.add_parser("search");p.add_argument("--function",type=int,choices=FUNCTIONS,required=True)
    p.add_argument("--variant",choices=("full","no_state"),required=True);p.add_argument("--repeat",type=int,default=1)
    p.add_argument("--run-dir");p.add_argument("--initialize-only",action="store_true");p.add_argument("--generations",type=int)
    a=parser.parse_args();c=validate_config(read_json(a.config))
    if a.command in ("search","suite") and a.generations is not None and not 1<=a.generations<=c["generations"]:
        parser.error("--generations must be between 1 and the configured generation limit")
    if a.command=="status":
        print(json.dumps(progress(c,local_path(a.run_dir),a.record),ensure_ascii=False,indent=2));return
    if a.command=="plot":
        rows=plot_convergence(c,local_path(a.run_dir),local_path(a.output))
        output=local_path(a.output)
        figures=[str(output.with_name(f"{output.stem}_f{fid:03d}_mean_sd_panels.{ext}")) for fid in c["functions"] for ext in ("png","pdf")]
        print(json.dumps(dict(figures=figures,results=rows),ensure_ascii=False,indent=2));return
    if a.command=="plan":
        print(json.dumps(dict(functions={k:dict(name=v[0],group=v[1]) for k,v in FUNCTIONS.items()},configuration=c,
            total_searches=len(c["functions"])*2*c["search_repeats"],purpose="Compare cognitive-state-guided algorithm design with its ablation on the same four cases; no model requests"),ensure_ascii=False,indent=2));return
    if a.command=="suite":
        run_suite(c,local_path(a.run_dir),a.generations,variant=a.variant,functions=a.functions);return
    if a.command=="smoke":
        rows=[]
        for fid in c["functions"]:
            for name,source in SEEDS.items():
                row=evaluate(source,fid,c["dimension"],1,4201,100,30)
                rows.append(dict(initial_optimizer=name,**row))
                if row["status"] not in ("ok","target_reached"):raise RuntimeError(str(row))
        write_json(local_path(a.output),rows);print(f"PASS: {len(rows)} official BBOB optimizer/interface smoke runs; no LLM requests");return
    folder=local_path(a.run_dir or f"runs/bbob_five_cases/f{a.function:03d}/{a.variant}/repeat_{a.repeat:02d}")
    initial=folder.parents[1]/"initialization"/"initialization.json"
    run=Runner(c,folder,a.function,a.variant,a.repeat,initialization=read_json(initial) if initial.exists() else None)
    if a.initialize_only:run.initialize()
    else:run.run(a.generations)

if __name__=="__main__":main()
