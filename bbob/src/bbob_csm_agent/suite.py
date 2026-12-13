"""Four parallel cases and serial repeats, one configuration per process."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from datetime import datetime,timezone
import os
import threading
import time
from .llm import ModelError
from .runner import Runner,initialization_signature,validate_initialization
from .storage import read_json,write_json,process_lock


def prepare_initialization(config,root,fid):
    folder=Path(root)/f"f{fid:03d}"/"initialization"
    path=folder/"initialization.json"
    if path.exists():
        payload=read_json(path)
        validate_initialization(config,payload,fid)
        print(f"F{fid:03d}: reusing evaluated 15-member initialization",flush=True)
        return payload
    with process_lock(folder/"initialization.lock",wait=True):
        if path.exists():
            payload=read_json(path)
            validate_initialization(config,payload,fid)
            return payload
        runner=Runner(config,folder,fid,"full",1)
        runner.initialize()
        payload=dict(function_id=fid,config=config,framework_sha256=runner.state["identity"]["framework_sha256"],
                     evaluation_sha256=initialization_signature(config),library=runner.lib.state())
        validate_initialization(config,payload,fid)
        write_json(path,payload)
        print(f"F{fid:03d}: all 15 initial optimizers evaluated; initialization ready",flush=True)
        return payload


def search_series(config,root,fid,variant,initial_future,generations,on_status=None):
    initial=initial_future.result()
    for repeat in range(1,config["search_repeats"]+1):
        folder=Path(root)/f"f{fid:03d}"/variant/f"repeat_{repeat:02d}"
        while True:
            runner=Runner(config,folder,fid,variant,repeat,initialization=initial)
            if on_status:on_status(fid,variant,dict(status="running",repeat=repeat,error=None))
            try:
                runner.run(generations)
            except ModelError as exc:
                runner.restore_complete()
                if on_status:on_status(fid,variant,dict(status="retrying" if exc.retryable else "error",repeat=repeat,error=str(exc)))
                if not exc.retryable:raise
                time.sleep(30)
                continue
            except Exception:
                runner.restore_complete()
                raise
            break
        if generations<config["generations"]:return


def run_suite(config,root,generations,variant,functions=None):
    if variant not in ("full","no_state"):raise ValueError("Select one configuration per process")
    functions=config["functions"] if functions is None else list(functions)
    if not functions or len(set(functions))!=len(functions) or not set(functions)<=set(config["functions"]):raise ValueError("Invalid case subset")
    tag=variant if functions==config["functions"] else variant+"_"+"_".join(f"f{f:03d}" for f in functions)
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    with process_lock(root/f"suite_{tag}.lock"):
        write_json(root/f"launch_{tag}.json",dict(config=config,functions=functions,generation_limit=generations,pid=os.getpid(),
            started_utc=datetime.now(timezone.utc).isoformat(),variant=variant,
            repeats="serial within each case/variant",case_initialization="shared, evaluated once"))
        states={f"f{f:03d}_{variant}":dict(status="initializing",repeat=1,error=None)
                for f in functions}
        mutex=threading.Lock()
        def save_status():
            write_json(root/f"suite_status_{tag}.json",dict(generation_limit=generations,series=states,
                completed=[k for k,v in states.items() if v["status"]=="complete"],
                errors={k:v["error"] for k,v in states.items() if v["status"]=="error"}))
        def update(fid,stream_variant,value):
            with mutex:
                states[f"f{fid:03d}_{stream_variant}"]=value
                save_status()
        save_status()
        with ThreadPoolExecutor(max_workers=len(functions)) as initial_pool,ThreadPoolExecutor(max_workers=len(functions)) as search_pool:
            initial={f:initial_pool.submit(prepare_initialization,config,root,f) for f in functions}
            searches={search_pool.submit(search_series,config,root,f,variant,initial[f],generations,update):(f,variant)
                      for f in functions}
            for future in as_completed(searches):
                f,v=searches[future]
                try:future.result()
                except Exception as exc:
                    update(f,v,dict(status="error",repeat=states[f"f{f:03d}_{v}"]["repeat"],error=f"{type(exc).__name__}: {exc}"))
                else:update(f,v,dict(status="complete",repeat=config["search_repeats"] if generations==config["generations"] else 1,error=None))
        if any(s["status"]=="error" for s in states.values()):raise RuntimeError(f"Some search series need attention; see suite_status_{tag}.json")
