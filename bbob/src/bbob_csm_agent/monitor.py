"""An eight-row progress snapshot read only from complete checkpoints."""
from datetime import datetime,timezone
from pathlib import Path
from .storage import read_json,write_json,digest,process_running
from .library import performance_key
from .benchmark import SELECTION_CRITERION,TARGET_ERROR,summarize


def progress(config,root,record=False):
    root=Path(root);output=root/"monitor.json"
    previous=read_json(output) if output.exists() else dict(rows=[])
    prior={(r["function_id"],r["variant"]):r for r in previous["rows"]}
    status=dict(series={})
    process_states={}
    for variant in ("full","no_state"):
        path=root/f"suite_status_{variant}.json"
        if path.exists():status["series"].update(read_json(path)["series"])
        launch=root/f"launch_{variant}.json"
        if launch.exists():process_states[variant]=process_running(read_json(launch).get("pid"))
        for scoped in sorted(root.glob(f"launch_{variant}_f*.json")):
            launch_data=read_json(scoped)
            scoped_status=root/("suite_status_"+scoped.stem[len("launch_"):]+".json")
            if scoped_status.exists():status["series"].update(read_json(scoped_status)["series"])
            for fid in launch_data["functions"]:process_states[f"f{fid:03d}_{variant}"]=process_running(launch_data.get("pid"))
    rows=[]
    current_framework=digest(''.join(p.read_text(encoding="utf-8") for p in sorted(Path(__file__).parent.glob('*.py'))))
    for fid in config["functions"]:
        for variant in ("full","no_state"):
            case=root/f"f{fid:03d}";folder=case/variant
            repeats=sorted(folder.glob("repeat_*")) if folder.exists() else []
            repeat=int(repeats[-1].name.split("_")[1]) if repeats else 1
            run=folder/f"repeat_{repeat:02d}"
            complete=run/"completed.json"
            state=read_json(complete) if complete.exists() else None
            history=state["history"] if state else []
            score=history[-1]["best_score"] if history else None
            mean_feterm=history[-1].get("best_mean_feterm") if history else None
            if score is None:
                initial=case/"initialization/initialization.json"
                if initial.exists():
                    payload=read_json(initial)
                    compatible=all(payload.get("config",{}).get(k)==config[k] for k in ("screening_instances","screening_seeds"))
                    if compatible:
                        performances=[summarize(r["performance"]["records"]) if "records" in r["performance"] else r["performance"]
                                      for r in payload["library"]["R"].values()]
                        best=min(performances,key=performance_key)
                        score=best["score"];mean_feterm=best.get("mean_feterm")
            old=prior.get((fid,variant),{})
            framework=state.get("identity",{}).get("framework_sha256") if state else None
            compatible_framework=framework is None or framework==current_framework
            improvement=(score-old["best_score"] if old.get("repeat")==repeat and old.get("framework_sha256")==framework and old.get("best_score") is not None and score is not None else None)
            stream=status.get("series",{}).get(f"f{fid:03d}_{variant}",{})
            stream_status=stream.get("status","not_started")
            running=process_states.get(f"f{fid:03d}_{variant}",process_states.get(variant))
            if stream_status in ("running","retrying","initializing") and (variant in process_states or f"f{fid:03d}_{variant}" in process_states):
                if running is False:stream_status="stopped"
                elif running is None:stream_status="process_unknown"
            active=read_json(run/"state.json") if (run/"state.json").exists() else {}
            initial_state=case/"initialization/state.json"
            initialization=read_json(initial_state) if initial_state.exists() and score is None else {}
            rows.append(dict(function_id=fid,variant=variant,repeat=repeat,completed_generations=len(history),
                target_generations=config["generations"],best_score=score,best_mean_feterm=mean_feterm,improvement_since_previous=improvement,
                initialization_trials=sum(r.get("instance") in config["screening_instances"] and r.get("seed") in config["screening_seeds"] for r in initialization.get("trials",{}).values()) if initialization else None,
                target_initialization_trials=15*len(config["screening_instances"])*len(config["screening_seeds"]),
                status=stream_status,framework_sha256=framework,
                compatible_framework=compatible_framework,
                current_action=active.get("current_action") if stream_status in ("running","retrying") else None,error=stream.get("error")))
    result=dict(time_utc=datetime.now(timezone.utc).isoformat(),metric=SELECTION_CRITERION+"; score is negative mean target-capped endpoint error. compatible_framework reports source identity only; a mismatch alone does not establish a change in evaluation or search behavior.",rows=rows)
    if record:write_json(output,result)
    return result


def convergence_series(config,root):
    """Complete-generation error curves; efficiency is a final summary only."""
    rows=[]
    for fid in config["functions"]:
        for variant in ("full","no_state"):
            for repeat in range(1,config["search_repeats"]+1):
                path=Path(root)/f"f{fid:03d}"/variant/f"repeat_{repeat:02d}"/"completed.json"
                if not path.exists():continue
                state=read_json(path)
                points=[state["baseline"]]+state["history"]
                if [p["generation"] for p in points]!=list(range(len(points))):
                    raise ValueError("Non-contiguous complete generations: "+str(path))
                rows.append(dict(function_id=fid,variant=variant,repeat=repeat,
                    generations=[p["generation"] for p in points],
                    errors=[max(TARGET_ERROR,-p["best_score"]) for p in points],
                    final_mean_evaluations=points[-1]["best_mean_feterm"],
                    complete=len(state["history"])==config["generations"],
                    framework_sha256=state["identity"]["framework_sha256"]))
    return rows


def plot_convergence(config,root,output):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .benchmark import FUNCTIONS
    rows=convergence_series(config,root)
    if not rows:raise ValueError("No complete checkpoints available for plotting")
    plt.rcParams.update({"font.family":"Times New Roman","mathtext.fontset":"stix","pdf.fonttype":42})
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    for fid in config["functions"]:
        fig,axes=plt.subplots(2,1,figsize=(6.4,5.2),sharex=True,gridspec_kw={"height_ratios":[2.5,1]},layout="constrained")
        for variant,label,color,style in (("full","Full CSM","#005A9C","-"),("no_state","Ablation","#D55E00",(0,(7,3)))):
            curves=[r for r in rows if r["function_id"]==fid and r["variant"]==variant]
            if not curves:continue
            # Only the common completed prefix is compared; no future values are filled.
            length=min(len(r["errors"]) for r in curves)
            values=np.array([r["errors"][:length] for r in curves]);mean=values.mean(axis=0)
            sd=values.std(axis=0,ddof=1) if len(curves)>1 else np.zeros(length)
            x=np.arange(length)
            axes[0].plot(x,mean,label=label,color=color,linestyle=style,linewidth=1.6)
            axes[1].plot(x,sd,color=color,linestyle=style,linewidth=1.6)
        axes[0].set(title=f"F{fid}: {FUNCTIONS[fid][0]}",ylabel="Mean final error",yscale="log")
        axes[0].legend(frameon=False)
        axes[1].set(xlabel="Generation",ylabel="Standard deviation")
        for axis in axes:
            axis.set_xlim(0,config["generations"]);axis.set_xticks([0,10,20,30]);axis.grid(color="#dddddd",linewidth=.5)
        target=output.with_name(f"{output.stem}_f{fid:03d}_mean_sd_panels")
        for extension in ("png","pdf"):fig.savefig(target.with_suffix("."+extension),dpi=300)
        plt.close(fig)
    return rows
