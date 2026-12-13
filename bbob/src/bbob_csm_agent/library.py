"""One P/R/E state: only replaced members enter E."""
import copy
import math
import numpy as np
from .storage import digest

def performance_key(performance):
    return -performance["score"],performance["mean_feterm"]


class Library:
    def __init__(self, capacity, state=None):
        self.capacity=capacity
        self.P={} if state is None else state["P"]
        self.R={} if state is None else state["R"]
        self.E=[] if state is None else state["E"]
        if capacity<2 or set(self.P)!=set(self.R) or len(self.P)>capacity:
            raise ValueError("Inconsistent algorithm libraries")
    def state(self):return dict(P=self.P,R=self.R,E=self.E)
    def best(self):return min(self.P,key=lambda n:performance_key(self.R[n]["performance"]))
    def worst(self):return max(self.P,key=lambda n:performance_key(self.R[n]["performance"]))
    def evidence(self,record):
        result=copy.deepcopy(record)
        perf=record["performance"]
        result["performance"]=dict(score=perf["score"],mean_evaluations=perf["mean_feterm"],
                                   target_fraction=perf["target_hits"]/perf["trials"])
        return result
    def records(self):
        ordered=sorted(self.P,key=lambda n:performance_key(self.R[n]["performance"]))
        ranks={n:1+sum(performance_key(self.R[m]["performance"])<performance_key(self.R[n]["performance"]) for m in ordered) for n in ordered}
        records=[self.evidence(dict(name=n,**self.R[n])) for n in self.P]
        for row in records:row["performance"]["rank"]=ranks[row["name"]]
        return records
    def add(self,n,source,profile,performance):
        if n in self.P or len(self.P)>=self.capacity or not math.isfinite(performance["score"]):
            raise ValueError("Invalid initial library entry")
        self.P[n]=source;self.R[n]=dict(profile=profile,performance=performance)
    def primary(self,seed,exclude=()):
        names=[n for n in self.P if n not in exclude]
        if not names:raise ValueError("No eligible optimizer")
        scores=np.array([self.R[n]["performance"]["score"] for n in names],dtype=float)
        span=scores.max()-scores.min()
        if span==0:
            scores=-np.array([self.R[n]["performance"]["mean_feterm"] for n in names],dtype=float)
            span=scores.max()-scores.min()
        weights=np.ones(len(scores)) if span==0 else (scores-scores.min())/span+.1
        probabilities=weights/weights.sum()
        return str(np.random.default_rng(seed).choice(names,p=probabilities)),dict(zip(names,probabilities.tolist()))
    def admission(self,path,source,performance):
        score=performance["score"]
        if not math.isfinite(score):return dict(accepted=False,reason="invalid score",replaced=None)
        if digest(source) in [digest(x) for x in self.P.values()]:return dict(accepted=False,reason="duplicate source",replaced=None)
        best,worst=self.best(),self.worst();replaced=None;key=performance_key(performance)
        if path=="greedy":
            accepted=key<performance_key(self.R[best]["performance"]);replaced=best
        elif path=="crossover":
            accepted=key<performance_key(self.R[worst]["performance"])
            replaced=worst if len(self.P)>=self.capacity else None
        elif path=="mutation":
            accepted=len(self.P)<self.capacity or key<performance_key(self.R[worst]["performance"])
            replaced=worst if len(self.P)>=self.capacity else None
        else:raise ValueError(path)
        if not accepted:return dict(accepted=False,reason="path admission criterion not met",replaced=None)
        return dict(accepted=True,reason="path admission criterion met",replaced=replaced)
    def admit(self,path,n,source,profile,performance):
        if n in self.P:return dict(accepted=False,reason="duplicate name",replaced=None)
        decision=self.admission(path,source,performance)
        if not decision["accepted"]:return decision
        replaced=decision["replaced"]
        if replaced:
            self.E.append(dict(name=replaced,**self.R.pop(replaced),replaced_by=n,path=path))
            del self.P[replaced]
        self.add(n,source,profile,performance)
        return decision
