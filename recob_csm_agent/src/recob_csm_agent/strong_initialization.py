"""Task-specific seed variants; no claim of identical official baseline code.

Reference ideas: RECOB 4249ad9387341b10dda12340b6031be8c364ecda,
run_benchmark_pilot_v2.py (GP acquisition / HEBO).
Only observed responses are used; pool constraints are enforced by the harness.
"""
from __future__ import annotations

import ast

TASK_POLICIES = {
    "opv_degradation": (
        "gp_ei", "gp_pi", "gp_ucb", "gp_thompson", "gp_rank_ei",
        "gp_logratio_ei", "gp_category_ei", "gp_local_ei", "rf_ei",
        "rf_ucb", "extra_thompson", "rbf_ei", "quadratic_ei",
        "category_balanced_ei", "ensemble_ei",
    ),
    "n_benzylation_impurity": (
        "ensemble_ei", "gp_ei", "gp_pi", "gp_ucb", "gp_thompson",
        "gp_rank_ei", "gp_physical_ei", "gp_local_ei", "rf_ei",
        "rf_ucb", "extra_thompson", "rbf_ei", "quadratic_ei",
        "gp_warp_ei", "gp_lcb_explore",
    ),
}

SOURCE = '''import numpy as np
from scipy.special import ndtr
from scipy.stats import rankdata
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import BayesianRidge
from scipy.interpolate import RBFInterpolator

def suggest(problem, observations, seed):
    policy = POLICY
    rng = np.random.default_rng(int(seed) & 0xffffffff)
    pool = problem["candidate_pool"]
    specs = problem["search_space"]["inputs"]
    objectives = problem["objectives"]
    def encode(point):
        row = []
        for name, spec in specs.items():
            if spec["type"] == "categorical":
                row.extend([float(point[name] == level) for level in spec["allowed_values"]])
            else:
                row.append((float(point[name])-float(spec["lower"])) / max(float(spec["upper"])-float(spec["lower"]), 1e-12))
        if "physical" in policy:
            if problem["task_id"] == "n_benzylation_impurity":
                flow = max(float(point["input_amine_flow_rate_ml_min"]), 1e-6)
                row.extend([1.0/flow, float(point["input_benzyl_bromide_to_amine_ratio"])/max(float(point["input_solvent_to_amine_ratio"]),1e-6)])
        if "logratio" in policy:
            fractions = np.asarray([float(point[n]) for n,s in specs.items() if s["type"] != "categorical"])
            logs = np.log(np.maximum(fractions,1e-5))
            row.extend((logs-logs.mean()).tolist())
        return row
    X = np.asarray([encode(o["x"]) for o in observations])
    C = np.asarray([encode(p) for p in pool])
    Y = np.asarray([[float(o["y"][a["name"]])*(1 if a["direction"]=="maximize" else -1) for a in objectives] for o in observations])
    center = X.mean(axis=0)
    scale = np.maximum(X.std(axis=0),0.1)
    X,C = (X-center)/scale,(C-center)/scale
    if "warp" in policy:
        X,C = np.arcsinh(X),np.arcsinh(C)
    lo,span = Y.min(axis=0),np.maximum(np.ptp(Y,axis=0),1e-8)
    U = (Y-lo)/span
    if "rank" in policy:
        U = np.column_stack([rankdata(U[:,j])/(len(U)+1) for j in range(U.shape[1])])
    category_offsets = None
    if policy == "gp_category_ei":
        category = next(n for n,s in specs.items() if s["type"]=="categorical")
        category_means = {level: U[[o["x"][category]==level for o in observations]].mean(axis=0)
                          for level in specs[category]["allowed_values"]
                          if any(o["x"][category]==level for o in observations)}
        overall = U.mean(axis=0)
        category_offsets = np.asarray([category_means.get(p[category],overall) for p in pool])
        original_U = U.copy()
        U = U-np.asarray([category_means[o["x"][category]] for o in observations])
    def predict(kind):
        means, stds = [], []
        for j in range(U.shape[1]):
            y=U[:,j]
            if kind in ("rf","extra"):
                cls=RandomForestRegressor if kind=="rf" else ExtraTreesRegressor
                model=cls(n_estimators=32,min_samples_leaf=2,max_features=1.0,random_state=int(seed)&0xffffffff,n_jobs=1)
                model.fit(X,y)
                samples=np.asarray([tree.predict(C) for tree in model.estimators_])
                mu,sd=samples.mean(axis=0),np.maximum(samples.std(axis=0),0.02)
            elif kind=="quadratic":
                poly=PolynomialFeatures(2,include_bias=False)
                A=poly.fit_transform(X)
                model=BayesianRidge().fit(A,y)
                mu,sd=model.predict(poly.transform(C),return_std=True)
            elif kind=="rbf":
                model=RBFInterpolator(X,y,kernel="thin_plate_spline",smoothing=0.1,degree=0)
                mu=model(C)
                sd=0.1+0.2*np.min(np.linalg.norm(C[:,None]-X[None],axis=2),axis=1)
            else:
                kernel=ConstantKernel(1.0,(0.05,20.0))*Matern(np.ones(X.shape[1]),(0.05,20.0),nu=2.5)+WhiteKernel(1e-4,(1e-7,0.1))
                model=GaussianProcessRegressor(kernel=kernel,normalize_y=True,alpha=1e-7,random_state=int(seed)&0xffffffff)
                model.fit(X,y)
                mu,sd=model.predict(C,return_std=True)
            means.append(mu);stds.append(np.maximum(sd,1e-8))
        return np.column_stack(means),np.column_stack(stds)
    kind = "extra" if policy.startswith("extra") else "rf" if policy.startswith("rf") else "quadratic" if policy.startswith("quadratic") else "rbf" if policy.startswith("rbf") else "gp"
    mu,sd=predict(kind)
    if category_offsets is not None:
        mu = mu+category_offsets
        U = original_U
    if policy.startswith("ensemble"):
        other,unc=predict("rf")
        sd=np.sqrt(0.5*(sd*sd+unc*unc)+0.25*(mu-other)**2)
        mu=0.5*(mu+other)
    novelty=np.min(np.linalg.norm(C[:,None]-X[None],axis=2),axis=1)
    mean,std=mu[:,0],sd[:,0]
    improvement=mean-U[:,0].max()
    z=improvement/std
    ei=improvement*ndtr(z)+std*np.exp(-0.5*z*z)/np.sqrt(2*np.pi)
    score=ei
    if "pi" in policy:score=ndtr(z)
    if "ucb" in policy:score=mean+np.sqrt(2*np.log(len(X)+2))*std
    if "explore" in policy:score=mean+0.5*std+0.1*novelty
    if "thompson" in policy:score=mean+std*rng.normal(size=len(pool))
    if "local" in policy:
        best=int(np.argmax(U[:,0]));distance=np.linalg.norm(C-X[best],axis=1)
        score=ei/(1+distance)
    if policy == "category_balanced_ei":
        names=[n for n,s in specs.items() if s["type"]=="categorical"]
        if names:
            counts=np.asarray([sum(o["x"][names[0]]==p[names[0]] for o in observations) for p in pool])
            score=ei+0.03/np.sqrt(counts+1)
    if not np.all(np.isfinite(score)):
        raise ValueError("Nonfinite acquisition values")
    return dict(pool[int(np.argmax(score+1e-10*novelty))])
'''


def initial_pool(task_id):
    result = []
    for policy in TASK_POLICIES[task_id]:
        source = SOURCE.replace("POLICY", repr(policy))
        ast.parse(source)
        result.append({"name": "task_seed_" + policy, "source": source,
                       "profile": {
                           "algorithm_type": policy,
                           "core_idea": f"{task_id}: {policy}; task bounds, categories and objective directions from explicit problem data.",
                           "mechanisms": ["Observed-data-only model fitting", "Feasible candidate pool acquisition", policy],
                           "risks": ["Not identical to the official baseline implementation; performance must be measured", "Limited observations can impair surrogate calibration"],
                           "combination_potential": ["Combine measured surrogate and acquisition strengths with complementary seeds"],
                       }})
    return result
