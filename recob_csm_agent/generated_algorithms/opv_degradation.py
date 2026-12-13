import numpy as np
from scipy.special import ndtr
from scipy.stats import rankdata
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import BayesianRidge
from scipy.interpolate import RBFInterpolator

def suggest(problem, observations, seed):
    policy = 'rf_ei'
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
            else:
                row.extend([float(point["input_acid_equiv"])/max(float(point["input_coupling_reagent_equiv"]),1e-6), float(point["input_temperature_C"])*float(point["input_residence_time_min"])/10000])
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
    if U.shape[1]==1:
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
    elif "parego" in policy or "chebyshev" in policy:
        w=rng.dirichlet(np.ones(U.shape[1])) if "random" in policy else np.roll(np.asarray([0.6,0.2,0.2]),len(X)%3)
        augmentation = 0.05
        if "chebyshev" in policy:
            w=np.ones(U.shape[1])/U.shape[1]
            augmentation=0.15
        incumbent=np.max(np.min(U*w,axis=1)+augmentation*(U@w))
        draws=mu[None]+sd[None]*rng.normal(size=(64,len(pool),U.shape[1]))
        scalar=np.min(draws*w,axis=2)+augmentation*np.sum(draws*w,axis=2)
        score=np.maximum(scalar-incumbent,0).mean(axis=0)
    elif "objective_cycle" in policy:
        j=len(X)%U.shape[1];score=mu[:,j]+1.5*sd[:,j]
    else:
        # Monte Carlo dominated-volume gain in an observed-data reference box.
        # This is an independent pool-based variant, not official qNEHVI.
        ref=(Y[:10].min(axis=0)-0.1*np.maximum(np.ptp(Y[:10],axis=0),1e-8)-lo)/span
        upper=np.maximum(U.max(axis=0),np.max(mu+2*sd,axis=0))
        grid=rng.uniform(ref,upper,size=(256,U.shape[1]))
        uncovered=grid[~np.any(np.all(U[:,None]>=grid[None],axis=2),axis=0)]
        if len(uncovered):
            if "mean_hvi" in policy:score=np.mean(np.all(mu[:,None]>=uncovered[None],axis=2),axis=1)
            elif "thompson" in policy:
                draw=mu+sd*rng.normal(size=mu.shape)
                score=np.mean(np.all(draw[:,None]>=uncovered[None],axis=2),axis=1)
            else:score=np.mean(np.prod(ndtr((mu[:,None]-uncovered[None])/sd[:,None]),axis=2),axis=1)
        else:score=sd.sum(axis=1)
        if "pareto_ucb" in policy:score=score+0.1*sd.sum(axis=1)
        if "local" in policy:score=score/(1+np.min(np.linalg.norm(C[:,None]-X[None],axis=2),axis=1))
    if not np.all(np.isfinite(score)):
        raise ValueError("Nonfinite acquisition values")
    return dict(pool[int(np.argmax(score+1e-10*novelty))])
