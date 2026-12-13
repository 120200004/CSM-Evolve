"""Fifteen fixed initial optimizers, shared across paired configurations and repeats."""
PREFIX = 'import numpy as np\n\ndef optimize(problem, seed):\n    rng=np.random.default_rng(seed)\n    d=problem.dimension\n    lo,hi=problem.lower,problem.upper\n'

SEEDS = {
    'random_search': PREFIX + """    while problem.remaining:
        problem.evaluate(rng.uniform(lo,hi))
    return problem.best_x
""",

    'adaptive_es': PREFIX + """    x=rng.uniform(lo,hi); y=problem.evaluate(x); sigma=1.0; count=0
    while problem.remaining:
        z=x+sigma*rng.normal(size=d); value=problem.evaluate(z)
        if value<y:
            x,y=z,value; sigma=min(5.,sigma*1.2); count=0
        else:
            sigma=max(1e-10,sigma*.98); count+=1
        if count>100*d and problem.remaining:
            x=rng.uniform(lo,hi); y=problem.evaluate(x); sigma=1.; count=0
    return problem.best_x
""",

    'coordinate_search': PREFIX + """    x=rng.uniform(lo,hi); y=problem.evaluate(x); step=1.
    while problem.remaining:
        improved=False
        for j in rng.permutation(d):
            for sign in (-1.,1.):
                if not problem.remaining: break
                z=x.copy(); z[j]+=sign*step; value=problem.evaluate(z)
                if value<y: x,y=z,value; improved=True
        if not improved: step*=.5
        if step<1e-8 and problem.remaining:
            x=rng.uniform(lo,hi); y=problem.evaluate(x); step=1.
    return problem.best_x
""",

    'de_rand_1_bin': PREFIX + """    size=min(max(8,5*d),problem.remaining)
    pop=rng.uniform(lo,hi,size=(size,d)); values=np.full(size,np.inf)
    for i in range(size):
        if not problem.remaining: break
        values[i]=problem.evaluate(pop[i])
    while problem.remaining:
        for i in range(size):
            if not problem.remaining: break
            ids=np.delete(np.arange(size),i); a,b,c=rng.choice(ids,3,replace=False)
            donor=np.clip(pop[a]+.7*(pop[b]-pop[c]),lo,hi)
            mask=rng.random(d)<.9; mask[rng.integers(d)]=True
            trial=np.where(mask,donor,pop[i]); value=problem.evaluate(trial)
            if value<values[i]: pop[i]=trial;values[i]=value
    return problem.best_x
""",

    'particle_swarm': PREFIX + """    size=min(20,problem.remaining); pop=rng.uniform(lo,hi,size=(size,d)); vel=np.zeros_like(pop)
    personal=pop.copy(); values=np.full(size,np.inf)
    for i in range(size):
        if not problem.remaining: break
        values[i]=problem.evaluate(pop[i])
    while problem.remaining:
        best=personal[int(np.argmin(values))].copy()
        for i in range(size):
            if not problem.remaining:break
            vel[i]=.7*vel[i]+1.4*rng.random(d)*(personal[i]-pop[i])+1.4*rng.random(d)*(best-pop[i])
            pop[i]=np.clip(pop[i]+vel[i],lo,hi); value=problem.evaluate(pop[i])
            if value<values[i]:values[i]=value;personal[i]=pop[i].copy()
    return problem.best_x
""",

    'de_best_1_bin': PREFIX + """    size=min(max(8,5*d),problem.remaining)
    pop=rng.uniform(lo,hi,(size,d)); vals=np.full(size,np.inf)
    for i in range(size):
        if problem.remaining: vals[i]=problem.evaluate(pop[i])
    while problem.remaining:
        for i in range(size):
            if not problem.remaining:break
            a,b=rng.choice(np.delete(np.arange(size),i),2,replace=False)
            donor=pop[int(np.argmin(vals))]+.5*(pop[a]-pop[b])
            mask=rng.random(d)<.7;mask[rng.integers(d)]=True
            z=np.where(mask,donor,pop[i]);v=problem.evaluate(z)
            if v<vals[i]:pop[i]=z;vals[i]=v
    return problem.best_x
""",

    'simulated_annealing': PREFIX + """    x=rng.uniform(lo,hi);y=problem.evaluate(x);scale=max(1.,abs(y));budget=max(1,problem.remaining)
    while problem.remaining:
        progress=problem.nfe/budget;t=max(1e-8,scale*(1-progress)**3)
        z=x+rng.normal(size=d)*max(.01,1-progress);v=problem.evaluate(z)
        if v<y or rng.random()<np.exp(min(0.,(y-v)/t)):x,y=z,v
    return problem.best_x
""",

    'nelder_mead': PREFIX + """    from scipy.optimize import minimize
    while problem.remaining:
        x=rng.uniform(lo,hi)
        minimize(problem.evaluate,x,method='Nelder-Mead',options={'maxfev':problem.remaining,'xatol':1e-10,'fatol':1e-10})
    return problem.best_x
""",

    'powell_search': PREFIX + """    from scipy.optimize import minimize
    while problem.remaining:
        minimize(problem.evaluate,rng.uniform(lo,hi),method='Powell',options={'maxfev':problem.remaining,'xtol':1e-8,'ftol':1e-10})
    return problem.best_x
""",

    'cma_es': PREFIX + """    lam=max(4,4+int(3*np.log(d)));mu=lam//2
    weights=np.log(mu+.5)-np.log(np.arange(1,mu+1));weights/=weights.sum()
    mueff=1./np.sum(weights**2);cc=(4+mueff/d)/(d+4+2*mueff/d);cs=(mueff+2)/(d+mueff+5)
    c1=2/((d+1.3)**2+mueff);cmu=min(1-c1,2*(mueff-2+1/mueff)/((d+2)**2+mueff))
    damp=1+2*max(0.,np.sqrt((mueff-1)/(d+1))-1)+cs
    mean=rng.uniform(lo,hi);sigma=1.;C=np.eye(d);pc=np.zeros(d);ps=np.zeros(d);g=0
    chi=np.sqrt(d)*(1-1/(4*d)+1/(21*d*d))
    while problem.remaining:
        eig,B=np.linalg.eigh(C);eig=np.maximum(eig,1e-20);A=B*np.sqrt(eig);inv=(B*(1/np.sqrt(eig)))@B.T
        count=min(lam,problem.remaining);Y=rng.normal(size=(count,d))@A.T;X=mean+sigma*Y;vals=[]
        for x in X:
            if not problem.remaining:break
            vals.append(problem.evaluate(x))
        if len(vals)<mu:continue
        ids=np.argsort(vals)[:mu];old=mean.copy();mean=weights@X[ids];yw=(mean-old)/sigma;g+=1
        ps=(1-cs)*ps+np.sqrt(cs*(2-cs)*mueff)*(inv@yw)
        h=float(np.linalg.norm(ps)/np.sqrt(1-(1-cs)**(2*g))/chi < 1.4+2/(d+1))
        pc=(1-cc)*pc+h*np.sqrt(cc*(2-cc)*mueff)*yw
        C=(1-c1-cmu)*C+c1*(np.outer(pc,pc)+(1-h)*cc*(2-cc)*C)+cmu*(Y[ids].T*weights)@Y[ids]
        C=(C+C.T)*.5;sigma=float(np.clip(sigma*np.exp(np.clip(cs/damp*(np.linalg.norm(ps)/chi-1),-1,1)),1e-12,1e3))
    return problem.best_x
""",

    'cross_entropy': PREFIX + """    size=max(10,5*d);mean=(lo+hi)/2;sd=(hi-lo)/3
    while problem.remaining:
        X=mean+sd*rng.normal(size=(min(size,problem.remaining),d));vals=[]
        for x in X:
            if not problem.remaining:break
            vals.append(problem.evaluate(x))
        elite=X[np.argsort(vals)[:max(1,len(vals)//5)]]
        mean=.3*mean+.7*elite.mean(axis=0);sd=np.maximum(1e-8,.3*sd+.7*elite.std(axis=0))
    return problem.best_x
""",

    'genetic_algorithm': PREFIX + """    size=min(max(8,4*d),problem.remaining);pop=rng.uniform(lo,hi,(size,d));vals=np.full(size,np.inf)
    for i in range(size):
        if problem.remaining:vals[i]=problem.evaluate(pop[i])
    while problem.remaining:
        ids=rng.integers(size,size=4);a=ids[0] if vals[ids[0]]<vals[ids[1]] else ids[1];b=ids[2] if vals[ids[2]]<vals[ids[3]] else ids[3]
        mix=rng.random(d);z=mix*pop[a]+(1-mix)*pop[b]+rng.normal(size=d)*.2*(rng.random(d)<1/d)
        v=problem.evaluate(z);worst=int(np.argmax(vals))
        if v<vals[worst]:pop[worst]=z;vals[worst]=v
    return problem.best_x
""",

    'differential_evolution_current_to_best': PREFIX + """    size=min(max(8,5*d),problem.remaining);pop=rng.uniform(lo,hi,(size,d));vals=np.full(size,np.inf)
    for i in range(size):
        if problem.remaining:vals[i]=problem.evaluate(pop[i])
    while problem.remaining:
        for i in range(size):
            if not problem.remaining:break
            a,b=rng.choice(np.delete(np.arange(size),i),2,replace=False);best=pop[int(np.argmin(vals))]
            donor=pop[i]+.6*(best-pop[i])+.6*(pop[a]-pop[b]);mask=rng.random(d)<.9;mask[rng.integers(d)]=True
            z=np.where(mask,donor,pop[i]);v=problem.evaluate(z)
            if v<vals[i]:pop[i]=z;vals[i]=v
    return problem.best_x
""",

    'harmony_search': PREFIX + """    size=min(20,problem.remaining);pop=rng.uniform(lo,hi,(size,d));vals=np.full(size,np.inf)
    for i in range(size):
        if problem.remaining:vals[i]=problem.evaluate(pop[i])
    while problem.remaining:
        z=rng.uniform(lo,hi)
        for j in range(d):
            if rng.random()<.9:
                z[j]=pop[rng.integers(size),j]
                if rng.random()<.3:z[j]+=rng.normal()*.1
        v=problem.evaluate(z);i=int(np.argmax(vals))
        if v<vals[i]:pop[i]=z;vals[i]=v
    return problem.best_x
""",

    'orthogonal_pattern_search': PREFIX + """    x=rng.uniform(lo,hi);y=problem.evaluate(x);step=1.
    while problem.remaining:
        B,_=np.linalg.qr(rng.normal(size=(d,d)));improved=False
        for direction in B.T:
            for sign in (-1.,1.):
                if not problem.remaining:break
                z=x+sign*step*direction;v=problem.evaluate(z)
                if v<y:x,y=z,v;improved=True
        step=min(3.,step*1.2) if improved else step*.5
        if step<1e-8 and problem.remaining:x=rng.uniform(lo,hi);y=problem.evaluate(x);step=1.
    return problem.best_x
""",

}
