"""Official COCO values; benchmark internals never enter optimizer input."""
import ast
import builtins
import math
import multiprocessing as mp
import queue
import random
import time
import traceback
import numpy as np
from .storage import digest

TARGETS=tuple(10.**(2-i/5) for i in range(51))
TARGET_ERROR=TARGETS[-1]
SELECTION_CRITERION="minimum mean target-capped endpoint error, then minimum mean evaluations"

FUNCTIONS={7:("Step Ellipsoidal","ill-conditioned, plateaus"),12:("Bent Cigar","high conditioning, unimodal"),15:("Rastrigin","multimodal, adequate global structure"),21:("Gallagher Gaussian 101-me Peaks","multimodal, weak global structure")}

class DesignError(ValueError):pass


def validate_state_flow(tree):
    """Reject provably false strict comparisons, without prescribing an optimizer."""
    def exhausts_remaining(test):
        return ast.unparse(test) in ("problem.remaining", "problem.remaining > 0")
    for func in (n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="optimize"):
        exhausted=False
        for node in func.body:
            if isinstance(node,ast.While) and exhausts_remaining(node.test):
                if exhausted:raise DesignError(f"Unreachable budget loop at line {node.lineno}; an earlier loop already exhausts problem.remaining")
                if not any(isinstance(n,ast.Break) for n in ast.walk(node)):exhausted=True
    for node in ast.walk(tree):
        if not isinstance(node,ast.Compare):continue
        values=[node.left]+node.comparators
        for left,op,right in zip(values,node.ops,values[1:]):
            if isinstance(op,(ast.Lt,ast.Gt)) and isinstance(left,ast.Name) and ast.dump(left)==ast.dump(right):
                raise DesignError(f"Impossible strict self-comparison at line {node.lineno}")
    def check_fresh_aliases(block):
        for index,node in enumerate(block):
            if (isinstance(node,ast.If) and index and isinstance(block[index-1],ast.Assign)
                    and len(block[index-1].targets)==1
                    and isinstance(block[index-1].targets[0],ast.Name)
                    and isinstance(block[index-1].value,ast.Name)):
                assignment=block[index-1]
                pair={assignment.targets[0].id,assignment.value.id}
                comparisons=[] if any(isinstance(n,(ast.Call,ast.NamedExpr)) for n in ast.walk(node.test)) else ast.walk(node.test)
                for comparison in (n for n in comparisons if isinstance(n,ast.Compare) and len(n.ops)==1):
                    left,right=comparison.left,comparison.comparators[0];op=comparison.ops[0]
                    if not isinstance(left,ast.Name):continue
                    strict=isinstance(op,(ast.Lt,ast.Gt))
                    if isinstance(right,ast.BinOp) and isinstance(right.right,ast.Constant) and isinstance(right.right.value,(int,float)) and right.right.value>=0:
                        strict=(isinstance(op,ast.Lt) and isinstance(right.op,ast.Sub)) or (isinstance(op,ast.Gt) and isinstance(right.op,ast.Add))
                        right=right.left
                    if strict and isinstance(right,ast.Name) and {left.id,right.id}==pair:
                        raise DesignError(f"Progress comparison uses a freshly copied unchanged value at line {comparison.lineno}; save the reference before the compared work")
            for attr in ("body","orelse","finalbody"):
                nested=getattr(node,attr,None)
                if isinstance(nested,list):check_fresh_aliases(nested)
    check_fresh_aliases(tree.body)
    # Track direct objectives and their collection positions; predicted values
    # and arithmetic transformations are not assumed to be evaluated objectives.
    kinds={};wrappers=set()
    for func in (n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef)):
        if any(isinstance(n,ast.Return) and isinstance(n.value,ast.Name) and
               sum(isinstance(a,ast.Name) and isinstance(a.ctx,ast.Store) and a.id==n.value.id for a in ast.walk(func))==1 and
               any(isinstance(a,ast.Assign) and any(isinstance(t,ast.Name) and t.id==n.value.id for t in a.targets)
                   and isinstance(a.value,ast.Call) and ast.unparse(a.value.func)=="problem.evaluate" for a in ast.walk(func))
               for n in ast.walk(func)):
            wrappers.add(func.name)
    def kind(node):
        if isinstance(node,ast.Name):return kinds.get(node.id)
        if isinstance(node,ast.Tuple):return ("tuple",tuple(kind(x) for x in node.elts))
        if isinstance(node,ast.List):
            elements=[kind(x) for x in node.elts]
            if not elements:return ("collection",None)
            if elements[0] and all(x==elements[0] for x in elements):return ("collection",elements[0])
        if isinstance(node,ast.Call):
            name=ast.unparse(node.func)
            if name=="problem.evaluate" or name in wrappers:return "objective"
            if name in ("np.argsort","numpy.argsort"):return "indices"
            if name in ("np.array","np.asarray","numpy.array","numpy.asarray","sorted") and node.args:return kind(node.args[0])
        if isinstance(node,ast.ListComp) and len(node.generators)==1:
            gen=node.generators[0]
            iterable=kind(gen.iter)
            if isinstance(gen.target,ast.Name) and isinstance(iterable,tuple) and iterable[0]=="collection":
                previous=kinds.get(gen.target.id);kinds[gen.target.id]=iterable[1];element=kind(node.elt)
                if previous is None:kinds.pop(gen.target.id,None)
                else:kinds[gen.target.id]=previous
                return ("collection",element) if element else None
            if kind(node.elt)=="objective":return ("collection","objective")
        if isinstance(node,ast.Subscript):
            container=kind(node.value)
            if isinstance(container,tuple):
                if container[0]=="collection":return container if isinstance(node.slice,ast.Slice) or kind(node.slice)=="indices" else container[1]
                if container[0]=="tuple" and isinstance(node.slice,ast.Constant) and type(node.slice.value) is int and -len(container[1])<=node.slice.value<len(container[1]):
                    return container[1][node.slice.value]
        return None
    def comparisons(expr):
        for node in ast.walk(expr):
            if not isinstance(node,ast.Compare) or len(node.ops)!=1:continue
            left,right=node.left,node.comparators[0];op=node.ops[0]
            if ((isinstance(op,ast.Lt) and kind(left)=="objective" and ast.unparse(right)=="problem.best_y")
                or (isinstance(op,ast.Gt) and ast.unparse(left)=="problem.best_y" and kind(right)=="objective"
                    and not any(isinstance(x,ast.Call) for x in ast.walk(right)))):
                raise DesignError(f"An already evaluated objective cannot improve on problem.best_y at line {node.lineno}; compare against a value saved before that work")
    def merged(before,after):
        result={n:k for n,k in before.items() if after.get(n)==k}
        for n,k in after.items():
            if before.get(n)==("collection",None) and isinstance(k,tuple) and k[0]=="collection":result[n]=k
        return result
    def assign(target,value_kind):
        if isinstance(target,ast.Name):
            if value_kind:kinds[target.id]=value_kind
            else:kinds.pop(target.id,None)
        elif isinstance(target,ast.Subscript) and isinstance(target.value,ast.Name):kinds.pop(target.value.id,None)
    def block(statements):
        nonlocal kinds
        for node in statements:
            if isinstance(node,ast.Assign):
                comparisons(node.value)
                value_kind=kind(node.value)
                # Mutable aliases may subsequently contain predictions or modified
                # values. Stop inferring provenance instead of rejecting that design.
                if isinstance(node.value,ast.Name) and isinstance(value_kind,tuple):
                    kinds.pop(node.value.id,None);value_kind=None
                for target in node.targets:assign(target,value_kind)
            elif isinstance(node,ast.AugAssign):assign(node.target,None)
            elif isinstance(node,ast.If):
                comparisons(node.test);before=kinds.copy();block(node.body);yes=kinds.copy()
                kinds=before;block(node.orelse);kinds=merged(yes,kinds)
            elif isinstance(node,(ast.For,ast.While)):
                comparisons(node.iter if isinstance(node,ast.For) else node.test);before=kinds.copy()
                if isinstance(node,ast.For):
                    iterable=kind(node.iter)
                    assign(node.target,iterable[1] if isinstance(iterable,tuple) and iterable[0]=="collection" else None)
                block(node.body);kinds=merged(before,kinds);block(node.orelse)
            elif isinstance(node,ast.With):block(node.body)
            elif isinstance(node,ast.Try):
                before=kinds.copy();block(node.body);states=[before,kinds.copy()]
                for handler in node.handlers:
                    kinds=before.copy();block(handler.body);states.append(kinds.copy())
                kinds=states[0]
                for state in states[1:]:kinds=merged(kinds,state)
                block(node.orelse);block(node.finalbody)
            elif isinstance(node,ast.Expr):
                comparisons(node.value);call=node.value
                if isinstance(call,ast.Call) and isinstance(call.func,ast.Attribute) and isinstance(call.func.value,ast.Name):
                    name=call.func.value.id
                    if call.func.attr=="append" and call.args:
                        element=kind(call.args[0]);previous=kinds.get(name)
                        if element and previous in (("collection",None),("collection",element)):kinds[name]=("collection",element)
                        else:kinds.pop(name,None)
                    elif call.func.attr not in ("sort","copy"):kinds.pop(name,None)
    for func in (n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="optimize"):block(func.body)

def task_payload(fid,dimension,budget):
    name,group=FUNCTIONS[fid]
    return dict(task_id=f"bbob_f{fid:03d}",name=name,function_group=group,dimension=dimension,direction="minimize",
        initialization_region=[-5,5],domain="unconstrained real vectors; supplied region is for initialization",max_fes=budget,
        target_error=TARGET_ERROR,screening=SELECTION_CRITERION,
        precision_targets=TARGETS,score_formula="negative mean(max(endpoint_error, target_error)); equal quality is ordered by lower mean evaluations",
        observation="Only objective evaluations and local optimizer state; instance transformations and optimum are hidden")

def validate(source):
    if not isinstance(source,str) or len(source)>150000:raise ValueError("Invalid source length")
    tree=ast.parse(source)
    compile(tree,"<optimizer>","exec")
    funcs=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=="optimize"]
    if len(funcs)!=1 or [a.arg for a in funcs[0].args.args]!=["problem","seed"] or funcs[0].args.vararg or funcs[0].args.kwarg or funcs[0].args.kwonlyargs:
        raise ValueError("Define optimize(problem, seed)")
    # Allow private helper calls declared on the candidate's own class only.
    local_helpers=set()
    for cls in (n for n in ast.walk(tree) if isinstance(n,ast.ClassDef)):
        methods={n.name for n in cls.body if isinstance(n,ast.FunctionDef)}
        for method in (n for n in cls.body if isinstance(n,ast.FunctionDef) and n.args.args):
            receiver=method.args.args[0].arg
            for call in (n for n in ast.walk(method) if isinstance(n,ast.Call)):
                f=call.func
                if (isinstance(f,ast.Attribute) and isinstance(f.value,ast.Name)
                        and f.value.id==receiver and f.attr in methods and not f.attr.startswith('__')):
                    local_helpers.add(id(f))
    forbidden={"open","eval","exec","compile","getattr","setattr","delattr","vars","globals","locals","dir","input","breakpoint","__import__"}
    bound={n.id for n in ast.walk(tree) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Store)}
    for node in ast.walk(tree):
        if isinstance(node,(ast.Import,ast.ImportFrom)):
            names=[n.name for n in node.names] if isinstance(node,ast.Import) else [node.module or ""]
            if isinstance(node,ast.ImportFrom) and node.level:raise ValueError("Relative import")
            if any(n.split('.')[0] not in {"numpy","scipy","math","random"} for n in names):raise ValueError("Unsupported import")
        if isinstance(node,ast.Attribute) and node.attr.startswith('_') and id(node) not in local_helpers:
            raise ValueError(f"Private/introspection access at line {node.lineno}: {ast.unparse(node)}")
        if isinstance(node,ast.Name) and (node.id.startswith('__') or (node.id in forbidden and node.id not in bound)):
            raise ValueError(f"Unsupported builtin at line {node.lineno}: {node.id}")
    validate_state_flow(tree)
    return tree

class BudgetExhausted(Exception):pass

class Problem:
    __slots__=("_dimension","_lower","_upper","_nfe","_best_x","_best_y","_fn","_optimum","_budget","_trace","_target","_target_fes")
    def __init__(self,fn,budget):
        self._fn=fn;self._optimum=float(fn.best_value());self._dimension=fn.dimension
        self._lower=np.full(self.dimension,-5.);self._upper=np.full(self.dimension,5.)
        self._lower.flags.writeable=False;self._upper.flags.writeable=False
        self._budget=budget;self._nfe=0;self._best_x=None;self._best_y=math.inf;self._trace=[];self._target=False;self._target_fes=[None]*len(TARGETS)
    @property
    def dimension(self):return self._dimension
    @property
    def lower(self):return self._lower.copy()
    @property
    def upper(self):return self._upper.copy()
    @property
    def nfe(self):return self._nfe
    @property
    def remaining(self):return 0 if self._target else max(0,self._budget-self._nfe)
    @property
    def best_x(self):return None if self._best_x is None else self._best_x.copy()
    @property
    def best_y(self):return self._best_y
    def evaluate(self,x):
        if self.remaining<=0:raise BudgetExhausted()
        a=np.asarray(x,dtype=float)
        if a.shape!=(self.dimension,) or not np.all(np.isfinite(a)):raise ValueError("Expected finite D-vector")
        y=float(self._fn(a));self._nfe+=1
        if not math.isfinite(y):raise ValueError("Nonfinite objective")
        if y<self._best_y:self._best_y=y;self._best_x=a.copy()
        if self._best_y < self._optimum-1e-8:raise ValueError("Observed value below known optimum")
        error=max(0.,self._best_y-self._optimum)
        for i,target in enumerate(TARGETS):
            if self._target_fes[i] is None and error<=target:self._target_fes[i]=self.nfe
        if error<=1e-8:self._target=True
        # Retain a compact best-so-far trace with exact target/terminal records.
        if self.nfe==1 or self.nfe%max(1,self._budget//100)==0 or self.remaining==0:self._trace.append([self.nfe,error])
        return y


def _import(name,globals=None,locals=None,fromlist=(),level=0):
    if level or name.split('.')[0] not in {"numpy","scipy","math","random"}:raise ImportError(name)
    return builtins.__import__(name,globals,locals,fromlist,level)

def worker(source,fid,dim,instance,seed,budget,q):
    started=time.perf_counter();problem=None
    try:
        import cocoex
        fn=cocoex.BareProblem("bbob",fid,dim,instance);problem=Problem(fn,budget)
    except Exception as exc:
        q.put(dict(status="system_error",error=f"Benchmark setup failed: {type(exc).__name__}: {exc}"));return
    try:
        validate(source);random.seed(seed);np.random.seed(seed%(2**32))
        allowed={k:getattr(builtins,k) for k in ("abs","all","any","bool","dict","enumerate","Exception","float","int","isinstance","len","list","map","max","min","range","reversed","round","set","sorted","str","sum","tuple","ValueError","zip","object","type","property","staticmethod","classmethod","next","filter","iter","hasattr","callable","issubclass","RuntimeError","TypeError","ZeroDivisionError","FloatingPointError","OverflowError","StopIteration","__build_class__")}
        allowed["__import__"]=_import
        ns={"__builtins__":allowed,"__name__":"candidate","np":np}
        with np.errstate(over="raise",divide="raise",invalid="raise",under="ignore"):
            exec(compile(source,"<optimizer>","exec"),ns)
            try:returned=ns["optimize"](problem,seed)
            except BudgetExhausted:returned=problem.best_x
        a=np.asarray(returned,dtype=float)
        if a.shape!=(dim,) or not np.all(np.isfinite(a)):raise ValueError("Optimizer must return finite D-vector")
        if not problem._target and problem.nfe!=budget:raise ValueError("Optimizer returned before target or FE budget")
        result=dict(status="target_reached" if problem._target else "ok",best=problem.best_y,endpoint_error=max(0.,problem.best_y-problem._optimum),feterm=problem.nfe,trace=problem._trace,target_fes=problem._target_fes,error="")
    except BaseException as exc:
        frames=[dict(line=f.lineno,function=f.name,source_line=source.splitlines()[f.lineno-1])
                for f in traceback.extract_tb(exc.__traceback__)
                if f.filename=="<optimizer>" and 0<f.lineno<=len(source.splitlines())]
        result=dict(status="failed",error=f"{type(exc).__name__}: {exc}",feterm=problem.nfe if problem else 0,
                    remaining=problem.remaining if problem else budget,candidate_traceback=frames)
    result.update(function_id=fid,dimension=dim,instance=instance,seed=seed,max_fes=budget,source_sha256=digest(source),elapsed_seconds=time.perf_counter()-started)
    q.put(result)

def evaluate(source,fid,dim,instance,seed,budget,timeout):
    validate(source);context=mp.get_context("spawn");q=context.Queue();proc=context.Process(target=worker,args=(source,fid,dim,instance,seed,budget,q))
    proc.start()
    try:
        # Drain queue before join: a best-so-far trace must not deadlock the worker.
        try:result=q.get(timeout=timeout)
        except queue.Empty:result=dict(status="timeout",error="Execution time limit exceeded",function_id=fid,dimension=dim,instance=instance,seed=seed,max_fes=budget,source_sha256=digest(source))
    finally:
        if proc.is_alive():proc.terminate()
        proc.join();q.close();q.join_thread()
    if result["status"]=="system_error":raise RuntimeError(result["error"])
    return result

class ScreeningError(ValueError):
    def __init__(self,failures):
        self.failures=failures
        super().__init__(f"Incomplete screening trials: {len(failures)} failed")


def summarize(rows):
    if not rows:raise ValueError("No screening trials supplied")
    failed=[{k:r[k] for k in ("instance","seed","status","error","feterm","max_fes","remaining","candidate_traceback") if k in r}
            for r in rows if r["status"] not in ("ok","target_reached")]
    if failed:raise ScreeningError(failed)
    scores=[]
    for r in rows:
        hits=r["target_fes"];budget=r["max_fes"]
        if budget<=1 or len(hits)!=len(TARGETS):raise ValueError("Invalid ECDF target records")
        reached=[h for h in hits if h is not None]
        if any(type(h) is not int or not 1<=h<=r["feterm"]<=budget for h in reached):raise ValueError("Invalid first-hit FE")
        if reached!=sorted(reached) or hits[:len(reached)]!=reached:raise ValueError("Targets must be reached in precision order")
        scores.append(sum(math.log(budget/h)/math.log(budget) for h in reached)/len(TARGETS))
    ert=[]
    for i,target in enumerate(TARGETS):
        count=sum(r["target_fes"][i] is not None for r in rows)
        cost=sum(r["target_fes"][i] if r["target_fes"][i] is not None else r["feterm"] for r in rows)
        ert.append(dict(target=target,successes=count,ert=cost/count if count else None))
    errors=[r["endpoint_error"] for r in rows]
    if any(not math.isfinite(e) or e<0 for e in errors):raise ValueError("Invalid endpoint error")
    return dict(score=-float(np.mean([max(TARGET_ERROR,e) for e in errors])),
                ecdf_area=float(np.mean(scores)),ert_by_target=ert,
                mean_feterm=float(np.mean([r["feterm"] for r in rows])),mean_endpoint_error=float(np.mean(errors)),
                target_hits=sum(r["status"]=="target_reached" for r in rows),trials=len(rows),records=rows)
