import json
import ast
import os
import re
import time
from datetime import datetime,timezone
import requests
from .prompts import request,OUTPUTS,COGNITIVE_ROUTES,TASK_CONTEXT_FIELDS
from .storage import write_json


def check_reply(role,value,evidence,task=None):
    def text(item,label):
        if not isinstance(item,str) or not item.strip():raise ValueError("Missing nonempty string: "+label)
    def strings(item,label,nonempty=True):
        if not isinstance(item,list) or (nonempty and not item):raise ValueError("Expected string list: "+label)
        for s in item:text(s,label)
    if not isinstance(value,dict):raise ValueError("Expected JSON object")
    expected=set(OUTPUTS[role])
    if set(value)!=expected:
        raise ValueError("Required fields: "+", ".join(sorted(expected))+"; missing: "+", ".join(sorted(expected-set(value)))+"; extra: "+", ".join(sorted(set(value)-expected)))
    if role=="diagnosis":
        experience=value.get("experience")
        if not isinstance(experience,dict) or set(experience)!={"task_context"}:
            raise ValueError("Preserve exact task_context only in experience")
        context=experience["task_context"]
        if not isinstance(context,dict) or set(context)!=set(TASK_CONTEXT_FIELDS):
            raise ValueError("Preserve all required task_context fields")
        if task is not None and all(k in task for k in TASK_CONTEXT_FIELDS) and context!={k:task[k] for k in TASK_CONTEXT_FIELDS}:
            raise ValueError("Copy all task_context values exactly from the supplied task")
        catalog=value.get("catalog")
        if not isinstance(catalog,dict) or set(catalog)!={r["name"] for r in evidence.get("library",[])}:
            raise ValueError("Cognitive catalog must cover every current library name exactly")
        records={r["name"]:r for r in evidence.get("library",[])+evidence.get("eliminated",[])}
        def mechanism_indices(name,indices):
            if (name not in records or not isinstance(indices,list) or not indices
                    or any(not isinstance(i,str) or i not in {str(j) for j in range(len(records[name]["profile"]["mechanisms"]))} for i in indices)
                    or len(set(indices))!=len(indices)):
                raise ValueError("Select distinct quoted zero-based profile.mechanisms index strings for "+name)
        for name,indices in catalog.items():
            mechanism_indices(name,indices)
            if set(indices)!={str(i) for i in range(len(records[name]["profile"]["mechanisms"]))}:
                raise ValueError("Cognitive catalog must retain every implemented mechanism for "+name)
        for path in COGNITIVE_ROUTES.values():
            route=value.get(path)
            if not isinstance(route,dict) or set(route)!={"evidence","hypothesis","direction"}:
                raise ValueError("Unexpected diagnostic route fields: "+path)
            if not isinstance(route["evidence"],dict) or not route["evidence"]:
                raise ValueError("Diagnostic evidence must map supporting names to mechanism indices: "+path)
            for name,indices in route["evidence"].items():mechanism_indices(name,indices)
            text(route["hypothesis"],path+".hypothesis")
            text(route["direction"],path+".direction")
    elif role=="parent":
        for field in ("complementary","reason"):text(value.get(field),field)
        if "library" in evidence:
            eligible={r["name"] for r in evidence["library"]}
            if value["complementary"]==evidence["primary"]["name"] or value["complementary"] not in eligible:
                raise ValueError("Select a different eligible complementary parent; fixed primary="+evidence["primary"]["name"]+"; eligible names="+json.dumps(sorted(eligible),ensure_ascii=False))
    elif role.endswith("strategy"):
        text(value.get("mechanism"),"mechanism")
        strings(value.get("steps"),"steps")
    elif role.endswith("code"):
        for field in ("name","code"):text(value.get(field),field)
    elif role=="profile":
        text(value.get("idea"),"idea");strings(value.get("mechanisms"),"mechanisms")
        strings(value.get("limitations"),"limitations",False)
        source=evidence.get("source")
        facts=[value["idea"]]+value["mechanisms"]+value["limitations"]
        if source and any("`" in fact for fact in facts):
            expressions={ast.unparse(n) for n in ast.walk(ast.parse(source)) if isinstance(n,(ast.expr,ast.stmt))}
            for fact in facts:
                for quote in re.findall(r"`([^`]+)`",fact):
                    try:
                        node=ast.parse(quote).body
                        normalized=ast.unparse(node[0].value if len(node)==1 and isinstance(node[0],ast.Expr) else node[0]) if len(node)==1 else ""
                    except (SyntaxError,ValueError):normalized=""
                    if normalized and normalized not in expressions:
                        raise ValueError("Profile expression is not present in the supplied source: "+quote)


def parse_response(content):
    if not isinstance(content,str):raise ValueError("Expected response text")
    text=content.strip()
    fenced=re.fullmatch(r"```(?:json)?\s*\n?(.*?)\s*```",text,flags=re.DOTALL)
    if fenced:text=fenced.group(1)
    def unique_fields(pairs):
        result={}
        for key,value in pairs:
            if key in result:raise ValueError("Duplicate JSON field: "+key)
            result[key]=value
        return result
    options=dict(object_pairs_hook=unique_fields,parse_constant=lambda x:(_ for _ in ()).throw(ValueError(x)))
    try:result=json.loads(text,**options)
    except json.JSONDecodeError as exc:
        # Accept only a missing final object delimiter after otherwise complete
        # fields. Never complete strings, source, nested objects or truncated output.
        if exc.pos!=len(text) or exc.msg!="Expecting ',' delimiter":raise
        result=json.loads(text+"}",**options)
    if not isinstance(result,dict):raise ValueError("Expected JSON object")
    json.dumps(result,allow_nan=False)
    return result


class ModelError(RuntimeError):
    def __init__(self,message,*,retryable=True):
        super().__init__(message);self.retryable=retryable


class Client:
    def __init__(self,config,log_dir,*,cognitive_state=True):
        self.config=config;self.log_dir=log_dir;self.cognitive_state=cognitive_state
    def ask(self,key,role,task,evidence):
        system,user=request(role,task,evidence,cognitive_state=self.cognitive_state)
        cfg=self.config;secret=os.environ.get(cfg["api_key_env"],"").strip()
        if not secret:raise ModelError("Missing model credential environment variable: "+cfg["api_key_env"],retryable=False)
        parameters={k:cfg[k] for k in ("model","thinking","temperature","top_p","max_tokens")}
        parameters["response_format"]={"type":"json_object"}
        correction=""
        for attempt in range(3):
            current_user=user+correction
            started=time.perf_counter()
            record=dict(role=role,model=cfg["model"],request_parameters=parameters,
                        system=system,user=current_user,request_attempt=attempt+1,
                        started_utc=datetime.now(timezone.utc).isoformat())
            try:
                response=requests.post(cfg["endpoint"],headers={"Authorization":"Bearer "+secret},
                    json=dict(parameters,messages=[dict(role="system",content=system),dict(role="user",content=current_user)]),
                    timeout=cfg["timeout_seconds"])
                response.raise_for_status();body=response.json();record["usage"]=body.get("usage")
                record["response_model"]=body.get("model")
                choice=body["choices"][0];content=choice["message"]["content"];record["response"]=content
                record["finish_reason"]=choice.get("finish_reason")
                if choice.get("finish_reason")=="length":raise ValueError("Truncated model output")
                result=parse_response(content)
                check_reply(role,result,evidence,task)
                record["status"]="received";return result
            except (requests.RequestException,ValueError,KeyError,IndexError,TypeError) as exc:
                record["status"]="failed";record["error_type"]=type(exc).__name__;record["error"]=str(exc)[:1000]
                if isinstance(exc,(ValueError,KeyError,IndexError,TypeError)):
                    correction="\nOutput correction: "+str(exc)[:500]+". Return the complete required JSON object only; match all required fields and JSON string escaping. Keep explanations concise and source complete.\n"
                permanent=isinstance(exc,requests.HTTPError) and exc.response is not None and 400<=exc.response.status_code<500 and exc.response.status_code not in (408,429)
                if permanent or attempt==2:
                    raise ModelError("Model request/response failed ("+type(exc).__name__+")",
                                     retryable=not permanent and isinstance(exc,requests.RequestException)) from exc
            finally:
                record["elapsed_seconds"]=time.perf_counter()-started
                # Preserve every response/usage, including failed retries; never record authorization headers.
                folder=self.log_dir/key.split("_",1)[0]/"requests" if re.match(r"g[0-9]{3}_",key) else self.log_dir
                path=folder/(key+"_"+str(time.time_ns())+".json")
                write_json(path,record)
            time.sleep(attempt+1)
