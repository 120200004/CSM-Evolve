"""Recompute Supplementary Tables S1/S2 token use from packaged native logs.
Run from any directory: python -B scripts/recompute_search_activity.py
No model calls, external repositories, Git history or generated files are needed.
"""
import bisect
import csv
import datetime as dt
import glob
import hashlib
import json
import re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
NATIVE=ROOT/'data/raw/search_activity/native'
def read(p):
 return json.loads(p.read_text(encoding='utf-8-sig'))
def rows(p):
 return [json.loads(x) for x in p.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
def usage(a):
 u=a.get('usage') or {}
 return (u.get('prompt_tokens',0) or 0)+(u.get('completion_tokens',0) or 0)
def csvrows(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
RESULT=[]
def save(table,fw,run,g,token,full,expected,phase=None):
 assert token==expected,(table,fw,run,token,expected)
 RESULT.append(dict(table=table,framework=fw,run=run,first_attainment_generation=g,tokens=token,full_search_tokens=full,diagnosis_strategy_tokens=phase))
def cutoff(fw,run):
 h=read(ROOT/f'data/raw/frameworks/search_history/{fw}/circle21.json')['runs'][run]['generations']
 return next(x['generation'] for x in h if x['best_original_value']==h[-1]['best_original_value'])
for i,expected in enumerate([6148692,3245743,2453717],1):
 run=f'run_{i:02}';g=cutoff('CSM-Evolve',run);base=NATIVE/f'frameworks/CSM-Evolve/task_sources/CirclePacking/circle_results/n21/{run}'
 lines=[]
 for p in base.glob('logs/*.log'):lines+=p.read_text(encoding='utf-8-sig').splitlines()
 generation=0;total=kept=phase=0
 for s in lines:
  m=re.search(r'Starting generation (\d+)/',s)
  if m:generation=int(m[1])
  m=re.search(r'\(input: (\d+) tokens, output: (\d+) tokens\)',s)
  if m and generation>0:
   t=int(m[1])+int(m[2]);total+=t
   if generation<=g:
    kept+=t
    if 'llm_phase0_diagnosis_' in s or 'llm_phase1_selection_' in s:phase+=t
 save('S1','CSM-Evolve',run,g,kept,total,expected,phase)
for i,expected in enumerate([1017279,320103,523371],1):
 run=f'run_{i:02}';g=cutoff('EoH',run);base=NATIVE/f'frameworks/EoH/runs/formal/circle_packing_rect_21/{run}';a=rows(base/'llm.jsonl')
 probes={j for j,x in enumerate(a) if any('1+1=?' in m['content'] for m in x['messages'])}
 end=len(a)-1
 if g<30:
  samples=read(next(base.glob('results/samples/samples_1~*.json')));code=next(x['code'] for x in samples if x['sample_order']==3*g);key=code[code.index('# EVOLVE-BLOCK-START'):].strip();end=next(j for j,x in enumerate(a) if key in x['response'])
 save('S1','EoH',run,g,sum(usage(x) for j,x in enumerate(a) if j<=end and j not in probes),sum(usage(x) for j,x in enumerate(a) if j not in probes),expected)
for i,expected in enumerate([592857,8717,477979],1):
 run=f'run_{i:02}';g=cutoff('OpenEvolve',run);base=NATIVE/f'frameworks/openevolve/runs/formal/circle_packing_rect_21/{run}';a=rows(base/'llm.jsonl')
 if i==1:a=a[5:35]
 # Formal records are chronological. Run 3's sole extra retry is after cutoff 23.
 programs=[read(p) for p in base.glob('checkpoints/checkpoint_30/programs/*.json')]
 for j,row in enumerate(a[:g],1):
  assert any(p['iteration_found']==j and any(isinstance(v,dict) and row['response'] in v.get('responses',[]) and v.get('user') in [m['content'] for m in row['messages'] if m['role']=='user'] for v in (p.get('prompts') or {}).values()) for p in programs),(run,j)
 save('S1','OpenEvolve',run,g,sum(usage(x) for x in a[:g]),sum(usage(x) for x in a),expected)
for i,expected in enumerate([2918273,4081190,5549451],1):
 run=f'run_{i:02}';g=cutoff('Science-CodeEvolve',run);base=NATIVE/f'frameworks/science-codeevolve/runs/formal/circle_packing_rect_21/{run}';total=kept=0
 for p in base.glob('island_*/logs/run*.log'):
  epoch=0
  for s in p.read_text(encoding='utf-8-sig').splitlines():
   m=re.search(r'= EPOCH (\d+) =',s)
   if m:epoch=int(m[1])
   m=re.search(r'Successfully retrieved response, using (\d+) prompt tokens and (\d+) completion tokens',s)
   if m and epoch>0:
    t=int(m[1])+int(m[2]);total+=t
    if epoch<=g:kept+=t
 save('S1','CodeEvolve',run,g,kept,total,expected)
for i,(run,expected) in enumerate(zip(['ch150','ch150_run2','ch150_run3'],[3151776,2580861,3390373])):
 base=NATIVE/f'three_framework_comparison/runs/search/csm_evolve/{run}/search_run';h=csvrows(base/'generation_summary.csv');v=float(h[-1]['best_score']);hit=next(x for x in h if float(x['best_score'])==v);g=int(hit['generation']);end=hit['timestamp'];a=csvrows(base/'llm_logs/llm_request_summary.csv');kept=[x for x in a if x['time']<=end];token=lambda x:int(x['total_tokens'] or 0)
 save('S2','CSM-Evolve',run,g,sum(map(token,kept)),sum(map(token,a)),expected,sum(token(x) for x in kept if x['phase'] in ['phase0_diagnosis','phase1_strategy']))
for run,expected in zip(['ch150','ch150_run2','ch150_run3'],[67239,46030,33536]):
 base=NATIVE/f'three_framework_comparison/runs/search/llamea/{run}';h=read(base/'search_checkpoint.json');v=h['best']['fitness'];g=min(x['generation'] for x in h['history'] if x.get('fitness')==v);a=sorted([read(p) for p in base.glob('llm_requests/llamea/*.json')],key=lambda x:x['timestamp_unix']);ts=[usage(x.get('response') or {}) for x in a];save('S2','LLaMEA',run,g,sum(ts[:g]),sum(ts),expected)
for run,expected in zip(['ch150','ch150_run2','ch150_run3'],[564598,991653,991758]):
 base=NATIVE/f'three_framework_comparison/runs/search/reevo/{run}';h=read(base/'search_checkpoint.json');v=h['best_obj_overall'];g=next(x['generation'] for x in h['generation_metrics'] if x['best_score']==v);markers=[]
 for s in (base/'run.log').read_text(encoding='utf-8-sig').splitlines():
  m=re.search(r'^\[([0-9-]+ [0-9:]+,[0-9]+)\].*Search generation (\d+)/',s)
  if m:markers.append((dt.datetime.strptime(m[1],'%Y-%m-%d %H:%M:%S,%f').replace(tzinfo=dt.timezone(dt.timedelta(hours=8))).timestamp(),int(m[2])))
 markers.sort();total=kept=0
 for p in base.glob('llm_requests/reevo/*.json'):
  a=read(p);j=bisect.bisect_right([x[0] for x in markers],a['timestamp_unix'])-1
  if j>=0:
   t=usage(a.get('response') or {});total+=t
   if markers[j][1]<=g:kept+=t
 save('S2','ReEvo',run,g,kept,total,expected)
for table in ['S1','S2']:
 for fw in dict.fromkeys(x['framework'] for x in RESULT if x['table']==table):
  a=[x for x in RESULT if x['table']==table and x['framework']==fw];print(table,fw,'first_attainment_generations='+str([x['first_attainment_generation'] for x in a]),'mean_first_attainment_generation='+f"{sum(x['first_attainment_generation'] for x in a)/3:.2f}",'mean_tokens='+f"{sum(x['tokens'] for x in a)/3:,.2f}")
for fw in ['CSM-Evolve']:
 for table in ['S1','S2']:
  a=[x for x in RESULT if x['table']==table and x['framework']==fw];n=sum(x['diagnosis_strategy_tokens'] for x in a);d=sum(x['tokens'] for x in a);print(table,'combined diagnosis + strategy',n,'/',d,f'={100*n/d:.1f}%')
print('PASS: all 21 searches reproduced from packaged native records.')
