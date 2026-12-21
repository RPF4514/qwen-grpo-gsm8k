if not __debug__: raise RuntimeError('Validation requires assertions')
import sys,tarfile,hashlib,json,math
from pathlib import Path
p=Path(sys.argv[1])
print(p,hashlib.sha256(p.read_bytes()).hexdigest())
with tarfile.open(p,'r:gz') as f:
 def get(name):
  return f.extractfile(name).read()
 def sha(name): return hashlib.sha256(get(name)).hexdigest()
 def obj(name): return json.loads(get(name))
 def lines(name): return [json.loads(x) for x in get(name).splitlines()]
 def stage(sub,n):
  d='runs/'+sub+'/'
  st=obj(d+'pass.json')
  assert st['steps']==n and st['reload_preview'].strip()
  logs=obj(d+'log.json')
  loss=[x['loss'] for x in logs if 'loss' in x]
  assert len(loss)==n and all(map(math.isfinite,loss))
  diffs=list(obj(d+'update.json').values())
  assert max(diffs)>0 and all(map(math.isfinite,diffs))
  raw=get(d+'adapter/adapter_model.safetensors')
  count=int.from_bytes(raw[:8],'little')
  tensors=json.loads(raw[8:8+count])
  assert len(raw)==8+count+max(v['data_offsets'][1] for k,v in tensors.items() if k!='__metadata__')
  print(sub,st['steps'],st['seconds'],st['peak_bytes']/2**30,loss[0],loss[-1],sum(loss)/len(loss),sum(v>0 for v in diffs),len(diffs),max(diffs),hashlib.sha256(raw).hexdigest())
 stage('pilot01/sft',10)
 if p.name=='Qwen-sft.tgz': sys.exit(0)
 stage('pilot01/grpo',5)
 rewards=lines('runs/pilot01/grpo/reward.jsonl')
 assert len(rewards)==5 and all(len(x)==16 and all(v in (0,1) for v in x) for x in rewards)
 print('reward',[sum(x)/16 for x in rewards],sum(map(sum,rewards))/80)
 if p.name in ('Qwen-formal.tgz','Qwen-A.tgz','Qwen-B.tgz'):
  assert 'runs/formal/sft/pass.json' in f.getnames()
 if p.name in ('Qwen-A.tgz','Qwen-B.tgz'):
  assert len(set(r['id'] for r in lines('reports/A.jsonl')))==500
 if p.name=='Qwen-B.tgz': assert 'reports/B.jsonl' in f.getnames()
 if 'runs/formal/sft/pass.json' in f.getnames():
  stage('formal/sft',188)
  assert sha('runs/formal/sft/adapter/adapter_model.safetensors')==get('reports/B.sha256').decode().split()[0]
 if 'reports/B.jsonl' in f.getnames():
  a,b=[lines('reports/'+k+'.jsonl') for k in ('A','B')]
  assert len(a)==len(b)==len(set(x['id'] for x in a))==500 and [x['id'] for x in a]==[x['id'] for x in b]
  for t in (a,b):print([(k,sum(x[k] for x in t)) for k in ('correct','fmt','truncated')])
  print('gains/losses',sum(y['correct']>x['correct'] for x,y in zip(a,b)),sum(y['correct']<x['correct'] for x,y in zip(a,b)))
