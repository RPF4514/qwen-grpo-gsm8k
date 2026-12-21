import json, random, hashlib, re, urllib.request
from pathlib import Path
from src.score import score, number

root=Path(__file__).resolve().parents[1]
cfg=json.loads((root/'configs/plan.json').read_text())
blobs={'train':'7d97154b91aef28d01c3301741c81ce90039a4b1','test':'e4c2ff4942b9a78bd74f04141224c11e28d12dc9'}
def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()
def read(name):
    file=root/'data/raw'/f'{name}.jsonl'
    if not file.exists():
        file.parent.mkdir(exist_ok=True,parents=True)
        raw=urllib.request.urlopen(f'https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/{name}.jsonl',timeout=60).read()
    else:
        raw=file.read_bytes()
    if hashlib.sha1(b'blob %d\0'%len(raw)+raw).hexdigest()!=blobs[name]:
        raise ValueError('Source revision changed: '+name)
    if not file.exists():
        file.write_bytes(raw)
    for i,line in enumerate(raw.decode().splitlines(),1):
        row=json.loads(line)
        q=row['question'].strip()
        key=' '.join(q.casefold().split())
        yield digest(key),digest(re.sub(r'\d+','#',key)),i,q,row
def dump(path,rows):
    data=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows)
    path.write_bytes(data.encode())
    return digest(data)
def main():
    out=root/'data/prepared'
    out.mkdir(parents=True,exist_ok=True)
    test=list(read('test'))
    ids={x[0] for x in test}
    shapes={x[1] for x in test}
    stats={'test':len(test),'duplicate':0,'overlap':0,'numeric_variant':0}
    seen={}
    for h,k,i,q,row in read('train'):
        if h in seen:
            stats['duplicate']+=1
            continue
        if h in ids or k in shapes:
            stats['overlap' if h in ids else 'numeric_variant']+=1
            continue
        steps,sep,gold=row['answer'].rpartition('#### ')
        if not sep or not steps.strip():
            raise ValueError(i)
        ans=re.sub(r'<<[^<>]*>>','',steps).rstrip()+'\n#### '+gold.strip()
        label=str(number(gold))
        if '<<' in ans or score(ans,label)!=(1,1):
            raise ValueError((i,ans))
        seen[h]=(k,i,q,ans,label)
    keys=sorted(seen)
    random.Random(cfg['seed']).shuffle(keys)
    manifests=[]
    parts={}
    occupied=set(shapes)
    for name in ['val','sft','grpo','reserve']:
        rows=[]
        group=set()
        rest=[]
        for h in keys:
            k,i,q,ans,label=seen[h]
            if name!='reserve' and (len(rows)>=cfg[name] or k in occupied):
                rest.append(h)
                continue
            group.add(k)
            manifests.append(dict(split=name,id=h,line=i))
            if name=='reserve':
                continue
            rec=dict(id=h,prompt=[dict(role='user',content=q+'\n'+cfg['instruction'])])
            if name=='sft':
                rec['completion']=[dict(role='assistant',content=ans)]
            else:
                rec['gold']=label
            rows.append(rec)
        keys=rest
        occupied.update(group)
        if name!='reserve':
            if len(rows)!=cfg[name]:
                raise ValueError(name)
            stats[name]=len(rows)
            parts[name]=dump(out/(name+'.jsonl'),rows)
    stats['reserve']=len(seen)-sum(cfg[x] for x in ('sft','val','grpo'))
    stats['checked_labels']=len(seen)
    parts['manifest']=dump(root/'reports/manifest.jsonl',manifests)
    stats['sha256']=parts
    stats['source_blobs']=blobs
    (root/'reports/audit.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(stats)
if __name__=='__main__':
    main()
