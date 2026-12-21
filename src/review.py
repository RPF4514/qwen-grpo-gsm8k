import json
from src.prepare import root
source=(root/'data/raw/train.jsonl').read_text().splitlines()
manifest=[json.loads(x) for x in (root/'reports/manifest.jsonl').read_text().splitlines()]
for name in ['val','sft','grpo']:
    rows=[x for x in manifest if x['split']==name]
    for x in rows[:10]:
        r=json.loads(source[x['line']-1])
        print(name,x['line'],r['question'],r['answer'].split('####')[-1])
