import json, unittest, re
from src.prepare import root,cfg,digest
from src.score import score

class Prepared(unittest.TestCase):
    def test_partitions(self):
        test={digest(' '.join(json.loads(x)['question'].casefold().split())) for x in (root/'data/raw/test.jsonl').read_text().splitlines()}
        shapes=set()
        manifest=[json.loads(x) for x in (root/'reports/manifest.jsonl').read_text().splitlines()]
        self.assertEqual(len(manifest),len({x['id'] for x in manifest}))
        for name in ['val','sft','grpo']:
            part=[json.loads(x) for x in (root/f'data/prepared/{name}.jsonl').read_text().splitlines()]
            self.assertEqual(len(part),cfg[name])
            self.assertEqual([x['id'] for x in part],[x['id'] for x in manifest if x['split']==name])
            local=set()
            for x in part:
                q=x['prompt'][0]['content'].removesuffix('\n'+cfg['instruction'])
                key=' '.join(q.casefold().split())
                self.assertEqual(digest(key),x['id'])
                self.assertNotIn(x['id'],test)
                self.assertEqual(set(x),{'id','prompt','completion' if name=='sft' else 'gold'})
                local.add(re.sub(r'\d+','#',key))
            self.assertFalse(local & shapes)
            shapes.update(local)
