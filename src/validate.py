import json,sys,torch
from pathlib import Path
from src.score import score
from transformers import AutoTokenizer,AutoModelForCausalLM
from peft import PeftModel
tag=sys.argv[1]
assert tag in ['A','B']
torch.manual_seed(42)
tok=AutoTokenizer.from_pretrained('./base',padding_side='left')
m=AutoModelForCausalLM.from_pretrained('./base',torch_dtype=torch.bfloat16)
if tag=='B': m=PeftModel.from_pretrained(m,'runs/formal/sft/adapter')
m.cuda().eval()
rows=[json.loads(x) for x in open('data/prepared/val.jsonl')]
assert len(set(x['id'] for x in rows))==len(rows)==500
out=Path('reports')/(tag+'.jsonl')
hits=0
with out.open('x') as f, torch.inference_mode():
 for i in range(0,len(rows),32):
  batch=rows[i:i+32]
  prompts=[tok.apply_chat_template(x['prompt'],tokenize=False,add_generation_prompt=True) for x in batch]
  inputs=tok(prompts,padding=True,add_special_tokens=False,return_tensors='pt').to('cuda')
  outputs=m.generate(**inputs,do_sample=False,max_new_tokens=384,pad_token_id=tok.pad_token_id)[:,inputs.input_ids.shape[1]:].cpu()
  for x,ids in zip(batch,outputs):
   truncated=len(ids)==384 and not any(t in m.generation_config.eos_token_id for t in ids.tolist()) if isinstance(m.generation_config.eos_token_id,list) else len(ids)==384 and tok.eos_token_id not in ids
   text=tok.decode(ids,skip_special_tokens=True)
   correct,fmt=score(text,x['gold'],truncated)
   hits+=correct
   print(json.dumps(dict(id=x['id'],gold=x['gold'],response=text,correct=correct,fmt=fmt,truncated=truncated)),file=f,flush=True)
  print(tag,i+len(batch),hits,flush=True)
