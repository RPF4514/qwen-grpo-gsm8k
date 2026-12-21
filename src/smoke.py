"""P2 smoke runs or P3 supervised training. Run sequentially on one already authorized GPU."""
import argparse,json,math,time
from src.prepare import root,cfg
from src.score import reward
from src.diagnostics import export

def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['sft','grpo'])
    p.add_argument('--revision',required=True,help='Model commit SHA')
    p.add_argument('--run',required=True,help='New experiment directory name')
    args=p.parse_args()
    import re
    if not re.fullmatch('[a-f0-9]{40}',args.revision) or not re.fullmatch('[a-zA-Z0-9_-]+',args.run):
        p.error('Invalid revision or run name')
    import torch
    from datasets import load_dataset
    from transformers import AutoTokenizer,AutoModelForCausalLM,set_seed
    from peft import LoraConfig,get_peft_model,PeftModel
    from trl import SFTConfig,SFTTrainer,GRPOConfig,GRPOTrainer
    if torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Expected one visible BF16 GPU')
    stage=args.stage
    formal=args.run=='formal'
    if formal:
        import subprocess
        subprocess.run(['bash','gate.sh','grpo'],cwd=root,check=True)
        if stage!='sft': raise ValueError('Formal GRPO is out of scope')
        for st,k in [('sft',10),('grpo',5)]:
            prev=json.loads((root/'runs'/'pilot01'/st/'pass.json').read_text())
            assert prev['revision']==args.revision and prev['steps']==k
    work=root/'runs'/args.run
    dest=work/stage
    parent=work/'sft'
    if stage=='grpo' and json.loads((parent/'pass.json').read_text())['revision']!=args.revision:
        raise ValueError('Check SFT parent revision')
    dest.mkdir(parents=True,exist_ok=False)
    set_seed(cfg['seed'])
    tok=AutoTokenizer.from_pretrained(cfg['model'],revision=args.revision)
    base=AutoModelForCausalLM.from_pretrained(cfg['model'],revision=args.revision,torch_dtype=torch.bfloat16)
    ds=load_dataset('json',data_files=str(root/f'data/prepared/{stage}.jsonl'),split='train')
    common=dict(output_dir=str(dest),seed=cfg['seed'],bf16=True,report_to='none',
                logging_steps=1,save_strategy='steps' if formal else 'no',save_steps=50,save_total_limit=2,gradient_checkpointing=True,
                gradient_checkpointing_kwargs={'use_reentrant':False},
                gradient_accumulation_steps=16,per_device_train_batch_size=1,
                logging_nan_inf_filter=False,lr_scheduler_type='constant')
    if stage=='sft':
        l=cfg['lora']
        model=get_peft_model(base,LoraConfig(task_type='CAUSAL_LM',r=l['r'],lora_alpha=l['alpha'],
                          target_modules=l['targets'],lora_dropout=l['dropout']))
        opt=SFTConfig(**common,learning_rate=cfg['sft_options']['lr'],max_steps=-1 if formal else 10,num_train_epochs=1,
                      completion_only_loss=True,max_length=1024)
        trainer=SFTTrainer(model=model,args=opt,processing_class=tok,train_dataset=ds)
        lengths=[len(r['input_ids']) for r in trainer.train_dataset]
        (dest/'lengths.json').write_text(json.dumps(dict(n=len(lengths),longest=max(lengths),over=sum(v>1024 for v in lengths))))
        assert max(lengths)<=1024
        for row in trainer.train_dataset.select(range(10)):
            batch=trainer.data_collator([row])
            y=batch['labels'][0]
            if y[0].item()!=-100 or '####' not in tok.decode(y[y!=-100].tolist()):
                raise ValueError('Check prompt masking / truncation')
    else:
        model=PeftModel.from_pretrained(base,str(parent/'adapter'),is_trainable=True)
        # Avoid losing input gradients when reloading the trainable adapter.
        common['gradient_checkpointing']=False
        common.pop('gradient_checkpointing_kwargs')
        model.enable_input_require_grads()
        if not any(p.requires_grad for p in model.parameters()):
            raise RuntimeError("No trainable adapter")
        opt=GRPOConfig(**common,learning_rate=cfg['grpo_options']['lr'],max_steps=5,
                       num_generations=4,max_completion_length=384,temperature=0.8,top_p=0.95,
                       beta=0.0,remove_unused_columns=False)
        def correct(completions,gold,prompts,**kw):
            scores=[reward(c[-1]['content'],g) for c,g in zip(completions,gold)]
            if len(scores)!=16:
                raise ValueError('Unexpected generation batch size')
            for i in range(0,16,4):
                if any(x!=prompts[i] for x in prompts[i:i+4]):
                    raise ValueError('Bad grouping')
            with (dest/'reward.jsonl').open('a') as f:
                print(json.dumps(scores),file=f)
            return scores
        trainer=GRPOTrainer(model=model,args=opt,processing_class=tok,train_dataset=ds,reward_funcs=correct)
    before={n:w.detach().cpu().clone() for n,w in model.named_parameters() if w.requires_grad}
    torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    result=trainer.train()
    torch.cuda.synchronize()
    secs=time.monotonic()-start
    peak=torch.cuda.max_memory_allocated()
    logs=trainer.state.log_history
    (dest/'log.json').write_text(json.dumps(logs,indent=2))
    export(dest)
    if result.global_step!=(188 if formal else opt.max_steps) or not math.isfinite(result.training_loss) or any(
            not math.isfinite(row.get('loss',0)) for row in logs):
        raise RuntimeError('Invalid training run')
    if not any(not torch.equal(before[n],w.detach().cpu()) for n,w in model.named_parameters() if n in before):
        raise RuntimeError('No update. Inspect masks or same-reward groups')
    diffs={n:(w.detach().cpu().float()-before[n].float()).abs().max().item() for n,w in model.named_parameters() if n in before}
    if not all(math.isfinite(v) for v in diffs.values()):
        raise RuntimeError("Nonfinite parameters")
    (dest/'update.json').write_text(json.dumps(diffs,indent=2))
    model.save_pretrained(dest/'adapter')
    import gc
    del trainer, model, base
    gc.collect()
    torch.cuda.empty_cache()
    fresh=AutoModelForCausalLM.from_pretrained(cfg['model'],revision=args.revision,torch_dtype=torch.bfloat16)
    m=PeftModel.from_pretrained(fresh,str(dest/'adapter')).cuda().eval()
    x=tok.apply_chat_template(ds[0]['prompt'],add_generation_prompt=True,return_tensors='pt').cuda()
    with torch.no_grad():
        out=m.generate(x,attention_mask=torch.ones_like(x),max_new_tokens=64,do_sample=False)
    answer=tok.decode(out[0,x.shape[1]:],skip_special_tokens=True)
    if not answer.strip():
        raise RuntimeError('Empty reload generation')
    report=dict(revision=args.revision,steps=result.global_step,seconds=secs,peak_bytes=peak,
                gpu=torch.cuda.get_device_name(),reload_preview=answer)
    (dest/'pass.json').write_text(json.dumps(report,indent=2))
    print(report)
if __name__=='__main__':
    main()
