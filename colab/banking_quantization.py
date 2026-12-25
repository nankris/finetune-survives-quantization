"""Resumable Banking77 fine-tuning and same-runtime quantization experiment.
Run only in the documented Colab T4 environment. No hosted inference APIs.
"""
import argparse, csv, gc, hashlib, io, json, os, pathlib, re, signal, subprocess, sys, time
os.environ.update(OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false', USE_TF='0', USE_FLAX='0')
MODEL='Qwen/Qwen3-1.7B'; REV='70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'
DATA_REV='57ec275d8078af65b7731c2a98be812d844a6d6b'
GSM_REV='740312add88f781978c0658806c59bc2815b9866'
SEEDS=[17,29,43]; PRECISIONS=['BF16','Q4_K_M','Q3_K_M']
p=argparse.ArgumentParser(); p.add_argument('--root',required=True); p.add_argument('--stage',default='all',choices=['all','data','pilot-train','train','merge','evaluate']); p.add_argument('--seed',type=int,default=17); p.add_argument('--guard',action='store_true'); args=p.parse_args()
R=pathlib.Path(args.root); R.mkdir(parents=True,exist_ok=True); L=pathlib.Path('/content/llama.cpp')
def save(path,obj):
    path=pathlib.Path(path); tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(obj,indent=2)); tmp.replace(path)
def read(path): return json.loads(pathlib.Path(path).read_text())
def run(cmd): subprocess.run([str(x) for x in cmd],check=True)
def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL,revision=REV)
def prompt(text,names):
    return 'Classify the banking request. Reply with only the intent number.\n'+ '\n'.join(f'{i}: {name}' for i,name in enumerate(names))+'\n\nRequest: '+text

def data():
    if (R/'data.json').exists(): return
    import requests, numpy as np
    from datasets import load_dataset
    base=f'https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/{DATA_REV}/banking_data/'
    def get(name):
        r=requests.get(base+name,timeout=120); r.raise_for_status(); return r.text
    names=json.loads(get('categories.json')); train=list(csv.DictReader(io.StringIO(get('train.csv')))); test=list(csv.DictReader(io.StringIO(get('test.csv'))))
    assert len(names)==77 and len(test)==3080
    tok=tokenizer(); rng=np.random.default_rng(17)
    def item(r,i):
        text=prompt(r['text'],names); rendered=tok.apply_chat_template([{'role':'user','content':text}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        return {'id':i,'text':r['text'],'gold':names.index(r['category']),'prompt':rendered}
    tr=[item(train[int(i)],int(i)) for i in rng.permutation(len(train))[:8000]]; te=[item(r,i) for i,r in enumerate(test)]
    assert max(len(tok.encode(x['prompt'],add_special_tokens=False)) for x in tr+te)<1530
    gs=load_dataset('openai/gsm8k','main',revision=GSM_REV,split='test')
    guard=[]
    for i in rng.permutation(len(gs))[:500]:
        x=gs[int(i)]; s='Solve this math problem. Show your work briefly, then give the final answer as #### followed by the number.\n\n'+x['question']
        guard.append({'id':int(i),'gold':float(x['answer'].split('####')[-1].strip().replace(',','')),'prompt':tok.apply_chat_template([{'role':'user','content':s}],tokenize=False,add_generation_prompt=True,enable_thinking=False)})
    save(R/'data.json',{'model':MODEL,'revision':REV,'banking_revision':DATA_REV,'gsm_revision':GSM_REV,'names':names,'train':tr,'test':te,'guard':guard,'exact_train_test_text_overlap':len({x['text'] for x in tr}&{x['text'] for x in te})})
    save(R/'environment.json',{'pip_freeze':subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True),'llama_commit':subprocess.check_output(['git','-C',str(L),'rev-parse','HEAD'],text=True),'gpu':subprocess.check_output(['nvidia-smi'],text=True)})

def train(pilot=False):
    import torch
    torch.set_num_threads(2)
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig, Trainer, TrainingArguments, set_seed
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from datasets import Dataset
    s=args.seed; target=R/('training-pilot' if pilot else f'seed-{s}')
    if (target/'TRAIN_COMPLETE').exists(): return
    target.mkdir(exist_ok=True); set_seed(s); tok=tokenizer()
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,device_map={'':0},torch_dtype=torch.float16,quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16))
    model=prepare_model_for_kbit_training(model); model=get_peft_model(model,LoraConfig(r=16,lora_alpha=32,lora_dropout=0.0,target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],task_type='CAUSAL_LM')); model.config.use_cache=False
    records=[]
    for x in read(R/'data.json')['train']:
        pre=tok.encode(x['prompt'],add_special_tokens=False); ans=tok.encode(str(x['gold'])+tok.eos_token,add_special_tokens=False)
        assert len(pre)+len(ans)<=1536
        records.append({'input_ids':pre+ans,'labels':[-100]*len(pre)+ans})
    def collate(batch):
        n=max(len(x['input_ids']) for x in batch)
        return {'input_ids':torch.tensor([x['input_ids']+[tok.pad_token_id]*(n-len(x['input_ids'])) for x in batch]),'labels':torch.tensor([x['labels']+[-100]*(n-len(x['labels'])) for x in batch]),'attention_mask':torch.tensor([[1]*len(x['input_ids'])+[0]*(n-len(x['input_ids'])) for x in batch])}
    cfg=TrainingArguments(output_dir=str(target/'checkpoints'),num_train_epochs=1,max_steps=8 if pilot else -1,per_device_train_batch_size=2,gradient_accumulation_steps=16,learning_rate=2e-4,lr_scheduler_type='cosine',warmup_ratio=.03,fp16=True,gradient_checkpointing=True,save_steps=25,save_total_limit=2,logging_steps=5,report_to='none',seed=s,data_seed=s,dataloader_num_workers=0,optim='adamw_torch',max_grad_norm=1.0)
    trainer=Trainer(model=model,args=cfg,train_dataset=Dataset.from_list(records),data_collator=collate)
    checkpoints=sorted((target/'checkpoints').glob('checkpoint-*'),key=lambda x:int(x.name.split('-')[-1])); t=time.time()
    result=trainer.train(resume_from_checkpoint=str(checkpoints[-1]) if checkpoints else None)
    model.save_pretrained(target/'adapter'); tok.save_pretrained(target/'adapter'); save(target/'training.json',{'seconds':time.time()-t,'metrics':result.metrics,'seed':s,'pilot':pilot}); (target/'TRAIN_COMPLETE').touch()

def merge():
    import torch
    torch.set_num_threads(2)
    from transformers import AutoModelForCausalLM
    from peft import PeftModel
    target=R/f'seed-{args.seed}'; dst=target/'merged'
    if (dst/'MERGE_COMPLETE').exists(): return
    assert (target/'TRAIN_COMPLETE').exists(), 'Training must finish before merging'
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,torch_dtype=torch.bfloat16,device_map={'':'cpu'},low_cpu_mem_usage=True)
    model=PeftModel.from_pretrained(model,target/'adapter').merge_and_unload(); model.to(torch.bfloat16)
    # A completion marker, rather than config.json, controls downstream use.
    model.save_pretrained(dst,max_shard_size='2GB'); tokenizer().save_pretrained(dst); (dst/'MERGE_COMPLETE').touch()

def evaluate():
    import requests
    data=read(R/'data.json'); target=R/f'seed-{args.seed}'; target.mkdir(exist_ok=True)
    if args.seed==0:
        from huggingface_hub import snapshot_download
        src=pathlib.Path(snapshot_download(MODEL,revision=REV)); precisions=['BF16']
    else:
        src=target/'merged'; assert (src/'MERGE_COMPLETE').exists(); precisions=PRECISIONS
    full=target/'BF16.gguf'
    if not full.exists():
        run([sys.executable,L/'convert_hf_to_gguf.py',src,'--outfile',str(full)+'.tmp','--outtype','bf16']); pathlib.Path(str(full)+'.tmp').replace(full)
    for prec in precisions:
        path=target/f'{prec}.gguf'
        if not path.exists():
            run([L/'build/bin/llama-quantize',full,str(path)+'.tmp',prec]); pathlib.Path(str(path)+'.tmp').replace(path)
        tasks=[('banking',data['test'],8)]
        if args.guard: tasks.append(('gsm',data['guard'],1024))
        log=(target/f'{prec}-server.log').open('a')
        server=subprocess.Popen([str(L/'build/bin/llama-server'),'-m',str(path),'-ngl','99','-c','4096','--parallel','1','--port','8080','--host','127.0.0.1','-t','2'],stdout=log,stderr=log)
        try:
            for _ in range(300):
                if server.poll() is not None: raise RuntimeError('Server failed; see saved server log')
                try:
                    if requests.get('http://127.0.0.1:8080/health',timeout=2).ok: break
                except requests.RequestException: pass
                time.sleep(1)
            else: raise TimeoutError('Server startup')
            for task,items,cap in tasks:
                dest=target/f'{prec}-{task}.jsonl'; done={}
                if dest.exists():
                    for line in dest.read_text().splitlines():
                        r=json.loads(line); assert r['id'] not in done; done[r['id']]=r
                t=time.time(); new=0
                with dest.open('a',buffering=1) as f:
                    for x in items:
                        if x['id'] in done: continue
                        response=requests.post('http://127.0.0.1:8080/completion',json={'prompt':x['prompt'],'temperature':0,'seed':17,'n_predict':cap,'cache_prompt':True},timeout=600); response.raise_for_status(); z=response.json(); text=z['content']
                        if task=='banking': pred=int(text.strip()) if re.fullmatch(r'\d{1,2}',text.strip()) and 0<=int(text.strip())<77 else None
                        else:
                            numbers=re.findall(r'####\s*([-+]?\d*\.?\d+)',text.replace(',','')); pred=float(numbers[-1]) if numbers else None
                        assert 'stop_type' in z, 'Stop-reason schema changed; inspect before continuing'
                        r={'id':x['id'],'seed':args.seed,'precision':prec,'task':task,'gold':x['gold'],'prediction':pred,'correct':pred==x['gold'],'text':text,'tokens':z.get('tokens_predicted'),'stop_type':z['stop_type'],'timings':z.get('timings')}; f.write(json.dumps(r)+'\n'); f.flush(); os.fsync(f.fileno()); new+=1
                        if new==32:
                            elapsed=time.time()-t; estimate=elapsed/32*len(items)
                            save(target/f'{prec}-{task}-pilot.json',{'n':32,'seconds':elapsed,'projected_arm_seconds':estimate})
                            if task=='banking' and estimate*10>7*3600: raise RuntimeError('Pilot projects more than seven evaluation hours; preserve partial outputs and stop')
                assert len(done)+new==len(items)
            save(target/f'{prec}-size.json',{'bytes':path.stat().st_size})
        finally:
            server.terminate()
            try: server.wait(timeout=20)
            except subprocess.TimeoutExpired: server.kill(); server.wait()
            log.close()

def all_stages():
    budget=R/'budget_start.json'
    if not budget.exists(): raise RuntimeError('Create budget_start.json in the first notebook cell')
    def child(stage,seed=17):
        remaining=10*3600-(time.time()-read(budget)['unix_time'])
        if remaining<=60: raise RuntimeError('Ten-hour / eighteen-CU budget exhausted')
        cmd=[sys.executable,__file__,'--root',str(R),'--stage',stage,'--seed',str(seed)]+(['--guard'] if args.guard else [])
        process=subprocess.Popen(cmd,start_new_session=True)
        try:
            code=process.wait(timeout=remaining)
            if code: raise RuntimeError(f'Stage {stage} failed with exit {code}')
        except subprocess.TimeoutExpired:
            os.killpg(process.pid,signal.SIGTERM); raise RuntimeError('Hard wall-time cap reached')
    child('data'); child('pilot-train')
    pilot=read(R/'training-pilot'/'training.json'); projection=pilot['seconds']/8*250*3
    save(R/'training_projection.json',{'projected_seconds':projection,'basis':'8 pilot optimizer steps, 250 per seed, three seeds'})
    if projection>5*3600: raise RuntimeError('Training pilot projects more than five hours; stop without changing protocol')
    for seed in SEEDS:
        child('train',seed); child('merge',seed); child('evaluate',seed)
    child('evaluate',0)
    save(R/'COMPLETE.json',{'elapsed_wall_seconds':time.time()-read(budget)['unix_time'],'guard_requested':args.guard})
if args.stage=='all': all_stages()
elif args.stage=='data': data()
elif args.stage=='pilot-train': train(True)
elif args.stage=='train': train()
elif args.stage=='merge': merge()
else: evaluate()
