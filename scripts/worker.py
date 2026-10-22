import os,sys,json,time,pathlib,re,random,subprocess,gc
os.environ['USE_TF']='0'
os.environ['USE_FLAX']='0'
ROOT=pathlib.Path('/content/finetune-quantization');os.chdir(ROOT)
RESULTS=ROOT/'results';RESULTS.mkdir(exist_ok=True)
SEED=49
MODEL='Qwen/Qwen3-8B'
def save(path,x):
    path=pathlib.Path(path);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2));tmp.replace(path)
def prompt(row,task):
    if task=='ag':return 'Classify this news article. Reply with only the category number: 1 = World, 2 = Sports, 3 = Business, 4 = Science/Technology.\n\nArticle: '+row['text']
    return 'Solve this math problem. Show your work briefly, then give the final answer as #### followed by the number.\n\n'+row['question']
def chat(tok,row,task):return tok.apply_chat_template([{'role':'user','content':prompt(row,task)}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
def extract(text,task):
    if task=='ag':
        m=re.fullmatch(r'\s*([1-4])\s*[.!]?\s*',text);return int(m.group(1))-1 if m else None
    text=text.replace(',','')
    matches=re.findall(r'####\s*([-+]?\d*\.?\d+)',text)
    if not matches:matches=re.findall(r'[-+]?\d*\.?\d+',text)
    if not matches:return None
    try:return float(matches[-1])
    except ValueError:return None
def seed():
    import torch,numpy as np
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(4)
def data():
    if (RESULTS/'data.json').exists() and (RESULTS/'paths.json').exists():return
    from datasets import load_dataset
    from huggingface_hub import snapshot_download,model_info
    ag=load_dataset('ag_news');gs=load_dataset('openai/gsm8k','main')
    train=ag['train'].shuffle(seed=SEED).select(range(8000))
    import numpy as np
    rng=np.random.default_rng(SEED)
    ai=rng.permutation(len(ag['test']))[:1000];gi=rng.permutation(len(gs['test']))[:200]
    a=[dict(ag['test'][int(i)],id=int(i)) for i in ai];g=[dict(gs['test'][int(i)],id=int(i)) for i in gi]
    save(RESULTS/'data.json',{'train':list(train),'ag':a,'gsm':g,'seed':SEED,'ag_fingerprint':ag['test']._fingerprint,'gsm_fingerprint':gs['test']._fingerprint})
    info=model_info(MODEL);path=snapshot_download(MODEL,revision=info.sha,ignore_patterns=['*.gguf','*.bin'])
    save(RESULTS/'paths.json',{'base':path,'ft':str(ROOT/'merged'),'model_revision':info.sha})
    print('DATA and MODEL READY',info.sha,flush=True)
def load(kind,precision):
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM,BitsAndBytesConfig
    paths=json.load(open(RESULTS/'paths.json'));path=paths[kind]
    tok=AutoTokenizer.from_pretrained(path,padding_side='left');tok.pad_token=tok.eos_token
    kw=dict(torch_dtype=torch.bfloat16,device_map={'':'cuda:0'},attn_implementation='sdpa')
    if precision=='NF4':kw['quantization_config']=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)
    model=AutoModelForCausalLM.from_pretrained(path,**kw);model.eval();return model,tok

def train():
    if (ROOT/'adapter/COMPLETE').exists():return
    import torch
    from transformers import Trainer,TrainingArguments
    from peft import LoraConfig,get_peft_model,prepare_model_for_kbit_training
    seed();model,tok=load('base','NF4');model.train();model.config.use_cache=False
    model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False})
    model=get_peft_model(model,LoraConfig(r=16,lora_alpha=32,lora_dropout=0.05,bias='none',task_type='CAUSAL_LM',target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']))
    model.print_trainable_parameters()
    rows=[]
    for row in json.load(open(RESULTS/'data.json'))['train']:
        ids=tok.encode(chat(tok,row,'ag'),add_special_tokens=False)
        suffix=tok.encode(str(row['label']+1)+'<|im_end|>',add_special_tokens=False)
        # Keep instruction and beginning of article; always retain answer tokens.
        ids=ids if len(ids)+len(suffix)<=384 else ids[:384-len(suffix)-12]+ids[-12:]
        rows.append({'input_ids':ids+suffix,'labels':[-100]*len(ids)+suffix})
    def collate(batch):
        n=max(len(x['input_ids']) for x in batch)
        return {'input_ids':torch.tensor([x['input_ids']+[tok.pad_token_id]*(n-len(x['input_ids'])) for x in batch]),'attention_mask':torch.tensor([[1]*len(x['input_ids'])+[0]*(n-len(x['input_ids'])) for x in batch]),'labels':torch.tensor([x['labels']+[-100]*(n-len(x['labels'])) for x in batch])}
    args=TrainingArguments(output_dir='checkpoints',num_train_epochs=1,per_device_train_batch_size=2,gradient_accumulation_steps=16,learning_rate=2e-4,lr_scheduler_type='cosine',warmup_ratio=0.03,bf16=True,logging_steps=5,save_steps=50,save_total_limit=2,optim='paged_adamw_8bit',report_to='none',seed=SEED,data_seed=SEED,gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False},dataloader_num_workers=2)
    trainer=Trainer(model=model,args=args,train_dataset=rows,data_collator=collate)
    checkpoints=sorted(pathlib.Path('checkpoints').glob('checkpoint-*'),key=lambda p:int(p.name.split('-')[-1]))
    start=time.time();result=trainer.train(resume_from_checkpoint=str(checkpoints[-1]) if checkpoints else None)
    model.save_pretrained('adapter');tok.save_pretrained('adapter')
    save(RESULTS/'training.json',{'seconds':time.time()-start,'metrics':result.metrics,'history':trainer.state.log_history,'train_n':8000,'trainable_parameters':model.get_nb_trainable_parameters(),'max_seq':384})
    (ROOT/'adapter/COMPLETE').write_text('done')

def merge():
    if (ROOT/'merged/COMPLETE').exists():return
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from peft import PeftModel
    seed();path=json.load(open(RESULTS/'paths.json'))['base']
    # CPU merge avoids holding a second BF16 copy on the 24GB GPU.
    model=AutoModelForCausalLM.from_pretrained(path,torch_dtype=torch.bfloat16,device_map={'':'cpu'})
    model=PeftModel.from_pretrained(model,'adapter');model=model.merge_and_unload(safe_merge=True)
    model.save_pretrained('merged',max_shard_size='4GB');AutoTokenizer.from_pretrained(path).save_pretrained('merged')
    (ROOT/'merged/COMPLETE').write_text('done')

def completed(path):
    if not path.exists():return {}
    # A VM interruption can leave a partial final record. Remove it before
    # appending, or the next valid record would become part of the broken line.
    out={};lines=path.read_bytes().splitlines(keepends=True);offset=0
    for i,line in enumerate(lines):
        try:r=json.loads(line);out[r['id']]=r
        except (json.JSONDecodeError,UnicodeDecodeError):
            if i!=len(lines)-1:raise
            with path.open('r+b') as f:f.truncate(offset)
            break
        offset+=len(line)
    if lines and out and not path.read_bytes().endswith(b'\n'):
        with path.open('ab') as f:f.write(b'\n')
    return out

def hf(kind,prec):
    expected=json.load(open(RESULTS/'data.json'))
    if all(len(completed(RESULTS/f'{kind}_{prec}_{task}.jsonl'))==len(expected[task]) for task in ['ag','gsm']) and (RESULTS/f'{kind}_{prec}_meta.json').exists():return
    import torch
    seed();model,tok=load(kind,prec)
    meta={'kind':kind,'precision':prec,'runtime':'transformers','logical_param_bytes':sum(p.numel()*p.element_size() for p in model.parameters()),'memory_footprint_bytes':model.get_memory_footprint(),'weight_file_bytes':sum(p.stat().st_size for p in pathlib.Path(json.load(open(RESULTS/'paths.json'))[kind]).glob('*.safetensors')) if prec=='BF16' else None}
    if prec=='NF4':
        packed=ROOT/f'{kind}.nf4';model.save_pretrained(packed,max_shard_size='4GB');tok.save_pretrained(packed)
        meta['weight_file_bytes']=sum(p.stat().st_size for p in packed.glob('*.safetensors'))
    # Common single-request 128-token benchmark after warmup; force length equally.
    inp=tok(chat(tok,{'question':'What is 17 times 23? Explain each step.'},'gsm'),return_tensors='pt').to('cuda')
    with torch.inference_mode():model.generate(**inp,max_new_tokens=8,do_sample=False,pad_token_id=tok.pad_token_id)
    torch.cuda.synchronize();t=time.time()
    with torch.inference_mode():out=model.generate(**inp,min_new_tokens=128,max_new_tokens=128,do_sample=False,pad_token_id=tok.pad_token_id)
    torch.cuda.synchronize();meta['bench_128_seconds']=time.time()-t;meta['bench_tokens_per_second']=128/meta['bench_128_seconds']
    for task in ['ag','gsm']:
        path=RESULTS/f'{kind}_{prec}_{task}.jsonl';done=completed(path);rows=[r for r in expected[task] if r['id'] not in done]
        batchsize=8 if prec=='BF16' else 16
        for i in range(0,len(rows),batchsize):
            batch=rows[i:i+batchsize];texts=[chat(tok,r,task) for r in batch]
            inputs=tok(texts,return_tensors='pt',padding=True,add_special_tokens=False).to('cuda')
            torch.cuda.synchronize();t=time.time();limit=4 if task=='ag' else 256
            with torch.inference_mode():out=model.generate(**inputs,max_new_tokens=limit,do_sample=False,pad_token_id=tok.pad_token_id)
            torch.cuda.synchronize();elapsed=time.time()-t
            eos=model.generation_config.eos_token_id
            eos_ids=set(eos if isinstance(eos,list) else [eos])
            for r,ids in zip(batch,out[:,inputs['input_ids'].shape[1]:]):
                ids=ids.tolist();n=next((j+1 for j,x in enumerate(ids) if x in eos_ids),len(ids))
                text=tok.decode(ids[:n],skip_special_tokens=True);pred=extract(text,task);gold=r['label'] if task=='ag' else extract(r['answer'],task)
                result={'id':r['id'],'kind':kind,'precision':prec,'task':task,'text':text,'prediction':pred,'gold':gold,'correct':pred is not None and pred==gold,'generated_tokens':n,'seconds':elapsed/len(batch),'truncated':n==limit and ids[n-1] not in eos_ids}
                with path.open('a') as f:f.write(json.dumps(result)+'\n')
            print(f'EVAL {kind} {prec} {task} {i+len(batch)}/{len(rows)} seconds={elapsed:.3f}',flush=True)
    save(RESULTS/f'{kind}_{prec}_meta.json',meta)

def gguf(kind,prec):
    import requests,concurrent.futures
    from transformers import AutoTokenizer
    expected=json.load(open(RESULTS/'data.json'));meta_path=RESULTS/f'{kind}_{prec}_meta.json'
    if all(len(completed(RESULTS/f'{kind}_{prec}_{task}.jsonl'))==len(expected[task]) for task in ['ag','gsm']) and meta_path.exists():return
    path=f'{kind}.{prec}.gguf';tok=AutoTokenizer.from_pretrained(json.load(open(RESULTS/'paths.json'))['base'])
    log=open(RESULTS/f'{kind}_{prec}_server.log','a')
    proc=subprocess.Popen(['llama.cpp/build/bin/llama-server','-m',path,'-ngl','99','-c','16384','-np','8','-b','2048','-ub','512','--port','8049','--host','127.0.0.1','--no-webui','--metrics','-fa','on'],stdout=log,stderr=subprocess.STDOUT)
    try:
        for _ in range(180):
            if proc.poll() is not None:raise RuntimeError('llama server exited; inspect server log')
            try:
                if requests.get('http://127.0.0.1:8049/health',timeout=2).status_code==200:break
            except requests.RequestException:pass
            time.sleep(1)
        else:raise RuntimeError('server startup timed out')
        def gen(text,n,ignore=False):
            resp=requests.post('http://127.0.0.1:8049/completion',json={'prompt':text,'n_predict':n,'temperature':0,'seed':SEED,'cache_prompt':False,'ignore_eos':ignore},timeout=600);resp.raise_for_status();return resp.json()
        benchtext=chat(tok,{'question':'What is 17 times 23? Explain each step.'},'gsm');gen(benchtext,8)
        t=time.time();bench=gen(benchtext,128,True);benchseconds=time.time()-t
        meta={'kind':kind,'precision':prec,'runtime':'llama.cpp','weight_file_bytes':os.path.getsize(path),'bench_128_seconds':benchseconds,'bench_tokens_per_second':bench['tokens_predicted']/benchseconds,'bench_timings':bench.get('timings')}
        for task in ['ag','gsm']:
            pathout=RESULTS/f'{kind}_{prec}_{task}.jsonl';done=completed(pathout);rows=[r for r in expected[task] if r['id'] not in done]
            def evaluate(row):
                t=time.time();out=gen(chat(tok,row,task),4 if task=='ag' else 256);text=out['content'];pred=extract(text,task);gold=row['label'] if task=='ag' else extract(row['answer'],task)
                return {'id':row['id'],'kind':kind,'precision':prec,'task':task,'text':text,'prediction':pred,'gold':gold,'correct':pred is not None and pred==gold,'generated_tokens':out.get('tokens_predicted',0),'request_seconds':time.time()-t,'truncated':out.get('stopped_limit',False),'timings':out.get('timings')}
            # Save each finished item immediately; divide wall-time equally for aggregate throughput.
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                for i in range(0,len(rows),32):
                    batch=rows[i:i+32];t=time.time();outs=list(pool.map(evaluate,batch));elapsed=time.time()-t
                    with pathout.open('a') as f:
                        for r in outs:r['seconds']=elapsed/len(outs);f.write(json.dumps(r)+'\n')
                    print(f'EVAL {kind} {prec} {task} {i+len(batch)}/{len(rows)} seconds={elapsed:.3f}',flush=True)
        save(meta_path,meta)
    finally:
        proc.terminate()
        try:proc.wait(timeout=20)
        except subprocess.TimeoutExpired:proc.kill();proc.wait()
        log.close()

if __name__=='__main__':
    mode=sys.argv[1]
    {'data':data,'train':train,'merge':merge,'hf':hf,'gguf':gguf}[mode](*sys.argv[2:])
