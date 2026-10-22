"""Prepare base GGUFs while GPU training runs; no model evaluation or GPU work."""
import os,pathlib,json,subprocess,sys,time
root=pathlib.Path('/content/finetune-quantization');os.chdir(root)
os.environ['OMP_NUM_THREADS']='4';os.environ['USE_TF']='0'
def run(args):
    t=time.time();print('PREQUANT',time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),args,flush=True);subprocess.run(args,check=True)
    with open('results/prequant_stages.jsonl','a') as f:f.write(json.dumps({'stage':args,'seconds':time.time()-t,'end':time.time()})+'\n')
base=json.load(open('results/paths.json'))['base'];bf='base.bf16.gguf'
if not pathlib.Path(bf).exists():
    run([sys.executable,'llama.cpp/convert_hf_to_gguf.py',base,'--outfile',bf+'.tmp','--outtype','bf16']);os.rename(bf+'.tmp',bf)
for p in ['Q8_0','Q4_K_M','Q3_K_M']:
    dst=f'base.{p}.gguf'
    if not pathlib.Path(dst).exists():
        run(['llama.cpp/build/bin/llama-quantize',bf,dst+'.tmp',p,'4']);os.rename(dst+'.tmp',dst)
pathlib.Path('results/BASE_GGUF_READY').write_text(time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
print('BASE GGUF PREPARATION COMPLETE',flush=True)
