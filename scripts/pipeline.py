"""Resumable controller; every expensive stage runs in an isolated child."""
import os,sys,json,subprocess,time,pathlib
R=pathlib.Path('/content/finetune-quantization'); os.chdir(R)
def run(args):
    print(time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'STAGE',args,flush=True)
    t=time.time(); subprocess.run(args,check=True)
    with open('results/stages.jsonl','a') as f:f.write(json.dumps({'stage':args,'seconds':time.time()-t,'end':time.time()})+'\n')
def worker(*args):run(['flock',f'{args[0]}.lock',sys.executable,'worker.py',*args])
worker('data')
worker('train')
worker('merge')
for kind in ['base','ft']:
    for precision in ['BF16','NF4']:worker('hf',kind,precision)
    src=json.load(open('results/paths.json'))[kind]
    bf=f'{kind}.bf16.gguf'
    if not os.path.exists(bf):
        run([sys.executable,'llama.cpp/convert_hf_to_gguf.py',src,'--outfile',bf+'.tmp','--outtype','bf16']);os.rename(bf+'.tmp',bf)
    for precision in ['Q8_0','Q4_K_M','Q3_K_M']:
        dst=f'{kind}.{precision}.gguf'
        if not os.path.exists(dst):
            run(['llama.cpp/build/bin/llama-quantize',bf,dst+'.tmp',precision]);os.rename(dst+'.tmp',dst)
        worker('gguf',kind,precision)
pathlib.Path('results/COMPLETE').write_text(time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
