"""Short remote status check, suitable for colab exec -f scripts/status.py."""
import pathlib,subprocess,json,time
r=pathlib.Path('/content/finetune-quantization')
print(time.strftime('%Y-%m-%d %H:%M:%S UTC',time.gmtime()))
for name in ['run.log']:
    p=r/name
    if p.exists():
        lines=p.read_text(errors='replace').replace('\r','\n').splitlines()
        print(name+':\n'+'\n'.join([l for l in lines if l.strip()][-3:]))
print(subprocess.getoutput('nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader'))
for p in sorted((r/'results').glob('*_ag.jsonl')):print(p.name,sum(1 for _ in p.open()))
for p in sorted((r/'results').glob('*_gsm.jsonl')):print(p.name,sum(1 for _ in p.open()))
print('COMPLETE', (r/'results/COMPLETE').exists())
