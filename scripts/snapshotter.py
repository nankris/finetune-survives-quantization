"""Detached, atomic result snapshots; downloads need no notebook websocket."""
import pathlib,tarfile,time,traceback
root=pathlib.Path('/content/finetune-quantization')
while True:
    try:
        tmp=root/'results.tar.gz.tmp'
        with tarfile.open(tmp,'w:gz') as tar:
            tar.add(root/'results',arcname='results')
            for name in ['run.log','train.log']:
                if (root/name).exists():tar.add(root/name,arcname='results/'+name)
        tmp.replace(root/'results.tar.gz')
        print(time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'snapshot saved',flush=True)
    except Exception:traceback.print_exc()
    time.sleep(45)
