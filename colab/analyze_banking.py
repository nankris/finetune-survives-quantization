"""Validate complete paired predictions and bootstrap seeds and shared items."""
import argparse, json, pathlib
import numpy as np
SEEDS=[17,29,43]
def load(path,expected):
    rows=[json.loads(s) for s in path.read_text().splitlines()]
    assert len(rows)==expected and len({r['id'] for r in rows})==expected, str(path)
    rows=sorted(rows,key=lambda r:r['id'])
    assert all(r['correct']==(r['prediction']==r['gold']) for r in rows)
    return rows

def analyze(root):
    data=json.loads((root/'data.json').read_text()); gold=sorted((x['id'],x['gold']) for x in data['test']); n=len(gold); assert n==3080
    arrays={}; results={'n_per_seed':n,'seeds':SEEDS,'margin_pp':-1,'draws':20000,'bootstrap_seed':20261024,'comparisons':[],'guard':[]}
    for seed in SEEDS:
        for prec in ['BF16','Q4_K_M','Q3_K_M']:
            rows=load(root/f'seed-{seed}'/f'{prec}-banking.jsonl',n)
            assert [(r['id'],r['gold']) for r in rows]==gold
            assert all(r['seed']==seed and r['precision']==prec and r['task']=='banking' for r in rows)
            arrays[seed,prec]=np.array([r['correct'] for r in rows],int)
    rng=np.random.default_rng(20261024)
    for prec in ['Q4_K_M','Q3_K_M']:
        delta=np.stack([arrays[s,prec]-arrays[s,'BF16'] for s in SEEDS]); boots=[]
        for _ in range(20000):
            seeds=rng.integers(3,size=3); items=rng.integers(n,size=n)
            boots.append(delta[seeds][:,items].mean()*100)
        interval=np.percentile(boots,[2.5,97.5]).tolist(); per_seed=delta.mean(axis=1)*100
        results['comparisons'].append({'precision':prec,'delta_pp':float(delta.mean()*100),'ci_pp':interval,'per_seed_delta_pp':per_seed.tolist(),'seed_sd_pp':float(per_seed.std(ddof=1)),'accuracy_pct':[float(arrays[s,prec].mean()*100) for s in SEEDS],'reference_accuracy_pct':[float(arrays[s,'BF16'].mean()*100) for s in SEEDS],'verdict':'supported' if interval[0]>-1 else 'failed' if interval[1]<-1 else 'inconclusive'})
    basepath=root/'seed-0'/'BF16-banking.jsonl'
    if basepath.exists():
        rows=load(basepath,n); assert [(r['id'],r['gold']) for r in rows]==gold
        results['base_accuracy_pct']=100*np.mean([r['correct'] for r in rows])
    for seed in [0]+SEEDS:
        for prec in (['BF16'] if seed==0 else ['BF16','Q4_K_M','Q3_K_M']):
            path=root/f'seed-{seed}'/f'{prec}-gsm.jsonl'
            if path.exists():
                rows=load(path,500); assert [(r['id'],r['gold']) for r in rows]==sorted((x['id'],x['gold']) for x in data['guard'])
                results['guard'].append({'seed':seed,'precision':prec,'n':500,'accuracy_pct':100*np.mean([r['correct'] for r in rows]),'stop_type_counts':{k:sum(r['stop_type']==k for r in rows) for k in sorted({r['stop_type'] for r in rows})},'at_cap':sum(r['tokens']==1024 for r in rows)})
    results['guard_status']='complete' if len(results['guard'])==10 else 'omitted or incomplete; no general-skill conclusion'
    return results
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('root',type=pathlib.Path); p.add_argument('--output',type=pathlib.Path,required=True); a=p.parse_args()
    result=analyze(a.root)
    with a.output.open('x') as f: json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))
