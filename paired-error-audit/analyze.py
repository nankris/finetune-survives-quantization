"""Frozen paired error and output-boundary analyses; no model inference."""
import argparse, csv, hashlib, json, pathlib, re, resource, time
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(); p.add_argument('--pilot', action='store_true'); p.add_argument('--output', type=pathlib.Path); a = p.parse_args()
out = a.output or ROOT/'paired-error-audit'/('pilot' if a.pilot else 'results'); out.mkdir(parents=True, exist_ok=True)
if (out/'summary.json').exists(): raise SystemExit('Output exists; preserve it and choose a new directory.')
t0 = time.perf_counter(); rng = np.random.default_rng(20261024); draws = 200 if a.pilot else 20000
precs = ['BF16','Q8_0','Q4_K_M','Q3_K_M','NF4']; raw = {}; hashes = {}
for task,n in [('ag',1000),('gsm',200)]:
    for kind in ['base','ft']:
        for prec in precs:
            path = ROOT/'results'/f'{kind}_{prec}_{task}.jsonl'; data = [json.loads(x) for x in path.read_text().splitlines()]
            assert len(data)==n and len({x['id'] for x in data})==n
            data = sorted(data,key=lambda x:x['id']); raw[task,kind,prec] = data[:40] if a.pilot else data
            hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    ref = raw[task,'base','BF16']
    for kind in ['base','ft']:
        for prec in precs:
            assert [(r['id'],r['gold']) for r in raw[task,kind,prec]]==[(r['id'],r['gold']) for r in ref]
            assert all(bool(r['correct'])==(r['prediction'] is not None and r['prediction']==r['gold']) for r in raw[task,kind,prec])
def ci(x):
    x = np.asarray(x,dtype=float); samples=[]
    for start in range(0,draws,100):
        ix=rng.integers(len(x),size=(min(100,draws-start),len(x))); samples.extend(x[ix].mean(axis=1)*100)
    return np.percentile(samples,[2.5,97.5]).tolist()
def corr(task,kind,prec): return np.array([r['correct'] for r in raw[task,kind,prec]],dtype=int)
def verdict(interval): return 'supported' if interval[0]>-1 else 'failed' if interval[1]<-1 else 'inconclusive'
def strict(s): return int(s.strip())-1 if re.fullmatch('[1-4]',s.strip()) else None
def relaxed(s):
    ds=set(re.findall(r'(?<!\d)[1-4](?!\d)',s)); return int(next(iter(ds)))-1 if len(ds)==1 else None
summary={'bootstrap_draws':draws,'bootstrap_seed':20261024,'pilot':a.pilot,'ag':[],'math':[],'source_sha256':hashes}
rows=[]; confusion=[]
for kind in ['base','ft']:
    ref=corr('ag',kind,'BF16'); refrows=raw['ag',kind,'BF16']
    for prec in precs:
        data=raw['ag',kind,prec]; c=corr('ag',kind,prec); delta=c-ref; interval=ci(delta)
        record={'kind':kind,'precision':prec,'n':len(c),'correct':int(c.sum()),'accuracy_pct':float(c.mean()*100),'delta_pp':float(delta.mean()*100),'delta_ci_pp':interval,'margin_1pp':verdict(interval),'broken':int(((ref==1)&(c==0)).sum()),'repaired':int(((ref==0)&(c==1)).sum()),'prediction_flips':sum(r['prediction']!=s['prediction'] for r,s in zip(refrows,data)),'strict_invalid':sum(strict(r['text']) is None for r in data),'strict_correct':sum(strict(r['text'])==r['gold'] for r in data),'relaxed_correct':sum(relaxed(r['text'])==r['gold'] for r in data)}
        summary['ag'].append(record)
        for r,s in zip(refrows,data):
            rows.append({'task':'ag','kind':kind,'precision':prec,'id':s['id'],'gold':s['gold'],'reference_prediction':r['prediction'],'prediction':s['prediction'],'reference_correct':r['correct'],'correct':s['correct'],'strict_prediction':strict(s['text']),'relaxed_prediction':relaxed(s['text']),'text':s['text']})
        for gold in range(4):
            mask=np.array([r['gold']==gold for r in data]); dc=delta[mask]
            confusion.append({'kind':kind,'precision':prec,'gold':gold,'n':int(mask.sum()),'delta_pp':float(dc.mean()*100),'delta_ci_pp':ci(dc),'prediction_counts':{str(label):sum(r['gold']==gold and r['prediction']==label for r in data) for label in [None,0,1,2,3]}})
summary['category_confusions']=confusion
summary['difference_in_differences']=[]
for prec in precs[1:]:
    d=(corr('ag','ft',prec)-corr('ag','ft','BF16'))-(corr('ag','base',prec)-corr('ag','base','BF16'))
    summary['difference_in_differences'].append({'precision':prec,'delta_pp':float(d.mean()*100),'ci_pp':ci(d)})
for prec in precs:
    for kind in ['base','ft']:
        data=raw['gsm',kind,prec]; c=corr('gsm',kind,prec); boundary=np.array([r['generated_tokens']==256 for r in data]); lengths=[r['generated_tokens'] for r in data]
        summary['math'].append({'kind':kind,'precision':prec,'n':len(c),'correct':int(c.sum()),'boundary':int(boundary.sum()),'wrong_at_boundary':int((boundary&(c==0)).sum()),'with_final_marker':sum('####' in r['text'] for r in data),'median_tokens':float(np.median(lengths)),'mean_tokens':float(np.mean(lengths))})
def sensitivity(left,right,name):
    lc=np.array([r['correct'] for r in left],int); rc=np.array([r['correct'] for r in right],int)
    lb=np.array([r['generated_tokens']==256 for r in left]); rb=np.array([r['generated_tokens']==256 for r in right]); common=~(lb|rb); n=len(lc)
    # right minus left. Boundary values are allowed to vary independently.
    lower=(rc[~rb].sum()-(lc[~lb].sum()+lb.sum()))/n*100
    upper=((rc[~rb].sum()+rb.sum())-lc[~lb].sum())/n*100
    delta=(rc-lc).mean()*100
    return {'comparison':name,'n':n,'delta_pp':float(delta),'common_nonboundary_n':int(common.sum()),'common_nonboundary_delta_pp':float((rc-lc)[common].mean()*100),'common_nonboundary_ci_pp':ci((rc-lc)[common]),'arbitrary_boundary_bounds_pp':[float(lower),float(upper)],'monotone_repair_bounds_pp':[float(delta-(lb&(lc==0)).sum()/n*100),float(delta+(rb&(rc==0)).sum()/n*100)]}
summary['math_sensitivity']=[sensitivity(raw['gsm','base',prec],raw['gsm','ft',prec],f'FT minus base at {prec}') for prec in precs]
summary['math_sensitivity'] += [sensitivity(raw['gsm','ft','BF16'],raw['gsm','ft',prec],f'FT {prec} minus BF16') for prec in precs[1:]]
with (out/'rescored_items.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
# Preserve per-item math evidence independently of aggregated bounds.
with (out/'math_items.jsonl').open('w') as f:
    for (task,kind,prec),data in raw.items():
        if task=='gsm':
            for r in data: f.write(json.dumps({'kind':kind,'precision':prec,**{k:r[k] for k in ['id','gold','prediction','correct','generated_tokens','text']}})+'\n')
summary['elapsed_seconds']=time.perf_counter()-t0; summary['peak_rss_mb']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps({k:v for k,v in summary.items() if k in ['ag','difference_in_differences','math_sensitivity','elapsed_seconds','peak_rss_mb']},indent=2))
