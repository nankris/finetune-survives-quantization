"""Analyze fixed test items, preserving paired resampling across precisions."""
import pathlib,json,numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=pathlib.Path(__file__).resolve().parents[1];R=ROOT/'results';F=ROOT/'figures';F.mkdir(exist_ok=True)
precs=['BF16','Q8_0','Q4_K_M','Q3_K_M','NF4'];raw={};rows=[]
for p in precs:
    for k in ['base','ft']:
        for task,n in [('ag',1000),('gsm',200)]:
            path=R/f'{k}_{p}_{task}.jsonl';data={}
            for line in path.read_text().splitlines():
                d=json.loads(line);data[d['id']]=d
            assert len(data)==n,(path,len(data))
            raw[k,p,task]=[data[i] for i in sorted(data)]
rng=np.random.default_rng(49);boot={};summary=[]
for task,n in [('ag',1000),('gsm',200)]:
    indices=rng.integers(n,size=(10000,n));arrays={}
    for p in precs:
        for k in ['base','ft']:
            a=np.array([x['correct'] for x in raw[k,p,task]],float);arrays[k,p]=a
            boot[k,p,task]=a[indices].mean(axis=1)
    denom=arrays['ft','BF16']-arrays['base','BF16'];denboot=denom[indices].mean(axis=1)
    den_ci=np.percentile(denboot,[2.5,97.5]);den_ok=den_ci[0]>0
    for p in precs:
        b=arrays['base',p];f=arrays['ft',p];gain=f-b;gainboot=gain[indices].mean(axis=1)
        item={'task':task,'precision':p,'n':n,'base_accuracy':b.mean(),'ft_accuracy':f.mean(),'gain':gain.mean(),'gain_ci':np.percentile(gainboot,[2.5,97.5]).tolist(),'base_ci':np.percentile(boot['base',p,task],[2.5,97.5]).tolist(),'ft_ci':np.percentile(boot['ft',p,task],[2.5,97.5]).tolist()}
        for kind in ['base','ft']:
            delta=arrays[kind,p]-arrays[kind,'BF16'];item[kind+'_vs_BF16']=delta.mean();item[kind+'_vs_BF16_ci']=np.percentile(delta[indices].mean(axis=1),[2.5,97.5]).tolist()
        if task=='ag':
            valid=denboot!=0;ratio=100*gainboot[valid]/denboot[valid]
            item.update(retention=100*gain.mean()/denom.mean() if denom.mean()!=0 else None,retention_ci=np.percentile(ratio,[2.5,97.5]).tolist() if valid.any() else [None,None],undefined_bootstraps=int((~valid).sum()),nonpositive_denominator_bootstraps=int((denboot<=0).sum()),denominator_identifiable=bool(den_ok))
            lo,hi=item['retention_ci'];verdict='INCONCLUSIVE'
            if den_ok and p in ['Q8_0','Q4_K_M','Q3_K_M']:
                if p=='Q3_K_M':verdict='PROVEN' if hi<80 else ('DISPROVEN' if lo>=80 else 'INCONCLUSIVE')
                else:verdict='PROVEN' if lo>=95 else ('DISPROVEN' if hi<95 else 'INCONCLUSIVE')
            item['verdict']='reference' if p=='BF16' else ('descriptive' if p=='NF4' else verdict)
        for k in ['base','ft']:
            data=raw[k,p,task];item[k+'_eval_tps']=sum(x['generated_tokens'] for x in data)/sum(x['seconds'] for x in data);item[k+'_truncated']=sum(x['truncated'] for x in data);item[k+'_at_output_cap']=sum(x['generated_tokens']==(4 if task=='ag' else 256) for x in data)
        summary.append(item)
verdicts=[s['verdict'] for s in summary if s['task']=='ag' and s['precision'] in ['Q8_0','Q4_K_M','Q3_K_M']]
overall='DISPROVEN' if 'DISPROVEN' in verdicts else 'PROVEN' if all(x=='PROVEN' for x in verdicts) else 'INCONCLUSIVE'
(R/'analysis.json').write_text(json.dumps({'overall_verdict':overall,'bootstrap_draws':10000,'seed':49,'summary':summary},indent=2))
pd.DataFrame(summary).to_csv(R/'summary.csv',index=False)
plt.rcParams.update({'font.size':12,'axes.titlesize':17,'axes.labelsize':13,'figure.facecolor':'white','axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':150})
colors=['#34495e','#148f77'];ag=[s for s in summary if s['task']=='ag'];gsm=[s for s in summary if s['task']=='gsm'];x=np.arange(len(precs))
fig,ax=plt.subplots(figsize=(10,6))
for k,offset,c,label in [('base',-.12,colors[0],'Base'),('ft',.12,colors[1],'Fine-tuned')]:
    y=np.array([s[k+'_accuracy'] for s in ag])*100;ci=np.array([s[k+'_ci'] for s in ag]).T*100
    ax.errorbar(x+offset,y,yerr=[y-ci[0],ci[1]-y],fmt='o',capsize=5,color=c,label=label)
ax.set(xticks=x,xticklabels=precs,ylabel='AG News accuracy (%)',title='Does the fine-tune survive lower precision?');ax.legend();ax.grid(axis='y',alpha=.2);fig.text(.1,.02,'1,000 fixed test articles · paired item bootstrap · nominal 95% confidence intervals',fontsize=10);fig.tight_layout(rect=[0,.04,1,1]);fig.savefig(F/'accuracy.png');plt.close(fig)
fig,ax=plt.subplots(figsize=(10,6));s=ag[1:];y=np.array([r['retention'] for r in s]);ci=np.array([r['retention_ci'] for r in s]).T
ax.errorbar(np.arange(4),y,yerr=[np.maximum(0,y-ci[0]),np.maximum(0,ci[1]-y)],fmt='o',markersize=9,capsize=6,color=colors[1]);ax.axhline(100,color='gray',ls=':',label='BF16 gain = 100%');ax.axhline(95,color='#d35400',ls='--',label='Q8/Q4 hypothesis: 95%');ax.axhline(80,color='#8e44ad',ls='--',label='Q3 hypothesis: below 80%');ax.set(xticks=np.arange(4),xticklabels=precs[1:],ylabel='Fine-tune gain retained (%)',title='How much of the BF16 improvement remains?');ax.legend(fontsize=10);ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(F/'gain_retention.png');plt.close(fig)
fig,(ax,bx)=plt.subplots(1,2,figsize=(12,5.7))
for k,c,label in [('base',colors[0],'Base'),('ft',colors[1],'Fine-tuned')]:
    sizes=[];speeds=[]
    for p in precs:
        m=json.loads((R/f'{k}_{p}_meta.json').read_text());sizes.append((m.get('weight_file_bytes') or m['logical_param_bytes'])/1e9);speeds.append(m['bench_tokens_per_second'])
    ax.scatter(sizes,speeds,s=65,color=c,label=label)
    if k=='ft':
        for p,a,b in zip(precs,sizes,speeds):ax.annotate(p,(a,b),xytext=(4,6),textcoords='offset points',fontsize=9)
ax.set(xlabel='Weight size (GB, decimal)',ylabel='Generated tokens / second',title='Size and single-request speed');ax.legend(fontsize=10);ax.grid(alpha=.2)
for k,offset,c,label in [('base',-.12,colors[0],'Base'),('ft',.12,colors[1],'Fine-tuned')]:
    y=np.array([s[k+'_accuracy'] for s in gsm])*100;ci=np.array([s[k+'_ci'] for s in gsm]).T*100
    bx.errorbar(x+offset,y,yerr=[y-ci[0],ci[1]-y],fmt='o',capsize=4,color=c,label=label)
bx.set(xticks=x,xticklabels=precs,ylim=(60,100),ylabel='GSM8K accuracy (%)',title='General-skill guard: 200 problems');bx.grid(axis='y',alpha=.2);fig.text(.05,.015,'Speed: fixed 128-token generation, prompt included, model load excluded. NF4 size includes serialized quantization state.',fontsize=9);fig.tight_layout(rect=[0,.05,1,1]);fig.savefig(F/'size_speed_guard.png');plt.close(fig)
headers=['Precision','Base AG','FT AG','Gain (95% CI)','Retained (95% CI)','Verdict']
cells=[]
for a,g in zip(ag,gsm):
    p=a['precision'];m=json.loads((R/f'ft_{p}_meta.json').read_text());lo,hi=a['gain_ci'];rl,rh=a['retention_ci']
    cells.append([p,f"{a['base_accuracy']*100:.1f}%",f"{a['ft_accuracy']*100:.1f}%",f"{a['gain']*100:+.1f} [{lo*100:+.1f}, {hi*100:+.1f}] pp",'100% (reference)' if p=='BF16' else f"{a['retention']:.1f}% [{rl:.1f}, {rh:.1f}]",a['verdict']])
fig,ax=plt.subplots(figsize=(13,4.7));ax.axis('off');tab=ax.table(cellText=cells,colLabels=headers,cellLoc='center',loc='center',colWidths=[.10,.10,.10,.24,.26,.20]);tab.auto_set_font_size(False);tab.set_fontsize(11);tab.scale(1,2.3)
for (row,col),cell in tab.get_celld().items():
    cell.set_edgecolor('white')
    if row==0:cell.set_facecolor('#20364c');cell.set_text_props(color='white',weight='bold')
    else:cell.set_facecolor('#eaf6f2' if row==3 else ('#f1f4f7' if row%2 else '#ffffff'))
ax.set_title('Experiment 049 · Fine-tuning Qwen3-8B, then quantizing',fontsize=19,pad=20);fig.text(.02,.03,'AG News n=1,000 · 10,000 paired bootstrap draws · Gain in percentage points · Verdicts use preregistered thresholds.',fontsize=10);fig.tight_layout(rect=[0,.06,1,1]);fig.savefig(F/'table.png',bbox_inches='tight');plt.close(fig)
print(json.dumps({'overall':overall,'ag':ag,'gsm':gsm},indent=2))
