"""Render publication tables directly from saved measurements."""
import json, pathlib, sys
import os
sys.path.insert(0, os.environ.get('TIG_TOOLS', str(pathlib.Path(__file__).resolve().parent)))  # optional table renderer; override with TIG_TOOLS
from table2png import render_table
R=pathlib.Path(__file__).resolve().parents[1]
s=json.loads((R/'paired-error-audit/results/summary.json').read_text())
out=pathlib.Path(sys.argv[1]); out.mkdir(parents=True,exist_ok=True)
rows=[]
for p in ['BF16','Q4_K_M','Q3_K_M']:
    b=next(x for x in s['ag'] if x['kind']=='base' and x['precision']==p)
    f=next(x for x in s['ag'] if x['kind']=='ft' and x['precision']==p)
    meta=json.loads((R/'results'/f'ft_{p}_meta.json').read_text())
    ci=f['delta_ci_pp']; change='reference' if p=='BF16' else f"{f['delta_pp']:+.1f} [{ci[0]:+.1f}, {ci[1]:+.1f}]"
    rows.append([p,f"{b['accuracy_pct']:.1f}%",f"{f['accuracy_pct']:.1f}%",change,f"{meta['weight_file_bytes']/1e9:.2f}"])
render_table(['Format','Base accuracy','Fine-tuned accuracy','FT change, pp [95% CI]','FT weights, GB'],rows,str(out/'paired_accuracy.png'),title='Smaller weights, small observed accuracy changes',footnote='1,000 paired news articles · 20,000 item bootstrap draws · decimal GB; not runtime memory')
rows=[[('Fine-tuned' if x['kind']=='ft' else 'Base'),x['precision'],str(x['broken']),str(x['repaired']),str(x['prediction_flips'])] for x in s['ag'] if x['precision'] in ['Q4_K_M','Q3_K_M']]
render_table(['Model','Format','Correct → wrong','Wrong → correct','All label changes'],rows,str(out/'paired_transitions.png'),title='The net score hides broken and repaired answers',footnote='Each condition compared with its own BF16 answers · 1,000 paired articles')
