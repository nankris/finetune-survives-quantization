"""Independently check sensitivity endpoints from aggregate boundary counts."""
import json, pathlib
R=pathlib.Path(__file__).resolve().parent
s=json.loads((R/'results/summary.json').read_text())
m={(x['kind'],x['precision']):x for x in s['math']}
for x in s['math_sensitivity']:
    name=x['comparison']
    if name.startswith('FT minus base at '):
        prec=name.split(' at ')[1]; left=m['base',prec]; right=m['ft',prec]
    else:
        prec=name.split()[1]; left=m['ft','BF16']; right=m['ft',prec]
    n=left['n']; d=right['correct']-left['correct']
    monotone=[100*(d-left['wrong_at_boundary'])/n,100*(d+right['wrong_at_boundary'])/n]
    lc=left['correct']-(left['boundary']-left['wrong_at_boundary'])
    rc=right['correct']-(right['boundary']-right['wrong_at_boundary'])
    arbitrary=[100*(rc-lc-left['boundary'])/n,100*(rc+right['boundary']-lc)/n]
    for key,expected in [('monotone_repair_bounds_pp',monotone),('arbitrary_boundary_bounds_pp',arbitrary)]:
        assert all(abs(a-b)<1e-10 for a,b in zip(x[key],expected)),name
report={'status':'passed','contrasts':len(s['math_sensitivity']),'independent_bound_formula_check':True}
with (R/'verification/bounds_checks.json').open('x') as f: json.dump(report,f,indent=2)
print(json.dumps(report))
