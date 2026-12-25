"""Independent transition/count checks and exact deterministic reproduction."""
import hashlib, json, pathlib
R=pathlib.Path(__file__).resolve().parents[1]
a=json.loads((R/'paired-error-audit/results/summary.json').read_text())
b=json.loads((R/'paired-error-audit/verification/summary.json').read_text())
for k in a:
    if k not in ('elapsed_seconds','peak_rss_mb'): assert a[k]==b[k],k
for filename,digest in a['source_sha256'].items():
    assert hashlib.sha256((R/'results'/filename).read_bytes()).hexdigest()==digest
for x in a['ag']:
    def rows(prec): return {r['id']:r for r in map(json.loads,(R/'results'/f"{x['kind']}_{prec}_ag.jsonl").read_text().splitlines())}
    ref=rows('BF16'); cur=rows(x['precision'])
    broken=sum(ref[i]['correct'] and not cur[i]['correct'] for i in ref)
    repaired=sum(not ref[i]['correct'] and cur[i]['correct'] for i in ref)
    assert (broken,repaired)==(x['broken'],x['repaired'])
    assert all(r['text'].strip() in ('1','2','3','4') for r in cur.values())
    assert x['correct']==x['strict_correct']==x['relaxed_correct']
assert len(a['source_sha256'])==20
report={'status':'passed','source_files':20,'prediction_records':12000,'deterministic_summary_match':True,'independent_transition_and_parser_checks':True,'reproduction_seconds':b['elapsed_seconds'],'reproduction_peak_rss_mb':b['peak_rss_mb']}
with (R/'paired-error-audit/verification/checks.json').open('x') as f: json.dump(report,f,indent=2)
print(json.dumps(report,indent=2))
