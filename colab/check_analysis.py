"""Software-only checks using synthetic records; no model measurements."""
import ast, importlib.util, json, pathlib, tempfile, time
R=pathlib.Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('banking',R/'analyze_banking.py'); module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
start=time.monotonic()
with tempfile.TemporaryDirectory() as d:
    root=pathlib.Path(d); items=[{'id':i,'gold':i%77} for i in range(3080)]
    (root/'data.json').write_text(json.dumps({'test':items,'guard':[]}))
    for seed in module.SEEDS:
        folder=root/f'seed-{seed}'; folder.mkdir()
        for prec in ['BF16','Q4_K_M','Q3_K_M']:
            rows=[dict(x,seed=seed,precision=prec,task='banking',prediction=x['gold'],correct=True) for x in items]
            (folder/f'{prec}-banking.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows))
    result=module.analyze(root)
    assert all(x['delta_pp']==0 and x['ci_pp']==[0,0] and x['verdict']=='supported' for x in result['comparisons'])
    assert result['guard_status']=='omitted or incomplete; no general-skill conclusion'
    path=root/'seed-17/BF16-banking.jsonl'; rows=path.read_text().splitlines(); path.write_text('\n'.join(rows[:-1])+'\n')
    try: module.analyze(root)
    except AssertionError: pass
    else: raise AssertionError('Incomplete arm accepted')
    path.write_text('\n'.join(rows)+'\n'); row=json.loads(rows[0]); row['gold']=1; row['prediction']=1; rows[0]=json.dumps(row); path.write_text('\n'.join(rows)+'\n')
    try: module.analyze(root)
    except AssertionError: pass
    else: raise AssertionError('Mismatched labels accepted')
for path in R.glob('*.py'): ast.parse(path.read_text())
report={'synthetic_only':True,'zero_effect_bootstrap':'passed','missing_guard_label':'passed','incomplete_arm_rejected':True,'mismatched_gold_rejected':True,'python_syntax':'passed','seconds':time.monotonic()-start,'gpu_execution':'not performed'}
with (R/'checks/analysis.json').open('x') as f: json.dump(report,f,indent=2)
print(json.dumps(report,indent=2))
