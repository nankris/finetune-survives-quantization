"""Independent integrity checks for the complete measurement matrix."""
import pathlib,json,csv,collections,re,math
ROOT=pathlib.Path(__file__).resolve().parents[1];R=ROOT/'results';data=json.loads((R/'data.json').read_text());allrows=[];audit={}
for task,n in [('ag',1000),('gsm',200)]:
    expected={r['id']:r for r in data[task]};assert len(expected)==n
    for p in ['BF16','Q8_0','Q4_K_M','Q3_K_M','NF4']:
        for k in ['base','ft']:
            path=R/f'{k}_{p}_{task}.jsonl';rows=[json.loads(s) for s in path.read_text().splitlines()];ids=[r['id'] for r in rows]
            assert len(rows)==n and len(set(ids))==n and set(ids)==set(expected),(path,len(rows),len(set(ids)))
            for r in rows:
                assert r['kind']==k and r['precision']==p and r['task']==task
                assert r['correct']==(r['prediction'] is not None and r['prediction']==r['gold'])
                assert r['seconds']>0 and r['generated_tokens']>0
                if task=='ag':
                    assert r['gold']==expected[r['id']]['label']
                    match=re.fullmatch(r'\s*([1-4])\s*[.!]?\s*',r['text'])
                    parsed=int(match.group(1))-1 if match else None
                else:
                    gold_text=expected[r['id']]['answer'].replace(',','')
                    assert r['gold']==float(gold_text.split('####')[-1].strip())
                    output=r['text'].replace(',','')
                    numbers=re.findall(r'####\s*([-+]?\d*\.?\d+)',output)
                    if not numbers:numbers=re.findall(r'[-+]?\d*\.?\d+',output)
                    parsed=float(numbers[-1]) if numbers else None
                assert r['prediction']==parsed,(path,r['id'],'parser mismatch')
                assert math.isfinite(r['seconds'])
            audit[path.name]={'n':n,'correct':sum(r['correct'] for r in rows),'invalid':sum(r['prediction'] is None for r in rows),'recorded_truncated':sum(r['truncated'] for r in rows),'at_output_cap':sum(r['generated_tokens']==(4 if task=='ag' else 256) for r in rows),'stop_flag_reliable':p in ['BF16','NF4']}
            allrows.extend(rows)
assert len(data['train'])==8000
for kind in ['base','ft']:
    sizes={}
    for prec in ['BF16','Q8_0','Q4_K_M','Q3_K_M','NF4']:
        m=json.loads((R/f'{kind}_{prec}_meta.json').read_text())
        assert m['kind']==kind and m['precision']==prec
        assert m['weight_file_bytes']>0 and m['bench_tokens_per_second']>0 and m['bench_128_seconds']>0
        assert abs(m['bench_128_seconds']*m['bench_tokens_per_second']-128)<1e-6
        sizes[prec]=m['weight_file_bytes']
    assert sizes['BF16']>sizes['Q8_0']>sizes['Q4_K_M']>sizes['Q3_K_M']
traintexts={r['text'] for r in data['train']};dups=[r['id'] for r in data['ag'] if r['text'] in traintexts]
audit['exact_train_test_text_overlap']={'n':len(dups),'test_ids':dups}
keys=['kind','precision','task','id','gold','prediction','correct','generated_tokens','seconds','truncated','text']
with (R/'predictions.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(allrows)
(R/'integrity_audit.json').write_text(json.dumps(audit,indent=2));print('Validated',len(allrows),'predictions across all 20 evaluation cells. Exact train/test article overlaps:',len(dups))
