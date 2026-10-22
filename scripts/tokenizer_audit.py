"""Check saved tokenizer round-trip independently of model evaluation."""
import os,json,pathlib,hashlib,sys
os.environ['USE_TF']='0';os.environ['USE_FLAX']='0'
from transformers import AutoTokenizer
r=pathlib.Path('/content/finetune-quantization');paths=json.loads((r/'results/paths.json').read_text())
sys.path.insert(0,str(r))
from worker import chat
a=AutoTokenizer.from_pretrained(paths['base']);b=AutoTokenizer.from_pretrained(paths['ft'])
data=json.loads((r/'results/data.json').read_text());different=[];h=hashlib.sha256()
for task in ['ag','gsm']:
 for row in data[task]:
  ai=a.encode(chat(a,row,task),add_special_tokens=False)
  bi=b.encode(chat(b,row,task),add_special_tokens=False)
  if ai!=bi:different.append([task,row['id']])
  h.update(json.dumps(ai).encode())
result={'items':1200,'token_id_mismatches':different,'base_token_ids_sha256':h.hexdigest(),'base_class':type(a).__name__,'merged_class':type(b).__name__,'base_vocab_size':len(a),'merged_vocab_size':len(b)}
(r/'results/tokenizer_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
assert not different
