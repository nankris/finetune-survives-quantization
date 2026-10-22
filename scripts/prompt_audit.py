"""Short CPU-only audit, executed on the experiment's Colab VM."""
import sys,pathlib,json
sys.path.insert(0,'/content/finetune-quantization')
from worker import chat,ROOT,RESULTS,save
from transformers import AutoTokenizer
import numpy as np
data=json.loads((RESULTS/'data.json').read_text())
tok=AutoTokenizer.from_pretrained(json.loads((RESULTS/'paths.json').read_text())['base'])
audit={}
for task in ['ag','gsm']:
    lengths=[len(tok.encode(chat(tok,row,task),add_special_tokens=False)) for row in data[task]]
    budget=4 if task=='ag' else 256
    audit[task]={'n':len(lengths),'max_prompt_tokens':max(lengths),'prompt_token_percentiles':np.percentile(lengths,[50,95,99]).tolist(),'output_cap':budget,'over_2048_context':sum(n+budget>2048 for n in lengths)}
    assert audit[task]['over_2048_context']==0,audit[task]
audit['training_prompts_needing_truncation']=sum(len(tok.encode(chat(tok,row,'ag'),add_special_tokens=False))+len(tok.encode(str(row['label']+1)+'<|im_end|>',add_special_tokens=False))>384 for row in data['train'])
audit['chat_suffix_example']=chat(tok,data['ag'][0],'ag')[-100:]
save(RESULTS/'prompt_audit.json',audit)
print(json.dumps(audit,indent=2))
