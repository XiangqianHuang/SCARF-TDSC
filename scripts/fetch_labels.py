import os,sys,time,json,pathlib,numpy as np
os.environ['HF_ENDPOINT']=os.environ.get('SCARF_HF_BASE','https://huggingface.co')
from datasets import load_dataset
from transformers import AutoTokenizer
start_doc=95588; token_offset=1824; n=65536
data_dir=pathlib.Path(__file__).resolve().parents[1]/'data'
out=data_dir/f'labels_100915841_{n}.npy'
tok=AutoTokenizer.from_pretrained(str(data_dir),local_files_only=True)
ds=load_dataset('vietgpt/openwebtext_en',split='train',streaming=True,revision='2c684932f00d2f597d6f03bff34e26d1f8818079')
labels=[];t=time.time()
for i,ex in enumerate(ds):
 if i<start_doc:
  if i%10000==0: print('skip',i,'elapsed',round(time.time()-t,1),flush=True)
  continue
 ids=tok.encode(ex['text'],add_special_tokens=False)
 if i==start_doc: ids=ids[token_offset:]
 take=ids[:n-len(labels)]; labels.extend(take)
 print('collected',len(labels),'doc',i,flush=True)
 if len(labels)>=n: break
np.save(out,np.array(labels,dtype=np.int64))
print(out,len(labels),'elapsed',time.time()-t)
