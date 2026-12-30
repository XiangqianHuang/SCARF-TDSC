#!/usr/bin/env python3
"""Three-seed sensitivity on a disjoint 4,096-token subset of the final interval."""
import importlib.util,json,os,pathlib,time
import numpy as np
ROOT=pathlib.Path(__file__).resolve().parent
DATA=ROOT.parent/'data'
spec=importlib.util.spec_from_file_location('defenses',ROOT/'evaluate_defenses.py')
d=importlib.util.module_from_spec(spec);spec.loader.exec_module(d)
idx=np.load(DATA/'idx_100915841_65536.npy',mmap_mode='r')
y=np.load(DATA/'labels_100915841_65536.npy',mmap_mode='r')
cal=np.asarray(idx[:16384]);real=np.asarray(idx[49152:53248]);labels=np.asarray(y[49152:53248])
model=d.load_model(os.environ.get('SCARF_CKPT',str(DATA/'inverter_v5_l10_multihot.pt')))
out={};t0=time.time()
for method in ['uniform','popular','scarf']:
 for budget in [4,12]:
  records=[]
  for base in [17000,27000,37000]:
   seed=base+budget
   obs=d.make_observed(real,method,budget,np.random.default_rng(seed),cal)
   metrics,*_=d.evaluate(model,obs,labels,batch_size=8)
   rec={'seed':seed,**metrics};records.append(rec)
   print(method,budget,rec,'elapsed',round(time.time()-t0,1),flush=True)
   out[f'{method}_d{budget}']=records
   (ROOT.parent/'results/multiseed.json').write_text(json.dumps({'token_start':100915841+49152,'tokens':4096,'results':out},indent=2))
print('done',flush=True)
