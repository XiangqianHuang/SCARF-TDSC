#!/usr/bin/env python3
"""Decode the highest-confidence residual cases from the final confirmation run."""
import json,pathlib
import numpy as np
from transformers import AutoTokenizer
ROOT=pathlib.Path(__file__).resolve().parents[1];RES=ROOT/'results'
z=np.load(RES/'final2_scarf.npz');y=z['labels']
tok=AutoTokenizer.from_pretrained(ROOT/'data',local_files_only=True)
rows=[]
for key in ['scarf3_d4','scarf3_d12']:
    p=z[key+'_prob'];pred=z[key+'_top'][:,0]
    for rank,i in enumerate(np.argsort(-p)[:8]):
        rows.append({'defense':key,'rank':rank+1,'token_index':int(i),'block':int(i//32),'position':int(i%32),
                     'true_token_id':int(y[i]),'true_token':tok.decode([int(y[i])]),
                     'predicted_token_id':int(pred[i]),'predicted_token':tok.decode([int(pred[i])]),
                     'probability':float(p[i]),'correct':bool(pred[i]==y[i])})
(RES/'final2_residual_cases.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False))
def esc(s):
    s=s.replace('\\','\\textbackslash{}').replace('&','\\&').replace('%','\\%')
    return s.replace('_','\\_').replace('#','\\#').replace('\n','\\n').replace('\r','\\r').replace('\t','\\t')
for key,name in [('scarf3_d4','failure_d4_tabular.tex'),('scarf3_d12','failure_d12_tabular.tex')]:
    lines=[r'\begin{tabular}{@{}rrlrl@{}}',r'\toprule',
           r'Block & Pos. & True token & \(P(y)\) (\%) & Top prediction \\',r'\midrule']
    for r in [x for x in rows if x['defense']==key]:
        lines.append(f"{r['block']} & {r['position']} & \\texttt{{{esc(r['true_token'])}}} & {100*r['probability']:.2f} & \\texttt{{{esc(r['predicted_token'])}}} \\\\")
    lines += [r'\bottomrule',r'\end{tabular}']
    (RES/name).write_text('\n'.join(lines)+'\n')
print(json.dumps(rows[-8:],indent=2,ensure_ascii=False))
