#!/usr/bin/env python3
"""Learn a public, per-layer decoy-saliency prior without victim text.

The prior is the mean public-inverter NLL derivative with respect to turning
on each non-real multi-hot expert. Only the public calibration interval is
used. A larger derivative means that a local input perturbation increases
reconstruction NLL; the defense later ranks non-real experts by this fixed
public prior. No development or confirmation labels are read here.
"""
import argparse, importlib.util, json, os, pathlib, time
import numpy as np
import torch
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parent
DATA = ROOT.parent/'data'
spec = importlib.util.spec_from_file_location('defenses', ROOT/'evaluate_defenses.py')
defenses = importlib.util.module_from_spec(spec); spec.loader.exec_module(defenses)


def forward_multihot(model, multihot):
    enc = model.encoder_in
    x = multihot
    if enc.layer_gating:
        gate = torch.sigmoid(enc.layer_gate).view(1,1,-1,1)
        x = x * gate
    x = enc.layer_norm(x)
    x = enc.layer_mlp(x)
    x = enc.proj(x.reshape(x.shape[0],x.shape[1],-1))
    pos = torch.arange(x.shape[1]).unsqueeze(0).expand(x.shape[0],-1)
    x = x + model.pos_emb(pos)
    mask = torch.ones(x.shape[:2],dtype=torch.bool)
    for block in model.blocks:
        x = block(x,mask)
    return model.head(model.norm(x))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--tokens',type=int,default=4096)
    ap.add_argument('--batch-size',type=int,default=4)
    ap.add_argument('--out',default=str(ROOT.parent/'results/public_saliency.npz'))
    ap.add_argument('--checkpoint',default=os.environ.get('SCARF_CKPT',str(DATA/'inverter_v5_l10_multihot.pt')))
    args=ap.parse_args()
    if args.tokens>16384 or args.tokens%32: raise ValueError('Use a 32-token multiple within public calibration')
    torch.set_num_threads(2)
    idx=np.load(DATA/'idx_100915841_65536.npy',mmap_mode='r')
    labels=np.load(DATA/'labels_100915841_65536.npy',mmap_mode='r')
    real=np.asarray(idx[:args.tokens]); y=np.asarray(labels[:args.tokens])
    model=defenses.load_model(args.checkpoint)
    for p in model.parameters(): p.requires_grad_(False)
    model.eval()
    grad_sum=np.zeros((24,32),dtype=np.float64)
    grad_sq=np.zeros((24,32),dtype=np.float64)
    nonreal_count=np.zeros((24,32),dtype=np.float64)
    t0=time.time();history=[]
    for s in range(0,args.tokens,32*args.batch_size):
        e=min(args.tokens,s+32*args.batch_size);n=(e-s)//32
        rr=torch.from_numpy(np.ascontiguousarray(real[s:e].reshape(n,32,24,4),dtype=np.int64))
        yy=torch.from_numpy(np.ascontiguousarray(y[s:e].reshape(n,32),dtype=np.int64))
        x=torch.zeros((n,32,24,32),dtype=torch.float32)
        x.scatter_(-1,rr,1.0);x.requires_grad_(True)
        logits=forward_multihot(model,x)
        loss=F.cross_entropy(logits.reshape(-1,logits.size(-1)),yy.reshape(-1))
        loss.backward()
        g=x.grad.detach().numpy(); base=x.detach().numpy()
        mask=(base==0)
        grad_sum+=np.sum(g*mask,axis=(0,1))
        grad_sq+=np.sum(g*g*mask,axis=(0,1))
        nonreal_count+=np.sum(mask,axis=(0,1))
        rec={'tokens_processed':e,'loss':float(loss.detach()),'elapsed_s':time.time()-t0}
        history.append(rec);print(rec,flush=True)
    mean=grad_sum/np.maximum(nonreal_count,1)
    std=np.sqrt(np.maximum(grad_sq/np.maximum(nonreal_count,1)-mean*mean,0))
    counts=np.stack([np.bincount(real[:,l,:].ravel(),minlength=32) for l in range(24)]).astype(np.float64)
    popularity=(counts+1)/(counts.sum(axis=1,keepdims=True)+32)
    out=pathlib.Path(args.out);out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out,saliency=mean,saliency_std=std,popularity=popularity,
                        counts=counts,nonreal_count=nonreal_count)
    meta={'config':vars(args),'public_interval':[0,args.tokens],
          'checkpoint_sha256':'cdd543a72c69c4fb09af82551627dca7ef79a1d750e257e972b731c27cc5c9ef',
          'history':history,'interpretation':'higher mean NLL derivative is preferred for a non-real decoy'}
    out.with_suffix('.json').write_text(json.dumps(meta,indent=2))
    print('SAVED',out,flush=True)

if __name__=='__main__':main()
