#!/usr/bin/env python3
"""Evaluate output-preserving decoys against the public sequence inverter."""
import argparse, importlib.util, json, math, os, pathlib, time
import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parent
DATA = ROOT.parent/'data'
spec = importlib.util.spec_from_file_location('inv', ROOT/'public_train_inverter_v5.py')
inv = importlib.util.module_from_spec(spec); spec.loader.exec_module(inv)


def load_model(ckpt_path):
    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    cfg = ck['config']
    sd = {k.removeprefix('_orig_mod.'): v for k, v in ck['model'].items()}
    model = inv.EncoderOnlyModel(
        vocab_size=200019, num_experts=32, num_layers=24, topk=4,
        d_model=cfg['d_model'], n_head=cfg['n_head'], d_ff=cfg['d_ff'],
        n_layer=cfg['n_layer'], dropout=0.0, max_len=32,
        layer_gating=cfg['layer_gating'], logit_softcap=cfg['logit_softcap'],
        layer_hidden=cfg['layer_hidden'], layer_proj=cfg['layer_proj'])
    model.load_state_dict(sd, strict=True); model.eval()
    return model


def make_observed(real, method, d, rng, calibration=None):
    """Convert real [T,L,K] routes to fixed-width [T,L,K+d] identity sets."""
    T, L, K = real.shape
    if method in ('cover_seq', 'cover_seq_min', 'scarf', 'scarf_sal') and T % 32:
        raise ValueError('Sequence-coherent defenses require complete 32-token blocks')
    out = np.empty((T,L,K+d), dtype=np.int64)
    out[:,:,:K] = real
    if method == 'scarf2':
        # Development audit: one complete cover at d=K; otherwise blended prior.
        return make_observed(real,'scarf_sal' if d==K else 'sblend50',d,rng,calibration)
    if method == 'scarf3':
        # Final frozen mechanism: public per-layer saliency saturation at every budget.
        return make_observed(real,'saliency',d,rng,calibration)
    if method == 'uniform':
        for t in range(T):
            for l in range(L):
                choices = np.setdiff1d(np.arange(32), real[t,l], assume_unique=False)
                out[t,l,K:] = rng.choice(choices, size=d, replace=False)
    elif method == 'popular':
        # Public, per-layer popularity ranking from a disjoint calibration interval.
        counts = np.zeros((L,32),dtype=np.int64)
        for l in range(L):
            counts[l] = np.bincount(calibration[:,l,:].ravel(), minlength=32)
        ranks = np.argsort(-counts,axis=1)
        for t in range(T):
            for l in range(L):
                chosen=[]
                for e in ranks[l]:
                    if e not in real[t,l] and e not in chosen: chosen.append(e)
                    if len(chosen)==d: break
                out[t,l,K:] = chosen
    elif method in ('cover','cover_max','cover_min'):
        # A single cover token supplies decoys at every layer, preserving cross-layer structure.
        candidates = rng.integers(0,len(calibration),size=(T,16 if method!='cover' else 1))
        for t in range(T):
            cis = candidates[t]
            if method != 'cover':
                overlaps = [len(np.intersect1d(real[t].ravel(), calibration[ci].ravel())) for ci in cis]
                ci = cis[int(np.argmax(overlaps) if method=='cover_max' else np.argmin(overlaps))]
            else: ci = cis[0]
            cover = calibration[ci]
            for l in range(L):
                pool = [int(e) for e in cover[l] if e not in real[t,l]]
                if len(pool)<d:
                    extra=[int(e) for e in rng.permutation(32) if e not in real[t,l] and e not in pool]
                    pool += extra[:d-len(pool)]
                # Randomly thin a cover when more than d distinct cover experts remain.
                if len(pool)>d: pool=list(rng.choice(pool,size=d,replace=False))
                out[t,l,K:] = pool
    elif method in ('cover_seq','cover_seq_min','cover_independent'):
        # Sequence-coherent covers preserve both position and inter-token structure.
        # The independent ablation deliberately breaks inter-token and cross-layer coherence.
        if method == 'cover_independent':
            covers = rng.integers(0,len(calibration),size=(T,L))
            for t in range(T):
                for l in range(L):
                    pool=[int(e) for e in calibration[covers[t,l],l] if e not in real[t,l]]
                    if len(pool)<d:
                        extra=[int(e) for e in rng.permutation(32) if e not in real[t,l] and e not in pool]
                        pool += extra[:d-len(pool)]
                    if len(pool)>d: pool=list(rng.choice(pool,size=d,replace=False))
                    out[t,l,K:]=pool
        else:
            nseq=T//32; calseq=calibration[:(len(calibration)//32)*32].reshape(-1,32,L,K)
            cand=rng.integers(0,len(calseq),size=(nseq,8 if method=='cover_seq_min' else 1))
            for s in range(nseq):
                cis=cand[s]
                if method=='cover_seq_min':
                    rr=real[s*32:(s+1)*32].reshape(32,-1)
                    overlap=[sum(len(np.intersect1d(rr[p],calseq[ci,p].ravel())) for p in range(32)) for ci in cis]
                    ci=cis[int(np.argmin(overlap))]
                else: ci=cis[0]
                cover=calseq[ci]
                for p in range(32):
                    t=s*32+p
                    for l in range(L):
                        pool=[int(e) for e in cover[p,l] if e not in real[t,l]]
                        if len(pool)<d:
                            extra=[int(e) for e in rng.permutation(32) if e not in real[t,l] and e not in pool]
                            pool += extra[:d-len(pool)]
                        if len(pool)>d: pool=list(rng.choice(pool,size=d,replace=False))
                        out[t,l,K:]=pool
    elif method in ('scarf','scarf_sal'):
        # SCARF: position-aligned, sequence-coherent weaving of one or more public covers.
        # Candidate covers are selected by minimum overlap; shortfalls use the public marginal.
        nseq=T//32; calseq=calibration[:(len(calibration)//32)*32].reshape(-1,32,L,K)
        ncovers=int(np.ceil(d/K)); counts=np.ones((L,32),dtype=np.float64)
        for l in range(L): counts[l]+=np.bincount(calibration[:,l,:].ravel(),minlength=32)
        probs=counts/counts.sum(axis=1,keepdims=True)
        if method=='scarf_sal':
            prior=np.load(ROOT.parent/'results/public_saliency.npz')
            sal=prior['saliency'];pop=np.log(prior['popularity'])
            sal=(sal-sal.mean(axis=1,keepdims=True))/(sal.std(axis=1,keepdims=True)+1e-8)
            pop=(pop-pop.mean(axis=1,keepdims=True))/(pop.std(axis=1,keepdims=True)+1e-8)
            prior_score=.5*sal+.5*pop
            prior_order=np.argsort(-prior_score,axis=1)
        for s in range(nseq):
            rr=real[s*32:(s+1)*32]
            covers=[]
            for j in range(ncovers):
                cis=rng.integers(0,len(calseq),size=8)
                scores=[]
                for ci in cis:
                    cc=calseq[ci]
                    # Discourage both real-cover and cover-cover redundancy.
                    ov=sum(len(np.intersect1d(rr[p,l],cc[p,l])) for p in range(32) for l in range(L))
                    if covers:
                        ov+=sum(len(np.intersect1d(calseq[cj,p,l],cc[p,l])) for cj in covers for p in range(0,32,4) for l in range(L))
                    scores.append(ov)
                covers.append(int(cis[int(np.argmin(scores))]))
            for p in range(32):
                t=s*32+p
                for l in range(L):
                    pool=list(set(int(e) for ci in covers for e in calseq[ci,p,l] if e not in real[t,l]))
                    if len(pool)<d:
                        need=d-len(pool); forbidden=set(real[t,l])|set(pool)
                        extra=[]
                        if method=='scarf_sal':
                            extra=[int(e) for e in prior_order[l] if e not in forbidden][:need]
                        else:
                            while len(extra)<need:
                                e=int(rng.choice(32,p=probs[l]))
                                if e not in forbidden and e not in extra: extra.append(e)
                        pool+=extra
                    if len(pool)>d:
                        if method=='scarf_sal': pool=sorted(pool,key=lambda e:prior_score[l,e],reverse=True)[:d]
                        else: pool=list(rng.choice(pool,size=d,replace=False))
                    out[t,l,K:]=pool
    elif method in ('saliency','sblend25','sblend50','sblend75','saliency_negative','saliency_layer_shuffle'):
        # Public white-box prior learned only from calibration routes and labels.
        # Negative and layer-shuffled scores are pre-registered mechanism controls;
        # neither uses labels or routes from the scored interval.
        prior=np.load(ROOT.parent/'results/public_saliency.npz')
        sal=prior['saliency'];pop=np.log(prior['popularity'])
        sal=(sal-sal.mean(axis=1,keepdims=True))/(sal.std(axis=1,keepdims=True)+1e-8)
        pop=(pop-pop.mean(axis=1,keepdims=True))/(pop.std(axis=1,keepdims=True)+1e-8)
        alpha={'saliency':1.0,'sblend25':.25,'sblend50':.5,'sblend75':.75,
               'saliency_negative':1.0,'saliency_layer_shuffle':1.0}[method]
        score=alpha*sal+(1-alpha)*pop
        if method == 'saliency_negative':
            score=-sal
        elif method == 'saliency_layer_shuffle':
            shuffle_rng=np.random.default_rng(20261130)
            for l in range(L):
                score[l]=sal[l,shuffle_rng.permutation(32)]
        ranks=np.argsort(-score,axis=1)
        for t in range(T):
            for l in range(L):
                chosen=[]
                for e in ranks[l]:
                    if e not in real[t,l] and e not in chosen: chosen.append(e)
                    if len(chosen)==d: break
                out[t,l,K:] = chosen
    elif method == 'replace':
        # Non-output-preserving reference: replace each real selection independently with prob. d/10.
        out = real.copy(); p=d/10.0
        for t in range(T):
            for l in range(L):
                for k in range(K):
                    if rng.random()<p:
                        choices=[int(e) for e in range(32) if e not in out[t,l]]
                        out[t,l,k]=rng.choice(choices)
    else: raise ValueError(method)
    return out


def evaluate(model, obs, labels, batch_size=16):
    # Inputs are complete 32-token chunks in the source stream.
    T=len(labels); assert T%32==0
    all_top=[]; all_nll=[]; all_prob=[]; all_margin=[]
    with torch.inference_mode():
        for s in range(0,T,32*batch_size):
            e=min(T,s+32*batch_size); n=(e-s+31)//32
            x=torch.from_numpy(np.ascontiguousarray(obs[s:e].reshape(n,32,24,-1),dtype=np.int64))
            y=torch.from_numpy(labels[s:e].reshape(n,32))
            mask=torch.ones((n,32),dtype=torch.bool)
            logits=model(x,mask)
            top=torch.topk(logits,k=10,dim=-1).indices.numpy().reshape(-1,10)
            lse=torch.logsumexp(logits,dim=-1)
            tgt=logits.gather(-1,y.unsqueeze(-1)).squeeze(-1)
            nll=(lse-tgt).numpy().reshape(-1)
            prob=(tgt-lse).exp().numpy().reshape(-1)
            # Margin between target and strongest alternative.
            alt=logits.clone();alt.scatter_(-1,y.unsqueeze(-1),float('-inf'))
            margin=(tgt-alt.max(dim=-1).values).numpy().reshape(-1)
            all_top.append(top);all_nll.append(nll);all_prob.append(prob);all_margin.append(margin)
    top=np.concatenate(all_top); y=labels
    return {'top1':float(np.mean(top[:,0]==y)), 'top5':float(np.mean((top[:,:5]==y[:,None]).any(1))),
            'top10':float(np.mean((top==y[:,None]).any(1))), 'nll':float(np.mean(all_nll)),
            'mean_target_probability':float(np.mean(all_prob)), 'median_target_probability':float(np.median(all_prob)),
            'mean_margin':float(np.mean(all_margin)), 'tokens':int(T)}, top, np.concatenate(all_nll), np.concatenate(all_prob)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--tokens',type=int,default=8192);ap.add_argument('--start',type=int,default=0)
    ap.add_argument('--batch-size',type=int,default=16);ap.add_argument('--out',default=str(ROOT.parent/'results/reproduction.json'))
    ap.add_argument('--checkpoint',default=os.environ.get('SCARF_CKPT',str(DATA/'inverter_v5_l10_multihot.pt')))
    ap.add_argument('--methods',default='uniform,cover,cover_max,popular');ap.add_argument('--ds',default='1,2,4')
    ap.add_argument('--save-details',action='store_true')
    args=ap.parse_args()
    idx=np.load(DATA/'idx_100915841_65536.npy',mmap_mode='r')
    labels=np.load(DATA/'labels_100915841_65536.npy',mmap_mode='r')
    # First 16384 tokens form the public calibration interval and are never scored.
    cal=np.asarray(idx[:16384]); start=16384+args.start; end=start+args.tokens
    real=np.asarray(idx[start:end]); y=np.asarray(labels[start:end])
    model=load_model(args.checkpoint)
    results={};details={};t0=time.time()
    results['clean'],top,nll,prob=evaluate(model,real,y,args.batch_size);print('clean',results['clean'],flush=True)
    if args.save_details: details['clean_top']=top;details['clean_nll']=nll;details['clean_prob']=prob
    for method in args.methods.split(','):
        for d in [int(x) for x in args.ds.split(',')]:
            rng=np.random.default_rng(17000+d)
            obs=make_observed(real,method,d,rng,cal)
            key=f'{method}_d{d}' if method!='replace' else f'replace_p{d/10:.1f}'
            results[key],top,nll,prob=evaluate(model,obs,y,args.batch_size)
            if args.save_details:
                details[key+'_top']=top;details[key+'_nll']=nll;details[key+'_prob']=prob
            results[key]['route_fidelity']=float(np.mean(obs[:,:,:4]==real)) if method=='replace' else 1.0
            print(key,results[key],'elapsed',round(time.time()-t0,1),flush=True)
            pathlib.Path(args.out).write_text(json.dumps({'config':vars(args),'token_start':100915841+start,'results':results},indent=2))
    if args.save_details:
        details['labels']=np.asarray(y);details['real']=real
        np.savez_compressed(str(pathlib.Path(args.out).with_suffix('.npz')),**details)

if __name__=='__main__': main()
