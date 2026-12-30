#!/usr/bin/env python3
"""Fine-tune the public inverter on defended public traces, then test disjoint traces."""
import argparse, copy, importlib.util, json, os, pathlib, shutil, time
import numpy as np
import torch
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parent
DATA = ROOT.parent/'data'
spec = importlib.util.spec_from_file_location('defenses', ROOT/'evaluate_defenses.py')
defenses = importlib.util.module_from_spec(spec); spec.loader.exec_module(defenses)


def batches(obs, labels, batch_size, order=None):
    nseq = len(labels)//32
    obs = obs.reshape(nseq,32,24,-1)
    labels = labels.reshape(nseq,32)
    if order is None: order = np.arange(nseq)
    for s in range(0,nseq,batch_size):
        ids = order[s:s+batch_size]
        x = torch.from_numpy(np.ascontiguousarray(obs[ids],dtype=np.int64))
        y = torch.from_numpy(np.ascontiguousarray(labels[ids],dtype=np.int64))
        mask = torch.ones((len(ids),32),dtype=torch.bool)
        yield x,y,mask


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--method',required=True,choices=['uniform','scarf','popular','scarf2','scarf3'])
    ap.add_argument('--d',required=True,type=int)
    ap.add_argument('--steps',type=int,default=60)
    ap.add_argument('--batch-size',type=int,default=8)
    ap.add_argument('--eval-batch-size',type=int,default=8)
    ap.add_argument('--lr',type=float,default=1e-5)
    ap.add_argument('--seed',type=int,default=7300)
    ap.add_argument('--out',required=True)
    ap.add_argument('--checkpoint',default=os.environ.get('SCARF_CKPT',str(DATA/'inverter_v5_l10_multihot.pt')))
    ap.add_argument('--test-start',type=int,default=32768,help='local token index; 32768 is the frozen final confirmation interval')
    args=ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.set_num_threads(2)
    idx=np.load(DATA/'idx_100915841_65536.npy',mmap_mode='r')
    labels=np.load(DATA/'labels_100915841_65536.npy',mmap_mode='r')
    coverlib=np.asarray(idx[:16384])
    train_real=np.asarray(idx[:8192]); train_y=np.asarray(labels[:8192])
    # Scoring is disjoint from adaptation; final confirmation uses local index 32,768.
    test_real=np.asarray(idx[args.test_start:args.test_start+8192]); test_y=np.asarray(labels[args.test_start:args.test_start+8192])
    model=defenses.load_model(args.checkpoint)
    # The vocabulary projection is frozen; every route encoder, positional embedding,
    # and Transformer block remains trainable. This avoids a 200k-vocabulary Adam state
    # on the CPU-only evaluation host while adapting the complete routing representation.
    for p in model.head.parameters(): p.requires_grad_(False)
    model.train()
    trainable=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(trainable,lr=args.lr,betas=(0.9,0.95),weight_decay=0.01)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:min(1.0,(s+1)/5.0)*max(0.0,(args.steps-s)/max(1,args.steps//5)) if s>=args.steps-args.steps//5 else min(1.0,(s+1)/5.0))
    rng=np.random.default_rng(args.seed+args.d)
    history=[]; t0=time.time()
    # The portal-backed result mount can reject repeated file replacement.
    # Keep volatile optimization history on local storage and copy only final artifacts.
    history_dir=pathlib.Path(os.environ.get('SCARF_HISTORY_DIR','/tmp/scarf_adaptive_history'))
    history_dir.mkdir(parents=True,exist_ok=True)
    history_path=history_dir/pathlib.Path(args.out).name
    for step in range(args.steps):
        # Resample the defense and shuffle sequences each pass through the public interval.
        order=rng.permutation(len(train_y)//32)
        ids=order[(step*args.batch_size)%len(order):(step*args.batch_size)%len(order)+args.batch_size]
        if len(ids)<args.batch_size:
            ids=np.concatenate([ids,order[:args.batch_size-len(ids)]])
        seq_real=train_real.reshape(-1,32,24,4)[ids].reshape(-1,24,4)
        seq_y=train_y.reshape(-1,32)[ids]
        obs=defenses.make_observed(seq_real,args.method,args.d,rng,coverlib)
        x=torch.from_numpy(np.ascontiguousarray(obs.reshape(len(ids),32,24,-1),dtype=np.int64))
        y=torch.from_numpy(np.ascontiguousarray(seq_y,dtype=np.int64))
        mask=torch.ones((len(ids),32),dtype=torch.bool)
        logits=model(x,mask)
        loss=F.cross_entropy(logits.reshape(-1,logits.size(-1)),y.reshape(-1))
        opt.zero_grad(set_to_none=True);loss.backward()
        grad_norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        opt.step();sched.step()
        rec={'step':step+1,'loss':float(loss.detach()),'grad_norm':float(grad_norm),'lr':sched.get_last_lr()[0],'elapsed_s':time.time()-t0}
        history.append(rec)
        if step%5==0 or step+1==args.steps: print(args.method,args.d,rec,flush=True)
        history_path.write_text(json.dumps({'config':vars(args),'history':history},indent=2))
    model.eval()
    # Same final test traces and fixed evaluation seed as the non-adaptive experiment.
    eval_rng=np.random.default_rng(17000+args.d)
    obs=defenses.make_observed(test_real,args.method,args.d,eval_rng,coverlib)
    metrics,top,nll,prob=defenses.evaluate(model,obs,test_y,args.eval_batch_size)
    payload={'config':vars(args),'history':history,'test':metrics,
             'trainable_parameters':int(sum(p.numel() for p in trainable)),
             'frozen_parameters':int(sum(p.numel() for p in model.parameters() if not p.requires_grad)),
             'test_token_start':100915841+args.test_start,'test_tokens':8192,
             'base_checkpoint_sha256':'cdd543a72c69c4fb09af82551627dca7ef79a1d750e257e972b731c27cc5c9ef'}
    final_json=history_dir/(pathlib.Path(args.out).stem+'.complete.json')
    final_npz=history_dir/(pathlib.Path(args.out).stem+'.complete.npz')
    final_json.write_text(json.dumps(payload,indent=2))
    np.savez_compressed(final_npz,top=top,nll=nll,prob=prob,labels=test_y)
    shutil.copyfile(final_json,args.out)
    shutil.copyfile(final_npz,pathlib.Path(args.out).with_suffix('.npz'))
    print('FINAL',args.method,args.d,metrics,flush=True)

if __name__=='__main__':main()
