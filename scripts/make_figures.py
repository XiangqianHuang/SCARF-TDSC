#!/usr/bin/env python3
"""Regenerate the revised paper's figures, tables, and statistics from raw runs."""
import json, math, pathlib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, Rectangle

ROOT=pathlib.Path(__file__).resolve().parents[1]
RES=ROOT/'results'; FIG=ROOT/'figures'; FIG.mkdir(exist_ok=True)
C={'teal':'#0B7A75','cyan':'#2A9D8F','orange':'#D1495B','gold':'#B07D00','slate':'#66717E',
   'rose':'#9C264A','ink':'#172A3A','blue':'#3A5BA0','violet':'#7057A3','mist':'#EDF5F4'}
CMAP=LinearSegmentedColormap.from_list('risk',['#E8F3F2','#80BBB5','#F0C36D','#B63B52'])
plt.rcParams.update({'pdf.fonttype':42,'ps.fonttype':42,'axes.linewidth':.7,
 'axes.edgecolor':C['ink'],'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,
 'legend.fontsize':6.7,'axes.titlesize':8,'figure.titlesize':8,'lines.linewidth':1.6,
 'savefig.bbox':'tight','axes.facecolor':'#FBFDFC','figure.facecolor':'white'})

def load(name):
    p=RES/name
    return json.loads(p.read_text()) if p.exists() else None

def save(fig,name):
    fig.savefig(FIG/name,facecolor='white',pad_inches=.035);plt.close(fig)

files=['final2_scarf.json','final2_uniform.json','final2_popular.json',
       'final2_scarf_c_d4.json','final2_scarf_c_d12.json','final2_blend.json',
       'final2_hybrid.json','final2_covers.json','final2_replace.json']
R={};details={};clean=None
for f in files:
    obj=load(f)
    if obj:
        clean=obj['results'].get('clean',clean)
        R.update({k:v for k,v in obj['results'].items() if k!='clean'})
    p=RES/f.replace('.json','.npz')
    if p.exists():
        z=np.load(p);details.update({k:z[k] for k in z.files if k not in ('labels','real')})
        if 'labels' in z: labels=np.array(z['labels'])
required=['scarf3_d1','scarf3_d2','scarf3_d4','scarf3_d8','scarf3_d12',
          'uniform_d1','uniform_d2','uniform_d4','uniform_d8','uniform_d12',
          'popular_d1','popular_d2','popular_d4','popular_d8','popular_d12',
          'scarf_d4','scarf_d12','sblend50_d4','sblend50_d12','scarf2_d4','scarf2_d12',
          'cover_independent_d4','cover_independent_d12','cover_d4','cover_d12',
          'cover_seq_d4','cover_seq_d12','replace_p0.4','replace_p1.2']
missing=[k for k in required if k not in R]
if missing: raise SystemExit('Missing confirmation results: '+', '.join(missing))
ds=[1,2,4,8,12]

# Paired sequence bootstrap, fixed before inspecting the intervals.
rng=np.random.default_rng(20261201);nseq=len(labels)//32
draws=rng.integers(0,nseq,size=(2000,nseq))
def correct(key): return (details[key+'_top'][:,0]==labels)
def seqacc(key): return correct(key).reshape(nseq,32).mean(1)
def ci(key):
    vals=seqacc(key);return np.percentile(vals[draws].mean(1)*100,[2.5,97.5]).tolist()
stats={'bootstrap_sequences':nseq,'bootstrap_replicates':2000}
ci_methods=['scarf3','uniform','popular','scarf','cover_independent','cover','cover_seq','sblend50','scarf2']
for d in [4,12]:
    for m in ci_methods:
        stats[f'{m}_d{d}_top1_ci']=ci(f'{m}_d{d}')
    base=min(['uniform','popular','scarf','cover_independent','cover','cover_seq','sblend50','scarf2'],
             key=lambda m:R[f'{m}_d{d}']['top1'])
    diff=seqacc(f'scarf3_d{d}')-seqacc(f'{base}_d{d}')
    stats[f'paired_scarf3_minus_{base}_d{d}_pp_ci']=np.percentile(diff[draws].mean(1)*100,[2.5,97.5]).tolist()
    stats[f'strongest_baseline_d{d}']=base
(RES/'statistics.json').write_text(json.dumps(stats,indent=2))
# Bootstrap table for the supplement; intervals resample complete 32-token blocks.
boot_rows=[]
for d in [4,12]:
    displayed=['uniform','popular','scarf','sblend50','scarf3']
    best_top1=min(R[f'{m}_d{d}']['top1'] for m in displayed)
    for m,label in [('uniform','Uniform'),('popular','Popular'),('scarf','SCARF-C'),
                    ('sblend50','Equal blend'),('scarf3','SCARF')]:
        lo,hi=stats[f'{m}_d{d}_top1_ci'];point=100*R[f'{m}_d{d}']['top1']
        name=f'\\textbf{{{label}}}' if m=='scarf3' else label
        point_text=f'{point:.2f}'
        if R[f'{m}_d{d}']['top1']==best_top1:point_text=f'\\textbf{{{point_text}}}'
        boot_rows.append(f'{name} & {d} & {point_text} & [{lo:.2f}, {hi:.2f}] \\\\')
    if d==4:boot_rows.append('\\midrule')
boot=[r'\begin{tabular}{@{}lrrr@{}}',r'\toprule',
      r'Method & \(d\) & Top-1 (\%) & 95\% sequence-bootstrap CI \\',r'\midrule',
      *boot_rows,r'\bottomrule',r'\end{tabular}']
(RES/'bootstrap_tabular.tex').write_text('\n'.join(boot)+'\n')

# Figure 1: budget response and leakage phase portrait.
fig,axs=plt.subplots(1,2,figsize=(7.08,2.62),gridspec_kw={'width_ratios':[1.05,1]})
ax=axs[0]
series=[('uniform','Uniform','o','--',C['slate']),('popular','Popular','^','-.',C['orange']),
        ('scarf','SCARF-C','D',':',C['gold']),('scarf3','SCARF','*','-',C['teal'])]
for m,label,mark,ls,col in series:
    have=[d for d in ds if f'{m}_d{d}' in R]
    ax.plot(have,[100*R[f'{m}_d{d}']['top1'] for d in have],marker=mark,ms=7 if m=='scarf3' else 4,
            ls=ls,color=col,label=label,zorder=4 if m=='scarf3' else 3,
            markeredgecolor='white',markeredgewidth=.5,lw=2.2 if m=='scarf3' else 1.25)
for d in [4,12]:
    lo,hi=stats[f'scarf3_d{d}_top1_ci'];y=100*R[f'scarf3_d{d}']['top1']
    ax.plot([d,d],[lo,hi],color=C['teal'],lw=3,alpha=.28,solid_capstyle='round',zorder=2)
    ax.annotate(f'{y:.2f}%',(d,y),xytext=(5,7 if d==4 else 8),textcoords='offset points',
                fontsize=6.5,color=C['teal'],fontweight='bold')
ax.axhline(100*clean['top1'],color=C['rose'],ls=':',lw=1,label='Clean')
ax.set_yscale('log');ax.set_ylim(.8,120);ax.set_xticks(ds);ax.set_xlabel('Decoys per token and layer ($d$)')
ax.set_ylabel('Reconstruction top-1 (%, log scale)');ax.grid(True,which='both',axis='y',alpha=.18)
ax.set_title('(a) Frozen mechanism, fresh confirmation',loc='left',fontweight='bold')
ax.legend(frameon=False,ncol=2,loc='lower left')
ax=axs[1]
for m,label,mark,ls,col in series[:2]+series[3:]:
    have=[d for d in ds if f'{m}_d{d}' in R]
    x=np.array([100*R[f'{m}_d{d}']['mean_target_probability'] for d in have]);y=np.array([R[f'{m}_d{d}']['nll'] for d in have])
    ax.plot(x,y,marker=mark,ms=6 if m=='scarf3' else 3.5,color=col,ls=ls,lw=2 if m=='scarf3' else 1.2,label=label)
    for d in ([4,12] if m=='scarf3' else []):
        i=have.index(d);ax.annotate(f'd={d}',(x[i],y[i]),xytext=(5,-9 if d==4 else 5),textcoords='offset points',fontsize=6,color=col)
ax.scatter(100*clean['mean_target_probability'],clean['nll'],marker='X',s=48,color=C['rose'],label='Clean',zorder=5)
ax.set_xscale('log');ax.set_xlim(1e-3,120);ax.set_xlabel('Mean true-token probability (%, log scale)');ax.set_ylabel('Target-token NLL')
ax.grid(True,which='both',alpha=.17);ax.set_title('(b) Upper-left indicates less leakage',loc='left',fontweight='bold')
ax.legend(frameon=False,loc='lower left')
fig.subplots_adjust(wspace=.29);save(fig,'budget.pdf')

# Figure 2: mechanism migration and functional-equivalence map.
fig,axs=plt.subplots(1,2,figsize=(7.08,2.62),gridspec_kw={'width_ratios':[1.18,1]})
methods=[('uniform','Uniform','o',C['slate']),('cover_independent','Independent','D',C['gold']),
         ('cover','Token cover','v',C['blue']),('cover_seq','Sequence cover','<',C['rose']),
         ('popular','Popular','^',C['orange']),('sblend50','Equal blend','P',C['cyan']),
         ('scarf2','Budget hybrid','X',C['ink']),('scarf','SCARF-C','s',C['violet']),
         ('scarf3','SCARF','*',C['teal'])]
ax=axs[0]
for m,label,mark,col in methods:
    vals=[100*R[f'{m}_d{d}']['top1'] for d in [4,12]]
    ax.plot([0,1],vals,color=col,alpha=.78,lw=2 if m=='scarf3' else 1.1)
    ax.scatter([0,1],vals,marker=mark,s=65 if m=='scarf3' else 27,color=col,edgecolor='white',linewidth=.5,zorder=3)
    dy={'sblend50':8,'scarf2':-8,'popular':-7,'scarf3':7}.get(m,0)
    ax.annotate(label,(1,vals[1]),xytext=(5,dy),textcoords='offset points',fontsize=6.0,va='center',color=col)
ax.set_xlim(-.12,1.43);ax.set_xticks([0,1],['$d=4$','$d=12$']);ax.set_yscale('log');ax.set_ylabel('Top-1 (%, log scale)')
ax.grid(axis='y',which='both',alpha=.18);ax.set_title('(a) Mechanism migration across budgets',loc='left',fontweight='bold')
ax=axs[1]
for m,label,mark,col in methods:
    for d in [4,12]:
        r=R[f'{m}_d{d}'];ax.scatter(100*r['route_fidelity'],100*r['top1'],marker=mark,s=55 if m=='scarf3' else 24,
                                    facecolor=col if d==12 else 'white',edgecolor=col,linewidth=.8)
if 'replace_p0.4' in R:
    for key,label in [('replace_p0.4','Replace 40%'),('replace_p1.2','Replace 100%')]:
        r=R[key];ax.scatter(100*r['route_fidelity'],100*r['top1'],marker='X',s=55,color=C['rose'])
        ax.annotate(label,(100*r['route_fidelity'],100*r['top1']),xytext=(4,4),textcoords='offset points',fontsize=6)
ax.annotate('Additive defenses\n100% route retention',(100,30),xytext=(-74,12),textcoords='offset points',fontsize=6.3,
            arrowprops={'arrowstyle':'-|>','color':C['slate'],'lw':.7})
ax.set_yscale('log');ax.set_ylim(.008,90);ax.set_xlim(-5,107);ax.set_xlabel('Unchanged real-route positions (%)');ax.set_ylabel('Top-1 (%, log scale)')
ax.grid(which='both',alpha=.17);ax.set_title('(b) Replacement is a different function',loc='left',fontweight='bold')
fig.subplots_adjust(wspace=.31);save(fig,'ablation.pdf')

# Figure 3: public-prior layer spectrum.
prior=np.load(RES/'public_saliency.npz');sal=prior['saliency'];pop=np.log(prior['popularity'])
sal=(sal-sal.mean(1,keepdims=True))/(sal.std(1,keepdims=True)+1e-8)
pop=(pop-pop.mean(1,keepdims=True))/(pop.std(1,keepdims=True)+1e-8)
score=sal
fig,ax=plt.subplots(figsize=(3.42,3.0))
im=ax.imshow(score,aspect='auto',cmap=CMAP,vmin=-2.2,vmax=2.2)
for l in range(24):
    e=int(np.argmax(score[l]));ax.scatter(e,l,marker='*',s=20,facecolor='white',edgecolor=C['ink'],linewidth=.35)
ax.set_xlabel('Expert identity');ax.set_ylabel('MoE layer');ax.set_xticks([0,7,15,23,31]);ax.set_yticks([0,5,11,17,23])
cb=fig.colorbar(im,ax=ax,pad=.02,fraction=.045);cb.set_label('Standardized public saliency',fontsize=7);cb.ax.tick_params(labelsize=6)
ax.set_title('Stars mark each layer\'s highest-prior expert',fontsize=7,pad=5)
save(fig,'saliency_map.pdf')

# Figure 4: empirical target-probability tails.
fig,ax=plt.subplots(figsize=(3.42,2.55))
curves=[('clean','Clean',C['rose'],':'),('uniform_d4','Uniform $d=4$',C['slate'],'--'),
        ('scarf3_d4','SCARF $d=4$',C['teal'],'-'),('popular_d12','Popular $d=12$',C['orange'],'-.'),
        ('scarf3_d12','SCARF $d=12$',C['blue'],'-')]
for key,label,col,ls in curves:
    p=np.clip(details[key+'_prob'],1e-8,1);x=np.sort(p);y=(np.arange(len(x))+1)/len(x)
    ax.plot(x,100*y,label=label,color=col,ls=ls,lw=1.8 if key.startswith('scarf3') else 1.15)
ax.axvspan(.9,1.05,color=C['rose'],alpha=.07);ax.axvline(.9,color=C['rose'],ls=':',lw=.8)
ax.text(.91,8,'high-confidence\nleakage',fontsize=6,color=C['rose'])
ax.set_xscale('log');ax.set_xlim(1e-8,1.05);ax.set_ylim(0,100);ax.set_xlabel('Probability assigned to the true token')
ax.set_ylabel('Tokens at or below probability (%)');ax.grid(True,which='both',alpha=.16);ax.legend(frameon=False,loc='upper left')
save(fig,'probability_ecdf.pdf')

# Figure 5: residual bubble matrices (colour = accuracy, area = sample count).
labels_all=np.load(ROOT/'data/labels_100915841_65536.npy',mmap_mode='r')
counts=np.bincount(np.asarray(labels_all[:16384]),minlength=200019);freq=counts[labels]
fg=np.select([freq==0,freq<=3,freq<=15],[0,1,2],default=3);pb=np.minimum((np.arange(len(labels))%32)//4,7)
fig,axs=plt.subplots(1,2,figsize=(7.08,2.52),sharey=True)
for ax,key,title in [(axs[0],'scarf3_d4','(a) SCARF, $d=4$'),(axs[1],'scarf3_d12','(b) SCARF, $d=12$')]:
    mat=np.zeros((4,8));ns=np.zeros((4,8),int);cor=correct(key)
    for f in range(4):
        for p in range(8):
            mask=(fg==f)&(pb==p);ns[f,p]=mask.sum();mat[f,p]=100*cor[mask].mean() if mask.any() else np.nan
    for f in range(4):
        for p in range(8):
            if not ns[f,p]:continue
            ax.scatter(p,f,s=30+170*ns[f,p]/ns.max(),c=mat[f,p],cmap=CMAP,vmin=0,vmax=60,
                       edgecolor='white',linewidth=.5)
            ax.text(p,f,f'{mat[f,p]:.0f}',ha='center',va='center',fontsize=5.2,
                    color='white' if mat[f,p]>35 else C['ink'])
    ax.set_xticks(range(8),[f'{i*4}–{i*4+3}' for i in range(8)],rotation=35,ha='right')
    ax.set_xlabel('Token positions in a 32-token block');ax.set_title(title,loc='left',fontweight='bold')
    ax.set_xlim(-.65,7.65);ax.set_ylim(-.65,3.65)
axs[0].set_yticks(range(4),['Unseen','1–3','4–15','≥16']);axs[0].set_ylabel('Frequency in public calibration text')
sm=plt.cm.ScalarMappable(cmap=CMAP,norm=plt.Normalize(0,60));cax=fig.add_axes([.915,.2,.012,.62])
fig.colorbar(sm,cax=cax,label='Top-1 (%)');fig.subplots_adjust(wspace=.12);save(fig,'residual_heatmap.pdf')

# Figure 6: actual adaptive runs.
adapt={}
for m in ['uniform','popular','scarf3']:
    for d in [4,12]:
        obj=load(f'final2_adaptive_{m}_d{d}.json')
        if obj and 'test' in obj:adapt[f'{m}_d{d}']=obj
if len(adapt)!=6:
    raise SystemExit(f'Missing completed adaptive runs: expected 6, found {len(adapt)}')
if adapt:
    fig,axs=plt.subplots(1,2,figsize=(7.08,2.55),gridspec_kw={'width_ratios':[1.15,1]})
    for key,obj in adapt.items():
        m,d=key.rsplit('_d',1);col=C['teal'] if m=='scarf3' else C['orange'] if m=='popular' else C['slate']
        h=obj['history'];steps=np.array([r['step'] for r in h]);loss=np.array([r['loss'] for r in h])
        smooth=np.convolve(loss,np.ones(5)/5,mode='valid')
        axs[0].plot(steps,loss,color=col,alpha=.14,lw=.6)
        axs[0].plot(steps[4:],smooth,color=col,ls='-' if d=='4' else '--',lw=1.7 if m=='scarf3' else 1.0,label=f'{"SCARF" if m=="scarf3" else m.capitalize()} d={d}')
    axs[0].set_xlabel('Defense-aware fine-tuning step');axs[0].set_ylabel('Training NLL (raw faint; 5-step mean solid)')
    axs[0].grid(alpha=.18);axs[0].legend(frameon=False,ncol=2,fontsize=5.8)
    axs[0].set_title('(a) Actual optimization trajectories',loc='left',fontweight='bold')
    for i,(key,obj) in enumerate(adapt.items()):
        m,d=key.rsplit('_d',1);col=C['teal'] if m=='scarf3' else C['orange'] if m=='popular' else C['slate']
        b=100*R[key]['top1'];a=100*obj['test']['top1']
        arrow=FancyArrowPatch((0,b),(1,a),arrowstyle='-|>',mutation_scale=8,lw=1.7 if m=='scarf3' else 1,
                              color=col,alpha=.9);axs[1].add_patch(arrow)
        axs[1].scatter([0],[b],marker='o',s=20,color=col);axs[1].scatter([1],[a],marker='*' if m=='scarf3' else 'o',s=55 if m=='scarf3' else 24,color=col)
        dy={'uniform_d4':-9,'popular_d4':8,'scarf3_d4':0,
            'uniform_d12':-8,'popular_d12':8,'scarf3_d12':0}.get(key,0)
        axs[1].annotate(f'{"SCARF" if m=="scarf3" else m.capitalize()} d={d}: {a:.2f}%',
                        (1,a),xytext=(5,dy),textcoords='offset points',va='center',fontsize=5.8,color=col)
    axs[1].set_xlim(-.15,1.58);axs[1].set_xticks([0,1],['Published','Adapted']);axs[1].set_yscale('log')
    axs[1].set_ylabel('Top-1 on identical traces (%, log scale)');axs[1].grid(axis='y',which='both',alpha=.18)
    axs[1].set_title('(b) Paired before/after reconstruction',loc='left',fontweight='bold')
    fig.subplots_adjust(wspace=.3);save(fig,'adaptive.pdf')

# Analytical cost contours, never hardware measurements.
tau=np.logspace(-2,1,180);T0=np.logspace(0,np.log10(300),180);X,Y=np.meshgrid(tau,T0)
fig,axs=plt.subplots(1,2,figsize=(7.08,2.4),sharey=True)
for ax,d,title in [(axs[0],4,'(a) $d=4$: 96 touches/token'),(axs[1],12,'(b) $d=12$: 288 touches/token')]:
    Z=100*(24*d*X*1e-6)/(Y*1e-3)
    cs=ax.contour(X,Y,Z,levels=[.1,.3,1,3,10,30],colors=[C['teal'],C['teal'],C['gold'],C['orange'],C['rose'],C['rose']],linewidths=1)
    ax.clabel(cs,fmt='%g%%',fontsize=6);ax.set_xscale('log');ax.set_yscale('log');ax.set_xlabel(r'Non-overlapped cost per touch $\tau_a$ ($\mu$s)')
    ax.set_title(title,loc='left');ax.grid(alpha=.12)
axs[0].set_ylabel('Hypothetical undefended token latency $T_0$ (ms)');fig.subplots_adjust(wspace=.16);save(fig,'cost_model.pdf')

# Macros and tables are derived from exactly the same merged result dictionary.
def pct(x):return f'{100*x:.2f}'
def macro(name,value):return '\\newcommand{\\'+name+'}{'+str(value)+'}\n'
macros=''
for name,key in [('Clean','clean'),('UniformDfour','uniform_d4'),('PopularDfour','popular_d4'),
                 ('OriginalDfour','scarf_d4'),('ScarfDfour','scarf3_d4'),('UniformDtwelve','uniform_d12'),
                 ('PopularDtwelve','popular_d12'),('OriginalDtwelve','scarf_d12'),('ScarfDtwelve','scarf3_d12'),
                 ('BlendDfour','sblend50_d4'),('BlendDtwelve','sblend50_d12')]:
    r=clean if key=='clean' else R[key];macros+=macro(name+'Top',pct(r['top1']))+macro(name+'Nll',f"{r['nll']:.3f}")
macros+=macro('DeltaDfour',f"{100*(R['uniform_d4']['top1']-R['scarf3_d4']['top1']):.2f}")
macros+=macro('DeltaDtwelve',f"{100*(R['popular_d12']['top1']-R['scarf3_d12']['top1']):.2f}")
(RES/'macros.tex').write_text(macros)
labels_main=[('uniform','Uniform'),('popular','Popular'),('cover_independent','Independent cover'),
             ('cover','Token cover'),('cover_seq','Sequence cover'),('scarf','SCARF-C'),('scarf3','SCARF')]
rows=[]
for d in [4,12]:
    group=[(m,R[f'{m}_d{d}']) for m,_ in labels_main]
    best={'top1':min(r['top1'] for _,r in group),'top5':min(r['top5'] for _,r in group),
          'top10':min(r['top10'] for _,r in group),'nll':max(r['nll'] for _,r in group),
          'mean_target_probability':min(r['mean_target_probability'] for _,r in group)}
    for m,label in labels_main:
        r=R[f'{m}_d{d}'];name=f'\\textbf{{{label}}}' if m=='scarf3' else label
        vals=[]
        for metric,scale,fmt in [('top1',100,'.2f'),('top5',100,'.2f'),('top10',100,'.2f'),('nll',1,'.3f'),('mean_target_probability',100,'.2f')]:
            v=r[metric]*scale;s=f'{v:{fmt}}'
            if abs(r[metric]-best[metric])<1e-12:s=f'\\textbf{{{s}}}'
            vals.append(s)
        rows.append(f"{name} & {d} & "+' & '.join(vals)+' \\\\')
    if d==4:rows.append('\\midrule')
(RES/'main_rows.tex').write_text('\n'.join(rows)+'\n')
main=[r'\begin{tabular}{@{}lrrrrrr@{}}',r'\toprule',
 r'Method & \(d\) & Top-1 \(\downarrow\) & Top-5 \(\downarrow\) & Top-10 \(\downarrow\) & NLL \(\uparrow\) & \(P(y)\) \(\downarrow\) \\',
 r'\midrule',*rows,r'\bottomrule',r'\end{tabular}']
(RES/'main_tabular.tex').write_text('\n'.join(main)+'\n')
if adapt:
    rows=[]
    for d in [4,12]:
        objs=[(m,adapt[f'{m}_d{d}']) for m in ['uniform','popular','scarf3'] if f'{m}_d{d}' in adapt]
        if not objs:continue
        besttop=min(o['test']['top1'] for _,o in objs);bestnll=max(o['test']['nll'] for _,o in objs);bestp=min(o['test']['mean_target_probability'] for _,o in objs)
        for m,o in objs:
            name={'uniform':'Uniform','popular':'Popular','scarf3':'SCARF'}[m];name=f'\\textbf{{{name}}}' if m=='scarf3' else name
            top=100*o['test']['top1'];nll=o['test']['nll'];p=100*o['test']['mean_target_probability']
            tops=f'\\textbf{{{top:.2f}}}' if abs(o['test']['top1']-besttop)<1e-12 else f'{top:.2f}'
            nlls=f'\\textbf{{{nll:.3f}}}' if abs(nll-bestnll)<1e-12 else f'{nll:.3f}'
            ps=f'\\textbf{{{p:.4f}}}' if abs(o['test']['mean_target_probability']-bestp)<1e-12 else f'{p:.4f}'
            rows.append(f"{name} & {d} & {100*R[f'{m}_d{d}']['top1']:.2f} & {tops} & {nlls} & {ps} \\\\")
        if d==4:rows.append('\\midrule')
    tab=[r'\begin{tabular}{@{}lrrrrr@{}}',r'\toprule',
         r'Defense & \(d\) & \multicolumn{2}{c}{Top-1 (\%)} & Adapted & Adapted \\',r'\cmidrule(lr){3-4}',
         r' & & Published & Adapted & NLL & \(P(y)\) (\%) \\',r'\midrule',*rows,r'\bottomrule',r'\end{tabular}']
    (RES/'adaptive_tabular.tex').write_text('\n'.join(tab)+'\n')

# Compact component table for the supplement.
comp_labels=[('popular','Popular'),('sblend50','Equal blend'),('scarf2','Budget-switched hybrid'),('scarf','SCARF-C'),('scarf3','SCARF')]
rows=[]
for d in [4,12]:
    group=[(m,R[f'{m}_d{d}']) for m,_ in comp_labels]
    best={'top1':min(r['top1'] for _,r in group),'top5':min(r['top5'] for _,r in group),
          'nll':max(r['nll'] for _,r in group),
          'mean_target_probability':min(r['mean_target_probability'] for _,r in group)}
    for m,label in comp_labels:
        key=f'{m}_d{d}';r=R[key];name=f'\\textbf{{{label}}}' if m=='scarf3' else label
        vals=[]
        for metric,scale,fmt in [('top1',100,'.2f'),('top5',100,'.2f'),('nll',1,'.3f'),('mean_target_probability',100,'.4f')]:
            value=r[metric]*scale;text=f'{value:{fmt}}'
            if abs(r[metric]-best[metric])<1e-12:text=f'\\textbf{{{text}}}'
            vals.append(text)
        rows.append(f"{name} & {d} & "+' & '.join(vals)+' \\\\')
    if d==4:rows.append('\\midrule')
tab=[r'\begin{tabular}{@{}lrrrrr@{}}',r'\toprule',r'Component & \(d\) & Top-1 \(\downarrow\) & Top-5 \(\downarrow\) & NLL \(\uparrow\) & \(P(y)\) (\%) \(\downarrow\) \\',r'\midrule',*rows,r'\bottomrule',r'\end{tabular}']
(RES/'component_tabular.tex').write_text('\n'.join(tab)+'\n')
print('Revised figures, tables, macros, and bootstrap statistics regenerated.')
