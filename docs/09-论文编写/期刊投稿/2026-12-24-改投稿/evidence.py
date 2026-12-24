"""Rebuild paired measurements and figures from the stored interval predictions."""
from pathlib import Path
import sys, csv, json
import numpy as np
from numpy.linalg import norm

here = Path(__file__).resolve().parent
outputs = here.parents[3] / 'code/enhance_sr_pinn_rk/outputs'
rev = outputs / 'revision_20261221'
jcs = here.parent / 'Journal-of-Computational-Science'
sys.path.insert(0, str(jcs))
import render_submission_figures as old
from matplotlib import pyplot as plt
from matplotlib.colors import LogNorm

seeds = (101, 1009, 5003, 12007, 65537)
data = here / 'data'
data.mkdir(exist_ok=True)
old.FIGURES = here / 'figures'
old.FIGURES.mkdir(exist_ok=True)
plt.rcParams.update({'pdf.fonttype':42, 'axes.spines.top':False, 'axes.spines.right':False,
                     'font.family':'DejaVu Sans','font.size':10})

def export(name, fields, rows):
    with (data / (name + '.csv')).open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(fields.split())
        writer.writerows(rows)

def load(path):
    y = np.load(path).astype(float)
    assert np.isfinite(y).all()
    return y

def nominal(seed):
    return outputs / f'formal_gradient/burgers_q50_seed{seed}_n250_formal_baseline'

def branch(src, path, start):
    info = json.loads((path/'result.json').read_text())
    assert info['checkpoint_match_max_abs'] == 0
    assert [r['interval'] for r in info['intervals']] == list(range(start,8))
    if path.name == 'baseline':
        assert info['start_interval_adam_epochs'] == 8000
    y = load(src/'prediction.npy')
    for n in range(start,8):
        y[n+1] = load(path/f'interval_{n:02d}_prediction.npy').ravel()
    return y

def area_end(y, ref):
    e = norm(y[5:9]-ref[5:9],axis=1)/norm(ref[5:9],axis=1)
    return .05*(e[0]+2*e[1]+2*e[2]+e[3]),e[-1]

b1, b2, triggers, spatial = [], [], [], []
curves = {}
for case in ['nominal','low','high','ic08']:
    for seed in seeds[:3] if case in ('low','high') else seeds:
        if case == 'nominal':
            src = nominal(seed)
        elif case == 'ic08':
            src = outputs / f'formal_q2/initial_condition/seed{seed}/baseline'
            dynamic = src.parent/'branches/baseline'
        else:
            visc = '020' if case=='high' else '005'
            src = outputs / f'formal_viscosity/burgers_nu_0p{visc}_seed{seed}'
            dynamic = src.with_name(src.name+'_branches')/'baseline'
        x = load(src/'x_grid.npy').ravel()
        p, r = load(src/'prediction.npy'),load(src/'reference.npy')
        s = abs(np.gradient(p[:-1],x,axis=1,edge_order=2)).max(axis=1)
        c = np.median(np.diff(x))*s/abs(p[:-1]).max(axis=1)
        n = np.flatnonzero(c>=.40)[0]
        assert n == np.flatnonzero(s>=50)[0]
        triggers.append([case,seed,n,s[:n].max(),s[n],c[:n].max(),c[n]])
        curves.setdefault(case,[]).append(c)
        if case in ('ic08','high'):
            assert n==4
            fixed = rev/'fixed3'/('ic08' if case=='ic08' else 'nu020')/f'seed{seed}/baseline'
            a0,e0 = area_end(p,r)
            a3,e3 = area_end(branch(src,fixed,3),r)
            a4,e4 = area_end(branch(src,dynamic,4),r)
            b1.append([case,seed,a0,a3,a4,a3-a4,a0-a4,e0,e3,e4,100*(1-a3/a0),100*(1-a4/a0)])
export('timing','case seed A0 A3 A4 D B E0 E3 E4 gain3_pct gain4_pct',b1)
export('trigger','case seed first S_before S_at C_before C_at',triggers)

for cohort, ids in [('formal',seeds), ('development',(42,3407,2024))]:
    for seed in ids:
        formal = cohort=='formal'
        src = nominal(seed) if formal else outputs/f'burgers_q50_seed{seed}_n250_unified_baseline'
        folder = rev/'state_response' if formal else outputs/'validation/initial_condition'
        for n in (2,3,4):
            branch_dir = folder/src.name/f'interval_{n:02d}/exact'
            info = json.loads((branch_dir/'result.json').read_text())
            p = load(src/'prediction.npy')[n+1].ravel()
            q = load(branch_dir/'prediction.npy').ravel()
            r = load(src/'reference.npy')[n+1].ravel()
            a,b = (p-q)/norm(r),(q-r)/norm(r)
            orig,exact = norm(a+b),norm(b)
            cross = 2*(a@b)
            g = orig**2-exact**2
            assert abs(g-norm(a)**2-cross)<1e-15
            assert np.allclose([orig,exact],[info['original_metrics']['all'],info['metrics']['all']])
            assert info['checkpoint_match_max_abs']==0 and info['source']=='exact'
            b2.append([cohort,seed,n,orig,exact,norm(a),cross,a@b/(norm(a)*norm(b)),g])
export('response','cohort seed interval original reference_input response cross cosine G',b2)

def shift(x,u):
    idx = np.flatnonzero(np.signbit(u[:-1])!=np.signbit(u[1:]))
    k = idx[np.argmin(abs(x[idx]))]
    return x[k]-u[k]*(x[k+1]-x[k])/(u[k+1]-u[k])

maps = []
for seed in seeds:
    src = nominal(seed)
    x = load(src/'x_grid.npy').ravel()
    r = load(src/'reference.npy')
    ys = [load(src/'prediction.npy'),
          branch(src,outputs/f'validation/timing/seed{seed}/key/gradient_prevent',3),
          branch(src,outputs/f'validation/time_matched/seed{seed}/adam8000/baseline',3)]
    maps.append(abs(np.stack(ys)-r))
    regions = [abs(x)<=.06,(abs(x)>.06)&(abs(x)<=.3),abs(x)>.3]
    for name,y in zip(['base','gradient','Adam'],ys):
        for i,(u,v) in enumerate(zip(y,r)):
            diff = (ys[0][i]-v)**2-(u-v)**2
            parts = [diff[m].sum() for m in regions]
            assert np.isclose(sum(parts),diff.sum(),rtol=1e-10,atol=1e-15)
            spatial.append([seed,name,(i+1)/10,abs(shift(x,u)-shift(x,v)),*parts,diff.sum()])
export('space','seed arm t abs_shift shock_gain mid_gain far_gain total_gain',spatial)
for name in ('gradient','Adam'):
    m = np.asarray([z[4:] for z in spatial if z[1]==name and z[2]==.9])
    print(name,m.sum(axis=0),m.sum(axis=0)/m[:,-1].sum())
for name in ('ic08','high'):
    m = np.array([z[2:] for z in b1 if z[0]==name])
    print(name,'means',m.mean(0),'min/median/max D, B',np.percentile(m[:,3:5],[0,50,100],axis=0))

save = old.save
for source,target in [(2,2),(4,6),(5,8),(3,'S1'),(7,'S2'),(8,'S3')]:
    old.save = lambda fig, number: save(fig,target)
    getattr(old,f'figure_{source}')()
old.save = save
blue,red,teal,gray = '#175882','#b4412f','#007968','#586574'
fig,ax=plt.subplots(figsize=(10,3.05),layout='constrained')
ax.set(xlim=(0,10),ylim=(0,3))
ax.axis('off')
def box(x,y,label,color):
    ax.text(x,y,label,ha='center',va='center',color=color,fontsize=11,
            bbox=dict(boxstyle='round,pad=.6',ec=color,fc='white',lw=1.3))
def arrow(x,y,u,v):
    ax.annotate('',(u,v),(x,y),arrowprops=dict(arrowstyle='-|>',color=gray,lw=1.4))
box(1.06,2.28,'Predicted input\n+ inherited weights',blue)
box(3.73,2.28,'Evaluate steepness\nbefore training',teal)
box(6.35,2.28,'Train one interval\nAdam then L-BFGS',blue)
box(9,2.28,'Pass state and\nweights forward',blue)
for x0 in (2.14,4.81,7.44): arrow(x0,2.28,x0+.50,2.28)
box(1.06,.73,'Reference input\n+ same weights',red)
box(3.73,.73,'Retrain with the\nbaseline schedule',red)
arrow(2.14,.73,2.65,.73)
arrow(4.85,.73,5.42,.73)
ax.text(5.52,.73,'Compare both outputs against the reference\nfor diagnosis only. Stop this branch here.',va='center',color=red,fontsize=11)
save(fig,1)
fig,axes=plt.subplots(1,2,figsize=(9.8,3.45),layout='constrained')
for ax,ids,cohort in zip(axes,[(42,3407,2024),seeds],['development','formal']):
    for k,sid in enumerate(ids):
        vals=[z[7] for z in b2 if z[0]==cohort and z[1]==sid]
        ax.plot([2,3,4],vals,'o-',color=[blue,teal,red,'#82639e','#ae760b'][k],label=str(sid))
    ax.axhline(0,lw=.8,c=gray,ls='--')
    ax.set(xticks=[2,3,4],ylim=(-1.04,1.05),title=cohort.title()+' trajectories',xlabel='Interval',ylabel='Cosine of error components')
    ax.legend(fontsize=8,ncol=2,loc='lower right',frameon=False)
save(fig,3)
fig,axes=plt.subplots(2,3,figsize=(10,5.2),layout='constrained',sharex='row')
for j,ax in enumerate(axes[0]):
    z=np.mean(maps,axis=0)[j]
    ids=abs(x)<.12
    im=ax.pcolormesh(x[ids],np.arange(1,10)/10,z[:,ids],norm=LogNorm(1e-5,.1),cmap='magma',shading='nearest',rasterized=True)
    ax.axhline(.5,color='white',ls='--',lw=1)
    ax.set(title=['Baseline','Residual gradient','Extra Adam'][j],xlabel='Position',ylabel='Time')
    a=axes[1,j]
    for sid in seeds:
        a.plot(np.arange(1,10)/10,[1000*v[3] for v in spatial if v[0]==sid and v[1]==['base','gradient','Adam'][j]],'.-',lw=1)
    a.axvline(.5,c=gray,ls='--',lw=1)
    a.set(xlabel='Time',ylabel='Absolute shift × 1000',ylim=(0,max(v[3] for v in spatial)*1050))
fig.colorbar(im,ax=axes[0,:],label='Mean absolute error')
save(fig,4)
grid=old.read_json(outputs/'validation/q2_discretization/grid_indicator_audit.json')['rows']
fig,axes=plt.subplots(1,2,figsize=(10,3.5),layout='constrained')
for a in axes:
    a.axhline(.4,color=gray,ls='--',lw=1)
    a.set(xlabel='Input interval',ylabel='Mean steepness indicator',xticks=range(8),ylim=(0,1.03))
for (key,vals),label,color in zip(curves.items(),['Reference','Low viscosity','High viscosity','Amplitude 0.8'],[blue,teal,red,'#816393']):
    axes[0].plot(np.mean(vals,axis=0),'o-',ms=4,label=label,c=color)
for count in ('128','256','512'):
    axes[1].plot(np.mean([u['grids'][count]['indicators'] for u in grid],axis=0),'o-',ms=4,label=count+' points')
for ax,title in zip(axes,['Burgers cases on 256 points','Same predictions resampled']):
    ax.set_title(title)
    ax.legend(loc='lower right',frameon=False,fontsize=8,ncol=2)
save(fig,5)
fig,axes=plt.subplots(1,2,figsize=(10,3.4),layout='constrained')
for a,key in zip(axes,['ic08','high']):
    rows=[z for z in b1 if z[0]==key]
    for i,z in enumerate(rows):
        a.plot([z[10],z[11]],[i,i],c='#aab2bb',lw=1.8)
    for k,m,color,label in [(10,'o',blue,'Fixed 3'),(11,'x',red,'Selected 4')]:
        a.scatter([z[k] for z in rows],range(len(rows)),marker=m,c=color,label=label,s=45,zorder=3)
    a.axvline(0,c=gray,ls='--',lw=.9)
    a.set(yticks=range(len(rows)),yticklabels=[str(z[1]) for z in rows],ylim=(-.5,len(rows)-.15),xlabel='Area reduction from baseline (%)',ylabel='Seed',title='Amplitude 0.8' if key=='ic08' else 'Higher viscosity')
    a.legend(ncol=2,loc='upper center',frameon=False,fontsize=9)
save(fig,7)
