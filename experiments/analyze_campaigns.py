"""Generate paired, seed-level summaries without selecting successful runs."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent;OUT=ROOT/'analysis';OUT.mkdir(exist_ok=True)
COLORS={'fixed_hard':'#64748b','fixed_residual':'#2563eb','fixed_rb':'#047857',
        'hard_fixed':'#64748b','residual_fixed':'#2563eb','rb_fixed':'#047857'}
LABELS={'fixed_hard':'Hard fixed reference','fixed_residual':'Positive residual',
        'fixed_rb':'Set-conditioned residual','hard_fixed':'Hard fixed reference',
        'residual_fixed':'Positive residual','rb_fixed':'Set-conditioned residual'}

def interval(values,rng,replicates=30000):
    values=np.asarray(values,dtype=float)
    means=values[rng.integers(0,len(values),size=(replicates,len(values)))].mean(-1)
    return float(values.mean()),*map(float,np.quantile(means,[.025,.975]))

def check_campaign(name,seeds,methods,generations):
    df=pd.read_csv(ROOT/'results'/name/'trajectories.csv')
    assert len(df)==len(seeds)*len(methods)*(generations+1),(name,len(df))
    assert set(df.seed)==set(seeds) and set(df.method)==set(methods),name
    assert not df.duplicated(['seed','method','generation']).any(),name
    assert df.groupby(['seed','method']).generation.apply(lambda g:set(g)==set(range(generations+1))).all()
    return df

def band(ax,df,method,metric,delta=False):
    group=df[df.method==method]
    arr=group.pivot(index='seed',columns='generation',values=metric).sort_index().to_numpy()
    if delta:arr=arr-arr[:,[0]]
    rng=np.random.default_rng(827);means=arr[rng.integers(0,len(arr),size=(5000,len(arr)))].mean(1)
    lo,hi=np.quantile(means,[.025,.975],axis=0)
    g=np.arange(arr.shape[1]);ax.plot(g,arr.mean(0),label=LABELS[method],color=COLORS[method])
    ax.fill_between(g,lo,hi,color=COLORS[method],alpha=.14)

def main():
    rng=np.random.default_rng(572836);summary=[];contrasts=[];verification=[]
    specs=[('residual_confirmation',list(range(600,640)),8,18,['quality','rare_coverage','kl_to_ideal']),
           ('occupancy_confirmation',list(range(1200,1240)),11,18,['quality','rare_coverage','kl_to_ideal']),
           ('residual_language_confirmation',list(range(500,520)),8,6,['old_nll','new_nll','old_rare_nll','new_rare_nll']),
           ('occupancy_language_confirmation',list(range(1300,1320)),8,6,['old_nll','new_nll','old_rare_nll','new_rare_nll']),
           ('strong_controls_confirmation',list(range(3100,3140)),11,18,['quality','rare_coverage','kl_to_ideal']),
           ('contextual_controls_confirmation',list(range(4000,4040)),11,18,['quality','rare_coverage','kl_to_ideal']),
           ('smollm_confirmation',list(range(2100,2120)),6,6,['old_nll','new_nll','old_conditional_option_coverage','new_conditional_option_coverage'])]
    frames={}
    for name,seeds,nmethods,last,metrics in specs:
        config=json.loads((ROOT/'results'/name/'config.json').read_text());methods=config['methods']
        assert len(methods)==nmethods
        df=check_campaign(name,seeds,methods,last);frames[name]=df
        verification.append({'campaign':name,'seeds':len(seeds),'methods':len(methods),'rows':len(df),
                             'complete':True,'source_sha256':config['source_sha256']})
        final=df[df.generation==last]
        for method,group in final.groupby('method'):
            for metric in metrics:
                mean,lo,hi=interval(group[metric],rng)
                summary.append(dict(campaign=name,method=method,metric=metric,seeds=len(group),mean=mean,ci95_low=lo,ci95_high=hi))
        if 'language' in name or name=='smollm_confirmation':
            comparators=[('residual_fixed','hard_fixed'),('residual_current','hard_current_skip')]
            if name=='smollm_confirmation':
                comparators=[('residual_fixed','hard_fixed'),('rb_fixed','hard_fixed'),('rb_fixed','residual_fixed'),('rb_current','hard_current_skip')]
            if 'occupancy' in name:comparators +=[('rb_fixed','hard_fixed'),('rb_fixed','residual_fixed'),('rb_current','hard_current_skip'),('rb_current','residual_current')]
            guarded=df[df.method.isin(['rb_current','residual_current'])]
            if name=='smollm_confirmation':assert (final[final.method=='rb_current'].neutral_exact_checks==3).all()
            else:
                assert guarded.max_neutral_parameter_change.max()==0
                assert (final[final.method.isin(['rb_current','residual_current'])].neutral_checks==3).all()
        else:
            comparators=[('fixed_residual','fixed_hard'),('incremental_residual','incremental_hard_skip')]
            if 'occupancy' in name:comparators +=[('fixed_rb','fixed_hard'),('fixed_rb','fixed_residual'),('incremental_rb','incremental_residual')]
            if name in ['strong_controls_confirmation','contextual_controls_confirmation']:
                comparators=[('fixed_ht_avg','fixed_avg'),('fixed_residual_avg','fixed_avg'),
                             ('fixed_ht_avg','fixed_residual_avg'),('fixed_ht_avg','fixed_low_lr'),
                             ('fixed_rb','fixed_hard'),('fixed_lower_cache','fixed_avg')]
        for candidate,baseline in comparators:
            for metric in metrics:
                pivot=final.pivot(index='seed',columns='method',values=metric)
                d=pivot[candidate]-pivot[baseline];mean,lo,hi=interval(d,rng)
                contrasts.append(dict(campaign=name,candidate=candidate,baseline=baseline,metric=metric,
                                      seeds=len(d),mean_difference=mean,ci95_low=lo,ci95_high=hi,
                                      positive_differences=int((d>0).sum()),negative_differences=int((d<0).sum())))
    pd.DataFrame(summary).to_csv(OUT/'seed_level_summary.csv',index=False)
    pd.DataFrame(contrasts).to_csv(OUT/'paired_contrasts.csv',index=False)
    (OUT/'verification.json').write_text(json.dumps(verification,indent=2))
    # Main figures include every generation and independent-seed uncertainty.
    fig,axes=plt.subplots(1,2,figsize=(10,3.6),constrained_layout=True)
    df=frames['occupancy_confirmation']
    for method in ['fixed_hard','fixed_residual','fixed_rb']:
        band(axes[0],df,method,'quality');band(axes[1],df,method,'rare_coverage')
    for ax in axes:ax.set_xlabel('Generation');ax.grid(alpha=.2)
    axes[0].set_ylabel('Correct response probability');axes[1].set_ylabel('Tail coverage at half initial mass')
    axes[1].legend(fontsize=8);fig.savefig(OUT/'categorical_confirmation.pdf');fig.savefig(OUT/'categorical_confirmation.png',dpi=190);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,3.6),constrained_layout=True)
    df=frames['occupancy_language_confirmation']
    for method in ['hard_fixed','residual_fixed','rb_fixed']:
        band(axes[0],df,method,'old_nll',True);band(axes[1],df,method,'new_nll',True)
    for ax,title in zip(axes,['Shakespeare retention','Bryant held-out text']):
        ax.set(xlabel='Round',ylabel='NLL change (nats/character)',title=title);ax.grid(alpha=.2)
    axes[1].legend(fontsize=8);fig.savefig(OUT/'language_confirmation.pdf');fig.savefig(OUT/'language_confirmation.png',dpi=190);plt.close(fig)
    # No model checkpoint is needed for statistics; hashes still bind the inputs.
    source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in ROOT.rglob('*.py') if '__pycache__' not in p.parts}
    (OUT/'source_hashes.json').write_text(json.dumps(source_hashes,indent=2))
    print(pd.DataFrame(contrasts).to_string(index=False))

if __name__=='__main__':main()
