"""Nonnegative residual importance targets, independent exploratory seeds.

Classical ingredients: control variates, soft distillation, importance weighting.
Candidate contribution: empirical neutral invariance plus a positive residual
estimator, with explicit score-query budgets in recursive evidence updates.
"""
from pathlib import Path
import argparse,copy,hashlib,json,time
import numpy as np
import pandas as pd
import torch
from finite_feedback import Net,fit,prob,softmax,kl,DT
from occupancy import conditional_frequencies
from tail_escrow import project_full

ROOT=Path(__file__).resolve().parent
torch.set_num_threads(2)

def run(seed,methods,steps=16,samples=16,styles=32,generations=18,strength=1.):
    torch.manual_seed(seed);rng=np.random.default_rng(seed);contexts=32
    truth=rng.integers(0,2,contexts)
    x=torch.tensor(np.concatenate([np.eye(contexts),rng.normal(size=(contexts,8))*.2],1),dtype=DT)
    style=np.exp(-np.arange(styles)*.17);style/=style.sum()
    desired=np.zeros((contexts,2*styles))
    for i in range(contexts):
        desired[i,truth[i]::2]=.8*style;desired[i,1-truth[i]::2]=.2*style
    base=Net(x.shape[1],styles*2).to(DT);fit(base,x,desired,600,.012)
    p0=prob(base,x);wrong=np.arange(2*styles)[None,:]%2!=truth[:,None]
    rare=np.arange(2*styles)[None,:]//2>=styles-8
    rare0=(p0*(~wrong)*rare).sum(-1)
    models={m:copy.deepcopy(base) for m in methods};rows=[]
    previous=np.zeros_like(p0);previous_bound=np.zeros(contexts)
    totals={m:np.zeros_like(p0) for m in methods};batches={m:np.zeros((contexts,1)) for m in methods}
    score_cache={m:np.zeros_like(p0) for m in methods}
    world=np.random.default_rng(np.random.SeedSequence([seed,51173]))
    utilities=[world.uniform(-.2,.2,size=p0.shape) for _ in range(3)]
    for g in range(generations+1):
        potential=np.zeros_like(p0)
        bound=np.zeros(contexts)
        if g>=1:
            active=(np.arange(contexts)<16)[:,None]
            potential+=active*(-strength*wrong+utilities[0]);bound[:16]+=strength+.2
        if g>=7:
            active=(np.arange(contexts)>=16)[:,None]
            potential+=active*(-strength*wrong+utilities[1]);bound[16:]+=strength+.2
        if g>=13:
            potential+=-strength*wrong+utilities[2];bound+=strength+.2
        delta=potential-previous;changed=np.any(delta!=0)
        changed_rows=np.any(delta!=0,axis=-1)
        if changed:
            for m in methods:
                totals[m][changed_rows]=0;score_cache[m][changed_rows]=0;batches[m][changed_rows]=0
        ideal=softmax(np.log(p0)+potential)
        for method,model in models.items():
            before=prob(model,x);q=before;measure=before;queries=0;unique_queries=0;trained=0
            local=np.random.default_rng(np.random.SeedSequence([seed,g,981]))
            if method.startswith('fixed'):
                teacher=p0;weight=np.exp(potential)
            else:teacher=before;weight=np.exp(delta)
            if method=='frozen':pass
            elif method in ['fixed_exact','incremental_exact']:
                measure=teacher*weight;q=measure/measure.sum(-1,keepdims=True)
                queries=contexts*styles*2 if (method=='fixed_exact' or changed) else 0
                unique_queries=queries
            elif method in ['incremental_hard_skip','incremental_residual','incremental_rb'] and not changed:
                # Exact neutral fixed point. This is a defined algorithmic action.
                q=before
            else:
                counts=np.array([local.multinomial(samples,p) for p in teacher])/samples
                queries=contexts*samples
                unique_queries=int(np.count_nonzero(counts))
                observed=counts>0
                if method in ['fixed_avg','fixed_residual_avg','fixed_ht_avg','fixed_lower_cache']:
                    totals[method]+=counts;batches[method]+=1
                    score_cache[method][observed]=weight[observed]
                    counts=totals[method]/batches[method]
                if method in ['fixed_ht','fixed_ht_avg']:
                    draws=samples*batches[method] if method=='fixed_ht_avg' else samples
                    inclusion=-np.expm1(draws*np.log1p(-teacher))
                    counts=np.where(counts>0,teacher/np.maximum(inclusion,1e-300),0)
                elif method=='fixed_lower_cache':counts=np.where(counts>0,teacher,0)
                if method in ['fixed_rb','fixed_rb_hard','incremental_rb']:
                    counts=np.stack([conditional_frequencies(p,np.flatnonzero(f),samples) for p,f in zip(teacher,counts)])
                if method in ['fixed_residual','incremental_residual','fixed_rb','incremental_rb',
                              'fixed_residual_avg','fixed_ht','fixed_ht_avg','fixed_lower_cache']:
                    # Analytic documented score bound, not a full-table score lookup.
                    lower=np.exp(-bound if method.startswith('fixed') else -(bound-previous_bound))[:,None]
                    measure=lower*teacher+(weight-lower)*counts
                else:measure=weight*counts
                q=measure/measure.sum(-1,keepdims=True)
            if g and method!='frozen' and (method.startswith('fixed') or changed or method=='recursive'):
                lr=.001 if method=='fixed_low_lr' else (.0003 if method=='fixed_very_low_lr' else .003)
                fit(model,x,measure,steps,lr);trained=steps
            p=prob(model,x);r=(p*(~wrong)*rare).sum(-1)
            rows.append(dict(seed=seed,method=method,generation=g,
                  quality=(p*(~wrong)).sum(-1).mean(),rare_mass=r.mean(),
                  rare_coverage=(r>=.5*rare0).mean(),kl_to_ideal=kl(ideal,p).mean(),
                  target_mse=np.square(q-ideal).sum(-1).mean(),
                  score_queries_this_generation=queries if g else 0,
                  unique_score_queries_this_generation=unique_queries if g else 0,
                  optimizer_steps_this_generation=trained,
                  neutral_max_parameter_probability_change=float(abs(p-before).max()) if not changed else None))
            # Deployment-level calibration; training remains identical to the
            # unguarded arm. Protect both values of the rare styles, without truth.
            guarded=[];costs=[]
            for current,reference in zip(p,p0):
                qg,policy=project_full(current,reference,rare[0]);guarded.append(qg);costs.append(policy.total_variation)
            qg=np.stack(guarded);rg=(qg*(~wrong)*rare).sum(-1)
            row=rows[-1].copy();row.update(method=method+'_escrow',
                  quality=(qg*(~wrong)).sum(-1).mean(),rare_mass=rg.mean(),
                  rare_coverage=(rg>=.5*rare0).mean(),kl_to_ideal=kl(ideal,qg).mean(),
                  escrow_mean_tv=float(np.mean(costs)),escrow_max_tv=float(np.max(costs)))
            rows[-1]['escrow_mean_tv']=0.;rows[-1]['escrow_max_tv']=0.;rows.append(row)
            assert np.all(rg>=.5*rare0)
        previous=potential;previous_bound=bound
    return rows

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seeds',nargs='+',type=int,default=list(range(400,408)))
    ap.add_argument('--name',default='strong_controls_discovery');ap.add_argument('--strength',type=float,default=1.)
    ap.add_argument('--methods',nargs='+',default=['fixed_hard','fixed_residual','fixed_rb','fixed_ht',
                  'fixed_avg','fixed_residual_avg','fixed_ht_avg','fixed_lower_cache',
                  'fixed_low_lr','fixed_very_low_lr','fixed_exact'])
    a=ap.parse_args();out=ROOT/'results'/a.name;out.mkdir(parents=True,exist_ok=True)
    (out/'config.json').write_text(json.dumps(vars(a)|{'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             'samples_per_context':16,'response_support':64,'styles':32,'generation_steps':16,'generations':18,
             'information_events':[1,7,13],
             'verifier':'binary factual penalty plus independent graded outcome utilities U[-0.2,0.2]',
             'loss':'unnormalized weighted likelihood; normalized target used only in diagnostics',
             'postprocessing':'rho=.51; protect both values of the eight rarest styles; no truth labels for selection',
             'phase':'post-hoc mathematical policy audit on already recorded model seeds'},indent=2))
    rows=[];start=time.monotonic()
    for seed in a.seeds:
        rows+=run(seed,a.methods,strength=a.strength)
        pd.DataFrame(rows).to_csv(out/'trajectories.csv',index=False)
        print(json.dumps({'seed_complete':seed,'seconds':round(time.monotonic()-start,2)}),flush=True)
    df=pd.DataFrame(rows);final=df[df.generation==18]
    summary=final.groupby('method')[['quality','rare_coverage','kl_to_ideal','target_mse']].mean()
    summary.to_csv(out/'final_summary.csv');print(summary.to_string(),flush=True)

if __name__=='__main__':main()
