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
    previous=np.zeros_like(p0)
    for g in range(generations+1):
        potential=np.zeros_like(p0)
        if g>=1:potential-=strength*wrong*(np.arange(contexts)<16)[:,None]
        if g>=7:potential-=strength*wrong*(np.arange(contexts)>=16)[:,None]
        if g>=13:potential-=strength*wrong
        delta=potential-previous;changed=np.any(delta!=0)
        ideal=softmax(np.log(p0)+potential)
        for method,model in models.items():
            before=prob(model,x);q=before;queries=0;trained=0
            local=np.random.default_rng(np.random.SeedSequence([seed,g,981]))
            if method.startswith('fixed'):
                teacher=p0;weight=np.exp(potential)
            else:teacher=before;weight=np.exp(delta)
            if method=='frozen':pass
            elif method in ['fixed_exact','incremental_exact']:
                q=softmax(np.log(teacher)+np.log(weight))
                queries=contexts*styles*2 if (method=='fixed_exact' or changed) else 0
            elif method in ['incremental_hard_skip','incremental_residual'] and not changed:
                # Exact neutral fixed point. This is a defined algorithmic action.
                q=before
            else:
                counts=np.array([local.multinomial(samples,p) for p in teacher])/samples
                queries=contexts*samples
                if method in ['fixed_residual','incremental_residual']:
                    lower=weight.min(-1,keepdims=True) # known verifier range per prompt
                    q=lower*teacher+(weight-lower)*counts
                else:q=weight*counts
                q=q/q.sum(-1,keepdims=True)
            if g and method!='frozen' and (method.startswith('fixed') or changed or method=='recursive'):
                fit(model,x,q,steps,.003);trained=steps
            p=prob(model,x);r=(p*(~wrong)*rare).sum(-1)
            rows.append(dict(seed=seed,method=method,generation=g,
                  quality=(p*(~wrong)).sum(-1).mean(),rare_mass=r.mean(),
                  rare_coverage=(r>=.5*rare0).mean(),kl_to_ideal=kl(ideal,p).mean(),
                  target_mse=np.square(q-ideal).sum(-1).mean(),
                  score_queries_this_generation=queries if g else 0,
                  optimizer_steps_this_generation=trained,
                  neutral_max_parameter_probability_change=float(abs(p-before).max()) if not changed else None))
        previous=potential
    return rows

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seeds',nargs='+',type=int,default=list(range(400,408)))
    ap.add_argument('--name',default='residual_discovery');ap.add_argument('--strength',type=float,default=1.)
    ap.add_argument('--methods',nargs='+',default=['frozen','recursive','fixed_hard','fixed_residual',
          'fixed_exact','incremental_hard_skip','incremental_residual','incremental_exact'])
    a=ap.parse_args();out=ROOT/'results'/a.name;out.mkdir(parents=True,exist_ok=True)
    (out/'config.json').write_text(json.dumps(vars(a)|{'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             'samples_per_context':16,'response_support':64,'styles':32,'generation_steps':16,'generations':18,
             'information_events':[1,7,13],'phase':'exploratory'},indent=2))
    rows=[];start=time.monotonic()
    for seed in a.seeds:
        rows+=run(seed,a.methods,strength=a.strength)
        pd.DataFrame(rows).to_csv(out/'trajectories.csv',index=False)
        print(json.dumps({'seed_complete':seed,'seconds':round(time.monotonic()-start,2)}),flush=True)
    df=pd.DataFrame(rows);final=df[df.generation==18]
    summary=final.groupby('method')[['quality','rare_coverage','kl_to_ideal','target_mse']].mean()
    summary.to_csv(out/'final_summary.csv');print(summary.to_string(),flush=True)

if __name__=='__main__':main()
