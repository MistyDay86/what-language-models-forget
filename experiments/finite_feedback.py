"""Finite-compute autophagy experiments. All arms, including failures, are saved.

CPU; shared MLP conditional generator. This is not an open-ended LLM benchmark.
Population targets use only the frozen initial distribution plus shared verifier
events. Feedback adds no truth information. Adaptive targets are recomputed once
per generation, not at every optimizer step. The latter would be Renyi training.
"""
from pathlib import Path
import argparse, copy, hashlib, json, time
import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT=Path(__file__).resolve().parent
torch.set_num_threads(2)
DT=torch.float64

def softmax(x):
    x=x-x.max(-1,keepdims=True)
    z=np.exp(x);return z/z.sum(-1,keepdims=True)

def kl(p,q):
    return (p*(np.log(p+1e-200)-np.log(q+1e-200))).sum(-1)

class Net(nn.Module):
    def __init__(self,features,k):
        super().__init__();self.net=nn.Sequential(nn.Linear(features,48),nn.Tanh(),nn.Linear(48,k))
    def forward(self,x):return self.net(x)

def fit(model,x,q,steps,lr):
    optimizer=torch.optim.Adam(model.parameters(),lr=lr)
    target=torch.as_tensor(q,dtype=DT)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss=-(target*model(x).log_softmax(-1)).sum(-1).mean()
        loss.backward();optimizer.step()

@torch.no_grad()
def prob(model,x):return model(x).softmax(-1).numpy()

def simulate(seed,methods,generations=18,steps=8,contexts=32,styles=12,samples=32):
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    truth=rng.integers(0,2,contexts)
    features=np.concatenate([np.eye(contexts),rng.normal(size=(contexts,8))*.2],axis=1)
    x=torch.tensor(features,dtype=DT)
    prior=np.exp(-np.arange(styles)*.48);prior/=prior.sum()
    desired=np.zeros((contexts,2*styles))
    for i in range(contexts):
        desired[i,truth[i]::2]=.82*prior
        desired[i,1-truth[i]::2]=.18*prior
    base=Net(x.shape[1],2*styles).to(DT)
    fit(base,x,desired,500,.012)
    p0=prob(base,x)
    wrong=(np.arange(2*styles)[None,:]%2!=truth[:,None])
    rare=(np.arange(2*styles)[None,:]//2>=styles-3)
    potential=np.zeros_like(p0)
    models={m:copy.deepcopy(base) for m in methods}
    results=[]
    frozenrare=(p0*(~wrong)*rare).sum(-1)
    previous={m:None for m in methods}
    for g in range(generations+1):
        # Same external evidence for all arms; biased style assessment is revised.
        potential[:]=0
        if g>=1:potential-=3.0*wrong*(np.arange(contexts)<contexts//2)[:,None]+.8*rare
        if g>=6:potential+=.8*rare
        if g>=10:potential-=3.0*wrong*(np.arange(contexts)>=contexts//2)[:,None]
        target=softmax(np.log(p0)+potential)
        for method,model in models.items():
            before=prob(model,x)
            train_target=target.copy();lr=.003
            if method=='recursive':
                # Stable, arm-independent seed for the stochastic sampler.
                local=np.random.default_rng(np.random.SeedSequence([seed,g,18]))
                train_target=np.array([local.multinomial(samples,p)/samples for p in before])
            elif method=='fixed_hard':
                local=np.random.default_rng(np.random.SeedSequence([seed,g,18]))
                train_target=np.array([local.multinomial(samples,p)/samples for p in target])
            elif method.startswith('fixed_lr'):
                lr*=float(method.split('lr')[1])
            elif method.startswith('feedback_'):
                gain=float(method.split('_')[1])
                correction=np.clip(np.log(target)-np.log(before),-4,4)
                train_target=softmax(np.log(target)+gain*correction)
            elif method=='feedback_adaptive':
                raise AssertionError('unreachable')
            if g and method!='frozen':fit(model,x,train_target,steps,lr)
            p=prob(model,x);quality=(p*(~wrong)).sum(-1)
            prare=(p*(~wrong)*rare).sum(-1)
            results.append(dict(seed=seed,method=method,generation=g,quality=quality.mean(),
                  rare_mass=prare.mean(),rare_coverage=np.mean(prare>=.5*frozenrare),
                  target_kl=kl(target,p).mean(),target_tv=(abs(target-p).sum(-1)/2).mean(),
                  max_log_error=abs(np.log(target)-np.log(p)).max(),
                  learning_rate=lr,training_steps=g*steps if method!='frozen' else 0,
                  tail_target_kl=(target*(~wrong)*rare*(np.log(target)-np.log(p))).sum(-1).mean()))
    return results

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--name',default='discovery')
    ap.add_argument('--seeds',type=int,nargs='+',default=[100,101,102,103])
    ap.add_argument('--steps',type=int,default=8)
    ap.add_argument('--methods',nargs='+',default=['frozen','recursive','fixed_hard','fixed_lr1','fixed_lr2','fixed_lr4','feedback_0.25','feedback_0.5','feedback_1.0'])
    a=ap.parse_args();out=ROOT/'results'/a.name;out.mkdir(parents=True,exist_ok=True)
    config=vars(a)|{'generations':18,'contexts':32,'styles':12,'samples_per_context':32,
                   'device':'CPU','architecture':'shared MLP, 48 hidden units, tanh',
                   'phase':'exploratory' if a.name=='discovery' else 'held-out seeds',
                   'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (out/'config.json').write_text(json.dumps(config,indent=2))
    rows=[];start=time.monotonic()
    for seed in a.seeds:
        rows+=simulate(seed,a.methods,steps=a.steps)
        pd.DataFrame(rows).to_csv(out/'trajectories.csv',index=False)
        print(json.dumps({'seed_complete':seed,'seconds':round(time.monotonic()-start,2)}),flush=True)
    df=pd.DataFrame(rows);final=df[df.generation==18]
    final.groupby('method').agg({'quality':['mean','std'],'rare_coverage':['mean','std'],
                                'target_kl':['mean','std'],'target_tv':['mean','std']}).to_csv(out/'final_summary.csv')
    print(final.groupby('method')[['quality','rare_coverage','target_kl','target_tv']].mean().to_string(),flush=True)

if __name__=='__main__':main()
