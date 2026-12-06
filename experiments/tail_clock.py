"""Test a diffusion prediction in its own clock, including the upper boundary.

The Wright-Fisher diffusion and Brownian first-passage calculation are classical.
This experiment evaluates their use as an operational tail-loss predictor. It
does not relabel classical probability theory as a newly discovered LLM law.
"""
from pathlib import Path
import argparse,json,time
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent

def laplace(p0,rho,s):
    a=-np.log(rho);b=-np.log(p0);k=.5*np.sqrt(1+8*s)
    return np.exp(a/2)*np.sinh(k*b)/np.sinh(k*(a+b))

def experiment(p0,n,replicates,rng,rho=.5,max_generations=150000):
    p=np.full(replicates,p0);clock=np.zeros(replicates);hit=np.zeros(replicates,dtype=bool)
    upper=np.zeros(replicates,dtype=bool);active=np.ones(replicates,dtype=bool)
    hitgeneration=np.full(replicates,-1,dtype=int)
    for generation in range(1,max_generations+1):
        ids=np.flatnonzero(active)
        if not len(ids):break
        before=p[ids];clock[ids]+=(1-before)/(n*before)
        p[ids]=rng.binomial(n,before)/n
        lo=p[ids]<=rho*p0;hi=p[ids]==1
        hit[ids[lo]]=True;hitgeneration[ids[lo]]=generation
        upper[ids[hi]]=True;active[ids[lo|hi]]=False
    summary=[]
    for s in [0,.25,.5,1.,2.]:
        values=np.exp(-s*clock)*hit
        predicted=laplace(p0,rho,s)
        summary.append(dict(p0=p0,n=n,replicates=replicates,rho=rho,laplace_s=s,
                            observed=values.mean(),predicted=predicted,
                            monte_carlo_se=values.std(ddof=1)/np.sqrt(replicates),
                            absolute_error=abs(values.mean()-predicted),
                            censored=int(active.sum()),upper_absorbed=int(upper.sum()),
                            max_generation=generation))
    paths=pd.DataFrame(dict(initial_p=p0,n=n,first_half_clock=clock,hit_half=hit,
                            upper_absorbed=upper,censored=active,first_half_generation=hitgeneration))
    return summary,paths

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--replicates',type=int,default=5000)
    a=ap.parse_args();out=ROOT/'results/tail_clock';out.mkdir(parents=True,exist_ok=True)
    config={'replicates':a.replicates,'p0':[.01,.05,.2],'n':[1024,4096,16384],
            'rho':.5,'seed':912736,'phase':'specified before results','model':'categorical MLE / binomial resampling'}
    (out/'config.json').write_text(json.dumps(config,indent=2))
    rng=np.random.default_rng(config['seed']);rows=[];start=time.monotonic()
    for n in config['n']:
        for p0 in config['p0']:
            r,paths=experiment(p0,n,a.replicates,rng);rows+=r
            paths.to_csv(out/f'paths_n{n}_p{p0}.csv',index=False)
            pd.DataFrame(rows).to_csv(out/'prediction_check.csv',index=False)
            print(json.dumps({'n':n,'p0':p0,'seconds':round(time.monotonic()-start,1),
                              'censored':r[0]['censored'],'max_abs_error':max(x['absolute_error'] for x in r)}),flush=True)

if __name__=='__main__':main()
