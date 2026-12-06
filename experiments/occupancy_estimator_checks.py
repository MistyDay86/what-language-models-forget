"""Independent exhaustive and Monte Carlo checks of set conditioning."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from occupancy import conditional_frequencies,checks

ROOT=Path(__file__).resolve().parent

def main():
    out=ROOT/'results/occupancy_checks';out.mkdir(parents=True,exist_ok=True)
    exhaustive=checks();rng=np.random.default_rng(44831);n=8;replicates=100000
    p=np.array([.42,.23,.14,.08,.05,.035,.025,.02]);p/=p.sum()
    w=np.array([.8,.9,.4,1.,.6,.5,.95,.7]);c=.4
    counts=rng.multinomial(n,p,size=replicates)/n
    cache={};conditional=np.zeros_like(counts)
    for i,f in enumerate(counts):
        s=tuple(np.flatnonzero(f))
        if s not in cache:cache[s]=conditional_frequencies(p,s,n)
        conditional[i]=cache[s]
    plain=c*p+counts*(w-c);rb=c*p+conditional*(w-c)
    expected=p*w;rows=[]
    # The gradient covariance order should hold away from the teacher too.
    for shift in [0.,.5,1.5]:
        student=p*np.exp(shift*np.arange(len(p)));student/=student.sum()
        truth=expected.sum()*student-expected
        g0=plain.sum(-1,keepdims=True)*student-plain
        g1=rb.sum(-1,keepdims=True)*student-rb
        covdiff=np.cov(g0,rowvar=False)-np.cov(g1,rowvar=False)
        rows.append({'student_shift':shift,'positive_residual_gradient_mse':np.square(g0-truth).sum(-1).mean(),
                     'set_residual_gradient_mse':np.square(g1-truth).sum(-1).mean(),
                     'minimum_empirical_covariance_difference_eigenvalue':np.linalg.eigvalsh(covdiff).min()})
    pd.DataFrame(rows).to_csv(out/'gradient_checks.csv',index=False)
    result={'exhaustive':exhaustive,'replicates':replicates,'n':n,'cached_support_sets':len(cache),
            'positive_residual_target_mse':np.square(plain-expected).sum(-1).mean(),
            'set_residual_target_mse':np.square(rb-expected).sum(-1).mean(),
            'set_estimator_max_component_bias':abs(rb.mean(0)-expected).max()}
    (out/'checks.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));print(rows)

if __name__=='__main__':main()
