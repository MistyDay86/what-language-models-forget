"""Analytic and Monte Carlo checks for the residual estimator, CPU."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent

def main():
    out=ROOT/'results/estimator_checks';out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(746281);p=np.exp(-np.arange(64)*.075);p/=p.sum()
    n=16;replicates=100000;rows=[];neutral_error=None
    for oscillation in [0,.05,.2,.5,1.,2.]:
        score=rng.uniform(-oscillation,0,len(p));score[0]=-oscillation
        if oscillation==0:score[:]=0
        w=np.exp(score);c=np.exp(-oscillation)
        counts=rng.multinomial(n,p,size=replicates)/n
        ordinary=counts*w
        residual=c*p+counts*(w-c)
        true=p*w
        measured_hard=np.square(ordinary-true).sum(-1).mean()
        measured_residual=np.square(residual-true).sum(-1).mean()
        predicted_hard=((w*w)*p*(1-p)).sum()/n
        predicted_residual=(((w-c)**2)*p*(1-p)).sum()/n
        # At the teacher, the score vector is e_y-p.
        g0=ordinary.sum(-1,keepdims=True)*p-ordinary
        gc=residual.sum(-1,keepdims=True)*p-residual
        expected=true.sum()*p-true
        hard_grad_var=np.square(g0-expected).sum(-1).mean()
        residual_grad_var=np.square(gc-expected).sum(-1).mean()
        norm_ordinary=ordinary/ordinary.sum(-1,keepdims=True)
        norm_residual=residual/residual.sum(-1,keepdims=True)
        q=true/true.sum()
        rows.append(dict(oscillation=oscillation,n=n,replicates=replicates,
                    target_mse_hard=measured_hard,target_mse_residual=measured_residual,
                    predicted_mse_hard=predicted_hard,predicted_mse_residual=predicted_residual,
                    gradient_mse_hard=hard_grad_var,gradient_mse_residual=residual_grad_var,
                    normalized_target_mse_hard=np.square(norm_ordinary-q).sum(-1).mean(),
                    normalized_target_mse_residual=np.square(norm_residual-q).sum(-1).mean(),
                    smallest_normalized_ratio_to_teacher=(norm_residual/p).min(),
                    deterministic_ratio_lower_bound=c/w.max(),
                    neutral_exact=np.array_equal(norm_residual,np.broadcast_to(p,norm_residual.shape)) if oscillation==0 else None))
        assert (norm_residual/p).min()>=c/w.max()-1e-14
        assert residual_grad_var<=hard_grad_var
        if oscillation==0:
            neutral_error=float(np.max(abs(norm_residual-p)))
            assert neutral_error<1e-15
    frame=pd.DataFrame(rows);frame.to_csv(out/'monte_carlo.csv',index=False)
    checks={'replicates_per_setting':replicates,'total_batches':replicates*len(rows),
            'all_support_bounds_pass':True,'all_gradient_variance_comparisons_pass':True,
            'neutral_target_max_error':neutral_error,
            'normalization_note':'The unbiasedness theorem applies to unnormalized targets and their likelihood gradients, not ratios of random sums.'}
    (out/'checks.json').write_text(json.dumps(checks,indent=2));print(frame.to_string(index=False))

if __name__=='__main__':main()
