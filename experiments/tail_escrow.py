"""Sparse probability-mass escrow on complete outcomes, including token strings.

The lower-bound KL projection is classical convex optimization. This module
provides its exact finite-bank mixture implementation and auditable cost bounds
for recursive generative models. No semantic labels are required by the policy.
"""
from dataclasses import dataclass
import numpy as np

@dataclass
class EscrowPolicy:
    base_weight:float
    extra_weights:np.ndarray
    protected_probabilities:np.ndarray
    protected_lower_bounds:np.ndarray
    total_variation:float
    max_pointwise_logloss_increase:float

    def sample(self,base_sampler,protected_outcomes,rng):
        """Exactly sample the projected full distribution via a sparse mixture."""
        if rng.random()<self.base_weight:return base_sampler()
        extra=self.extra_weights/self.extra_weights.sum()
        return protected_outcomes[int(rng.choice(len(extra),p=extra))]

def policy_from_sparse_probabilities(current_protected,reference_protected,rho=.51):
    """Only probabilities of a finite protected set are needed, not full support.

    Outcomes must be disjoint events (e.g. complete token sequences including EOS).
    Their total current/reference probability must not exceed one. Probabilities
    must be strictly positive; zero-support KL repair needs a different reference.
    """
    p=np.asarray(current_protected,dtype=np.float64)
    r=np.asarray(reference_protected,dtype=np.float64)
    if p.ndim!=1 or p.shape!=r.shape or len(p)==0:raise ValueError('Invalid protected vectors')
    if not (0<rho<1) or np.any(p<=0) or np.any(r<0) or not np.isfinite(p+r).all():raise ValueError('Invalid probability or retention fraction')
    if p.sum()>1+1e-10 or r.sum()>1+1e-10:raise ValueError('Protected events must be disjoint')
    lower=rho*r;lam=1.;active=np.zeros(len(p),dtype=bool)
    for _ in range(len(p)+1):
        new_active=lower>lam*p
        if np.array_equal(active,new_active):break
        active=new_active
        lam=(1-lower[active].sum())/(1-p[active].sum())
    else:raise ArithmeticError('Projection active set did not converge')
    extra=np.maximum(lower-lam*p,0.)
    if abs(lam+extra.sum()-1)>1e-10:raise ArithmeticError('Mixture normalization failed')
    projected=lam*p+extra
    d=float(np.maximum(lower-p,0.).sum())
    return EscrowPolicy(float(lam),extra,projected,lower,d,float(-np.log(lam)))

def project_full(probabilities,reference,protected_mask,rho=.51):
    p=np.asarray(probabilities,dtype=np.float64);r=np.asarray(reference,dtype=np.float64)
    mask=np.asarray(protected_mask,dtype=bool)
    if p.ndim!=1 or p.shape!=r.shape or mask.shape!=p.shape:raise ValueError('Shape mismatch')
    if abs(p.sum()-1)>1e-6:raise ValueError('Current distribution is not normalized')
    # Work with normalized input to tolerate saved float32 roundoff.
    p=p/p.sum();r=r/r.sum()
    policy=policy_from_sparse_probabilities(p[mask],r[mask],rho)
    q=policy.base_weight*p;q[mask]+=policy.extra_weights
    assert abs(q.sum()-1)<1e-10
    assert np.all(q[mask]>=policy.protected_lower_bounds-1e-15)
    assert abs(.5*abs(q-p).sum()-policy.total_variation)<1e-10
    return q,policy

def sequence_probabilities_hf(model,prompt_token_ids,complete_token_sequences):
    """Teacher-forced absolute probabilities for a finite completion bank.

    Each completion must include exactly the termination tokens defining its
    event (e.g. EOS). The base sampler must use the identical token policy,
    temperature and stopping rule. Values are not normalized within the bank.
    This helper accepts Hugging Face-style causal models on CPU or GPU.
    """
    import torch
    if model.training:raise ValueError('Call model.eval() before probability scoring')
    device=next(model.parameters()).device
    prefix=list(map(int,prompt_token_ids))
    if not prefix:raise ValueError('A nonempty prompt or BOS prefix is required')
    log_probabilities=[]
    with torch.no_grad():
        for completion in complete_token_sequences:
            suffix=list(map(int,completion))
            if not suffix:raise ValueError('Empty completion event')
            ids=torch.tensor([prefix+suffix],dtype=torch.long,device=device)
            logits=model(input_ids=ids,use_cache=False).logits[0,len(prefix)-1:len(prefix)+len(suffix)-1].float()
            target=torch.tensor(suffix,dtype=torch.long,device=device)
            logp=logits.log_softmax(-1).gather(-1,target[:,None])[:,0].double().sum()
            log_probabilities.append(float(logp))
    return np.exp(np.asarray(log_probabilities,dtype=np.float64))

def checks():
    """Independent convex-solver comparison and exhaustive event-cost checks."""
    from scipy.optimize import minimize
    rng=np.random.default_rng(112768);max_q_error=0.;max_event_error=0.
    for _ in range(30):
        p=rng.dirichlet(np.ones(7));r=rng.dirichlet(np.ones(7));mask=np.array([1,0,1,0,0,1,0],bool)
        q,pol=project_full(p,r,mask);lower=np.where(mask,.51*r,0.)
        def objective(x):return np.sum(x*np.log(x/p))
        start=lower+(1-lower.sum())*p
        optimum=minimize(objective,start,method='SLSQP',bounds=[(max(v,1e-14),1) for v in lower],
                         constraints={'type':'eq','fun':lambda x:x.sum()-1},
                         options={'ftol':1e-12,'maxiter':1000})
        assert optimum.success
        max_q_error=max(max_q_error,float(abs(q-optimum.x).max()))
        worst_event=max(abs(sum((q-p)[i] for i in range(7) if (bits>>i)&1)) for bits in range(128))
        max_event_error=max(max_event_error,abs(worst_event-pol.total_variation))
        assert np.all(q>=pol.base_weight*p-1e-15)
    assert max_q_error<1e-6 and max_event_error<1e-12
    return {'convex_solver_cases':30,'max_solution_difference':max_q_error,
            'max_exhaustive_event_bound_error':max_event_error,'retention_fraction':.51}

if __name__=='__main__':
    import json
    print(json.dumps(checks(),indent=2))
