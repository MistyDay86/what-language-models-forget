"""Reusable finite-vocabulary estimators with no access to unqueried scores.

Inputs are teacher probabilities, sampled IDs and their observed deterministic
verifier weights. A valid lower bound over the entire verifier range is supplied
separately. The returned unnormalized measure has an unbiased population target;
normalizing it generally introduces ratio-estimation bias.
"""
import numpy as np
from occupancy import conditional_frequencies

def estimate_measure(teacher_probabilities,draws,observed_weights,lower_bound,mode='positive'):
    p=np.asarray(teacher_probabilities,dtype=np.float64)
    ids=np.asarray(draws,dtype=int);w=np.asarray(observed_weights,dtype=np.float64)
    c=float(lower_bound)
    if p.ndim!=1 or np.any(p<=0) or abs(p.sum()-1)>1e-8:raise ValueError('Positive normalized teacher probabilities required')
    if ids.ndim!=1 or len(ids)==0 or ids.shape!=w.shape or np.any((ids<0)|(ids>=len(p))):raise ValueError('Invalid sampled IDs')
    if not c>0 or np.any(w<c-1e-12) or not np.isfinite(w).all():raise ValueError('Observed scores violate the stated lower bound')
    unique=np.unique(ids);known={}
    for index,weight in zip(ids,w):
        if int(index) in known and abs(known[int(index)]-weight)>1e-12:raise ValueError('Repeated scores are not deterministic; retain independent observations explicitly')
        known[int(index)]=float(weight)
    frequency=np.bincount(ids,minlength=len(p))/len(ids)
    if mode=='set':frequency=conditional_frequencies(p,unique,len(ids))
    elif mode=='inclusion':
        inclusion=-np.expm1(len(ids)*np.log1p(-p))
        frequency=np.where(frequency>0,p/inclusion,0)
    elif mode!='positive':raise ValueError('Mode must be positive, set or inclusion')
    measure=c*p.copy()
    for index,weight in known.items():measure[index]+=(weight-c)*frequency[index]
    return measure,{'draws':len(ids),'distinct_verifier_queries':len(unique),'mode':mode,
                    'total_weight':float(measure.sum())}

def checks():
    from itertools import product
    p=np.array([.6,.3,.1]);w=np.array([.4,.8,1.2]);c=.4;n=4
    errors={}
    for mode in ['positive','set','inclusion']:
        total=np.zeros_like(p)
        for sequence in product(range(len(p)),repeat=n):
            ids=np.array(sequence);measure,_=estimate_measure(p,ids,w[ids],c,mode)
            total+=np.prod(p[ids])*measure
        errors[mode]=float(abs(total-p*w).max())
        assert errors[mode]<1e-12
    return errors

if __name__=='__main__':
    import json
    print(json.dumps(checks(),indent=2))
