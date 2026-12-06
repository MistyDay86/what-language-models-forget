"""Conditional multinomial means given the set of sampled outcomes.

Uses positive polynomial coefficients, avoiding alternating inclusion-exclusion.
The Rao-Blackwell principle is classical (including survey-sampling estimators
conditioned on unordered distinct samples); the intended application here is
to verified recursive distillation, not a claim to invent that principle.
"""
import math
import numpy as np

def conditional_frequencies(probabilities,observed_indices,n):
    p=np.asarray(probabilities,dtype=np.float64)
    ids=np.asarray(observed_indices,dtype=int)
    m=len(ids)
    if m<1 or m>n or len(np.unique(ids))!=m:raise ValueError('Invalid observed support')
    v=p[ids]/p[ids].sum()
    if np.any(v<=0):raise ValueError('Observed zero-probability outcome')
    if m==1:values=np.ones(1)
    elif m==n:values=np.full(m,1/n)
    else:
        # Divide each factor by v_i. Its constant scale cancels in every ratio.
        factors=[]
        for value in v:
            f=np.zeros(n+1)
            for k in range(1,n+1):f[k]=value**(k-1)/math.factorial(k)
            factors.append(f)
        unit=np.zeros(n+1);unit[0]=1
        prefix=[unit]
        for f in factors:prefix.append(np.convolve(prefix[-1],f)[:n+1])
        suffix=[None]*(m+1);suffix[m]=unit
        for i in range(m-1,-1,-1):suffix[i]=np.convolve(factors[i],suffix[i+1])[:n+1]
        denominator=prefix[m][n]
        counts=[]
        for i,f in enumerate(factors):
            other=np.convolve(prefix[i],suffix[i+1])[:n+1]
            numerator=np.convolve(other,f*np.arange(n+1))[n]
            counts.append(numerator/denominator)
        values=np.array(counts)/n
    if not np.isfinite(values).all() or abs(values.sum()-1)>1e-10:raise ArithmeticError('Unstable conditional count calculation')
    result=np.zeros_like(p);result[ids]=values/values.sum()
    return result

def checks():
    from itertools import product
    p=np.array([.63,.28,.09]);maximum_error=0.
    for n in range(1,7):
        sums={};mass={}
        for draws in product(range(3),repeat=n):
            support=tuple(sorted(set(draws)));weight=np.prod(p[list(draws)])
            f=np.bincount(draws,minlength=3)/n
            sums[support]=sums.get(support,np.zeros(3))+weight*f
            mass[support]=mass.get(support,0.)+weight
        for support in sums:
            oracle=sums[support]/mass[support]
            computed=conditional_frequencies(p,support,n)
            maximum_error=max(maximum_error,float(abs(oracle-computed).max()))
    assert maximum_error<1e-12
    return {'exhaustive_n_max':6,'support':3,'maximum_error':maximum_error}

if __name__=='__main__':
    import json
    print(json.dumps(checks(),indent=2))
