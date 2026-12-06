"""Grounded finite-query updates in a causal language model, CPU.

Human prefixes from a new corpus arrive as independent batches. A membership
verifier says whether a sampled next-token equals the observed continuation;
learners see only those answers. Direct supervised labels are an explicit
upper-bound arm. This is conditional text adaptation, not free-form factual QA.
"""
from pathlib import Path
import argparse,copy,hashlib,json,time
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from language_experiment import LM,evaluate,batch
from occupancy import conditional_frequencies

ROOT=Path(__file__).resolve().parent
torch.set_num_threads(2)

def load_data(corpus='austen_emma.txt'):
    raw=(ROOT/'data/tinyshakespeare.txt').read_text();chars=sorted(set(raw));mapping={c:i for i,c in enumerate(chars)}
    old=torch.tensor([mapping[c] for c in raw]);otrain=old[:int(.8*len(old))];otest=old[int(.9*len(old)):]
    newraw=(ROOT/'data'/corpus).read_text()
    # Keep only the established vocabulary; no new test-derived tokenizer choices.
    newraw=''.join(c if c in mapping else ' ' for c in newraw)
    new=torch.tensor([mapping[c] for c in newraw]);ntrain=new[:int(.8*len(new))];ntest=new[int(.8*len(new)):]
    f=torch.bincount(otrain,minlength=len(chars)).float()/len(otrain)
    return chars,otrain,otest,ntrain,ntest,f<.003

@torch.no_grad()
def last_prob(model,contexts):
    result=[]
    for j in range(0,len(contexts),32):result.append(model(contexts[j:j+32])[:,-1].softmax(-1))
    return torch.cat(result)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seeds',type=int,nargs='+',default=[300,301])
    ap.add_argument('--name',default='occupancy_language_discovery');ap.add_argument('--beta',type=float,default=1.)
    ap.add_argument('--corpus',default='austen_emma.txt')
    ap.add_argument('--methods',nargs='+',default=['hard_fixed','residual_fixed','rb_fixed','rb_hard_fixed',
                   'residual_current','rb_current','hard_current_skip','soft_current'])
    ap.add_argument('--steps',type=int,default=64);ap.add_argument('--generations',type=int,default=6)
    a=ap.parse_args();out=ROOT/'results'/a.name;out.mkdir(parents=True,exist_ok=True)
    chars,oldtrain,oldtest,newtrain,newtest,rare=load_data(a.corpus)
    config=vars(a)|{'query_draws_per_context':8,'contexts_per_generation':256,'prefix_length':32,
                   'information_generations':[1,3,5],'device':'CPU',
                   'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   'initial_corpus':'Shakespeare','new_corpus':a.corpus,
                   'evaluation':'untouched final 10% Shakespeare, final 20% adaptation corpus; no test tuning',
                   'phase':'exploratory' if 'discovery' in a.name else 'held-out initialization seeds',
                   'loss':'unnormalized weighted likelihood; same population gradient for hard and residual arms',
                   'neutral_guard':'skip current-teacher residual and oracle updates when weight range is a singleton'}
    (out/'config.json').write_text(json.dumps(config,indent=2))
    starts_old=np.arange(0,len(oldtest)-65,433)[:256];starts_new=np.arange(0,len(newtest)-65,673)[:256]
    rows=[];start=time.monotonic()
    for seed in a.seeds:
        torch.manual_seed(seed);base=LM(len(chars));basepath=ROOT/'results/natural_discovery'/f'base_{seed}.pt'
        if basepath.exists():base.load_state_dict(torch.load(basepath,weights_only=True))
        else:
            optimizer=torch.optim.AdamW(base.parameters(),lr=.001,weight_decay=.01);rng=np.random.default_rng(seed)
            for _ in range(900):
                x,y=batch(oldtrain,16,64,rng);optimizer.zero_grad(set_to_none=True)
                loss=F.cross_entropy(base(x).flatten(0,1),y.flatten());loss.backward()
                nn.utils.clip_grad_norm_(base.parameters(),1.);optimizer.step()
        torch.save(base.state_dict(),out/f'base_{seed}.pt')
        # Train-only inputs and labels; only the verifier accesses the labels.
        banks=[]
        for g in range(1,a.generations+1):
            contexts,all_labels=batch(newtrain,256,32,np.random.default_rng(np.random.SeedSequence([seed,g,711])))
            banks.append((contexts,all_labels[:,-1]))
        for method in a.methods:
            model=copy.deepcopy(base);queries=0;updates=0;elapsed=0.;max_neutral_drift=0.;neutral_checks=0
            for g in range(a.generations+1):
                if g:
                    event=g in [1,3,5]
                    neutral_snapshot=[p.detach().clone() for p in model.parameters()] if (not event and method in ['residual_current','rb_current']) else None
                    neutral_guard=(not event and method in ['residual_current','rb_current','oracle_sft'])
                    if not (method.endswith('_skip') and not event) and method!='soft_current' and not neutral_guard:
                        step_start=time.monotonic();contexts,truth=banks[g-1]
                        teacher=base if method in ['hard_fixed','hard_fixed_skip','residual_fixed','rb_fixed','rb_hard_fixed'] else model
                        p=last_prob(teacher,contexts);generator=torch.Generator().manual_seed(seed*100+g)
                        draws=torch.multinomial(p,8,replacement=True,generator=generator)
                        counts=F.one_hot(draws,num_classes=len(chars)).float().mean(1)
                        if method.startswith('rb_'):
                            frequencies=np.stack([conditional_frequencies(p[i].numpy(),np.unique(draws[i].numpy()),8)
                                                  for i in range(len(contexts))])
                            counts=torch.tensor(frequencies,dtype=p.dtype)
                        if event:
                            # The algorithm sees sample scores, not the label vector.
                            sampled_correct=draws==truth[:,None]
                            weights=torch.where(sampled_correct,torch.ones_like(draws,dtype=torch.float),
                                                torch.full_like(draws,np.exp(-a.beta),dtype=torch.float))
                            queries+=len(contexts)*8
                        else:weights=torch.ones_like(draws,dtype=torch.float)
                        if method=='oracle_sft':
                            target=F.one_hot(truth,len(chars)).float() if event else last_prob(model,contexts)
                        elif method.startswith('residual') or method in ['rb_fixed','rb_current']:
                            c=np.exp(-a.beta) if event else 1.
                            observed_weight=torch.full_like(p,c)
                            for row in range(len(contexts)):observed_weight[row,draws[row]]=weights[row]
                            residual=counts*(observed_weight-c)
                            target=c*p+residual
                        else:
                            observed_weight=torch.zeros_like(p)
                            for row in range(len(contexts)):observed_weight[row,draws[row]]=weights[row]
                            target=counts*observed_weight
                        before=[p.detach().clone() for p in model.parameters()]
                        optimizer=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=0.)
                        order=np.random.default_rng(np.random.SeedSequence([seed,g,712]))
                        for _ in range(a.steps):
                            ix=order.integers(0,len(contexts),16);optimizer.zero_grad(set_to_none=True)
                            logits=model(contexts[ix])[:,-1]
                            # Same CE logit gradient, computed as an exact difference.
                            grad=(target[ix].sum(-1,keepdim=True)*logits.softmax(-1)-target[ix]).detach()
                            loss=(logits*grad).sum(-1).mean();loss.backward()
                            nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();updates+=1
                        if not event and method in ['residual_current','oracle_sft']:
                            drift=max(float((p.detach()-b).abs().max()) for p,b in zip(model.parameters(),before))
                            max_neutral_drift=max(max_neutral_drift,drift)
                        elapsed+=time.monotonic()-step_start
                    if neutral_snapshot is not None:
                        neutral_checks+=1
                        drift=max(float((p.detach()-b).abs().max()) for p,b in zip(model.parameters(),neutral_snapshot))
                        max_neutral_drift=max(max_neutral_drift,drift)
                        assert all(torch.equal(p.detach(),b) for p,b in zip(model.parameters(),neutral_snapshot))
                # Evaluation has no influence on training or hyperparameters.
                om=evaluate(model,oldtest,starts_old,rare);nm=evaluate(model,newtest,starts_new,rare)
                rows.append(dict(seed=seed,method=method,generation=g,old_nll=om['nll'],new_nll=nm['nll'],
                                 old_rare_nll=om['rare_char_nll'],new_rare_nll=nm['rare_char_nll'],
                                 queries=queries,optimizer_steps=updates,seconds=elapsed,
                                 max_neutral_parameter_change=max_neutral_drift,neutral_checks=neutral_checks))
                pd.DataFrame(rows).to_csv(out/'trajectories.csv',index=False)
            torch.save(model.state_dict(),out/f'final_{seed}_{method}.pt')
            print(json.dumps({'seed':seed,'method':method,'old_nll':om['nll'],'new_nll':nm['nll'],
                              'neutral_drift':max_neutral_drift,'seconds':round(time.monotonic()-start,1)}),flush=True)
    df=pd.DataFrame(rows);final=df[df.generation==a.generations]
    summary=final.groupby('method')[['old_nll','new_nll','old_rare_nll','new_rare_nll','queries','optimizer_steps','max_neutral_parameter_change']].mean()
    summary.to_csv(out/'final_summary.csv');print(summary.to_string(),flush=True)

if __name__=='__main__':main()
