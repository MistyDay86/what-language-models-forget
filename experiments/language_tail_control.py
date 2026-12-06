"""CPU causal Transformer on natural text, with immutable disjoint text splits.

Experimental candidate: grouped probability memory. A small table of group
means replaces dense targets for a larger bank of training prefixes. This is
a candidate to evaluate, not a claim of established scientific novelty.
All arms have 1024 processed training-prefix tokens per optimizer update.
Runtime and target storage are also recorded; equal tokens are not equal FLOPs.
"""
from pathlib import Path
import argparse, copy, hashlib, json, time
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parent
torch.set_num_threads(2)

class LM(nn.Module):
    def __init__(self,vocab):
        super().__init__();self.emb=nn.Embedding(vocab,64);self.pos=nn.Embedding(64,64)
        layer=nn.TransformerEncoderLayer(64,4,128,dropout=0.,batch_first=True,norm_first=True)
        self.body=nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
        self.norm=nn.LayerNorm(64);self.head=nn.Linear(64,vocab)
    def forward(self,x):
        t=x.shape[1];h=self.emb(x)+self.pos(torch.arange(t))[None]
        return self.head(self.norm(self.body(h,mask=torch.ones(t,t,dtype=torch.bool).triu(1))))

def batch(data,b,n,rng):
    starts=rng.integers(0,len(data)-n-1,b)
    a=torch.stack([data[int(s):int(s)+n+1] for s in starts])
    return a[:,:-1],a[:,1:]

@torch.no_grad()
def evaluate(model,data,starts,rare):
    total=0.;tokens=0;tail=0.;ntail=0
    for j in range(0,len(starts),16):
        rows=torch.stack([data[int(s):int(s)+65] for s in starts[j:j+16]])
        loss=F.cross_entropy(model(rows[:,:-1]).flatten(0,1),rows[:,1:].flatten(),reduction='none')
        mask=rare[rows[:,1:].flatten()]
        total+=loss.sum().item();tokens+=len(loss);tail+=loss[mask].sum().item();ntail+=mask.sum().item()
    return {'nll':total/tokens,'perplexity':float(np.exp(total/tokens)),
            'rare_char_nll':tail/ntail,'evaluated_tokens':tokens,'rare_tokens':ntail}

@torch.no_grad()
def generate(model,seed,amount=8192,temperature=1.):
    rng=torch.Generator().manual_seed(seed);b=64;length=amount//b
    x=torch.zeros((b,1),dtype=torch.long)
    for _ in range(length):
        logits=model(x[:,-64:])[:,-1]/temperature
        nxt=torch.multinomial(logits.softmax(-1),1,generator=rng)
        x=torch.cat([x,nxt],1)
    return x[:,1:].flatten()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seeds',nargs='+',type=int,default=[300,301,302])
    ap.add_argument('--name',default='tail_discovery');ap.add_argument('--base-steps',type=int,default=900)
    ap.add_argument('--steps',type=int,default=100);ap.add_argument('--generations',type=int,default=8)
    ap.add_argument('--methods',nargs='+',default=['partial_bernoulli','tail_guard'])
    ap.add_argument('--weight',type=float,default=1.)
    a=ap.parse_args();out=ROOT/'results'/a.name;out.mkdir(parents=True,exist_ok=True)
    raw=(ROOT/'data/tinyshakespeare.txt').read_text();chars=sorted(set(raw));mapping={c:i for i,c in enumerate(chars)}
    data=torch.tensor([mapping[c] for c in raw]);n=len(data);train=data[:int(.8*n)]
    val=data[int(.8*n):int(.9*n)];test=data[int(.9*n):]
    frequency=torch.bincount(train,minlength=len(chars)).float()/len(train)
    rare=frequency<.003
    valstarts=np.arange(0,len(val)-65,433)[:256]
    teststarts=np.arange(0,len(test)-65,433)[:256]
    config=vars(a)|{'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   'corpus_sha256':hashlib.sha256(raw.encode()).hexdigest(),
                   'device':'CPU','vocabulary':len(chars),'train_chars':len(train),
                   'validation_chars':len(val),'test_chars':len(test),'processed_tokens_per_step':1024,
                   'rare_characters':[c for c,r in zip(chars,rare) if r],
                   'test_policy':'Only evaluated at the last generation; all parameters fixed before evaluation.'}
    (out/'config.json').write_text(json.dumps(config,indent=2))
    rows=[];total=time.monotonic()
    for seed in a.seeds:
        torch.manual_seed(seed);rng=np.random.default_rng(seed)
        base=LM(len(chars));opt=torch.optim.AdamW(base.parameters(),lr=.001,weight_decay=.01)
        base_start=time.monotonic()
        prior=ROOT/'results/natural_discovery'/f'base_{seed}.pt'
        if prior.exists():base.load_state_dict(torch.load(prior,weights_only=True))
        else:
            for step in range(a.base_steps):
                x,y=batch(train,16,64,rng);opt.zero_grad(set_to_none=True)
                loss=F.cross_entropy(base(x).flatten(0,1),y.flatten());loss.backward()
                torch.nn.utils.clip_grad_norm_(base.parameters(),1.);opt.step()
        torch.save(base.state_dict(),out/f'base_{seed}.pt')
        # Prefix bank is training-only and shared by all methods.
        anchors,_=batch(train,64,8,np.random.default_rng(seed+777))
        with torch.no_grad():reference=base(anchors).softmax(-1)
        groups=reference.reshape(8,8,8,len(chars)).mean(1)
        sparse=reference[::8]
        # Rank-six token: a plausible, non-modal alternative chosen without labels.
        event_ids=reference.argsort(-1,descending=True)[...,5]
        event_reference=reference.gather(-1,event_ids[...,None])[...,0].clamp(1e-7,1-1e-7)
        np.savez_compressed(out/f'memory_{seed}.npz',anchors=anchors.numpy(),
                            grouped_targets=groups.numpy(),sparse_targets=sparse.numpy(),
                            dense_targets=reference.numpy())
        baseline=evaluate(base,val,valstarts,rare)
        base_time=time.monotonic()-base_start
        for method in ['frozen']+a.methods:
            model=copy.deepcopy(base);elapsed=0.
            if method=='full_kl':memory=reference.numel()*4
            elif method in ['partial_bernoulli','tail_guard']:memory=event_reference.numel()*6
            elif method in ['group_memory','sparse_kl']:memory=groups.numel()*4
            else:memory=0
            dual=torch.zeros_like(event_reference)
            for generation in range(a.generations+1):
                if generation:
                    start=time.monotonic()
                    if method!='frozen':
                        teacher=base if method=='fixed_hard' else model
                        synthetic=generate(teacher,seed*100+generation)
                        optimizer=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.01)
                        local=np.random.default_rng(np.random.SeedSequence([seed,generation]))
                        for step in range(a.steps):
                            b=8 if method in ['group_memory','full_kl','partial_bernoulli','tail_guard'] else (15 if method=='sparse_kl' else 16)
                            x,y=batch(synthetic,b,64,local)
                            if method=='real_replay':
                                rx,ry=batch(train,4,64,local);x[:4]=rx;y[:4]=ry
                            optimizer.zero_grad(set_to_none=True)
                            loss=F.cross_entropy(model(x).flatten(0,1),y.flatten())
                            if method in ['group_memory','full_kl','sparse_kl']:
                                if method=='sparse_kl':
                                    logits=model(anchors[::8]);ref=sparse
                                    prob=logits.softmax(-1)
                                else:
                                    logits=model(anchors);prob=logits.softmax(-1)
                                    if method=='group_memory':prob=prob.reshape(8,8,8,len(chars)).mean(1);ref=groups
                                    else:ref=reference
                                penalty=(ref*(ref.clamp_min(1e-10).log()-prob.clamp_min(1e-10).log())).sum(-1).mean()
                                loss=loss+a.weight*penalty
                            elif method in ['partial_bernoulli','tail_guard']:
                                probs=model(anchors).softmax(-1)
                                pe=probs.gather(-1,event_ids[...,None])[...,0].clamp(1e-7,1-1e-7)
                                if method=='partial_bernoulli':
                                    r=event_reference
                                    penalty=(r*(r.log()-pe.log())+(1-r)*((1-r).log()-(1-pe).log())).mean()
                                else:
                                    ratio=pe/event_reference
                                    with torch.no_grad():dual.add_(.05*(.5-ratio.detach())).clamp_(0,10)
                                    penalty=(dual*(.5-ratio)).mean()
                                loss=loss+a.weight*penalty
                            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
                    elapsed+=time.monotonic()-start
                metrics=evaluate(model,val,valstarts,rare)
                with torch.no_grad():
                    p=model(anchors).softmax(-1)
                    grouped=p.reshape(8,8,8,len(chars)).mean(1)
                    moment_error=(groups-grouped).abs().sum(-1).mean().item()/2
                    anchor_kl=(reference*(reference.log()-p.log())).sum(-1).mean().item()
                    event_ratios=p.gather(-1,event_ids[...,None])[...,0]/event_reference
                row=dict(seed=seed,method=method,generation=generation,**metrics,
                         nll_delta=metrics['nll']-baseline['nll'],moment_tv=moment_error,
                         full_anchor_kl=anchor_kl,target_bytes=memory,
                         prefix_bank_bytes=anchors.numel()*8 if memory else 0,
                         training_tokens=generation*a.steps*1024 if method!='frozen' else 0,
                         optimizer_steps=generation*a.steps if method!='frozen' else 0,
                         cumulative_seconds=elapsed,base_training_seconds=base_time)
                row['protected_event_coverage']=float((event_ratios>=.5).float().mean())
                row['minimum_protected_ratio']=float(event_ratios.min())
                if generation==a.generations:
                    row.update({'test_'+k:v for k,v in evaluate(model,test,teststarts,rare).items()})
                    generated=generate(model,seed*10000+71,4096)
                    sample=''.join(chars[i] for i in generated.tolist())
                    (out/f'sample_{seed}_{method}.txt').write_text(sample)
                    torch.save(model.state_dict(),out/f'final_{seed}_{method}.pt')
                    row['distinct_char_trigrams']=len(set(zip(sample,sample[1:],sample[2:])))/max(len(sample)-2,1)
                rows.append(row)
                pd.DataFrame(rows).to_csv(out/'trajectories.csv',index=False)
            print(json.dumps({'seed':seed,'method':method,'final_val_nll':metrics['nll'],
                              'seconds':round(time.monotonic()-total,1)}),flush=True)
    df=pd.DataFrame(rows);last=df[df.generation==a.generations]
    last.groupby('method').agg({m:['mean','std'] for m in ['nll','nll_delta','rare_char_nll','moment_tv','test_nll','distinct_char_trigrams','cumulative_seconds']}).to_csv(out/'final_summary.csv')
    print(last.groupby('method')[['nll_delta','rare_char_nll','moment_tv','test_nll','distinct_char_trigrams','target_bytes']].mean().to_string(),flush=True)

if __name__=='__main__':main()
