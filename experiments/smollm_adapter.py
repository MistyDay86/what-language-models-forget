"""Pretrained SmolLM2-135M, frozen backbone and trainable output-head LoRA.

All hidden states and base logits are cached exactly for the fixed prefixes.
This accelerates CPU training without changing the output-adapter objective.
Results must not be described as full-parameter fine-tuning or new pretraining.
"""
from pathlib import Path
import argparse,copy,hashlib,json,time
import numpy as np
import pandas as pd
import torch
from torch import nn
from transformers import AutoTokenizer,AutoModelForCausalLM
from occupancy import conditional_frequencies

ROOT=Path(__file__).resolve().parent
MODEL='HuggingFaceTB/SmolLM2-135M';REV='93efa2f097d58c2a74874c7e644dbc9b0cee75a2'
torch.set_num_threads(2)

class HeadAdapter(nn.Module):
    def __init__(self,d,vocab,rank=8):
        super().__init__();self.a=nn.Parameter(torch.randn(d,rank)/np.sqrt(d))
        self.b=nn.Parameter(torch.zeros(rank,vocab));self.scale=2.
    def forward(self,h,base_logits):return base_logits+(h@self.a)@self.b*self.scale

@torch.no_grad()
def features(model,ids,starts):
    hidden=[];logits=[];truth=[]
    for j in range(0,len(starts),16):
        x=torch.stack([ids[int(s):int(s)+32] for s in starts[j:j+16]])
        h=model.model(input_ids=x,use_cache=False).last_hidden_state[:,-1].float()
        hidden.append(h);logits.append(model.lm_head(h).float())
        truth.append(torch.stack([ids[int(s)+32] for s in starts[j:j+16]]))
    return torch.cat(hidden),torch.cat(logits),torch.cat(truth)

@torch.no_grad()
def evaluate(adapter,bank,initial_events):
    h,z,y=bank;nll=0.;entropy=0.;coverage=0.;rare_loss=0.;rare_count=0
    for j in range(0,len(h),16):
        logits=adapter(h[j:j+16],z[j:j+16]);logp=logits.log_softmax(-1);p=logp.exp()
        loss=-logp.gather(-1,y[j:j+16,None])[:,0]
        nll+=loss.sum().item();entropy+=(-(p*logp).sum(-1)).sum().item()
        ids,r=initial_events
        values=p.gather(-1,ids[j:j+16]);coverage+=(values>=.5*r[j:j+16]).float().sum().item()
        original=z[j:j+16].softmax(-1).gather(-1,y[j:j+16,None])[:,0]
        mask=original<.01;rare_loss+=loss[mask].sum().item();rare_count+=mask.sum().item()
    return {'nll':nll/len(h),'entropy':entropy/len(h),
            'conditional_option_coverage':coverage/(len(h)*initial_events[0].shape[1]),
            'rare_observed_token_nll':rare_loss/max(rare_count,1),'rare_count':rare_count}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seeds',nargs='+',type=int,default=[2000,2001])
    ap.add_argument('--name',default='smollm_discovery');ap.add_argument('--steps',type=int,default=24)
    ap.add_argument('--methods',nargs='+',default=['hard_fixed','residual_fixed','rb_fixed','hard_current_skip','rb_current','frozen'])
    a=ap.parse_args();out=ROOT/'results'/a.name;out.mkdir(parents=True,exist_ok=True)
    tokenizer=AutoTokenizer.from_pretrained(MODEL,revision=REV)
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,use_safetensors=True).eval()
    for p in model.parameters():p.requires_grad_(False)
    old_text=(ROOT/'data/tinyshakespeare.txt').read_text();new_text=(ROOT/'data/austen_emma.txt').read_text()
    old_ids=torch.tensor(tokenizer.encode(old_text,add_special_tokens=False));new_ids=torch.tensor(tokenizer.encode(new_text,add_special_tokens=False))
    old_test=old_ids[int(.9*len(old_ids)):];new_train=new_ids[:int(.8*len(new_ids))];new_test=new_ids[int(.8*len(new_ids)):]
    rng=np.random.default_rng(85226)
    oldbank=features(model,old_test,rng.integers(0,len(old_test)-33,128))
    newbank=features(model,new_test,rng.integers(0,len(new_test)-33,128))
    events=[]
    for _,logits,_ in [oldbank,newbank]:
        p=logits.softmax(-1);ids=p.topk(16,dim=-1).indices[:,8:16]
        events.append((ids,p.gather(-1,ids)))
    config=vars(a)|{'model_id':MODEL,'revision':REV,'parameters':sum(p.numel() for p in model.parameters()),
             'adapter':'rank-8 output-head LoRA, scale 2; frozen pretrained backbone',
             'trainable_parameters':model.config.hidden_size*8+model.config.vocab_size*8,
             'dtype':'float32','device':'CPU','prefix_length':32,'contexts_per_round':128,
             'samples_per_context':8,'generations':6,'information_generations':[1,3,5],
             'beta':1.,'learning_rate':.001,'old_corpus':'Shakespeare','new_corpus':'Austen Emma',
             'pretraining_overlap':'unknown; held-out means held out from this adaptation experiment',
             'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             'phase':'exploratory' if 'discovery' in a.name else 'prospectively specified adapter/sample seeds'}
    (out/'config.json').write_text(json.dumps(config,indent=2))
    rows=[];start=time.monotonic()
    for seed in a.seeds:
        torch.manual_seed(seed);base=HeadAdapter(model.config.hidden_size,model.config.vocab_size)
        trainbanks=[]
        for g in range(1,7):
            local=np.random.default_rng(np.random.SeedSequence([seed,g,294]))
            trainbanks.append(features(model,new_train,local.integers(0,len(new_train)-33,128)))
        for method in a.methods:
            adapter=copy.deepcopy(base);queries=0;updates=0;seconds=0;neutral_checks=0
            for g in range(7):
                if g:
                    event=g in [1,3,5];guard=(not event and method in ['rb_current','hard_current_skip'])
                    snapshot=[p.detach().clone() for p in adapter.parameters()] if guard and method=='rb_current' else None
                    if method!='frozen' and not guard:
                        begin=time.monotonic();h,z,truth=trainbanks[g-1]
                        with torch.no_grad():
                            p=z.softmax(-1) if method in ['hard_fixed','residual_fixed','rb_fixed'] else adapter(h,z).softmax(-1)
                            draws=torch.multinomial(p,8,replacement=True,generator=torch.Generator().manual_seed(seed*100+g))
                            count=torch.zeros_like(p);count.scatter_add_(1,draws,torch.ones_like(draws,dtype=torch.float)/8)
                            if method.startswith('rb_'):
                                count.zero_()
                                for i in range(len(h)):
                                    ids=torch.unique(draws[i]).numpy()
                                    vals=conditional_frequencies(p[i,ids].numpy(),np.arange(len(ids)),8)
                                    count[i,ids]=torch.as_tensor(vals,dtype=p.dtype)
                            if event:
                                c=float(np.exp(-1));weights=torch.where(draws==truth[:,None],1.,c);queries+=len(h)*8
                            else:c=1.;weights=torch.ones_like(draws,dtype=torch.float)
                            if method in ['residual_fixed','rb_fixed','rb_current']:
                                known=torch.full_like(p,c);known.scatter_(1,draws,weights)
                                target=c*p+count*(known-c)
                            else:
                                known=torch.zeros_like(p);known.scatter_(1,draws,weights)
                                target=count*known
                        optimizer=torch.optim.Adam(adapter.parameters(),lr=.001)
                        local=np.random.default_rng(np.random.SeedSequence([seed,g,295]))
                        for _ in range(a.steps):
                            ix=local.integers(0,len(h),16);optimizer.zero_grad(set_to_none=True)
                            logits=adapter(h[ix],z[ix]);grad=(target[ix].sum(-1,keepdim=True)*logits.softmax(-1)-target[ix]).detach()
                            loss=(grad*logits).sum(-1).mean();loss.backward()
                            nn.utils.clip_grad_norm_(adapter.parameters(),1.);optimizer.step();updates+=1
                        seconds+=time.monotonic()-begin
                    if snapshot is not None:
                        assert all(torch.equal(p.detach(),q) for p,q in zip(adapter.parameters(),snapshot));neutral_checks+=1
                old=evaluate(adapter,oldbank,events[0]);new=evaluate(adapter,newbank,events[1])
                rows.append(dict(seed=seed,method=method,generation=g,**{'old_'+k:v for k,v in old.items()},
                                 **{'new_'+k:v for k,v in new.items()},queries=queries,optimizer_steps=updates,
                                 seconds=seconds,neutral_exact_checks=neutral_checks))
                pd.DataFrame(rows).to_csv(out/'trajectories.csv',index=False)
            torch.save(adapter.state_dict(),out/f'adapter_{seed}_{method}.pt')
            print(json.dumps({'seed':seed,'method':method,'old_nll':old['nll'],'new_nll':new['nll'],
                              'seconds':round(time.monotonic()-start,1)}),flush=True)
    df=pd.DataFrame(rows);final=df[df.generation==6]
    summary=final.groupby('method')[['old_nll','new_nll','old_conditional_option_coverage','new_conditional_option_coverage','queries','seconds']].mean()
    summary.to_csv(out/'final_summary.csv');print(summary.to_string(),flush=True)

if __name__=='__main__':main()
