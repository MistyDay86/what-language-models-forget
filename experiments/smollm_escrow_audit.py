"""Post-hoc exact escrow audit on the fixed pretrained-model query bank.

The bank is transductive: original probabilities were measured for these
prefixes before adaptation. No continuation labels select protected tokens.
This is a fixed-bank conservation certificate, not unseen-prompt generalization.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
from smollm_adapter import HeadAdapter,features,MODEL,REV
from tail_escrow import policy_from_sparse_probabilities

ROOT=Path(__file__).resolve().parent
torch.set_num_threads(2)

def main():
    source=ROOT/'results/smollm_confirmation';out=ROOT/'results/smollm_escrow_audit';out.mkdir(parents=True,exist_ok=True)
    config=json.loads((source/'config.json').read_text())
    tokenizer=AutoTokenizer.from_pretrained(MODEL,revision=REV)
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,use_safetensors=True).eval()
    for p in model.parameters():p.requires_grad_(False)
    old=torch.tensor(tokenizer.encode((ROOT/'data/tinyshakespeare.txt').read_text(),add_special_tokens=False))
    new=torch.tensor(tokenizer.encode((ROOT/'data/austen_emma.txt').read_text(),add_special_tokens=False))
    old=old[int(.9*len(old)):];new=new[int(.8*len(new)):]
    rng=np.random.default_rng(85226)
    banks={'old':features(model,old,rng.integers(0,len(old)-33,128)),
           'new':features(model,new,rng.integers(0,len(new)-33,128))}
    rows=[]
    for seed in config['seeds']:
        for method in config['methods']:
            adapter=HeadAdapter(model.config.hidden_size,model.config.vocab_size)
            adapter.load_state_dict(torch.load(source/f'adapter_{seed}_{method}.pt',weights_only=True))
            for split,(h,z,truth) in banks.items():
                with torch.no_grad():
                    reference=z.softmax(-1);ids=reference.topk(16,dim=-1).indices[:,8:16]
                    ref=reference.gather(-1,ids)
                    lp=adapter(h,z).log_softmax(-1);prob=lp.exp()
                    current=prob.gather(-1,ids)
                    logtrue=lp.gather(-1,truth[:,None])[:,0].numpy()
                qtrue=[];coverage=[];policies=[]
                for i in range(len(h)):
                    policy=policy_from_sparse_probabilities(current[i].numpy(),ref[i].numpy())
                    val=policy.base_weight*np.exp(float(logtrue[i]))
                    match=(ids[i].numpy()==int(truth[i]))
                    if match.any():val+=policy.extra_weights[match].sum()
                    qtrue.append(val);coverage.append(np.mean(policy.protected_probabilities>=.5*ref[i].numpy()))
                    policies.append(policy)
                guarded=-np.log(qtrue);before=-logtrue
                limits=np.array([p.max_pointwise_logloss_increase for p in policies])
                assert np.all(guarded-before<=limits+1e-7)
                rows.append(dict(seed=seed,method=method,split=split,
                            original_nll=float(before.mean()),escrow_nll=float(guarded.mean()),
                            original_coverage=float((current>=.5*ref).float().mean()),
                            escrow_coverage=float(np.mean(coverage)),mean_tv=float(np.mean([p.total_variation for p in policies])),
                            mean_logloss_cost_bound=float(limits.mean()),
                            max_logloss_cost_bound=float(limits.max())))
        pd.DataFrame(rows).to_csv(out/'per_seed.csv',index=False)
        print('Audited adapter seed',seed,flush=True)
    df=pd.DataFrame(rows);df.groupby(['method','split']).mean(numeric_only=True).drop(columns='seed').to_csv(out/'summary.csv')
    (out/'checks.json').write_text(json.dumps({'seeds':len(config['seeds']),
         'all_pointwise_logloss_bounds_pass':True,'rho':.51,
         'scope':'fixed transductive prefix bank; token probabilities, not complete-sequence semantic diversity'},indent=2))

if __name__=='__main__':main()
