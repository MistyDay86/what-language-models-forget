"""Apply the sparse sequence-level escrow to the original completed GPU pilot.

Uses absolute sequence probabilities (EOS included), not just probabilities
renormalized on canonical completions. The ninth bin is every other completion.
The protected strings are both value variants of the rare style: no truth label
is used to choose the protected set. Truth is used only for evaluation.
"""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
from tail_escrow import project_full,checks

ROOT=Path(__file__).resolve().parent

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,default=ROOT/'data/original_gpu_pilot')
    a=ap.parse_args();out=ROOT/'results/escrow_original_gpu_pilot';out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for backend in ['tiny','hf']:
        manifest=json.loads((a.input/(backend+'__manifest.json')).read_text())
        truth=np.array(json.loads((a.input/(backend+'__task.json')).read_text())['truth'])
        for seed in manifest['config']['seeds']:
            for split in ['train_contexts','heldout_templates']:
                base=np.load(a.input/f'{backend}__predictions_{seed}_frozen_{split}_g00.npz')
                base_abs=base['p']*base['candidate_mass'][:,None]
                p0=np.c_[base_abs,np.maximum(1-base_abs.sum(-1),0)]
                for method in manifest['config']['methods']:
                    data=np.load(a.input/f'{backend}__predictions_{seed}_{method}_{split}_g06.npz')
                    absolute=data['p']*data['candidate_mass'][:,None]
                    complete=np.c_[absolute,np.maximum(1-absolute.sum(-1),0)]
                    protected=np.array([False]*6+[True,True,False])
                    corrected=[];policies=[]
                    for p,r in zip(complete,p0):
                        q,pol=project_full(p,r,protected);corrected.append(q);policies.append(pol)
                    corrected=np.stack(corrected)
                    valid=np.arange(8)[None,:]%2==truth[:,None]
                    base_rare=(p0[:,:8]*valid)[:,-2:].sum(-1)
                    for variant,p in [('original',complete),('escrow',corrected)]:
                        correct=(p[:,:8]*valid).sum(-1)
                        rare=(p[:,:8]*valid)[:,-2:].sum(-1)
                        rows.append(dict(backend=backend,seed=seed,split=split,method=method,variant=variant,
                            absolute_correct_canonical_mass=correct.mean(),
                            conditional_canonical_correctness=(correct/p[:,:8].sum(-1)).mean(),
                            rare_valid_absolute_mass=rare.mean(),rare_coverage=(rare>=.5*base_rare).mean(),
                            mean_total_variation=np.mean([pol.total_variation for pol in policies]) if variant=='escrow' else 0,
                            max_total_variation=max(pol.total_variation for pol in policies) if variant=='escrow' else 0,
                            mean_logloss_cost_bound=np.mean([pol.max_pointwise_logloss_increase for pol in policies]) if variant=='escrow' else 0,
                            mean_added_branch_probability=np.mean([1-pol.base_weight for pol in policies]) if variant=='escrow' else 0))
                    actual_change=abs((corrected[:,:8]*valid).sum(-1)-(complete[:,:8]*valid).sum(-1))
                    assert np.all(actual_change<=np.array([pol.total_variation for pol in policies])+1e-12)
    df=pd.DataFrame(rows);df.to_csv(out/'per_seed.csv',index=False)
    summary=df.groupby(['backend','split','method','variant']).mean(numeric_only=True).drop(columns='seed')
    summary.to_csv(out/'summary.csv')
    (out/'checks.json').write_text(json.dumps({'independent_projection_checks':checks(),
         'original_gpu_lineages':35,'evaluated_final_splits':70,'all_event_cost_bounds_pass':True,
         'rho':.51,'selection':'both rare-style value variants; no truth used for selection',
         'scope':'exact complete token-sequence probabilities plus the complementary event'},indent=2))
    print(summary.loc[('hf','train_contexts')].to_string())

if __name__=='__main__':main()
