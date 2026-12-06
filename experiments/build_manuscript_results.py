"""Build publication tables, figures and text directly from verified outputs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analyze_campaigns import interval,band

ROOT=Path(__file__).resolve().parent;OUT=ROOT/'analysis';PAPER=ROOT/'paper'

def tex_table(header,rows,caption,label):
    cols='l'+'r'*(len(header)-1)
    lines=['\\begin{table}[t]','\\centering\\small','\\begin{tabular}{'+cols+'}','\\toprule',
           ' & '.join(header)+r' \\',r'\midrule']
    lines += [' & '.join(map(str,row))+r' \\' for row in rows]
    lines += [r'\bottomrule',r'\end{tabular}','\\caption{'+caption+'}','\\label{'+label+'}',r'\end{table}']
    return '\n'.join(lines)

def main():
    rng=np.random.default_rng(646518)
    paired=pd.read_csv(OUT/'paired_contrasts.csv');summary=pd.read_csv(OUT/'seed_level_summary.csv')
    parts=[];facts={}
    def contrast(campaign,candidate,baseline,metric):
        g=paired[(paired.campaign==campaign)&(paired.candidate==candidate)&(paired.baseline==baseline)&(paired.metric==metric)]
        assert len(g)==1
        return g.iloc[0]
    # Complete fixed-context audit, including postprocessing policies.
    escrow=pd.read_csv(ROOT/'results/escrow_controls/trajectories.csv')
    assert len(escrow)==40*22*19 and not escrow.duplicated(['seed','method','generation']).any()
    final=escrow[escrow.generation==18]
    original=pd.read_csv(ROOT/'results/contextual_controls_confirmation/trajectories.csv')
    compare=escrow[~escrow.method.str.endswith('_escrow')].merge(original,on=['seed','method','generation'],suffixes=('_audit','_original'))
    max_replay_error=max(float(abs(compare[m+'_audit']-compare[m+'_original']).max()) for m in ['quality','rare_coverage','kl_to_ideal'])
    assert max_replay_error<1e-10
    facts['escrow_replayed_model_metric_max_error']=max_replay_error
    assert (final[final.method.str.endswith('_escrow')].rare_coverage==1).all()
    methods=[('fixed_avg','Accumulated hard'),('fixed_residual_avg','Accumulated residual'),
             ('fixed_ht_avg','Accumulated inclusion residual'),('fixed_lower_cache','Lower-envelope cache'),('fixed_exact','Exact target')]
    means=final.groupby('method').mean(numeric_only=True)
    rows=[]
    for method,label in methods:
        x=means.loc[method];y=means.loc[method+'_escrow']
        rows.append([label,f'{100*x.quality:.3f}',f'{100*y.quality:.3f}',f'{100*x.rare_coverage:.2f}',
                     f'{100*y.rare_coverage:.2f}',f'{100*y.escrow_mean_tv:.3f}'])
    parts.append('\\subsection{Strong accumulated-reference controls and conservation cost}\n')
    parts.append(tex_table(['Method','Q before','Q after','Tail before','Tail after','TV cost'],rows,
         'Controlled graded-verifier experiment, 40 worlds/initializations. Correctness and tail coverage are percentages; TV cost is mean probability mass moved, in percentage points. After denotes sparse escrow with retention fraction 0.51. The exact target has more outcome-score information. Escrow is deployment-level postprocessing of the identical fitted model.','tab:escrow'))
    key=contrast('contextual_controls_confirmation','fixed_ht_avg','fixed_avg','quality')
    coverage=contrast('contextual_controls_confirmation','fixed_ht_avg','fixed_avg','rare_coverage')
    kgap=contrast('contextual_controls_confirmation','fixed_ht_avg','fixed_avg','kl_to_ideal')
    parts.append(f'Ordinary accumulation is a substantially stronger baseline than discarding batches. Against this contextual accumulated reference, inclusion residuals improve correctness by {100*key.mean_difference:.3f} percentage points (paired 95\\% interval [{100*key.ci95_low:.3f}, {100*key.ci95_high:.3f}]) and tail coverage by {100*coverage.mean_difference:.2f} points ([{100*coverage.ci95_low:.2f}, {100*coverage.ci95_high:.2f}]). The KL difference to the ideal target is {kgap.mean_difference:.5f} nats ([{kgap.ci95_low:.5f}, {kgap.ci95_high:.5f}]).\n')
    parts.append('The lower-envelope cache yields high correctness but almost eliminates tail coverage. Sparse escrow restores the specified tail constraint at a small measured quality cost. Both guarded and unguarded controls are reported; the conservation layer is not reserved for the preferred training estimator. The inclusion estimator has lower target error, while its tail-coverage advantage over accumulated positive residuals is not established.\n')
    # Full paired differences for the post-hoc policy audit.
    audit=[]
    for m,_ in methods:
        x=final[final.method==m].set_index('seed');y=final[final.method==m+'_escrow'].set_index('seed')
        for metric in ['quality','rare_coverage','kl_to_ideal']:
            mean,lo,hi=interval(y[metric]-x[metric],rng)
            audit.append({'method':m,'metric':metric,'mean_change':mean,'ci95_low':lo,'ci95_high':hi})
    pd.DataFrame(audit).to_csv(OUT/'escrow_paired_costs.csv',index=False)
    final.to_csv(OUT/'escrow_final_by_seed.csv',index=False)
    facts['controlled_inclusion_vs_accumulated']={m:float(key[m]) for m in ['mean_difference','ci95_low','ci95_high']}
    fig,axes=plt.subplots(1,2,figsize=(10,3.5),sharey=True,constrained_layout=True)
    for i,(m,label) in enumerate(methods):
        x=means.loc[m];y=means.loc[m+'_escrow']
        for ax,metric in zip(axes,['quality','rare_coverage']):
            ax.plot([100*x[metric],100*y[metric]],[i,i],color='#94a3b8')
            ax.scatter(100*x[metric],i,color='#64748b',marker='o',s=28)
            ax.scatter(100*y[metric],i,color='#047857',marker='D',s=28)
    axes[0].set_yticks(range(len(methods)),[l for _,l in methods]);axes[0].invert_yaxis()
    axes[0].set_xlabel('Correctness (%)');axes[1].set_xlabel('Half-initial tail coverage (%)')
    for ax in axes:ax.grid(axis='x',alpha=.2)
    fig.suptitle('Gray: fitted model; green: sparse mass escrow',fontsize=10)
    fig.savefig(OUT/'escrow_frontier.pdf');fig.savefig(OUT/'escrow_frontier.png',dpi=190);plt.close(fig)
    parts.append('\\begin{figure}[t]\\centering\\includegraphics[width=\\linewidth]{../analysis/escrow_frontier.pdf}\\caption{Sparse conservation and empirical quality cost. The policy is applied to every baseline on the same fitted probabilities; coverage is guaranteed for the named protected set.}\\end{figure}\n')
    # Natural text, independent Transformer initializations.
    parts.append('\\subsection{Natural-text Transformer experiments}\n')
    rows=[]
    for campaign,label in [('residual_language_confirmation','Shakespeare / Melville'),('occupancy_language_confirmation','Shakespeare / Bryant')]:
        for metric,domain in [('old_nll','Old domain'),('new_nll','New domain')]:
            candidate='rb_fixed' if 'occupancy' in campaign else 'residual_fixed'
            d=contrast(campaign,candidate,'hard_fixed',metric)
            rows.append([label,domain,f'{d.mean_difference:.4f}',f'[{d.ci95_low:.4f}, {d.ci95_high:.4f}]'])
    parts.append(tex_table(['Experiment','Domain','$\\Delta$ NLL','Paired 95\\% interval'],rows,
        'Residual versus ordinary sampled fixed-reference training, 20 independently initialized character Transformers per experiment. Units are nats per character; negative differences favor residual training. Melville uses positive residuals; Bryant uses set-conditioned residuals. Test corpora and model initializations differ between experiments.','tab:character'))
    parts.append('The estimator change improves held-out log loss under the same query and update budgets. The set-conditioning step does not establish an additional final-NLL advantage over plain positive residuals: its paired intervals include zero, despite its variance guarantee at a fixed parameter. This distinction separates an estimator theorem from a claim about an entire nonlinear optimization trajectory.\n')
    parts.append('\\begin{figure}[t]\\centering\\includegraphics[width=\\linewidth]{../analysis/language_confirmation.pdf}\\caption{Character-Transformer held-out loss change from the initial model. Bands are pointwise 95\\% bootstrap intervals obtained by resampling whole seed trajectories.}\\end{figure}\n')
    # Pretrained 134.5M backbone, trained adapter.
    parts.append('\\subsection{Pretrained SmolLM2-135M with an output adapter}\n')
    parts.append('We additionally evaluate HuggingFaceTB/SmolLM2-135M at commit \\texttt{93efa2f097d5} (full revision in the protocol). Its 134,515,008-parameter backbone is frozen and a rank-8 output-head LoRA adapter (397,824 parameters, scale 2) is trained. Fixed-prefix hidden states and base logits are cached exactly, which accelerates CPU execution without changing the adapter objective. Twenty prospective adapter/sample seeds vary the adapter and sampled training prefixes. They share pretrained weights and are not independent pretraining runs. Prefixes have 32 tokens; each of six rounds supplies 128 contexts and eight verifier draws per context. Information rounds are 1, 3 and 5, with 24 Adam steps at learning rate 0.001. Evaluation uses 128 fixed Shakespeare and 128 fixed Austen prefixes withheld from adaptation. Pretraining overlap with public texts is unknown.\n')
    smol=pd.read_csv(ROOT/'results/smollm_confirmation/trajectories.csv');sf=smol[smol.generation==6];smean=sf.groupby('method').mean(numeric_only=True)
    rows=[]
    names=[('frozen','Initial model'),('hard_fixed','Sampled fixed reference'),('residual_fixed','Positive residual'),('rb_fixed','Set-conditioned residual'),('hard_current_skip','Current hard, neutral skip'),('rb_current','Current set-conditioned residual')]
    for m,label in names:
        x=smean.loc[m]
        rows.append([label,f'{x.old_nll:.4f}',f'{x.new_nll:.4f}',f'{100*x.old_conditional_option_coverage:.2f}',f'{100*x.new_conditional_option_coverage:.2f}'])
    parts.append(tex_table(['Method','Old NLL','New NLL','Old coverage','New coverage'],rows,
        'SmolLM2 output-adapter experiment, 20 adapter/sample seeds. NLL is nats per subword token. Coverage refers to initial ranks 9--16 of the conditional token distribution, at half their initial mass; it is a probability proxy rather than semantic diversity.','tab:smol'))
    d0=contrast('smollm_confirmation','rb_fixed','hard_fixed','old_nll');d1=contrast('smollm_confirmation','rb_fixed','hard_fixed','new_nll')
    parts.append(f'The set-conditioned fixed-reference variant reduces old-domain NLL by {-d0.mean_difference:.4f} nats per token (paired difference interval [{d0.ci95_low:.4f}, {d0.ci95_high:.4f}]) and new-domain NLL by {-d1.mean_difference:.4f} ([{d1.ci95_low:.4f}, {d1.ci95_high:.4f}]). These runs support improved stability relative to hard resampling, with final loss close to the frozen initial model; they do not establish gains over pretraining itself. The extra set-conditioning improvement over positive residuals is not resolved by the final-NLL intervals.\n')
    facts['smollm_fixed_reference_nll']={'old_difference':float(d0.mean_difference),'old_ci':[float(d0.ci95_low),float(d0.ci95_high)],'new_difference':float(d1.mean_difference),'new_ci':[float(d1.ci95_low),float(d1.ci95_high)]}
    fig,axes=plt.subplots(1,2,figsize=(10,3.4),constrained_layout=True)
    for m in ['hard_fixed','residual_fixed','rb_fixed']:
        band(axes[0],smol,m,'old_nll',True);band(axes[1],smol,m,'new_nll',True)
    for ax,title in zip(axes,['Shakespeare','Austen']):
        ax.set(xlabel='Round',ylabel='NLL change (nats/subword)',title=title);ax.axhline(0,color='#94a3b8',lw=.8,ls='--');ax.grid(alpha=.2)
    axes[1].legend(fontsize=8);fig.savefig(OUT/'smollm_confirmation.pdf');fig.savefig(OUT/'smollm_confirmation.png',dpi=190);plt.close(fig)
    parts.append('\\begin{figure}[t]\\centering\\includegraphics[width=\\linewidth]{../analysis/smollm_confirmation.pdf}\\caption{Pretrained-model stability under equal verifier-query budgets. The backbone is frozen; the output adapter is trainable. Bands resample paired adapter/sample seed trajectories.}\\end{figure}\n')
    # Original full neural GPU runs, absolute sequence-level projection.
    parts.append('\\subsection{Complete-response escrow on the original GPU pilot}\n')
    old=pd.read_csv(ROOT/'results/escrow_original_gpu_pilot/per_seed.csv')
    g=old[(old.backend=='hf')&(old.split=='train_contexts')].groupby(['method','variant']).mean(numeric_only=True)
    rows=[]
    for m,label in [('recursive','Recursive'),('repeated_filter','Repeated filter'),('incremental_exact','Incremental exact'),('fixed_reference','Fixed reference')]:
        a=g.loc[(m,'original')];b=g.loc[(m,'escrow')]
        rows.append([label,f'{100*a.conditional_canonical_correctness:.2f}',f'{100*b.conditional_canonical_correctness:.2f}',f'{100*a.rare_coverage:.2f}',f'{100*b.rare_coverage:.2f}',f'{100*b.mean_total_variation:.3f}'])
    parts.append(tex_table(['Method','Q before','Q after','Tail before','Tail after','TV cost'],rows,
        'Original SmolLM2 GPU pilot, descriptive mean of two seeds. Q is correctness conditional on the canonical benchmark responses; the escrow and TV cost use absolute complete-sequence probabilities, including the complementary event. No significance claim is made from two seeds.','tab:original'))
    a=g.loc[('repeated_filter','original')];b=g.loc[('repeated_filter','escrow')]
    facts['original_gpu_filter_escrow']={
       'conditional_quality_before':float(a.conditional_canonical_correctness),'conditional_quality_after':float(b.conditional_canonical_correctness),
       'absolute_quality_before':float(a.absolute_correct_canonical_mass),'absolute_quality_after':float(b.absolute_correct_canonical_mass),
       'coverage_before':float(a.rare_coverage),'coverage_after':float(b.rare_coverage),'mean_tv':float(b.mean_total_variation)}
    parts.append('All 70 final split/model/seed states from the 35 completed original GPU lineages are audited, including both prompt orders. Coverage is 100\\% for the named rare-style completions after the constraint is applied. This verifies implementation of the certificate; the measured quality and mass-transfer costs determine whether the certificate is useful. The protected set contains both values, including potentially incorrect alternatives, so the experiment does not obtain validity labels for free.\n')
    # Negative controls and exact calculations.
    parts.append('\\subsection{Checks, failure cases and interpretation}\n')
    est=json.loads((ROOT/'results/occupancy_checks/checks.json').read_text());mc=pd.read_csv(ROOT/'results/estimator_checks/monte_carlo.csv')
    reduction=1-est['set_residual_target_mse']/est['positive_residual_target_mse']
    parts.append(f'On 100,000 matched eight-draw Monte Carlo batches, set conditioning reduces positive-residual target MSE by {100*reduction:.1f}\\%. Exhaustive enumeration up to six draws on three outcomes agrees with the positive-polynomial calculation within {est["exhaustive"]["maximum_error"]:.2e}. The projection agrees with an independent constrained optimizer on 30 random cases; exhaustive event subsets check the TV cost bound. All recorded neutral current-teacher checks are bitwise exact.\n')
    parts.append('Simple proportional log-probability feedback fails to improve convincingly over a tuned exact-reference learner. Grouped and quantized probability memories mitigate some drift but do not match the strongest fixed-reference controls. A raw distinct-trigram score can increase while held-out NLL worsens, so it is not interpreted as useful semantic diversity. The diffusion tail-clock approximation has visible finite-sample error, especially when the initial expected tail count is small; it is not used as an exact neural prediction. Complete exploratory outputs accompany the positive results.\n')
    (PAPER/'results_generated.tex').write_text('\n\n'.join(parts))
    (OUT/'headline_results.json').write_text(json.dumps(facts,indent=2))
    print(json.dumps(facts,indent=2))

if __name__=='__main__':main()
