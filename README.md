# What Language Models Forget When They Train on Themselves

Reproduction materials for the manuscript by Carlo Metta. The archive includes the original experiment implementations, configurations, corpus snapshots, seed-level outputs, analysis code, and the sources of the five figures in the Neurocomputing manuscript.

## Reproduce the reported analysis and figures

Use Python 3.12. To check the archived inputs and recompute the statistics without training a model, run these commands from the repository directory.

```sh
python -m pip install -r requirements-analysis.txt
python verify_artifact.py
python experiments/run_reproduction.py --mode analysis
python verify_artifact.py
```

The analysis command recomputes the paired contrasts in `experiments/analysis/paired_contrasts.csv` from the saved trajectories. It also regenerates historical analysis plots and a LaTeX table file under `experiments/`. The figures in the submitted manuscript use the separate `figure_data/` snapshots, which `verify_artifact.py` checks against the experiment outputs and the analysis.

To regenerate the submitted figures, install a LaTeX distribution that provides `pdflatex`, the `standalone` class, TikZ, PGFPlots, `lmodern`, and the usual AMS packages. Then run:

```sh
python make_figures.py
```

The command writes `figures/src/plot_values.tex` and all five PDFs in `figures/`. The PDFs as included in the submission are already in the archive.

## Where each manuscript result comes from

| Manuscript item | Source | Recorded inputs and outputs |
| --- | --- | --- |
| Figure 1. Sampling and omission | `make_figures.py`, `figures/src/rare_answer.tex` | Exact binomial probabilities calculated by the figure generator |
| Figure 2. Verifier and update schematic | `figures/src/verifier_update.tex` | Illustrative probabilities defined in the figure source |
| Figure 3. Contextual synthetic experiment | `experiments/contextual_reference_controls.py` | `experiments/results/contextual_controls_confirmation/`; seeds 4000–4039 |
| Appendix protocol. Character Transformer, Melville | `experiments/residual_language.py` | `experiments/results/residual_language_confirmation/`; seeds 500–519 |
| Appendix protocol. Character Transformer, Bryant | `experiments/occupancy_language.py` | `experiments/results/occupancy_language_confirmation/`; seeds 1300–1319 |
| Figure 4 and appendix protocol. SmolLM2 output adapter | `experiments/smollm_adapter.py` | `experiments/results/smollm_confirmation/`; seeds 2100–2119 |
| Figure 5. Complete-sequence probability audit | `experiments/escrow_pilot_reanalysis.py`, `experiments/tail_escrow.py` | Saved pilot probabilities in `experiments/data/original_gpu_pilot/`. The plotted subset is SmolLM2, repeated filter, training contexts, seeds 20261114 and 20261115 |
| Paired confidence intervals | `experiments/analyze_campaigns.py` | `experiments/analysis/paired_contrasts.csv`; 30,000 whole-seed bootstrap draws |
| Theory and numerical checks | `experiments/residual_estimators.py`, `experiments/occupancy.py`, `experiments/residual_estimator_checks.py`, `experiments/occupancy_estimator_checks.py`, `experiments/sequence_probability_check.py` | `experiments/results/estimator_checks/`, `experiments/results/occupancy_checks/`, `experiments/analysis/sequence_probability_check.json` |

## Run the experiments from scratch

Install `experiments/requirements.txt` in a fresh Python 3.12 environment. The original software versions are listed in `experiments/environment.json`. The CPU campaigns used PyTorch 2.5.1 and two threads. The SmolLM2 campaign downloads `HuggingFaceTB/SmolLM2-135M` at commit `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` on first use.

```sh
python -m pip install -r experiments/requirements.txt
python experiments/run_reproduction.py --mode full
```

The original driver runs the confirmation campaigns and the main numerical checks in `experiments/replications/<UTC timestamp>/`. The complete-sequence audit uses the archived pilot predictions. The driver also writes fresh SmolLM2 output adapter weights in the replication directory. Allow substantially more time and disk space for this command than for the saved-output analysis.

To run one original seed from each of the four main training campaigns:

```sh
python experiments/contextual_reference_controls.py --name smoke_contextual --seeds 4000
python experiments/residual_language.py --name smoke_melville --corpus melville_moby_dick.txt --seeds 500
python experiments/occupancy_language.py --name smoke_bryant --corpus bryant_stories.txt --seeds 1300
python experiments/smollm_adapter.py --name smoke_smollm --seeds 2100
```

The archived campaign configurations in `experiments/results/*/config.json` record the exact original seed lists, parameters, and source hashes. The `*source.json` files in `experiments/data/` document the corpus sources.

`pilot/` contains the original pilot notebooks, GPU training code, configurations, model revision lock, and unit tests. For a fresh pilot run in Colab, place the contents of `pilot/` in `/content/gdrive/MyDrive/Colab Notebooks/AI_Autophagy` after mounting Drive at `/content/gdrive`. Run the original notebooks in order from NB01 through NB04. The first three stages require their preceding stage to pass, and NB02 and NB03 require a GPU. The later CPU experiments and figure verification do not require these notebook stages. `experiments/Replica_Autofagia_20261127.ipynb` and the old report and release builders are retained as historical drivers. Use the Python commands above for this distribution.

The saved output of the early exploratory `occupancy_discovery` run is included. Its exact source version was not separately frozen, as recorded in `experiments/analysis/PROVENANCE_AUDIT.json`. That run is outside the confirmatory evidence. Pretrained weights and adapter checkpoints are fetched or generated by the code as needed.

## Checks performed on this archive

- Matched the recorded code hashes for 19 campaigns and the original source and protocol hashes for both pilot backends.
- Recomputed the 105 paired contrasts from the archived trajectories and matched the archived CSV byte for byte.
- Reproduced the reported numerical trajectories for one original seed per main experiment, covering all methods and generations for those seeds. The elapsed time field was excluded.
- Reran the residual and set conditioning numerical checks, the complete-sequence audit from the stored predictions, the EOS probability check against the pinned model, and the 13 original pilot unit tests.
- Checked both appendix result tables against the archived outputs at the precision printed in the manuscript.
- Regenerated all five figure PDFs and compared their rendered pages with the submitted versions pixel for pixel.
