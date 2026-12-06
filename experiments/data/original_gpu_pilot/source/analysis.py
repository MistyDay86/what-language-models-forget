"""Evidence synthesis without treating generations or tokens as independent units."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from .common import atomic_json, stable_rng, write_csv

ENDPOINTS = ["quality", "valid_gini", "rare_valid_mass", "restricted_candidate_mass"]


def integrate(x, y):
    fun = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(fun(y, x) / max(float(x[-1] - x[0]), 1))


def analyze(root):
    root = Path(root)
    output = root / "analysis"
    output.mkdir(exist_ok=True)
    records, statuses = [], []
    for manifest_path in sorted((root / "runs").glob("NB0[23]*/*/manifest.json")):
        run = manifest_path.parent
        manifest = json.loads(manifest_path.read_text())
        cfg = manifest["config"]
        if cfg.get("allow_cpu_smoke"):
            continue
        if not (run / "summary.json").exists():
            statuses.append({"run": str(run.relative_to(root)), "status": "INCOMPLETE_EXCLUDED"})
            continue
        summary = json.loads((run / "summary.json").read_text())
        statuses.append({"run": str(run.relative_to(root)), **summary})
        if not (run / "metrics.csv").exists():
            continue
        df = pd.read_csv(run / "metrics.csv")
        df["run"] = str(run.relative_to(root))
        df["backend"] = cfg["backend"]
        df["protocol_hash"] = manifest["protocol_hash"]
        df["base_calibration_ok"] = summary["status"] == "COMPLETE"
        records.append(df)
    atomic_json(output / "run_statuses.json", statuses)
    if not records:
        report = {"status": "WAITING_FOR_GPU_RUNS", "gpu_runs_available": False,
                  "novelty_established": False, "message": "Esegui NB02; i controlli CPU non sono evidenze su LLM."}
        atomic_json(output / "evidence_summary.json", report)
        print(json.dumps(report, indent=2))
        return output
    df = pd.concat(records, ignore_index=True)
    df.to_csv(output / "all_neural_metrics.csv", index=False)
    auc_rows = []
    grouping = ["run", "backend", "protocol_hash", "base_calibration_ok", "method", "seed", "split"]
    for key, group in df.groupby(grouping):
        group = group.sort_values("generation")
        row = dict(zip(grouping, key))
        for endpoint in ENDPOINTS:
            row[endpoint + "_auc"] = integrate(group.generation.to_numpy(), group[endpoint].to_numpy())
        auc_rows.append(row)
    auc = pd.DataFrame(auc_rows)
    auc.to_csv(output / "lineage_auc.csv", index=False)
    pairs = []
    for key, group in auc.groupby(["run", "split"]):
        for comparator in ["fixed_reference", "repeated_filter", "frozen", "incremental_sampled"]:
            for endpoint in ENDPOINTS:
                metric = endpoint + "_auc"
                p = group.pivot(index="seed", columns="method", values=metric)
                if "incremental_exact" not in p or comparator not in p:
                    continue
                difference = (p["incremental_exact"] - p[comparator]).dropna().to_numpy()
                if len(difference) == 0:
                    continue
                low, high = None, None
                if len(difference) >= 5:
                    rng = stable_rng(20261114, *key, comparator, endpoint)
                    boot = rng.choice(difference, (5000, len(difference)), replace=True).mean(1)
                    low, high = map(float, np.quantile(boot, [.025, .975]))
                pairs.append({"run": key[0], "split": key[1], "comparator": comparator,
                              "endpoint": metric, "paired_lineages": len(difference),
                              "mean_difference": float(difference.mean()),
                              "base_calibration_ok": bool(group.base_calibration_ok.all()), "bootstrap_95_low": low,
                              "bootstrap_95_high": high, "inference": "DESCRIPTIVE_PILOT" if len(difference) < 5
                              else "EXPLORATORY_LINEAGE_BOOTSTRAP_NOT_MULTIPLICITY_CORRECTED"})
    write_csv(output / "paired_lineage_differences.csv", pairs)
    _plot(df, output)
    adequate = [r for r in statuses if r.get("status") == "COMPLETE"]
    report = {"status": "EXPLORATORY_EVIDENCE_COMPILED", "gpu_runs_available": True,
              "completed_adequate_runs": len(adequate), "runs_with_metrics": len(records),
              "comparisons": len(pairs), "natural_language_generalization_established": False,
              "novelty_established": False,
              "interpretation": "The population rule equals a fixed-reference target. Neural gaps require optimization/sampling analysis. No automatic method-success verdict.",
              "files": ["lineage_auc.csv", "paired_lineage_differences.csv", "run_statuses.json"]
                       + sorted(p.name for p in output.glob("*_trajectories.png"))}
    atomic_json(output / "evidence_summary.json", report)
    # The theory source reads this exact generated file on its next compilation.
    escaped = str(len(records))
    text = ("\\paragraph{Automatically imported experimental status.}\n"
            + "Completed controlled neural runs with metrics: " + escaped + ". "
            + "These experiments use eight canonical completions and do not establish open-ended language generalization. "
            + "Paired complete-lineage summaries are written to \\texttt{analysis/lineage\\_auc.csv}. "
            + "The population equivalence remains a mandatory negative control.\n")
    (root / "theory/generated_evidence.tex").write_text(text)
    print(json.dumps(report, indent=2))
    return output


def _plot(df, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for run, group in df[df.split == "train_contexts"].groupby("run"):
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), constrained_layout=True)
        for method, sub in group.groupby("method"):
            means = sub.groupby("generation")[ENDPOINTS].mean()
            for ax, endpoint in zip(axes, ENDPOINTS[:3]):
                ax.plot(means.index, means[endpoint], label=method)
                ax.set(xlabel="Generation", ylabel=endpoint)
                ax.grid(alpha=.2)
        axes[0].legend(fontsize=6)
        name = run.replace("/", "_")
        fig.savefig(output / (name + "_trajectories.png"), dpi=180)
        fig.savefig(output / (name + "_trajectories.pdf"))
        plt.close(fig)
