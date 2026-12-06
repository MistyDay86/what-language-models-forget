"""Exact checks, finite-sample simulations, and explicit falsification controls."""
from pathlib import Path
import json
import numpy as np
from .common import (atomic_json, complete_run, publish_summary, run_directory,
                     stable_rng, write_csv)
from .core import (EvidenceBank, anchor_expectation, categorical_metrics, gini,
                   neutral_expectation, sample_rows, tilt)


def fast_multinomial_rows(p, n, rng):
    # Equivalent sequential binomial factorization, vectorized across trajectories.
    result = np.zeros_like(p)
    left = np.full(p.shape[0], n, dtype=np.int64)
    mass = np.ones(p.shape[0])
    for k in range(p.shape[1] - 1):
        prob = np.clip(np.divide(p[:, k], mass, out=np.zeros_like(mass), where=mass > 1e-14), 0, 1)
        count = rng.binomial(left, prob)
        result[:, k] = count / n
        left -= count
        mass -= p[:, k]
    result[:, -1] = left / n
    return result


def run_cpu(root, config=None):
    root = Path(root)
    if config is None:
        config = json.loads((root / "config/cpu.json").read_text())
    path = run_directory(root, "NB01_CPU", config)
    if (path / "summary.json").exists():
        summary = json.loads((path / "summary.json").read_text())
        publish_summary(root, "NB01_CPU", path, summary)
        return path
    reps, n, G = config["replicates"], config["samples_per_generation"], config["generations"]
    k = config["categories"]
    r = np.arange(1, k + 1, dtype=float) ** -1.1
    r /= r.sum()
    rows, checks = [], []
    for s in [1.0, 0.95, 0.5]:
        rng = stable_rng(config["seed"], "neutral", s)
        p = np.broadcast_to(r, (reps, k)).copy()
        for g in range(G + 1):
            observed = gini(p)
            predicted = float(anchor_expectation(r, n, s, g))
            se = float(observed.std(ddof=1) / np.sqrt(reps))
            mean = float(observed.mean())
            rows.append({"synthetic_fraction": s, "generation": g, "theoretical_gini": predicted,
                         "empirical_gini": mean, "mc_se": se})
            if g in [G // 2, G]:
                checks.append({"check": "neutral_moment", "s": s, "generation": g,
                               "absolute_error": abs(mean - predicted), "mc_se": se,
                               "pass": bool(abs(mean - predicted) <= 6 * se + 1e-12)})
            if g < G:
                p = fast_multinomial_rows((1 - s) * r + s * p, n, rng)
    write_csv(path / "neutral_moments.csv", rows)
    print("Momenti neutrali e rinnovo esterno: completati", flush=True)

    # Paired, population-level identity; this is a necessary negative control.
    p0 = np.array([.72, .18, .10])
    v_initial = np.log([1, .9, .2])
    v_revised = np.log([1, 1, .2])
    deterministic, max_equivalence_error = [], 0.0
    inc, repeated, old = p0.copy(), p0.copy(), np.zeros(3)
    for g in range(21):
        if g:
            current = v_initial if g < 11 else v_revised
            inc = tilt(inc, current - old, config["beta"])
            repeated = tilt(repeated, current, config["beta"])
            old = current.copy()
        fixed = tilt(p0, old, config["beta"])
        max_equivalence_error = max(max_equivalence_error, float(abs(inc - fixed).max()))
        for method, p in [("incremental_exact", inc), ("fixed_reference_exact", fixed),
                          ("repeated_filter_exact", repeated), ("frozen", p0)]:
            deterministic.append({"method": method, "generation": g,
                                   **categorical_metrics(p, [True, True, False], [1])})
    write_csv(path / "population_controls.csv", deterministic)
    checks.append({"check": "incremental_equals_fixed_reference", "absolute_error": max_equivalence_error,
                   "pass": bool(max_equivalence_error < 1e-12)})

    bank = EvidenceBank((3,))
    _, first = bank.add("source-A", v_initial, "known-independent-A")
    _, duplicate = bank.add("source-A", v_initial, "known-independent-A")
    before = bank.potential.copy()
    _, new = bank.add("calibration-revision", v_revised - v_initial, "independent-audit-B")
    checks.append({"check": "known_duplicate_idempotence", "pass": bool(first and not duplicate and new
                   and np.allclose(before, v_initial) and np.allclose(bank.potential, v_revised))})
    atomic_json(path / "evidence_ledger_example.json", bank.state())

    # Stochastic training does not inherit the population identity automatically.
    stochastic = []
    methods = ["repeated_filter", "incremental_sampled", "incremental_skip_unchanged",
               "fixed_reference_sampled", "frozen", "oracle_reference"]
    for seed in config["lineage_seeds"]:
        states = {m: p0.copy() for m in methods}
        previous = np.zeros(3)
        for g in range(config["finite_generations"] + 1):
            current = (v_initial if g < config["revision_generation"] else v_revised) if g else previous
            delta = current - previous
            for method in methods:
                p = states[method]
                if g:
                    rng = stable_rng(seed, "finite", method, g)
                    if method == "frozen":
                        pass
                    elif method == "oracle_reference":
                        p = tilt(p0, current, config["beta"])
                    elif method == "fixed_reference_sampled":
                        p = tilt(sample_rows(p0, config["finite_n"], rng), current, config["beta"])
                    elif method == "incremental_skip_unchanged" and np.array_equal(delta, np.zeros(3)):
                        pass
                    else:
                        sampled = sample_rows(p, config["finite_n"], rng)
                        p = tilt(sampled, current if method == "repeated_filter" else delta, config["beta"])
                    states[method] = p
                stochastic.append({"method": method, "seed": seed, "generation": g,
                                   **categorical_metrics(p, [True, True, False], [1])})
            previous = current.copy()
    write_csv(path / "finite_lineages.csv", stochastic)

    # Finite-sample counterexample: resampled incremental training is not universally stable.
    demo = np.array([.999, .001])
    after = np.array([1., 0.])  # A possible sample when n=10, probability .999**10.
    restored = tilt(after, [0., 20.])
    checks.append({"check": "support_loss_counterexample", "probability": float(.999 ** 10),
                   "pass": bool(restored[1] == 0)})
    atomic_json(path / "checks.json", checks)
    _plots(path, rows, deterministic)
    all_pass = all(c["pass"] for c in checks)
    summary = {"status": "PASS" if all_pass else "FAIL", "checks_passed": sum(c["pass"] for c in checks),
               "checks_total": len(checks), "population_equivalence_max_error": max_equivalence_error,
               "novelty_gate": "FORMULA_EQUIVALENT_TO_FIXED_REFERENCE; NOT_A_NEW_ALGORITHM",
               "evidence_level": "EXACT_CATEGORICAL_AND_MONTE_CARLO_ONLY",
               "llm_results_available": False,
               "next": "NB02 su GPU per il pilot autoregressivo controllato; NB03 per SmolLM2."}
    complete_run(path, summary)
    publish_summary(root, "NB01_CPU", path, summary)
    if not all_pass:
        raise AssertionError("CPU checks failed. Inspect checks.json; do not proceed to GPU.")
    return path


def _plots(path, neutral, deterministic):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    for s in [1., .95, .5]:
        rr = [r for r in neutral if r["synthetic_fraction"] == s]
        x = [r["generation"] for r in rr]
        axes[0].plot(x, [r["theoretical_gini"] for r in rr], label=f"theory, s={s:g}")
        axes[0].plot(x[::5], [r["empirical_gini"] for r in rr][::5], ".", ms=3)
    for method in ["repeated_filter_exact", "incremental_exact", "fixed_reference_exact"]:
        rr = [r for r in deterministic if r["method"] == method]
        axes[1].plot([r["generation"] for r in rr], [r["rare_valid_mass"] for r in rr],
                     label=method, linestyle="--" if method == "fixed_reference_exact" else "-")
    axes[0].set(ylabel="Expected semantic Gini diversity", xlabel="Generation")
    axes[1].set(ylabel="Minority valid mass", xlabel="Generation")
    for ax in axes:
        ax.legend(fontsize=6)
        ax.grid(alpha=.2)
    fig.savefig(path / "cpu_theory_checks.png", dpi=180)
    fig.savefig(path / "cpu_theory_checks.pdf")
    plt.close(fig)
