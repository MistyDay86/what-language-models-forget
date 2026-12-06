"""Autoregressive neural pilot with auditable finite completion support.

This is a controlled conditional-distribution experiment, NOT an open-ended
language-model benchmark. No model judges, private data, API keys or paid APIs.
"""
from __future__ import annotations
import gc
import json
import math
import re
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from .common import (atomic_json, canonical_hash, complete_run, environment,
                     publish_summary, run_directory, stable_rng, write_csv)
from .core import EvidenceBank, sample_rows, tilt


def seed_torch(seed):
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class WordTokenizer:
    def __init__(self, texts):
        words = sorted(set(t for s in texts for t in self.tokens(s)))
        self.id_to_token = ["<pad>", "<bos>", "<eos>", "<unk>"] + words
        self.mapping = {s: i for i, s in enumerate(self.id_to_token)}
        self.pad_token_id, self.bos_token_id, self.eos_token_id = 0, 1, 2

    @staticmethod
    def tokens(text):
        return re.findall(r"[A-Za-z0-9_]+|[^\w\s]", text)

    def encode(self, text, add_special_tokens=False):
        return [self.mapping.get(t, 3) for t in self.tokens(text)]

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(self.id_to_token[int(i)] for i in ids
                        if not skip_special_tokens or int(i) > 3)

    def __len__(self):
        return len(self.id_to_token)


class TinyCausalLM(nn.Module):
    def __init__(self, vocab, dim=64, layers=2, heads=4, max_length=256):
        super().__init__()
        self.embedding = nn.Embedding(vocab, dim)
        self.position = nn.Embedding(max_length, dim)
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 4, dropout=0.0,
                                           batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.output = nn.Linear(dim, vocab, bias=False)

    def forward(self, input_ids, attention_mask=None, **kwargs):
        length = input_ids.shape[1]
        pos = torch.arange(length, device=input_ids.device)
        x = self.embedding(input_ids) + self.position(pos)[None]
        causal = torch.triu(torch.ones(length, length, device=x.device, dtype=torch.bool), 1)
        pad = attention_mask == 0 if attention_mask is not None else None
        x = self.transformer(x, mask=causal, src_key_padding_mask=pad)
        return SimpleNamespace(logits=self.output(self.norm(x)))


def task(config):
    contexts = config["contexts"]
    truth = stable_rng(991, "external-world", contexts).integers(0, 2, contexts)
    # Same entity, held-out word order. No held-out entity/factual-generalization claim.
    templates = ["Lookup record {e}. What is the value? Answer:",
                 "What is the value for record {e}? Answer:"]
    prompts, heldout = [], []
    for i in range(contexts):
        prompts.append(templates[i % 2].format(e=f"E{i:03d}"))
        heldout.append(templates[1 - i % 2].format(e=f"E{i:03d}"))
    responses = []
    for style in ["The value is {v}.", "It is {v}.", "Recorded value: {v}.", "{v} is the value."]:
        for value in ["amber", "blue"]:
            responses.append(style.format(v=value))
    oracle = np.zeros((contexts, 8))
    initial = np.zeros_like(oracle)
    for i, y in enumerate(truth):
        for style, mass in enumerate(config["style_prior"]):
            oracle[i, 2 * style + y] = mass
            initial[i, 2 * style + y] = mass * (1 - config["initial_wrong_mass"])
            initial[i, 2 * style + 1 - y] = mass * config["initial_wrong_mass"]
    return {"truth": truth, "prompts": prompts, "heldout_prompts": heldout,
            "responses": responses, "oracle": oracle, "initial": initial}


def scheduled_events(data, config, generation):
    n = len(data["truth"])
    first_known = np.arange(n) < (n + 1) // 2
    wrong = np.arange(8)[None, :] % 2 != data["truth"][:, None]
    rare = np.broadcast_to((np.arange(8) // 2 == 3)[None], (n, 8)).astype(float)
    result = []
    if generation >= 1:
        score = -config["quality_penalty"] * wrong * first_known[:, None] - config["rare_penalty"] * rare
        result.append(("initial-audit", score, "controlled-independent-audit-A"))
    if generation >= config["revision_generation"]:
        result.append(("rare-style-calibration", config["rare_penalty"] * rare,
                       "controlled-independent-audit-B"))
    if generation >= config["new_fact_generation"]:
        result.append(("previously-unverified-records", -config["quality_penalty"] * wrong * (~first_known[:, None]),
                       "controlled-independent-oracle-C"))
    return result


def potential_at(data, config, generation):
    bank = EvidenceBank(data["initial"].shape)
    for ident, evidence, source in scheduled_events(data, config, generation):
        bank.add(ident, evidence, source)
    return bank


class CandidateDataset:
    def __init__(self, tokenizer, prompts, responses, max_tokens=256):
        self.tokenizer, self.prompts, self.responses = tokenizer, prompts, responses
        self.items = []
        for prompt in prompts:
            prefix = tokenizer.encode(prompt, add_special_tokens=False)
            if tokenizer.bos_token_id is not None:
                prefix = [tokenizer.bos_token_id] + prefix
            candidates = []
            for response in responses:
                suffix = tokenizer.encode(" " + response, add_special_tokens=False) + [tokenizer.eos_token_id]
                ids = prefix + suffix
                if len(ids) > max_tokens:
                    raise ValueError("Input exceeds configured maximum tokens; truncation is forbidden.")
                candidates.append((ids, len(prefix)))
            self.items.append(candidates)

    def batch(self, context_indices, device):
        items = [item for i in context_indices for item in self.items[int(i)]]
        length = max(len(ids) for ids, _ in items)
        ids = torch.full((len(items), length), self.tokenizer.pad_token_id, dtype=torch.long, device=device)
        mask = torch.zeros_like(ids)
        labels = torch.full_like(ids, -100)
        for j, (seq, prefix_length) in enumerate(items):
            ids[j, :len(seq)] = torch.tensor(seq, device=device)
            mask[j, :len(seq)] = 1
            labels[j, prefix_length:len(seq)] = ids[j, prefix_length:len(seq)]
        return ids, mask, labels


def candidate_scores(model, dataset, indices, device):
    ids, mask, labels = dataset.batch(indices, device)
    logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits[:, :-1].float()
    target = labels[:, 1:]
    valid = target != -100
    token_logp = logits.log_softmax(-1).gather(-1, target.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    scores = (token_logp * valid).sum(-1).reshape(len(indices), len(dataset.responses))
    return scores


@torch.no_grad()
def probabilities(model, dataset, batch_contexts, device):
    model.eval()
    scores = []
    for start in range(0, len(dataset.prompts), batch_contexts):
        indices = list(range(start, min(start + batch_contexts, len(dataset.prompts))))
        scores.append(candidate_scores(model, dataset, indices, device).cpu())
    scores = torch.cat(scores)
    return scores.softmax(-1).numpy().astype(np.float64), scores.logsumexp(-1).exp().numpy()


def fit(model, dataset, targets, steps, config, seed, device, objective="candidate_ce"):
    seed_torch(seed)
    generator = stable_rng(seed, "training-context-order")
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                 weight_decay=config["weight_decay"])
    model.train()
    losses, start = [], time.monotonic()
    target_tensor = torch.tensor(targets, dtype=torch.float32, device=device)
    for step in range(steps):
        idx = generator.choice(len(dataset.prompts), size=min(config["batch_contexts"], len(dataset.prompts)), replace=False)
        optimizer.zero_grad(set_to_none=True)
        scores = candidate_scores(model, dataset, idx, device)
        logp = scores if objective == "sequence_ce" else scores.log_softmax(-1)
        loss = -(target_tensor[idx] * logp).sum(-1).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite loss: run is invalid, not silently skipped.")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), config["max_grad_norm"], error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    del optimizer
    return {"steps": steps, "loss_last": losses[-1] if losses else None,
            "fit_seconds": time.monotonic() - start}


def metrics(p, mass, truth, baseline_rare=None):
    valid = np.arange(8)[None, :] % 2 == truth[:, None]
    quality = (p * valid).sum(-1)
    by_style = (p * valid).reshape(-1, 4, 2).sum(-1)
    cond = by_style / np.maximum(quality[:, None], 1e-30)
    rare = by_style[:, -1]
    entropy = -(cond * np.log(np.maximum(cond, 1e-30))).sum(-1)
    result = {"quality": float(quality.mean()), "valid_gini": float((1 - (cond * cond).sum(-1)).mean()),
              "valid_effective_modes": float(np.exp(entropy).mean()), "rare_valid_mass": float(rare.mean()),
              "restricted_candidate_mass": float(np.mean(mass)),
              "rare_retention": float(np.mean(rare / np.maximum(baseline_rare, 1e-12))) if baseline_rare is not None else 1.,
              "rare_coverage_half_baseline": float(np.mean(rare >= .5 * baseline_rare)) if baseline_rare is not None else 1.}
    return result, rare


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def save_checkpoint(path, payload):
    tmp = Path(str(path) + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


@torch.no_grad()
def open_audit(model, tokenizer, data, device, backend, contexts=4):
    model.eval()
    result = []
    for i, prompt in enumerate(data["heldout_prompts"][:contexts]):
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        if tokenizer.bos_token_id is not None:
            ids = [tokenizer.bos_token_id] + ids
        start = len(ids)
        for _ in range(24):
            x = torch.tensor([ids], dtype=torch.long, device=device)
            y = int(model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False).logits[0, -1].argmax())
            ids.append(y)
            if y == tokenizer.eos_token_id:
                break
        text = tokenizer.decode(ids[start:], skip_special_tokens=True)
        colors = set(re.findall(r"\b(?:amber|blue)\b", text.lower()))
        expected = ["amber", "blue"][data["truth"][i]]
        result.append({"context": i, "prompt": prompt, "completion": text,
                       "unambiguous_value_correct": len(colors) == 1 and expected in colors,
                       "note": "Descriptive greedy audit; not a natural-language quality benchmark."})
    return result


def run_neural(root, config_name="tiny_pilot.json", overrides=None):
    root = Path(root)
    config = json.loads((root / "config" / config_name).read_text())
    if overrides:
        config.update(overrides)
    if config["styles"] != 4:
        raise ValueError("This release supports exactly four semantic styles and two values.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and config["require_gpu"] and not config["allow_cpu_smoke"]:
        raise RuntimeError("Seleziona GPU T4 in Colab: Runtime > Cambia tipo di runtime > T4 GPU.")
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    backend = config["backend"]
    data = task(config)
    if backend == "hf":
        from huggingface_hub import HfApi
        from transformers import AutoTokenizer, AutoModelForCausalLM
        lock_path = root / "config" / ("model_lock_" + config["model_id"].replace("/", "__") + ".json")
        if lock_path.exists():
            revision = json.loads(lock_path.read_text())["commit"]
        else:
            revision = HfApi().model_info(config["model_id"]).sha
            atomic_json(lock_path, {"model_id": config["model_id"], "commit": revision})
        config["resolved_model_commit"] = revision
        tokenizer = AutoTokenizer.from_pretrained(config["model_id"], revision=revision,
                                                  cache_dir=str(root / "cache_hf"), trust_remote_code=False)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        def factory():
            model = AutoModelForCausalLM.from_pretrained(config["model_id"], revision=revision,
                     cache_dir=str(root / "cache_hf"), trust_remote_code=False,
                     torch_dtype=torch.float32, attn_implementation="eager")
            model.config.use_cache = False
            return model.to(device)
    elif backend == "tiny":
        tokenizer = WordTokenizer(data["prompts"] + data["heldout_prompts"] + data["responses"])
        def factory():
            return TinyCausalLM(len(tokenizer), config["model_dim"], config["layers"], config["heads"]).to(device)
    else:
        raise ValueError("Unknown backend")
    stage = "NB02_TINY" if backend == "tiny" else "NB03_SMOLLM2"
    path = run_directory(root, stage, config)
    if (path / "summary.json").exists():
        publish_summary(root, stage, path, json.loads((path / "summary.json").read_text()))
        return path
    train = CandidateDataset(tokenizer, data["prompts"], data["responses"], config.get("maximum_input_tokens", 256))
    heldout = CandidateDataset(tokenizer, data["heldout_prompts"], data["responses"], config.get("maximum_input_tokens", 256))
    atomic_json(path / "task.json", {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in data.items()})
    all_rows, base_qualities = [], []
    for seed in config["seeds"]:
        seed_torch(seed)
        base_path = path / f"base_seed_{seed}.pt"
        model = factory()
        if base_path.exists():
            payload = torch.load(base_path, map_location="cpu", weights_only=True)
            model.load_state_dict(payload["state"])
        else:
            print(f"{stage}: seed {seed}, calibrazione iniziale ({config['initial_steps']} step)", flush=True)
            fit(model, train, data["initial"], config["initial_steps"], config, seed, device,
                objective="sequence_ce")
            payload = {"state": cpu_state(model)}
            save_checkpoint(base_path, payload)
        base_state = payload["state"]
        pbase, base_mass = probabilities(model, train, config["batch_contexts"], device)
        base_metric, base_rare = metrics(pbase, base_mass, data["truth"])
        base_qualities.append(base_metric["quality"])
        for method in config["methods"]:
            marker = path / f"complete_{seed}_{method}.json"
            if marker.exists():
                all_rows.extend(json.loads(marker.read_text())["rows"])
                continue
            model.load_state_dict(base_state)
            checkpoint = path / f"active_{seed}_{method}.pt"
            rows, first_generation, cumulative_steps = [], 0, 0
            if checkpoint.exists():
                payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
                model.load_state_dict(payload["state"])
                rows = payload["rows"]
                first_generation = payload["generation"] + 1
                cumulative_steps = payload["cumulative_steps"]
            for generation in range(first_generation, config["generations"] + 1):
                started = time.monotonic()
                info = {"steps": 0, "loss_last": None, "fit_seconds": 0.0}
                bank = potential_at(data, config, generation)
                if generation:
                    previous = potential_at(data, config, generation - 1).potential
                    delta = bank.potential - previous
                    teacher, _ = probabilities(model, train, config["batch_contexts"], device)
                    rng = stable_rng(seed, "synthetic-corpus", method, generation)
                    skip = method == "frozen" or (method == "incremental_exact" and not np.any(delta))
                    if method == "oracle_replay":
                        target = sample_rows(data["oracle"], config["samples_per_context"], rng)
                    elif method == "fixed_reference":
                        target = tilt(pbase, bank.potential, config["beta"])
                    elif method == "incremental_exact":
                        target = tilt(teacher, delta, config["beta"])
                    elif method == "incremental_sampled":
                        target = tilt(sample_rows(teacher, config["samples_per_context"], rng), delta, config["beta"])
                    elif method == "repeated_filter":
                        target = tilt(sample_rows(teacher, config["samples_per_context"], rng), bank.potential, config["beta"])
                    elif method == "recursive":
                        target = sample_rows(teacher, config["samples_per_context"], rng)
                    elif method == "frozen":
                        target = teacher.copy()
                    else:
                        raise ValueError("Unknown method " + method)
                    np.savez_compressed(path / f"targets_{seed}_{method}_g{generation:02d}.npz",
                                        teacher=teacher, target=target, potential=bank.potential, delta=delta)
                    if not skip:
                        if not config["warm_start"]:
                            model.load_state_dict(base_state)
                        train_seed = int(stable_rng(seed, "optimizer", method, generation).integers(0, 2**31 - 1))
                        info = fit(model, train, target, config["generation_steps"], config, train_seed, device)
                cumulative_steps += info["steps"]
                for split, dataset in [("train_contexts", train), ("heldout_templates", heldout)]:
                    probs, mass = probabilities(model, dataset, config["batch_contexts"], device)
                    # Retention is relative to initial TRAIN prompts; reported only on that split.
                    m, _ = metrics(probs, mass, data["truth"], base_rare if split == "train_contexts" else None)
                    rows.append({"method": method, "seed": seed, "generation": generation,
                                 "split": split, "cumulative_training_steps": cumulative_steps,
                                 **info, **m, "wall_seconds_generation": time.monotonic() - started})
                    np.savez_compressed(path / f"predictions_{seed}_{method}_{split}_g{generation:02d}.npz", p=probs, candidate_mass=mass)
                if config["open_generation_audit"]:
                    atomic_json(path / f"audit_{seed}_{method}_g{generation:02d}.json",
                                open_audit(model, tokenizer, data, device, backend))
                save_checkpoint(checkpoint, {"state": cpu_state(model), "generation": generation,
                                            "cumulative_steps": cumulative_steps, "rows": rows})
                write_csv(path / f"metrics_{seed}_{method}.csv", rows)
                atomic_json(path / f"ledger_g{generation:02d}.json", bank.state())
                print(f"{stage}: seed={seed} metodo={method} generazione={generation}/{config['generations']} "
                      f"Q={rows[-2]['quality']:.3f} rare={rows[-2]['rare_valid_mass']:.4f}", flush=True)
            atomic_json(marker, {"rows": rows})
            if not config["save_generation_checkpoints"]:
                checkpoint.unlink(missing_ok=True)
            all_rows.extend(rows)
        del model, base_state, payload
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
    write_csv(path / "metrics.csv", all_rows)
    calibration_ok = min(base_qualities) >= config["minimum_initial_quality"]
    summary = {"status": "COMPLETE" if calibration_ok else "BASE_CALIBRATION_INADEQUATE",
               "evidence_level": "CONTROLLED_AUTOREGRESSIVE_CANDIDATE_BENCHMARK",
               "backend": backend, "device": device, "seeds": config["seeds"],
               "generations": config["generations"], "methods": config["methods"],
               "initial_quality_by_seed": base_qualities, "initial_quality_threshold": config["minimum_initial_quality"],
               "natural_language_generalization_established": False,
               "novelty_established": False,
               "next": "Esegui NB04 per analisi delle traiettorie; non modificare il protocollo per selezionare risultati favorevoli."}
    complete_run(path, summary)
    publish_summary(root, stage, path, summary)
    return path
