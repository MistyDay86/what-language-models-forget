import importlib.util
import unittest
import numpy as np


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch not installed")
class NeuralTests(unittest.TestCase):
    def setUp(self):
        import torch
        torch.set_num_threads(min(2, torch.get_num_threads()))

    def test_causality(self):
        import torch
        from autophagy.neural import TinyCausalLM
        torch.manual_seed(9)
        model = TinyCausalLM(12, dim=16, layers=1, heads=2).eval()
        a = torch.tensor([[1, 4, 5, 6]])
        b = torch.tensor([[1, 4, 5, 9]])
        with torch.no_grad():
            x, y = model(a).logits, model(b).logits
        self.assertTrue(torch.allclose(x[:, :3], y[:, :3], atol=1e-6))

    def test_generation_resume_reproduces_uninterrupted_predictions(self):
        import tempfile, shutil, json, io, contextlib
        from pathlib import Path
        from unittest.mock import patch
        import autophagy.neural as neural
        project = Path(__file__).resolve().parents[1]
        overrides = {"methods":["recursive"], "generations":3, "initial_steps":5,
                     "generation_steps":2, "contexts":4, "seeds":[71],
                     "require_gpu":False, "allow_cpu_smoke":True, "open_generation_audit":False,
                     "minimum_initial_quality":0.0}
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp)/"a", Path(tmp)/"b"
            for root in [a,b]:
                shutil.copytree(project/"config",root/"config")
                shutil.copytree(project/"autophagy",root/"autophagy",ignore=shutil.ignore_patterns('__pycache__'))
            with contextlib.redirect_stdout(io.StringIO()):
                run_a = neural.run_neural(a, "tiny_smoke.json", overrides)
                original_fit = neural.fit
                calls = [0]
                def interrupted(*args, **kwargs):
                    calls[0] += 1
                    if calls[0] == 3:
                        raise RuntimeError("simulated disconnect inside generation 2")
                    return original_fit(*args, **kwargs)
                with patch.object(neural,"fit",interrupted):
                    with self.assertRaisesRegex(RuntimeError,"simulated disconnect"):
                        neural.run_neural(b,"tiny_smoke.json",overrides)
                run_b = neural.run_neural(b,"tiny_smoke.json",overrides)
                with patch.object(neural,"fit",side_effect=AssertionError("completed work repeated")):
                    neural.run_neural(b,"tiny_smoke.json",overrides)
            filename = 'predictions_71_recursive_train_contexts_g03.npz'
            self.assertTrue(np.array_equal(np.load(run_a/filename)['p'],np.load(run_b/filename)['p']))

    def test_candidate_probability_is_sequence_probability(self):
        import torch
        from autophagy.neural import WordTokenizer, CandidateDataset, TinyCausalLM, candidate_scores
        texts = ["Question E00 Answer:", "It is amber.", "It is blue."]
        tok = WordTokenizer(texts)
        model = TinyCausalLM(len(tok), dim=16, layers=1, heads=2).eval()
        ds = CandidateDataset(tok, [texts[0]], texts[1:])
        scores = candidate_scores(model, ds, [0], "cpu")
        manual = []
        for ids, prefix in ds.items[0]:
            x = torch.tensor([ids])
            logp = model(x).logits.log_softmax(-1)
            manual.append(sum(logp[0, j-1, ids[j]] for j in range(prefix, len(ids))))
        self.assertTrue(torch.allclose(scores[0], torch.stack(manual), atol=1e-5))
        self.assertLessEqual(float(scores.exp().sum().detach()), 1.00001)

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "Transformers not installed")
    def test_hf_llama_adapter_without_download(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM
        from autophagy.neural import WordTokenizer, CandidateDataset, candidate_scores
        texts = ["Question E00 Answer:", "It is amber.", "It is blue."]
        tok = WordTokenizer(texts)
        cfg = LlamaConfig(vocab_size=len(tok), hidden_size=16, intermediate_size=32,
                          num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2)
        model = LlamaForCausalLM(cfg)
        ds = CandidateDataset(tok, [texts[0]], texts[1:])
        scores = candidate_scores(model, ds, [0], "cpu")
        scores.log_softmax(-1).sum().backward()
        self.assertTrue(torch.isfinite(scores).all())
        self.assertTrue(any(p.grad is not None for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()
