"""Check absolute sequence scoring against the causal model's masked-label loss."""
from pathlib import Path
import json
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from tail_escrow import sequence_probabilities_hf
from smollm_adapter import MODEL, REV

ROOT = Path(__file__).resolve().parent

def main():
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REV, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REV, local_files_only=True, use_safetensors=True).eval()
    prefix = tokenizer.encode('The answer is', add_special_tokens=False)
    completions = [tokenizer.encode(s, add_special_tokens=False) + [tokenizer.eos_token_id]
                   for s in [' yes.', ' no.']]
    actual = sequence_probabilities_hf(model, prefix, completions)
    expected = []
    with torch.no_grad():
        for suffix in completions:
            ids = torch.tensor([prefix + suffix])
            labels = ids.clone()
            labels[:, :len(prefix)] = -100
            loss = model(input_ids=ids, labels=labels, use_cache=False).loss
            expected.append(float(np.exp(-float(loss) * len(suffix))))
    relative_error = float(np.max(np.abs(actual / np.asarray(expected) - 1)))
    assert relative_error < 1e-4
    result = {'model': MODEL, 'revision': REV, 'completion_events': 2,
              'termination': 'EOS', 'max_relative_error': relative_error,
              'absolute_probabilities': actual.tolist(),
              'masked_label_reference': expected, 'passed': True}
    target = ROOT/'analysis/sequence_probability_check.json'
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    main()
