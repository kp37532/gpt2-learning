"""Record Hugging Face GPT-2 outputs to compare our C++ engine against.

Writes reference.json with, per prompt:
  - token ids from the HF tokenizer
  - logits for the next token (all 50257)
  - 20 greedy-decoded token ids

Run from cpu/tests:  uv run --project ../modelLoader python hf_reference.py
"""

import json

import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

PROMPTS = [
    "The quick brown fox jumps over the lazy dog.",
    "Once upon a time, in a small village,",
    "Hello, world! I'm testing GPT-2's tokenizer: 123 + 456 = 579.",
    "They've said we'll go, but it's late.\nTomorrow, then",
    "  leading spaces and    multiple   gaps",
]
GREEDY_TOKENS = 20

tok = GPT2TokenizerFast.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained("gpt2").eval()

cases = []
with torch.no_grad():
    for prompt in PROMPTS:
        ids = tok.encode(prompt)
        x = torch.tensor([ids])
        logits = model(x).logits[0, -1].tolist()
        out = model.generate(
            x,
            max_new_tokens=GREEDY_TOKENS,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
        greedy = out[0, len(ids):].tolist()
        cases.append(
            {"prompt": prompt, "ids": ids, "logits": logits, "greedy": greedy}
        )
        print(f"{prompt!r}\n  ids={ids}\n  greedy={tok.decode(greedy)!r}")

with open("reference.json", "w") as f:
    json.dump({"cases": cases}, f)
print("wrote reference.json")
