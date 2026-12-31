"""Compare this implementation with GPT-2 weights already present in the local cache."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import GPT2LMHeadModel

from model import GPT, GPTConfig


TRANSPOSE_WEIGHTS = (
    "attn.c_attn.weight",
    "attn.c_proj.weight",
    "mlp.c_fc.weight",
    "mlp.c_proj.weight",
)
IGNORED_SUFFIXES = (".attn.bias", ".attn.masked_bias")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("demo/parity.js"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(0)
    reference = GPT2LMHeadModel.from_pretrained("gpt2", local_files_only=True).eval()
    model = GPT(GPTConfig()).eval()

    reference_state = {
        name: value
        for name, value in reference.state_dict().items()
        if not name.endswith(IGNORED_SUFFIXES)
    }
    model_state = {
        name: value
        for name, value in model.state_dict().items()
        if not name.endswith(IGNORED_SUFFIXES)
    }
    if model_state.keys() != reference_state.keys():
        missing = sorted(reference_state.keys() - model_state.keys())
        extra = sorted(model_state.keys() - reference_state.keys())
        raise SystemExit(f"state dictionary keys differ: missing={missing[:4]} extra={extra[:4]}")

    with torch.no_grad():
        for name, value in reference_state.items():
            model_state[name].copy_(value.t() if name.endswith(TRANSPOSE_WEIGHTS) else value)

    sequence = torch.arange(16, dtype=torch.long)
    tokens = torch.stack((sequence, sequence.flip(0)))
    with torch.no_grad():
        expected = reference(tokens).logits
        actual = model(tokens)
        targets = torch.roll(tokens, -1, dims=1)
        expected_loss = F.cross_entropy(expected.reshape(-1, expected.size(-1)), targets.reshape(-1))
        _, actual_loss = model(tokens, targets)

    max_error = (actual - expected).abs().max().item()
    loss_error = abs(actual_loss.item() - expected_loss.item())
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    result = {
        "parameters": parameter_count,
        "max_logit_error": max_error,
        "measured_loss": actual_loss.item(),
        "reference_loss": expected_loss.item(),
        "loss_error": loss_error,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "globalThis.GPT2Parity = " + json.dumps(result, indent=2) + ";\n",
        encoding="utf-8",
    )
    print(f"parameters: {parameter_count:,}")
    print(f"maximum logit error: {max_error:.2e}")
    print(f"loss: {actual_loss.item():.6f} (reference {expected_loss.item():.6f})")
    print(f"wrote {args.output}")
    passed = parameter_count == 124_439_808 and max_error < 1e-3 and loss_error < 1e-3
    print("parity:", "PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
