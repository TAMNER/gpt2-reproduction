"""Train a small character model on the demo's fictional story and write measured checkpoints."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from model import GPT, GPTConfig


BLOCK_SIZE = 32
BATCH_SIZE = 4
PROMPT = "Mira found "


def run_experiment(text: str, steps: int = 50, seed: int = 1337) -> dict:
    if steps < 1:
        raise ValueError("steps must be at least 1")
    characters = sorted(set(text))
    if len(text) < BLOCK_SIZE * 2 or len(characters) < 2:
        raise ValueError(f"text must contain at least {BLOCK_SIZE * 2} characters and two distinct characters")
    if any(character not in characters for character in PROMPT):
        raise ValueError(f"training text must contain the demo prompt {PROMPT!r}")

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    encode = {character: index for index, character in enumerate(characters)}
    tokens = torch.tensor([encode[character] for character in text], dtype=torch.long)
    split = int(len(tokens) * 0.8)
    training = tokens[:split]
    validation = tokens[split:]
    if len(training) <= BLOCK_SIZE + 1 or len(validation) <= BLOCK_SIZE + 1:
        raise ValueError("text must leave at least one full block in both training and validation")

    config = GPTConfig(
        block_size=BLOCK_SIZE,
        vocab_size=len(characters),
        n_layer=2,
        n_head=2,
        n_embd=32,
    )
    model = GPT(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)

    def batch(source: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        starts = torch.randint(0, len(source) - BLOCK_SIZE - 1, (BATCH_SIZE,))
        inputs = torch.stack([source[start : start + BLOCK_SIZE] for start in starts])
        targets = torch.stack([source[start + 1 : start + BLOCK_SIZE + 1] for start in starts])
        return inputs, targets

    @torch.no_grad()
    def validation_loss() -> float:
        model.eval()
        start = 0
        stop = len(validation) - BLOCK_SIZE - 1
        losses = []
        for offset in range(start, stop, BLOCK_SIZE):
            inputs = validation[offset : offset + BLOCK_SIZE][None, :]
            targets = validation[offset + 1 : offset + BLOCK_SIZE + 1][None, :]
            _, loss = model(inputs, targets)
            losses.append(loss.item())
        model.train()
        return sum(losses) / len(losses)

    @torch.no_grad()
    def next_characters() -> list[dict[str, float | str]]:
        model.eval()
        prompt_tokens = torch.tensor([[encode[character] for character in PROMPT]], dtype=torch.long)
        probabilities = F.softmax(model(prompt_tokens)[0, -1], dim=-1)
        top_probabilities, top_ids = torch.topk(probabilities, 5)
        model.train()
        return [
            {"character": characters[index], "probability": float(probability)}
            for probability, index in zip(top_probabilities.tolist(), top_ids.tolist())
        ]

    checkpoints = []

    def record(step: int) -> None:
        checkpoints.append({
            "step": step,
            "validation_loss": validation_loss(),
            "next_characters": next_characters(),
        })

    record(0)
    for step in range(1, steps + 1):
        model.train()
        inputs, targets = batch(training)
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(inputs, targets)
        loss.backward()
        optimizer.step()
        record(step)

    return {
        "description": "Two-block character model trained on the fictional story in story.txt.",
        "prompt": PROMPT,
        "steps": steps,
        "seed": seed,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "training_characters": len(training),
        "validation_characters": len(validation),
        "checkpoints": checkpoints,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--output", type=Path, default=Path("demo/results.js"))
    args = parser.parse_args()
    text = Path("demo/story.txt").read_text(encoding="utf-8")
    result = run_experiment(text, steps=args.steps, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "globalThis.GPT2DemoResults = " + json.dumps(result, indent=2) + ";\n",
        encoding="utf-8",
    )
    print(f"wrote {args.output}; {result['parameter_count']:,} parameters; "
          f"validation loss {result['checkpoints'][0]['validation_loss']:.4f} → "
          f"{result['checkpoints'][-1]['validation_loss']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
