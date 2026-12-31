# GPT-2 reproduction

I wanted a way to tell whether I'd got the attention calculation right.
A model can produce plausible-looking output even when a matrix is the
wrong way round. So I loaded the same GPT-2 weights into two implementations
and compared the scores they gave every possible next token.

## Two experiments

| Check | What ran | Result |
| --- | --- | --- |
| GPT-2 parity | The same two 16-token inputs and pretrained weights in my implementation and the Hugging Face reference | 124,439,808 parameters. Largest absolute difference between logits was 0.0000763. |
| Training on a CPU | A 27,520-parameter character model trained on a [short fictional story](demo/story.txt) for 50 steps | Validation loss fell from 3.4766 to 2.3714. |

The training result is for the small model. The full-size model used
existing weights for the comparison. Neither check establishes how the
models would perform on a new task.

## Try it

[Download the project](https://github.com/TAMNER/gpt2-reproduction/archive/refs/heads/main.zip),
unzip it and open [demo/index.html](demo/index.html). Start at step zero
and watch the probabilities change as you move the slider. The page reads
the measurements recorded by the Python scripts and runs offline.

## Reproduce the small run

Use Python 3.12. These commands create a virtual environment on macOS or
Linux, run the tests and regenerate `demo/results.js`.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python train_toy.py --steps 50 --seed 1337
```

[model.py](model.py) contains the attention mask and transformer blocks.
The [training script](train_toy.py) splits the text into training and
validation sections. The tests include a check that changing a future token
can't change an earlier prediction.

## Compare with pretrained GPT-2

This optional check expects the [GPT-2 weights](https://huggingface.co/openai-community/gpt2)
to be in the local Hugging Face cache under `gpt2`. The script requests
local files only. CI runs the small tests without the weights.

```sh
python -m pip install -r requirements-check.txt
HF_HUB_OFFLINE=1 python check_parity.py
```

[check_parity.py](check_parity.py) transposes the projection weights where
the implementations store them differently. It compares the logits and
cross-entropy loss and writes `demo/parity.js`. Small numerical differences
can vary with the PyTorch build and hardware.

## How I built it

I followed Andrej Karpathy’s [GPT-2 lesson](https://github.com/karpathy/build-nanogpt).
I wrote the attention code, transformer block and part of the feed-forward
layer during the exercise. Claude Code helped finish the forward pass,
loss and training loop. Codex helped turn that work into this standalone
experiment, including the tests and browser view.

The [Sofia Sans fonts](demo/fonts/OFL.txt) use the SIL Open Font License.
