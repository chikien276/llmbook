# llmbook

Learn to explain tiny-llm from its Python source and predict what a change will do. Start with high-school algebra. Work on paper before running each example. Then change one input and explain the result. Keep questions in [notes](notes/README.md).

## Running the lessons

From the repository root with Python 3.12 managed by uv and VS Code installed, run the following commands.

```powershell
uv sync
npm install
uv run python code/ch00/lesson.py
uv run python code/ch00/trace.py
uv run pytest -q
npm run check
```

Replace `ch00` in the lesson command with the chapter folder. Use `uv run pytest -q code` for book tests alone. Pass individual Markdown paths after `npm run check --`. Set `VSCODE_APP` to the installation or its `resources/app` folder if needed.

The trace needs the local TinyStories tokenizer. Set `TINY_LLM` to select a compatible checkout. Otherwise it tries `../mtg/tiny-llm` and falls back to this repo. Without weights the trace explicitly uses random initialization. To trace a trained model, supply matching files with `--config configs/model_5m.yaml --weights PATH` and optionally `--tokenizer PATH`. Use a safetensors state dict or PyTorch state dict (raw or under `model`). No trained results are assumed.

For the local training run, compare the untrained trace with the best saved checkpoint once it exists.

```powershell
uv run python code/ch00/trace.py --weights checkpoints/model_5m/best.pt
```

Use `best.pt` for inference. The resume file `latest.pt` also stores random generator state and is outside the trace's weights-only format.

## Reading order

Checks mark complete lessons.

### I · Foundations

- [x] [0. The whole machine](book/00.md)
- [x] [1. Reading the math](book/01.md)
- [x] [2. Vectors, matrices and shapes](book/02.md)
- [x] [3. Probability and information](book/03.md)
- [ ] [4. Derivatives and backprop](book/04.md) (goals only)
- [ ] [5. A first neural language model](book/05.md) (goals only)

### II · The model

- [ ] [6. Tokenization](book/06.md) (goals only)
- [ ] [7. Embeddings and the output head](book/07.md) (goals only)
- [ ] [8. Attention](book/08.md) (goals only)
- [ ] [9. Position and RoPE](book/09.md) (goals only)
- [ ] [10. The full block](book/10.md) (goals only)

### III · Training

- [ ] [11. The data pipeline](book/11.md) (goals only)
- [ ] [12. Optimization](book/12.md) (goals only)
- [ ] [13. The training loop](book/13.md) (goals only)
- [ ] [14. Reading experiments](book/14.md) (goals only)

### IV · Using it and going further

- [ ] [15. Generation](book/15.md) (goals only)
- [ ] [16. Beyond tiny-llm](book/16.md) (goals only)

[Symbols](book/A-symbols.md) · [Glossary](book/B-glossary.md) · [Source guide](book/C-source.md)
