# Book work

Read this first. Keep the shared model, datasets, checkpoints and implementation tests untouched. Read PLAN.md, the relevant source and any available README, ARCHITECTURE, TRAINING and EXPERIMENTS documents first. Never invent a run. Use TINY_LLM for external code, default ../mtg/tiny-llm, with this local implementation as fallback. Disable bytecode before imports.

Write one chapter at a time. Read notes/ first and never edit reader notes. Stop after Chapter 3 until asked. Keep later chapters as goals with a question, code map and navigation. Maintain the README checklist and appendices.

Use short English sentences. Vietnamese belongs only in Chapter 1. Order each lesson by question, intuition, math, hand calculation, scratch code, matching file and function, exercises and “You can now explain” checklist. Define symbols locally and add new ones to Chapter 1 and A. Add terms to B and source mappings to C.

Use English decimals and thousands separators. Use ln for natural logs. Use VS Code KaTeX with single dollar inline and double dollar block delimiters on separate lines. Use mid, lvert and lVert commands inside tables. Typeset vectors as math and shapes as code. Choose distinct axis sizes. Explain matrix notation slowly.

Compute and test numerical examples in code/chNN or cite EXPERIMENTS.md. Include runnable scripts, exercises and worked solutions. Use the shared Python 3.12 uv project only. Run each script, uv run pytest -q and npm run check after each chapter. Fix failures before continuing.
