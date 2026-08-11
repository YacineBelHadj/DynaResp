# Interactive Marimo tour

[`dynaresp_explorer.py`](dynaresp_explorer.py) is a standalone, reactive tour of
the complete DynaResp workflow. It declares its own dependencies for Molab and
uses the tagged `v0.2.0` package source, so the shared notebook is reproducible.

[Open the DynaResp explorer in Molab](https://molab.marimo.io/github/YacineBelHadj/DynaResp/blob/main/examples/marimo/dynaresp_explorer.py)

To edit it against the current local checkout instead:

```bash
uv sync --group notebooks
uv run --group notebooks marimo edit \
  examples/marimo/dynaresp_explorer.py --no-sandbox
```

Validate and execute it non-interactively with:

```bash
uv run --group notebooks marimo check --strict \
  examples/marimo/dynaresp_explorer.py
uv run --group notebooks marimo export html \
  examples/marimo/dynaresp_explorer.py \
  --no-sandbox \
  --output dynaresp-explorer.html
```
