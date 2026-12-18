# ct2-conversion-hf-hub

Reproducible conversion of Hugging Face models to [CTranslate2](https://github.com/OpenNMT/CTranslate2) format, published to the [CTranslate2HQ](https://huggingface.co/CTranslate2HQ) organization.

## Usage

Dependencies are managed with [uv](https://docs.astral.sh/uv/).

```bash
uv sync
export HF_TOKEN=...                           # write access to CTranslate2HQ
uv run convert.py models.json                 # convert everything in the manifest
uv run convert.py models.json --upload        # convert and push to the Hub (skips repos that already exist)
uv run convert.py models.json --upload --reconvert   # redo existing repos: same pipeline, overwrites files and removes stale ones
uv run convert.py models.json --upload --reconvert --only google/translategemma-27b-it
```

`models.json` lists the source models, quantizations and card metadata. Tokenizer/processor files present in the source repo are copied automatically (add extras with `copy_files`) (`usage_file` points to a usage snippet; `$repo` is replaced by the Hub repo id). Model cards are rendered from `model_card.md.tmpl`. Output repos are named `CTranslate2HQ/<model>-ct2-<quantization>`.

## Evaluation
After every conversion, entries with an `eval` block in `models.json` are evaluated on the converted model (FLORES-200 devtest BLEU/chrF, first `samples` sentences, greedy decoding, always on CPU; see `ct2_eval.py`). The result is printed, saved as `out/<model>.eval.json` and added to the model card **before** the upload. Use `--skip-eval` to skip it.

## Notes
- Check the source model license allows redistribution of derivatives.
- Large models need a lot of RAM; GitHub-hosted runners may be too small.
