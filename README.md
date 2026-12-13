# ct2-conversion-hf-hub

Reproducible conversion of Hugging Face models to [CTranslate2](https://github.com/OpenNMT/CTranslate2) format, published to the [CTranslate2HQ](https://huggingface.co/CTranslate2HQ) organization.

## Usage

Dependencies are managed with [uv](https://docs.astral.sh/uv/).

```bash
uv sync
export HF_TOKEN=...                           # write access to CTranslate2HQ
uv run convert.py models.json                 # convert everything in the manifest
uv run convert.py models.json --upload        # convert and push to the Hub
```

`models.json` lists the source models, quantizations and card metadata (`usage_file` points to a usage snippet; `$repo` is replaced by the Hub repo id). Model cards are rendered from `model_card.md.tmpl`. Output repos are named `CTranslate2HQ/<model>-ct2-<quantization>`.

## Notes
- Check the source model license allows redistribution of derivatives.
- Large models need a lot of RAM; GitHub-hosted runners may be too small.
