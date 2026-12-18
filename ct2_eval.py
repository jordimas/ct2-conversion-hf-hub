"""Post-conversion evaluation of converted CTranslate2 models."""
import ctranslate2
import pandas as pd
import sacrebleu
import transformers
from huggingface_hub import hf_hub_download

FLORES = "haoranxu/FLORES-200"  # FLORES-200 devtest (1012 sentences) per language pair


def _flores(src, tgt, n):
    path = hf_hub_download(FLORES, f"{src}-{tgt}/test-00000-of-00001.parquet", repo_type="dataset")
    rows = pd.read_parquet(path)[:n][f"{src}-{tgt}"]
    return [r[src] for r in rows], [r[tgt] for r in rows]


LANG_NAMES = {"en": "English", "uk": "Ukrainian"}

# Prompt formats, each the one documented by the model family (same as in its usage snippet).
PROMPTS = {
    "translategemma": lambda t, s, g: [{"role": "user", "content": [
        {"type": "text", "source_lang_code": s, "target_lang_code": g, "text": t}]}],
    "gemma3": lambda t, s, g: [{"role": "user", "content": (
        f"Translate the following {LANG_NAMES[s]} text to {LANG_NAMES[g]}. "
        f"Output only the translation.\n\n{t}")}],
    "tower": lambda t, s, g: [{"role": "user", "content": (
        f"Translate the following {LANG_NAMES[s]} source text to {LANG_NAMES[g]}:\n"
        f"{LANG_NAMES[s]}: {t}\n{LANG_NAMES[g]}: ")}],
    "marco": lambda t, s, g: [{"role": "user", "content": (
        f"Human: Please translate the following text into {LANG_NAMES[g]}: \n{t}")}],
}


def evaluate(model_dir, cfg, batch_size=16):
    """Run the eval described by a manifest entry's "eval" block against a converted model.

    Supported: {"type": "flores", "prompt": "translategemma"|"gemma3"|"tower"|"marco", "src", "tgt",
    "samples"} -- BLEU/chrF on the first `samples` FLORES-200 devtest sentences, greedy decoding.
    """
    if cfg["type"] != "flores" or cfg["prompt"] not in PROMPTS:
        raise ValueError(f"unknown eval config: {cfg}")
    make_messages = PROMPTS[cfg["prompt"]]
    src_lang, tgt_lang, n = cfg["src"], cfg["tgt"], cfg.get("samples", 400)
    sources, refs = _flores(src_lang, tgt_lang, n)
    tok = transformers.AutoTokenizer.from_pretrained(model_dir)
    # Always CPU so scores are reproducible regardless of the machine (GPU runs differ numerically).
    compute_type = cfg.get("compute_type", "auto")
    gen = ctranslate2.Generator(str(model_dir), device="cpu", compute_type=compute_type)
    prompts = []
    for s in sources:
        text = tok.apply_chat_template(make_messages(s, src_lang, tgt_lang),
                                       tokenize=False, add_generation_prompt=True)
        prompts.append(tok.convert_ids_to_tokens(tok.encode(text, add_special_tokens=False)))
    hyps = []
    for i in range(0, len(prompts), batch_size):
        res = gen.generate_batch(prompts[i:i + batch_size], max_length=256, sampling_topk=1,
                                 include_prompt_in_result=False)
        hyps += [tok.decode(r.sequences_ids[0], skip_special_tokens=True).strip() for r in res]
    del gen
    return {
        "dataset": "FLORES-200 devtest", "pair": f"{src_lang}-{tgt_lang}", "samples": len(refs),
        "device": "cpu", "compute_type": compute_type,
        "bleu": round(sacrebleu.corpus_bleu(hyps, [refs]).score, 2),
        "chrf": round(sacrebleu.corpus_chrf(hyps, [refs]).score, 2),
    }


def evaluate_original(source, cfg, batch_size=16):
    """Same eval as evaluate(), but on the original Hugging Face model (bf16, transformers)."""
    import torch

    make_messages = PROMPTS[cfg["prompt"]]
    src_lang, tgt_lang, n = cfg["src"], cfg["tgt"], cfg.get("samples", 400)
    sources, refs = _flores(src_lang, tgt_lang, n)
    tok = transformers.AutoTokenizer.from_pretrained(source)
    tok.padding_side = "left"
    model = transformers.AutoModelForCausalLM.from_pretrained(source, dtype=torch.bfloat16).to("cpu").eval()
    hyps = []
    for i in range(0, len(sources), batch_size):
        texts = [tok.apply_chat_template(make_messages(s, src_lang, tgt_lang), tokenize=False,
                                         add_generation_prompt=True)
                 for s in sources[i:i + batch_size]]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=256, do_sample=False)
        hyps += [tok.decode(o[enc.input_ids.shape[1]:], skip_special_tokens=True).strip() for o in out]
    return {
        "dataset": "FLORES-200 devtest", "pair": f"{src_lang}-{tgt_lang}", "samples": len(refs),
        "bleu": round(sacrebleu.corpus_bleu(hyps, [refs]).score, 2),
        "chrf": round(sacrebleu.corpus_chrf(hyps, [refs]).score, 2),
    }


def _main():
    """python ct2_eval.py models.json [--only SOURCE ...]: evaluate the ORIGINAL models (baseline)."""
    import argparse
    import json
    from pathlib import Path

    from huggingface_hub import scan_cache_dir

    p = argparse.ArgumentParser(description=_main.__doc__)
    p.add_argument("manifest")
    p.add_argument("--only", action="append")
    p.add_argument("--output", default="out")
    args = p.parse_args()
    for entry in json.loads(Path(args.manifest).read_text())["models"]:
        if (args.only and entry["source"] not in args.only) or not entry.get("eval"):
            continue
        result = evaluate_original(entry["source"], entry["eval"])
        print(f"Baseline {entry['source']}: {result}", flush=True)
        Path(args.output).mkdir(exist_ok=True)
        (Path(args.output) / f"{entry['source'].split('/')[-1]}.baseline.json").write_text(
            json.dumps(result, indent=2))
        cache = scan_cache_dir()  # free disk: these models are tens of GB
        hashes = [r.commit_hash for repo in cache.repos if repo.repo_id == entry["source"]
                  for r in repo.revisions]
        if hashes:
            cache.delete_revisions(*hashes).execute()


if __name__ == "__main__":
    _main()
