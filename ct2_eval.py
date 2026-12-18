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
    "tower": lambda t, s, g: [{"role": "user", "content": (
        f"Translate the following {LANG_NAMES[s]} source text to {LANG_NAMES[g]}:\n"
        f"{LANG_NAMES[s]}: {t}\n{LANG_NAMES[g]}: ")}],
    "marco": lambda t, s, g: [{"role": "user", "content": (
        f"Human: Please translate the following text into {LANG_NAMES[g]}: \n{t}")}],
}


def evaluate(model_dir, cfg, batch_size=16):
    """Run the eval described by a manifest entry's "eval" block against a converted model.

    Supported: {"type": "flores", "prompt": "translategemma"|"tower"|"marco", "src", "tgt",
    "samples"} -- BLEU/chrF on the first `samples` FLORES-200 devtest sentences, greedy decoding.
    """
    if cfg["type"] != "flores" or cfg["prompt"] not in PROMPTS:
        raise ValueError(f"unknown eval config: {cfg}")
    make_messages = PROMPTS[cfg["prompt"]]
    src_lang, tgt_lang, n = cfg["src"], cfg["tgt"], cfg.get("samples", 400)
    sources, refs = _flores(src_lang, tgt_lang, n)
    tok = transformers.AutoTokenizer.from_pretrained(model_dir)
    gen = ctranslate2.Generator(str(model_dir), device="auto", compute_type="auto")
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
        "bleu": round(sacrebleu.corpus_bleu(hyps, [refs]).score, 2),
        "chrf": round(sacrebleu.corpus_chrf(hyps, [refs]).score, 2),
    }
