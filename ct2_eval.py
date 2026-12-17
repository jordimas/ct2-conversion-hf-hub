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


def _translategemma_messages(text, src, tgt):
    return [{"role": "user", "content": [{"type": "text", "source_lang_code": src,
                                          "target_lang_code": tgt, "text": text}]}]


def evaluate(model_dir, cfg, batch_size=16):
    """Run the eval described by a manifest entry's "eval" block against a converted model.

    Supported types: "flores-translategemma" (BLEU/chrF on the first `samples` FLORES-200
    devtest sentences, greedy decoding, TranslateGemma chat prompt).
    """
    if cfg["type"] != "flores-translategemma":
        raise ValueError(f"unknown eval type: {cfg['type']}")
    src_lang, tgt_lang, n = cfg["src"], cfg["tgt"], cfg.get("samples", 400)
    sources, refs = _flores(src_lang, tgt_lang, n)
    tok = transformers.AutoTokenizer.from_pretrained(model_dir)
    gen = ctranslate2.Generator(str(model_dir), device="auto", compute_type="auto")
    prompts = []
    for s in sources:
        text = tok.apply_chat_template(_translategemma_messages(s, src_lang, tgt_lang),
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
