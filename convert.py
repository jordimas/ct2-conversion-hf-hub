#!/usr/bin/env python3
"""Convert models listed in a JSON manifest to CTranslate2 and optionally upload them."""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from string import Template

import ctranslate2
import transformers
from huggingface_hub import HfApi

from ct2_eval import evaluate

ORG = "CTranslate2HQ"

TEMPLATE = Template(Path(__file__).with_name("model_card.md.tmpl").read_text())


# Tokenizer/processor files copied next to the model whenever the source repo has them,
# so converted repos work with AutoTokenizer/AutoProcessor. Entries can add more via "copy_files".
DEFAULT_COPY_FILES = [
    "added_tokens.json", "chat_template.jinja", "chat_template.json", "generation_config.json",
    "merges.txt", "normalizer.json", "preprocessor_config.json", "processor_config.json",
    "special_tokens_map.json", "spiece.model", "tokenizer.json", "tokenizer.model",
    "tokenizer_config.json", "vocab.json", "vocab.txt",
]


def files_to_copy(entry):
    available = set(HfApi().list_repo_files(entry["source"]))
    wanted = [*DEFAULT_COPY_FILES, *entry.get("copy_files", [])]
    return [f for f in dict.fromkeys(wanted) if f in available]


def repo_name(entry, quant):
    # "repo_name" overrides the default <model>-ct2-<quantization> (for pre-existing repos)
    return entry.get("repo_name") or f"{entry['source'].split('/')[-1]}-ct2-{quant}"


def convert(entry, quant, out_root, skip_eval=False):
    name = repo_name(entry, quant)
    out = out_root / name
    cmd = ["ct2-transformers-converter", "--model", entry["source"],
           "--output_dir", str(out), "--quantization", quant, "--force"]
    copy_files = files_to_copy(entry)
    if copy_files:
        cmd += ["--copy_files", *copy_files]
    subprocess.run(cmd, check=True)
    repo = f"{ORG}/{name}"
    evaluation = ""
    if entry.get("eval") and not skip_eval:
        result = evaluate(out, entry["eval"])
        print(f"Eval {name}: {result}")
        (out_root / f"{name}.eval.json").write_text(json.dumps(result, indent=2))
        evaluation = (f"\n## Evaluation\n\n{result['dataset']}, {result['pair']}, first "
                      f"{result['samples']} sentences, greedy decoding, on CPU ({result['compute_type']}): "
                      f"BLEU {result['bleu']}, chrF {result['chrf']}.\n")
    usage_file = entry.get("usage_file")
    usage = Path(usage_file).read_text() if usage_file else "See the original model card."
    usage = Template(usage).safe_substitute(repo=repo)
    card = TEMPLATE.safe_substitute(
        license=entry["license"],
        source=entry["source"],
        pipeline_tag=entry["pipeline_tag"],
        language=json.dumps(entry.get("language", ["multilingual"])),
        tags="\n".join(f"  - {t}" for t in ["ctranslate2", *entry.get("tags", [])]),
        title=entry.get("title", entry["source"].split("/")[-1]),
        quantization=quant,
        notes=entry.get("notes", ""),
        version=ctranslate2.__version__,
        transformers_version=transformers.__version__,
        usage=usage.strip(),
        command=" ".join(cmd),
        evaluation=evaluation,
    )
    (out / "README.md").write_text(card)
    return name, out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("manifest")
    p.add_argument("--output", default="out")
    p.add_argument("--upload", action="store_true")
    p.add_argument("--reconvert", action="store_true",
                   help="reconvert and overwrite models that already exist on the Hub "
                        "(by default, existing repos are skipped when uploading)")
    p.add_argument("--skip-eval", action="store_true",
                   help="do not run the post-conversion evaluation (runs by default for entries with an \"eval\" block)")
    p.add_argument("--only", action="append", metavar="SOURCE",
                   help="only process this source model (e.g. google/translategemma-27b-it); repeatable")
    args = p.parse_args()

    models = json.loads(Path(args.manifest).read_text())["models"]
    api = HfApi() if args.upload else None
    if args.only:
        models = [m for m in models if m["source"] in args.only]
        unknown = set(args.only) - {m["source"] for m in models}
        if unknown:
            p.error(f"not in manifest: {', '.join(sorted(unknown))}")
    for entry in models:
        for quant in entry["quantizations"]:
            repo = f"{ORG}/{repo_name(entry, quant)}"
            if api and not args.reconvert and api.repo_exists(repo):
                print(f"Skipping {repo} (exists; use --reconvert to overwrite)")
                continue
            name, out = convert(entry, quant, Path(args.output), args.skip_eval)
            if api:
                api.create_repo(repo, exist_ok=True)
                # Same process as a new model; on reconvert, also drop stale remote
                # files (in the same commit) so the repo mirrors the fresh output.
                stale = []
                if args.reconvert:
                    new = {f.relative_to(out).as_posix() for f in out.rglob("*") if f.is_file()}
                    stale = [f for f in api.list_repo_files(repo)
                             if f not in new and f != ".gitattributes"]
                api.upload_folder(folder_path=str(out), repo_id=repo,
                                  delete_patterns=stale or None,
                                  commit_message="Reconvert model" if args.reconvert else None)
                print(f"Uploaded {repo}")
                shutil.rmtree(out)  # converted models are tens of GB; keep disk free


if __name__ == "__main__":
    sys.exit(main())
