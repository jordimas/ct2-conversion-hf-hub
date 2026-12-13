#!/usr/bin/env python3
"""Convert models listed in a JSON manifest to CTranslate2 and optionally upload them."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from string import Template

import ctranslate2
import transformers
from huggingface_hub import HfApi

ORG = "CTranslate2HQ"

TEMPLATE = Template(Path(__file__).with_name("model_card.md.tmpl").read_text())


def convert(entry, quant, out_root):
    name = f"{entry['source'].split('/')[-1]}-ct2-{quant}"
    out = out_root / name
    cmd = ["ct2-transformers-converter", "--model", entry["source"],
           "--output_dir", str(out), "--quantization", quant, "--force"]
    if entry.get("copy_files"):
        cmd += ["--copy_files", *entry["copy_files"]]
    subprocess.run(cmd, check=True)
    repo = f"{ORG}/{name}"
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
    )
    (out / "README.md").write_text(card)
    return name, out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("manifest")
    p.add_argument("--output", default="out")
    p.add_argument("--upload", action="store_true")
    args = p.parse_args()

    models = json.loads(Path(args.manifest).read_text())["models"]
    api = HfApi() if args.upload else None
    for entry in models:
        for quant in entry["quantizations"]:
            name, out = convert(entry, quant, Path(args.output))
            if api:
                repo = f"{ORG}/{name}"
                api.create_repo(repo, exist_ok=True)
                api.upload_folder(folder_path=str(out), repo_id=repo)
                print(f"Uploaded {repo}")


if __name__ == "__main__":
    sys.exit(main())
