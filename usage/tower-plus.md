```python
import ctranslate2, transformers
from huggingface_hub import snapshot_download

path = snapshot_download("$repo")
tokenizer = transformers.AutoTokenizer.from_pretrained(path)
generator = ctranslate2.Generator(path, device="auto", compute_type="auto")

text = "The weather is nice today, so we are going for a walk in the park."
messages = [{"role": "user", "content": f"Translate the following English source text to Ukrainian:\nEnglish: {text}\nUkrainian: "}]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
tokens = tokenizer.convert_ids_to_tokens(tokenizer.encode(prompt, add_special_tokens=False))

result = generator.generate_batch([tokens], max_length=256, sampling_topk=1, include_prompt_in_result=False)
print(tokenizer.decode(result[0].sequences_ids[0], skip_special_tokens=True).strip())
```
