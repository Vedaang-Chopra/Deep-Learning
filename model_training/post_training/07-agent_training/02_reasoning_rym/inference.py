import torch


def build_prompt(sample):
    numbers = sample["metadata"]["numbers"]
    target = sample["metadata"]["target"]

    return f"""
Use the numbers {numbers} exactly once to reach {target}.

Rules:
- Only use +, -, *, / and parentheses.
- Only binary arithmetic operations are allowed.
- Reason concisely.
- Return your final expression inside <answer></answer>.
- Do not include an equals sign inside the answer tags.
""".strip()


@torch.inference_mode()
def generate_rollouts(model, tokenizer, sample, DEVICE, n=8):

    messages = [{"role": "user", "content": build_prompt(sample)}]

    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(DEVICE)

    outputs = model.generate(
        **inputs, max_new_tokens=1024, do_sample=True, temperature=0.8,
        top_p=1.0, top_k=0,
        num_return_sequences=n, pad_token_id=tokenizer.pad_token_id)

    generated = outputs[:, inputs.input_ids.shape[1]:]
    responses = tokenizer.batch_decode( generated, skip_special_tokens=True)

    eos_ids = model.generation_config.eos_token_id
    eos_ids = {eos_ids} if isinstance(eos_ids, int) else set(eos_ids or [])

    lengths = []
    for row in generated.tolist():
        length = next((i + 1 for i, token in enumerate(row) if token in eos_ids), len(row))
        lengths.append(length)
    return responses, lengths