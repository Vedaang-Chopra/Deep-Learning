### Inference Time Scaling 
'''
Test Time Scaling. 
More tokens more accuracy.
'''


import torch



def extract_loss_logits(model_output):
    """Normalize local GPT and Hugging Face outputs to ``(loss, logits)``."""
    loss = getattr(model_output, "loss", None)
    logits = getattr(model_output, "logits", None)

    if isinstance(model_output, dict):
        loss = model_output.get("loss", loss)
        logits = model_output.get("logits", logits)
    
    elif torch.is_tensor(model_output):
        logits = model_output
    elif isinstance(model_output, (tuple, list)):
        # The local model returns (loss, logits). Hugging Face tuple mode
        # returns logits first without labels, and loss then logits with labels.
        for value in model_output:
            if torch.is_tensor(value):
                if value.ndim == 3 and logits is None:
                    logits = value
                elif value.ndim == 0 and loss is None:
                    loss = value

    if logits is None or not torch.is_tensor(logits) or logits.ndim != 3:
        raise TypeError(
            "Expected model output to contain rank-3 logits as `.logits`, "
            "a `logits` mapping entry, or a tensor in its output tuple."
        )

    return loss, logits


def generate_prob(token_input, context_len, model):
    ## Cropping for context Length
    idx_cropped = token_input[:, -context_len:]
    with torch.no_grad():
        _, logits = extract_loss_logits(model(idx_cropped))
    ## Focus only on the last time step
    ## (Batch, n_tokens, vocab_size) -> (batch, vocab_size)
    logits = logits[:, -1, :]
    
    probs = torch.softmax(logits, dim=-1)
    return probs

def gen_argmax(model, input_batch, max_new_tokens, context_len):
    
    for _ in range(max_new_tokens):
        probs = generate_prob(input_batch, context_len, model)    
        next_token = torch.argmax(probs, dim=-1, keepdim = True)    
        input_batch = torch.cat((input_batch, next_token), dim=1)
        
    return input_batch


def gen_sample(model, input_batch, max_new_tokens, context_len):
    
    for _ in range(max_new_tokens):
            probs = generate_prob(input_batch, context_len, model)    
            topk_probs , topk_indices = torch.topk(probs, min(50, probs.size(-1)), dim=-1)
            next_token = torch.multinomial(topk_probs, num_samples = 1)
            xcol = torch.gather(topk_indices, -1, next_token)
            input_batch = torch.cat((input_batch, xcol), dim=1)
    return input_batch




@torch.inference_mode()
def generate_hf_rollout(model, tokenizer, sample, content, DEVICE, n=8):

    messages = [{"role": "user", "content": content}]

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