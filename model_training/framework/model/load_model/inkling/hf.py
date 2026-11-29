
import torch


def build_inputs(processor, model, image, question, cfg):
    image = image.convert("RGB")
    image.thumbnail((cfg.max_image_size, cfg.max_image_size))
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": question + "\nAnswer with only a number."}
    ]}]
    prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False,
        reasoning_effort="none"
    )
    prompt += (
        "<|message_model|>"
        "<|content_thinking|><|end_message|>"
        "<|message_model|><|content_text|>ANSWER:"
    )
    return processor(text=[prompt], images=[image], return_tensors="pt").to(
        model.device, dtype=torch.bfloat16
    )
    
    
    
@torch.inference_mode()
def infer_depth(model, processor, inputs, R, cfg):
    set_loops(model, R, cfg)
    states = []
    layer = model.model.language_model.layers[cfg.core_end_layer]

    def hook(module, args, output):
        h = output[0] if isinstance(output, tuple) else output
        if h.shape[1] > 1:
            states.append(h[0, -1].detach().float().cpu().clone())

    handle = layer.register_forward_hook(hook)
    try:
        output = model.generate(
            **inputs, max_new_tokens=cfg.max_new_tokens,
            do_sample=False, use_cache=True,
            return_dict_in_generate=True, output_logits=True
        )
    finally:
        handle.remove()
    if len(states) != R:
        raise RuntimeError(f"Expected {R} prefill states; observed {len(states)}")
    generated = output.sequences[:, inputs["input_ids"].shape[1]:]
    raw = processor.batch_decode(generated, skip_special_tokens=False)[0]
    logits = output.logits[0][0].float().cpu()
    probs = logits.softmax(dim=-1)
    entropy = torch.special.entr(probs).sum().item()
    if not torch.isfinite(probs).all() or not np.isfinite(entropy):
        raise RuntimeError("Non-finite output probabilities")
    delta = ((states[-1] - states[-2]).norm() /
             states[-2].norm().clamp_min(1e-8)).item() if R > 1 else 0.0
    return dict(R=R, h_last=states[-1], delta_norm=delta,
                entropy=entropy, top1_prob=probs.max().item(), raw_output=raw), states
    
    
def set_loops(model, R, cfg):
    assert 1 <= R <= cfg.max_loops
    model.config.text_config.loop_num_passes = R
    model.model.language_model.config.loop_num_passes = R