import torch 
import torch.nn as nn
import torch.nn.functional as F





def compute_logprobs(logits, input_ids, response_mask):
    
    """
    Compute log probabilities.
    """
    
    ## Step-1:-Labels are inputs shifted 
    labels = input_ids[:, 1:].clone()
    
    
    # Step-2:- Truncate logits to match the labels num_tokens
    logits = logits[:, :-1, :]
    
    ## Step-3: - Log Softmax and then Gather
    log_probs = F.log_softmax(logits, dim=-1)
    
    # Gather the log probabilities for the actual labels
    target_logprobs = log_probs.gather(
        dim=-1,
        index=labels.unsqueeze(-1)
    ).squeeze(-1)
    
    if response_mask is not None:
        # Apply the mask to filter out padding tokens
        selected_log_probs = target_logprobs * response_mask[:, 1:]
        assert response_mask.shape == target_logprobs.shape
        assert response_mask.any(dim=-1).all()

        
        # Calculate the average log probability excluding padding tokens
        # This averages over the tokens, so the shape is (batch_size,)
        avg_log_prob = selected_log_probs.sum(-1) / response_mask.sum(-1)        
        return avg_log_prob

    else:
        return target_logprobs.mean(-1)
    




def compute_dpo_loss(model_chosen_logprobs, 
                    model_rejected_logprobs,
                    reference_chosen_logprobs, 
                    reference_rejected_logprobs,
                    beta=0.1):
    
    """
    Compute the DPO loss for a batch of policy and reference model log probabilities.    
    """
    
    
    model_log_ratios = model_chosen_logprobs -model_rejected_logprobs
    
    reference_log_ratios = reference_chosen_logprobs - reference_rejected_logprobs
    logits = model_log_ratios - reference_log_ratios
    
    # DPO (Eq. 7 of https://arxiv.org/pdf/2305.18290.pdf)
    loss = -F.logsigmoid(beta * logits)
    
    chosen_rewards = (beta *(model_chosen_logprobs - reference_chosen_logprobs)).detach()
    rejected_rewards = (beta * (model_rejected_logprobs - reference_rejected_logprobs)).detach()

    # .mean() to average over the samples in the batch
    return loss.mean(), chosen_rewards.mean(), rejected_rewards.mean()

    
    


def compute_dpo_loss_batch(batch, policy_model, reference_model, beta):
    """Compute the DPO loss on an input batch"""
    
    # where policy_model(batch["chosen"]) are the logits
    policy_chosen_log_probas = compute_logprobs(
        logits=policy_model(batch["chosen"]),
        input_ids=batch["chosen"],
        response_mask=batch["chosen_mask"]
    )
    policy_rejected_log_probas = compute_logprobs(
        logits=policy_model(batch["rejected"]),
        input_ids=batch["rejected"],
        response_mask=batch["rejected_mask"]
    )
    
    with torch.no_grad():
        ref_chosen_log_probas = compute_logprobs(
                logits=reference_model(batch["chosen"]),
                input_ids=batch["chosen"],
                response_mask=batch["chosen_mask"]
            )
        ref_rejected_log_probas = compute_logprobs(
            logits=reference_model(batch["rejected"]),
            input_ids=batch["rejected"],
            response_mask=batch["rejected_mask"]
        )
    
    loss, chosen_rewards, rejected_rewards = compute_dpo_loss(
        model_chosen_logprobs=policy_chosen_log_probas,
        model_rejected_logprobs=policy_rejected_log_probas,
        reference_chosen_logprobs=ref_chosen_log_probas,
        reference_rejected_logprobs=ref_rejected_log_probas,
        beta=beta
    )
    
    return loss, chosen_rewards, rejected_rewards