### Post-Training

Pretraining -> Is bulk of training

Model is trained on particular task, Faster and Cheaper

SFT -> Supervised Finetuning (Train model on Label Prompt-Response pairs) -> Hoping models to follow instructions
New behaviors or changes
DPO -> Direct preference Option -> Show Exact example for good and bad, it moves away from bad (Contrastive Learning)



Online Reinforcement learning -> Using a reward model so that model adapts
GRPO, PPO -> Algorithm 
Human labels act as this, Math problems or Coding Problems






Basic Post-Training Concepts
1. Initally the model has random weights and then we pre-train it on text data
2. Post-Training works on top of base-pretrained model; We get instruct or chat model from this. 
3. Continual Post Training -> Customised models, enhance a behviour, example for coding, or math





### DPO 

Dataset engineering for LLM training has four major areas: **data quality, data composition, tokenization, and efficient batching.**

## **1. Batching and computational efficiency**

| Technique             | Purpose                                                                            |
| --------------------- | ---------------------------------------------------------------------------------- |
| Static padding        | Pad all sequences to a fixed length.                                               |
| Dynamic padding       | Pad only to the longest sequence in a batch.                                       |
| Length bucketing      | Group similar-length sequences to reduce padding.                                  |
| Token-based batching  | Use a fixed token budget instead of a fixed sample count.                          |
| Sequence packing      | Combine multiple short sequences into one context window.                          |
| Padding-free batching | Flatten sequences with appropriate attention boundaries.                           |
| Dynamic batch sizing  | Use smaller batches for longer sequences and larger batches for shorter sequences. |

## **2. Tokenization and sequence preparation**

| Technique            | Purpose                                             |
| -------------------- | --------------------------------------------------- |
| Chat templating      | Match the model's expected conversation format.     |
| Completion masking   | Exclude prompt tokens from direct loss calculation. |
| Attention masking    | Prevent attention to padding tokens.                |
| Truncation           | Control maximum sequence length.                    |
| EOS handling         | Teach the model when to terminate generation.       |
| Pre-tokenization     | Avoid repeated tokenization during training.        |
| Tokenization caching | Store processed tokens for subsequent experiments.  |

## **3. Data quality and filtering**

| Technique                   | Purpose                                            |
| --------------------------- | -------------------------------------------------- |
| Deduplication               | Remove identical or near-identical samples.        |
| Quality filtering           | Remove incorrect or low-quality responses.         |
| Length filtering            | Remove excessively short or long samples.          |
| Data decontamination        | Prevent training and evaluation leakage.           |
| Preference consistency      | Verify that chosen responses are actually better.  |
| Hard negative mining        | Select plausible but incorrect rejected responses. |
| Preference margin filtering | Remove pairs with weak or ambiguous preferences.   |

## **4. Data composition and sampling**

| Technique            | Purpose                                                            |
| -------------------- | ------------------------------------------------------------------ |
| Random sampling      | Reduce ordering bias.                                              |
| Stratified sampling  | Maintain representation across categories.                         |
| Weighted sampling    | Increase exposure to important examples.                           |
| Curriculum learning  | Progress from easier to harder examples.                           |
| Data mixing          | Combine datasets with controlled proportions.                      |
| Importance sampling  | Correct for differences between sampling and target distributions. |
| Difficulty balancing | Maintain a useful distribution of easy and hard examples.          |

## **5. What we should implement for our DPO framework**

| Priority | Technique                            | Status       |
| -------- | ------------------------------------ | ------------ |
| P0       | Chat templating                      | Done         |
| P0       | Pre-tokenization                     | Done         |
| P0       | Dynamic padding                      | Done         |
| P0       | Attention and completion masking     | Done         |
| P0       | Length bucketing                     | Implementing |
| P0       | Length filtering and safe truncation | Next         |
| P0       | Deduplication and split integrity    | Pending      |
| P1       | Token-based batch sampler            | Pending      |
| P1       | Preference quality filtering         | Pending      |
| P1       | Hard negative mining                 | Pending      |
| P2       | Sequence packing                     | Later        |
| P2       | Padding-free training                | Later        |

**Recommended next concept: Token-based batching.**

Instead of specifying `batch_size=4`, specify `max_tokens=8192` and dynamically determine how many preference pairs fit within that budget, accounting for both chosen and rejected sequences.

This is particularly useful for DPO because each sample contains two variable-length sequences. Sequence packing is more complex for DPO, so defer it until our basic training pipeline works.