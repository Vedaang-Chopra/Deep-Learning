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





### Distillation 


There is **no fixed number of forms of knowledge distillation (KD)** in LLMs. We classify distillation along several independent dimensions.

### **1. Based on the knowledge transferred**

| Type           | Knowledge transferred                             |
| -------------- | ------------------------------------------------- |
| Response-based | Teacher logits or output probabilities            |
| Feature-based  | Intermediate hidden states or attention features  |
| Relation-based | Relationships between features or representations |
| Sequence-level | Complete teacher-generated responses              |

### **2. Based on who generates the training data**

| Type                         | Training data                                      |
| ---------------------------- | -------------------------------------------------- |
| Off-policy distillation      | Responses from another policy, such as the teacher |
| On-policy distillation (OPD) | Responses from the current student policy          |
| Hybrid distillation          | Combination of teacher and student responses       |

### **3. Based on the mathematical objective**

| Objective                 | Loss                                  |
| ------------------------- | ------------------------------------- |
| Forward KL                | \\(D\_{KL}(P_T\\\|P_S)\\)             |
| Reverse KL                | \\(D\_{KL}(P_S\\\|P_T)\\)             |
| Jensen–Shannon divergence | Symmetric distribution divergence     |
| Cross-entropy             | Teacher soft targets or hard targets  |
| MSE                       | Difference between logits or features |

### **4. Based on teacher access**

| Type      | Teacher access                               |
| --------- | -------------------------------------------- |
| White-box | Logits, weights and internal representations |
| Black-box | Generated responses only                     |

### **5. Based on teacher–student configuration**

- **Standard KD:** Larger teacher trains a smaller student.
- **Self-distillation:** A model learns from its own knowledge or earlier checkpoints.
- **Multi-teacher distillation:** Multiple teachers train one student.
- **Mutual distillation:** Models learn from each other.

These categories overlap. They are not mutually exclusive.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://doi.org\&sz=32)

doi.org+1



### **Where your experiment fits**

| Dimension            | Your implementation           |
| -------------------- | ----------------------------- |
| Knowledge            | Response-based (soft targets) |
| Granularity          | Token-level                   |
| Data collection      | On-policy                     |
| Objective            | Reverse KL                    |
| Teacher access       | White-box                     |
| Configuration        | Single frozen teacher         |
| Parameter adaptation | LoRA                          |

**For modern LLM post-training, prioritize these four experiments:**

1. Offline sequence-level distillation (SFT on teacher responses).
2. Offline logit-based distillation.
3. On-policy distillation with forward KL.
4. On-policy distillation with reverse KL.

You are currently implementing **experiment 4**.
```mermaid
flowchart TD
    KD["Knowledge Distillation"]

    KD --> A["Knowledge transferred"]
    KD --> B["Data collection"]
    KD --> C["Mathematical objective"]
    KD --> D["Teacher access"]
    KD --> E["Teacher-student configuration"]

    A --> A1["Response-based"]
    A --> A2["Feature-based"]
    A --> A3["Relation-based"]
    A --> A4["Sequence-level"]

    B --> B1["Off-policy"]
    B --> B2["On-policy"]
    B --> B3["Hybrid"]

    C --> C1["Forward KL: KL(T || S)"]
    C --> C2["Reverse KL: KL(S || T)"]
    C --> C3["Jensen-Shannon divergence"]
    C --> C4["Cross-entropy"]
    C --> C5["MSE"]

    D --> D1["White-box"]
    D --> D2["Black-box"]

    E --> E1["Standard distillation"]
    E --> E2["Self-distillation"]
    E --> E3["Multi-teacher"]
    E --> E4["Mutual distillation"]

    classDef selected fill:#166534,stroke:#22c55e,color:#ffffff,stroke-width:2px
    class A1,B2,C2,D1,E1 selected
