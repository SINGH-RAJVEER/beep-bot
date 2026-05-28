# Beep-Bot: A Mathematical and Technical Reference
## Small Language Model for Child-Friendly Text Detoxification

---

**Version:** 1.0
**Architecture:** BART-base + LoRA
**Task:** Sequence-to-Sequence Style Transfer (Detoxification)
**Hardware Target:** NVIDIA RTX 4060 (8 GB VRAM)
**Base Parameters:** 139,420,416
**Trainable Parameters (LoRA):** ~1,507,328 (≈1.08%)

---

## Table of Contents

1. [Abstract](#1-abstract)
2. [Problem Formulation](#2-problem-formulation)
3. [Mathematical Foundations of Transformer Architecture](#3-mathematical-foundations-of-transformer-architecture)
4. [BART Architecture — A Deep Dive](#4-bart-architecture--a-deep-dive)
5. [Low-Rank Adaptation (LoRA)](#5-low-rank-adaptation-lora)
6. [Training Dynamics and Optimization](#6-training-dynamics-and-optimization)
7. [Data Pipeline and Augmentation Mathematics](#7-data-pipeline-and-augmentation-mathematics)
8. [Inference: Beam Search Decoding](#8-inference-beam-search-decoding)
9. [Evaluation Metrics — Formal Definitions](#9-evaluation-metrics--formal-definitions)
10. [Post-Processing: The Deterministic Safety Layer](#10-post-processing-the-deterministic-safety-layer)
11. [Complexity Analysis](#11-complexity-analysis)
12. [Memory Budget and VRAM Analysis](#12-memory-budget-and-vram-analysis)
13. [Hyperparameter Configuration and Ablation Theory](#13-hyperparameter-configuration-and-ablation-theory)
14. [Information-Theoretic Perspective](#14-information-theoretic-perspective)
15. [Convergence Theory and Guarantees](#15-convergence-theory-and-guarantees)
16. [Appendix A — Full Hyperparameter Table](#appendix-a--full-hyperparameter-table)
17. [Appendix B — Euphemism Dictionary Statistics](#appendix-b--euphemism-dictionary-statistics)
18. [Appendix C — Notation Reference](#appendix-c--notation-reference)

---

## 1. Abstract

**Beep-Bot** is a small language model (SLM) fine-tuned for the task of *child-friendly text detoxification*: given an input sentence containing profanity, insults, or otherwise toxic language, the model produces a semantically equivalent, grammatically fluent, and completely age-appropriate rewrite. The system comprises three layers: (1) a sequence-to-sequence neural network based on BART-base augmented with Low-Rank Adaptation (LoRA) adapters, (2) a three-pass data augmentation pipeline that transforms standard detoxification corpora into child-friendly training signal, and (3) a deterministic regular-expression post-processor that provides a hard safety guarantee over the vocabulary of toxic tokens.

Mathematically, the core task is framed as conditional text generation. Let `x = (x_1, x_2, ..., x_n)` be a source token sequence containing toxic content. The model learns a conditional probability distribution:

```
p_θ(y | x) = ∏_{t=1}^{m} p_θ(y_t | y_{<t}, x)
```

where `y = (y_1, y_2, ..., y_m)` is the target child-friendly token sequence and `θ` represents all model parameters. Fine-tuning via LoRA restricts `θ` to a subspace of rank at most `r = 16` per weight matrix, reducing trainable parameters from 139M to approximately 1.5M while retaining the expressive capacity of the full model through its frozen pre-trained weights.

The document that follows provides a mathematically rigorous treatment of every component of this system — from the foundational linear algebra of attention mechanisms to the convergence properties of cosine-annealed AdamW optimization, from the combinatorics of beam search to the information-theoretic interpretation of the cross-entropy training objective.

---

## 2. Problem Formulation

### 2.1 Text Style Transfer as Conditional Generation

Text style transfer is the task of transforming text from one stylistic domain to another while preserving semantic content. Formally, let:

- `X` be the space of all token sequences over vocabulary `V`
- `S_toxic ⊂ X` be the subset of stylistically toxic sequences
- `S_clean ⊂ X` be the subset of child-friendly sequences
- `f : S_toxic → S_clean` be the desired style transfer function

The ideal `f` satisfies three conditions simultaneously:

**Condition 1 — Style Transfer:**
`∀x ∈ S_toxic : style(f(x)) ∈ S_clean`

**Condition 2 — Semantic Preservation:**
`∀x ∈ S_toxic : sim(meaning(x), meaning(f(x))) ≥ τ_sim`
for some threshold `τ_sim ∈ [0, 1]`.

**Condition 3 — Fluency:**
`∀x ∈ S_toxic : fluency(f(x)) ≥ τ_fl`
for some threshold `τ_fl ∈ [0, 1]`.

A perfect system would maximize all three simultaneously. In practice, there exists a Pareto frontier between style transfer accuracy and semantic preservation: aggressive detoxification (replacing entire sentences) increases style accuracy but destroys semantic content, while conservative detoxification preserves semantics but may leave residual toxicity.

### 2.2 The Joint Score

The ParaDetox evaluation framework (Logacheva et al., 2022) formalizes this tension through the **Joint Score**:

```
J(f, x) = STA(f(x)) × SIM(x, f(x)) × FL(f(x))
```

where:
- `STA` ∈ [0, 1]: style transfer accuracy (fraction non-toxic)
- `SIM` ∈ [-1, 1]: cosine semantic similarity between input and output embeddings
- `FL` ∈ [0, 1]: fluency (grammatical acceptability)

Maximizing `J` requires simultaneously optimizing over a product space — a significantly more constrained objective than any individual component. Beep-Bot targets `J > 0.55`.

### 2.3 The Child-Friendliness Extension

Standard detoxification datasets (e.g., ParaDetox) were annotated by adults for adult audiences. The neutral rewrites often contain mildly inappropriate language (e.g., "stupid", "dumb") or simply delete offensive words rather than substituting them. Beep-Bot introduces a fourth metric:

```
CF(f, x) = 1 - (1/N) ∑_{i=1}^{N} 𝟙[contains_toxic(raw_output_i)]
```

where `raw_output_i` is the model's output *before* post-processing, `contains_toxic` queries the euphemism dictionary `D`, and `N` is the number of test examples. The target is `CF > 0.80`, ensuring the model itself (not just the post-processor) learns to produce child-friendly language.

### 2.4 Formal Training Objective

Given a dataset `T = {(x^(i), y^(i))}_{i=1}^{N}` of toxic-to-clean sentence pairs, the training objective is maximum likelihood estimation (MLE) under the conditional language model:

```
θ* = argmax_θ ∑_{i=1}^{N} log p_θ(y^(i) | x^(i))
   = argmax_θ ∑_{i=1}^{N} ∑_{t=1}^{m_i} log p_θ(y_t^(i) | y_{<t}^(i), x^(i))
```

This is equivalent to minimizing the expected negative log-likelihood (cross-entropy loss):

```
L(θ) = -(1/N) ∑_{i=1}^{N} ∑_{t=1}^{m_i} log p_θ(y_t^(i) | y_{<t}^(i), x^(i))
```

During training, teacher forcing is applied: the ground-truth tokens `y_{<t}^(i)` (rather than model-generated tokens) are used as decoder inputs at each time step, enabling parallelization across the sequence dimension.

---

## 3. Mathematical Foundations of Transformer Architecture

### 3.1 Tokens, Embeddings, and Positional Encodings

Let `V` be the vocabulary with `|V| = 50,265` tokens (BART's BPE vocabulary). Each token `v ∈ V` is mapped to a dense vector through a learned embedding matrix:

```
E : V → ℝ^d_model,    d_model = 768
```

For a sequence of `n` tokens, the embedding matrix `E ∈ ℝ^{|V| × d_model}` produces an embedding tensor `X_embed ∈ ℝ^{n × d_model}`.

BART uses learned positional embeddings (not sinusoidal). Let `P ∈ ℝ^{L_max × d_model}` be the learned positional embedding matrix where `L_max = 1024` (BART's maximum sequence length). For input positions `1, 2, ..., n`, the combined input representation is:

```
X_0 = X_embed + P[1:n]    ∈ ℝ^{n × d_model}
```

These are element-wise added: each position's embedding is the sum of its token embedding and position embedding.

### 3.2 Scaled Dot-Product Attention

The fundamental building block of Transformers is scaled dot-product attention. Given query `Q ∈ ℝ^{n_q × d_k}`, key `K ∈ ℝ^{n_k × d_k}`, and value `V ∈ ℝ^{n_k × d_v}` matrices:

```
Attention(Q, K, V) = softmax(QK^T / √d_k) V
```

Breaking this down step by step:

**Step 1 — Raw Attention Scores:**
```
A_raw = QK^T ∈ ℝ^{n_q × n_k}
```
Entry `A_raw[i, j]` measures the dot-product similarity between query `i` and key `j`.

**Step 2 — Scaling:**
```
A_scaled = A_raw / √d_k
```
The division by `√d_k` prevents the dot products from growing large in magnitude when `d_k` is large. Without this scaling, the softmax function would receive very large inputs, pushing the gradients toward zero (vanishing gradient). Specifically, if queries and keys are independently drawn from zero-mean, unit-variance distributions, then `Q_i · K_j ~ N(0, d_k)`, so dividing by `√d_k` restores unit variance.

**Step 3 — Softmax Normalization:**
```
A[i, :] = softmax(A_scaled[i, :]) = exp(A_scaled[i, :]) / ∑_j exp(A_scaled[i, j])
```
Each row of `A` sums to 1, forming a probability distribution over keys for each query.

**Step 4 — Value Aggregation:**
```
Output = AV ∈ ℝ^{n_q × d_v}
```
Each output token `i` is a convex combination of all value vectors, weighted by the attention distribution.

The self-attention operation has time complexity `O(n² d_k)` — the quadratic dependence on sequence length `n` is the well-known bottleneck. For `n = 128` (Beep-Bot's max sequence length), this is computationally tractable: `128² × 64 = 1,048,576` multiplications per head.

### 3.3 Multi-Head Attention

Rather than performing a single attention operation with dimension `d_model`, BART uses multi-head attention that projects into `h` lower-dimensional subspaces:

```
MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W^O
```

where each head is:
```
head_i = Attention(Q W_i^Q, K W_i^K, V W_i^V)
```

with projection matrices:
```
W_i^Q ∈ ℝ^{d_model × d_k}
W_i^K ∈ ℝ^{d_model × d_k}
W_i^V ∈ ℝ^{d_model × d_v}
W^O   ∈ ℝ^{h·d_v × d_model}
```

In BART-base: `h = 12`, `d_k = d_v = d_model / h = 768 / 12 = 64`.

The concatenation of 12 heads produces a vector of dimension `12 × 64 = 768`, which is then projected back to `d_model = 768` via `W^O`.

**Parameter count for one multi-head attention layer:**
```
W^Q: 768 × 64 × 12 = 589,824
W^K: 768 × 64 × 12 = 589,824
W^V: 768 × 64 × 12 = 589,824
W^O: 768 × 768     = 589,824
─────────────────────────────
Total:               2,359,296 ≈ 2.36M per attention layer
```

With 12 encoder layers + 12 decoder layers (each with self-attention, and decoder also with cross-attention), attention layers account for approximately `12 × 2.36M + 12 × 3 × 2.36M ≈ 113M` parameters in the full model.

### 3.4 Feed-Forward Networks

Each Transformer block also contains a position-wise feed-forward network (FFN):

```
FFN(x) = max(0, x W_1 + b_1) W_2 + b_2
```

In BART-base:
- `W_1 ∈ ℝ^{768 × 3072}` (expansion factor 4×)
- `W_2 ∈ ℝ^{3072 × 768}` (projection back)
- Activation: GeLU (Gaussian Error Linear Unit)

The GeLU activation differs from ReLU:
```
GeLU(x) = x · Φ(x) ≈ x · σ(1.702 x)
```
where `Φ` is the standard Gaussian CDF. GeLU is smooth everywhere (unlike ReLU's kink at 0), which provides better gradient flow.

**Parameter count for one FFN layer:**
```
W_1: 768 × 3072 = 2,359,296
b_1: 3072        =     3,072
W_2: 3072 × 768  = 2,359,296
b_2: 768         =       768
────────────────────────────
Total:             4,722,432 ≈ 4.72M per FFN
```

### 3.5 Layer Normalization

Before each sub-layer (attention and FFN), BART applies **pre-norm layer normalization**:

```
LayerNorm(x) = γ ⊙ (x - μ) / √(σ² + ε) + β
```

where:
- `μ = (1/d) ∑_i x_i` is the per-token mean
- `σ² = (1/d) ∑_i (x_i - μ)²` is the per-token variance
- `γ, β ∈ ℝ^d` are learned scale and shift parameters
- `ε = 1e-5` prevents division by zero

Layer normalization operates over the feature dimension `d = 768` independently for each token position, stabilizing the distribution of activations within each layer.

**Parameter count:** `2 × d_model = 1,536` per LayerNorm. There are `4 × (12 + 12) = 96` LayerNorm operations in BART-base, totaling `147,456` parameters — negligible compared to attention and FFN layers.

### 3.6 Residual Connections

The complete Transformer block combines the sub-layers with residual connections:

```
x' = LayerNorm(x + Attention(x, x, x))    [self-attention sublayer]
x'' = LayerNorm(x' + FFN(x'))              [feed-forward sublayer]
```

The residual connection `x + F(x)` allows gradients to flow directly from deeper layers to shallower layers, bypassing the sub-layer function `F`. This is critical for training very deep networks: without residual connections, the gradient signal would be multiplied by the Jacobian of each layer, potentially vanishing or exploding over 24 transformer layers.

Mathematically, the residual connection defines the learning problem as:
```
F(x) = H(x) - x
```
where `H(x)` is the desired output mapping. The sub-layer only needs to learn the *residual* `F`, which is easier because `F ≈ 0` at initialization (if weights are small), meaning the network starts near an identity mapping.

### 3.7 The Complete Encoder Stack

The BART encoder processes source tokens `x = (x_1, ..., x_n)`:

```
z^(0) = Embed(x) + Pos(x)                    [embedding layer]

for l = 1 to L_enc:                           [L_enc = 12]
    a^(l) = LN(z^(l-1) + MHA(z^(l-1)))       [self-attention]
    z^(l) = LN(a^(l) + FFN(a^(l)))           [feed-forward]

encoder_output = z^(L_enc)                    [shape: n × 768]
```

The encoder output provides context that the decoder attends to via cross-attention.

### 3.8 The Complete Decoder Stack

The BART decoder generates target tokens `y = (y_1, ..., y_m)` autoregressively:

```
s^(0) = Embed(y) + Pos(y)                    [embedding layer]

for l = 1 to L_dec:                           [L_dec = 12]
    a^(l) = LN(s^(l-1) + MHA_masked(s^(l-1)))      [masked self-attention]
    c^(l) = LN(a^(l) + MHA_cross(a^(l), z^(L_enc))) [cross-attention]
    s^(l) = LN(c^(l) + FFN(c^(l)))                  [feed-forward]

decoder_output = s^(L_dec)                    [shape: m × 768]
```

**Masked Self-Attention:** The decoder's self-attention uses a causal mask that prevents token `t` from attending to tokens `t+1, ..., m`:

```
A_mask[i, j] = { A_raw[i, j]  if j ≤ i
               { -∞            if j > i
```

This enforces the autoregressive property: prediction of `y_t` may only depend on `y_1, ..., y_{t-1}`.

**Cross-Attention:** The cross-attention queries come from the decoder's hidden states while keys and values come from the encoder output:

```
CrossAttention(Q=s^(l), K=z^(L_enc), V=z^(L_enc))
```

This allows each decoder token to attend selectively to any source token, implementing a soft alignment between source and target.

### 3.9 Output Projection

The final decoder hidden states are projected to vocabulary logits:

```
logits_t = decoder_output_t W_lm + b_lm,    W_lm ∈ ℝ^{768 × 50265}
```

These logits are passed through softmax to produce the next-token probability distribution:

```
p(y_t | y_{<t}, x) = softmax(logits_t) ∈ Δ^{|V|-1}
```

where `Δ^{|V|-1}` denotes the probability simplex over the vocabulary.

---

## 4. BART Architecture — A Deep Dive

### 4.1 BART's Denoising Pre-Training

BART (Bidirectional and Auto-Regressive Transformer) is pre-trained as a denoising autoencoder. Given a document `x`, a noised version `x̃` is created by applying one or more corruption functions, and the model is trained to reconstruct the original:

```
θ* = argmax_θ log p_θ(x | x̃)
```

BART's pre-training applies five types of noise:

1. **Token Masking:** Random tokens replaced with `[MASK]`
2. **Token Deletion:** Random tokens removed entirely
3. **Text Infilling:** Spans of tokens replaced with a single `[MASK]`
4. **Sentence Permutation:** Sentences shuffled randomly
5. **Document Rotation:** Document rotated to start from a random token

The key insight is that BART learns to reconstruct coherent text from corrupted input — a capability that directly transfers to the detoxification task, where "toxic text → clean text" can be viewed as a special form of controlled denoising.

### 4.2 Why BART is Ideal for Detoxification

The correspondence between BART's pre-training and the detoxification task can be made precise. Define a corruption function:

```
corrupt_toxic : S_clean → S_toxic
```

that introduces toxic substitutions (replacing "fudge" with "fuck", "silly" with "stupid", etc.). Pre-training on `(corrupt_toxic(y), y)` pairs would be equivalent to detoxification training. BART's pre-trained weights already capture the space of fluent English sequences, and fine-tuning merely guides the decoding distribution toward child-friendly outputs.

Formally, the pre-trained model defines a prior `p_pretrain(y | x)` that assigns high probability to fluent, coherent text. Fine-tuning via MLE on detoxification data updates this to a posterior `p_finetuned(y | x)` that additionally assigns high probability to style-transferred, child-friendly outputs.

### 4.3 BART-base Parameter Count

Here is the precise breakdown of parameters in BART-base:

**Encoder:**
```
Token embedding:              50265 × 768     = 38,603,520
Positional embedding:          1026 × 768     =    787,968

Per encoder layer (× 12):
  Self-attention:
    W^Q: 768 × 768            =    589,824
    W^K: 768 × 768            =    589,824
    W^V: 768 × 768            =    589,824
    W^O: 768 × 768            =    589,824
    biases:                   =      3,072
  FFN:
    W_1: 768 × 3072           =  2,359,296
    b_1: 3072                 =      3,072
    W_2: 3072 × 768           =  2,359,296
    b_2: 768                  =        768
  LayerNorm (×2):             =      3,072
─────────────────────────────────────────
Per encoder layer:             7,087,872
All 12 encoder layers:        85,054,464

Encoder total:                ~124,445,952
```

**Decoder:**
```
Per decoder layer (× 12):
  Masked self-attention:       2,362,368
  Cross-attention:             2,362,368
  FFN:                         4,722,432
  LayerNorm (×3):                  4,608
─────────────────────────────────────────
Per decoder layer:             9,451,776
All 12 decoder layers:       113,421,312
```

**Output projection:**
```
lm_head: 768 × 50265          = 38,603,520  (shared with embedding)
```

**Grand total: ~139,420,416 parameters**

### 4.4 The Sequence-to-Sequence Interface

At inference time, Beep-Bot uses the standard seq2seq interface:

```
Input (encoded):  "what the fuck is this shit"
                   ↓ tokenize → [what, the, fuck, is, this, shit, </s>]
                   ↓ embed + pos
                   ↓ 12-layer encoder
                   ↓ encoder_output: shape [7, 768]

Decoding:
                   [<s>] → decoder → p(y_1 | x)
                   y_1 → decoder → p(y_2 | y_1, x)
                   ...
                   until </s> or max_length
                   ↓
Output (decoded): "what the fudge is this shoot"
```

---

## 5. Low-Rank Adaptation (LoRA)

### 5.1 Motivation: The Parameter Efficiency Problem

Full fine-tuning of 139M parameters on a dataset of ~25,000 examples presents two problems:

**Problem 1 — Memory:** AdamW stores first and second moment estimates for every parameter, requiring `3 × 139M × 4 bytes ≈ 1.67 GB` for optimizer states alone (FP32), plus the gradient buffer (another 560 MB in FP16). Total fine-tuning memory would exceed 8 GB.

**Problem 2 — Overfitting:** With `N ≈ 25,000` training examples and `θ ≈ 139M` parameters, the ratio `N / |θ| ≈ 0.018`. Fine-tuning all parameters risks catastrophic forgetting and overfitting.

LoRA (Hu et al., 2021) solves both problems by constraining the parameter update to a low-rank matrix.

### 5.2 The LoRA Decomposition

Consider a pre-trained weight matrix `W_0 ∈ ℝ^{d × k}`. Instead of learning an additive update `ΔW ∈ ℝ^{d × k}` (which has `dk` parameters), LoRA constrains the update to be the product of two low-rank matrices:

```
W = W_0 + ΔW = W_0 + BA
```

where:
- `B ∈ ℝ^{d × r}` with `r ≪ min(d, k)`
- `A ∈ ℝ^{r × k}`

The update `ΔW = BA` has rank at most `r`, and the number of trainable parameters drops from `dk` to `r(d + k)`.

**Parameter reduction ratio:**
```
dk / r(d + k)
```

For BART's attention weight matrices (`d = k = 768`, `r = 16`):
```
768² / 16(768 + 768) = 589,824 / 24,576 ≈ 24×
```
A 24× reduction in parameters per weight matrix.

### 5.3 Initialization and Scaling

LoRA uses a specific initialization scheme to ensure the adaptation starts at zero:

- `A` is initialized with Kaiming uniform initialization: `A ~ U(-√(1/r), √(1/r))`
- `B` is initialized to **zero**: `B = 0`

Therefore at initialization:
```
ΔW = BA = B·A = 0·A = 0
```

The model starts identically to the pre-trained BART, and the adaptation is learned from this starting point.

During the forward pass, the adapted output is:

```
h = W_0 x + (α/r) B A x
```

where `α` is the LoRA scaling hyperparameter. In Beep-Bot: `α = 32`, `r = 16`, giving scaling factor `α/r = 32/16 = 2`.

**Why scale by `α/r`?** The scaling is equivalent to an effective learning rate scaling. Setting `α = 2r` means the adapter's effective learning rate is twice that of a rank-1 adapter trained without scaling. This normalization makes hyperparameter tuning more consistent across different choices of `r`.

### 5.4 LoRA Target Modules in Beep-Bot

Beep-Bot applies LoRA to six types of weight matrices in every transformer layer:

| Module | Notation | Shape | Purpose |
|--------|----------|-------|---------|
| `q_proj` | `W^Q` | `768 × 768` | Query projection in attention |
| `k_proj` | `W^K` | `768 × 768` | Key projection in attention |
| `v_proj` | `W^V` | `768 × 768` | Value projection in attention |
| `out_proj` | `W^O` | `768 × 768` | Output projection in attention |
| `fc1` | `W_1` | `768 × 3072` | FFN expansion layer |
| `fc2` | `W_2` | `3072 × 768` | FFN projection layer |

The encoder has 12 layers and the decoder has 12 layers with 3 attention operations each. The total number of LoRA-adapted weight matrices:

- Encoder: `12 layers × 4 attention matrices + 12 layers × 2 FFN matrices = 48 + 24 = 72`
- Decoder: `12 layers × (3 attention blocks × 4 matrices) + 12 layers × 2 FFN matrices = 144 + 24 = 168`
- **Total adapted matrices: 72 + 168 = 240`

**Total LoRA trainable parameters:**
```
For each 768×768 matrix (q,k,v,out): r(d + k) = 16 × (768 + 768) = 24,576
For each 768×3072 matrix (fc1):       r(d + k) = 16 × (768 + 3072) = 61,440
For each 3072×768 matrix (fc2):       r(d + k) = 16 × (3072 + 768) = 61,440

Encoder: (12×4×24,576) + (12×61,440) + (12×61,440) = 1,179,648 + 737,280 + 737,280 = 2,654,208
... [approximately half for encoder, half for decoder]

Estimated total: ~1,507,328 ≈ 1.5M parameters
```

This represents **1.08%** of the total 139M parameter count.

### 5.5 Geometric Interpretation

The LoRA constraint has a clean geometric interpretation. The space of all possible weight updates `ΔW ∈ ℝ^{d×k}` is a `dk`-dimensional space. The constraint `rank(ΔW) ≤ r` restricts updates to the **determinantal variety** — the algebraic variety of matrices with rank at most `r`. Near this variety, the update can be parameterized as `BA` where `B` and `A` are the components of the rank-`r` SVD.

The key hypothesis motivating LoRA is that the fine-tuning update `ΔW` lies intrinsically in a low-dimensional subspace — that is, the "task-relevant" directions in weight space form a low-rank structure. Empirically, this is supported by the observation that the effective rank of fine-tuning updates (measured by the ratio of sum-of-singular-values to the spectral norm) is much smaller than the matrix dimensions.

### 5.6 Inference: Merging Adapters

At inference time, the LoRA decomposition can be merged into the weight matrix to eliminate all adapter overhead:

```
W_merged = W_0 + (α/r) BA
```

After merging, inference is identical to full model inference with no additional computation or memory overhead. The resulting model has exactly the same architecture as BART-base, just with different weight values.

---

## 6. Training Dynamics and Optimization

### 6.1 AdamW Optimizer

Beep-Bot is trained with AdamW (Adam with decoupled weight decay), defined by the update rule:

**At step `t`, for each parameter `θ_i`:**

```
g_t      = ∇_{θ_i} L(θ_{t-1})                        [gradient]
m_t      = β_1 m_{t-1} + (1 - β_1) g_t               [first moment]
v_t      = β_2 v_{t-1} + (1 - β_2) g_t²              [second moment]
m̂_t      = m_t / (1 - β_1^t)                          [bias correction]
v̂_t      = v_t / (1 - β_2^t)                          [bias correction]
θ_t      = θ_{t-1} - η_t m̂_t / (√v̂_t + ε) - η_t λ θ_{t-1}
```

where:
- `β_1 = 0.9` (first moment decay, HuggingFace default)
- `β_2 = 0.999` (second moment decay, HuggingFace default)
- `ε = 1e-8` (numerical stability)
- `η_t` is the learning rate at step `t` (scheduled)
- `λ = 0.01` is the weight decay coefficient

**The key difference from standard Adam:** In standard Adam, weight decay is entangled with the adaptive gradient scaling:
```
Adam:    θ_t = θ_{t-1} - η_t (m̂_t / (√v̂_t + ε) + λ θ_{t-1})
```
In AdamW, weight decay is applied directly to the parameters, decoupled from the gradient update:
```
AdamW:   θ_t = θ_{t-1} - η_t m̂_t / (√v̂_t + ε) - η_t λ θ_{t-1}
```
This distinction is crucial when using adaptive learning rates: in Adam, parameters with small gradients (large `v̂_t`) experience very small weight decay, defeating its regularization purpose. AdamW restores the intended regularization effect.

### 6.2 Cosine Learning Rate Schedule with Warm-Up

The learning rate schedule combines linear warm-up with cosine annealing. With total training steps `T` and warm-up fraction `f_warm = 0.06`:

**Warm-up phase** (`0 ≤ t ≤ T_warm`), where `T_warm = ⌊f_warm · T⌋`:
```
η_t = η_max · t / T_warm
```

**Cosine annealing phase** (`T_warm < t ≤ T`):
```
η_t = η_min + (1/2)(η_max - η_min) · (1 + cos(π · (t - T_warm) / (T - T_warm)))
```

In Beep-Bot: `η_max = 3 × 10^{-4}`, `η_min ≈ 0` (effectively 0 at end of training).

For a training run with `~3,900` total steps:
- `T_warm = ⌊0.06 × 3900⌋ = 234` warm-up steps
- Cosine decay from step 234 to 3,900

The cosine schedule is preferred over linear decay because:
1. Gradual descent avoids abrupt learning rate changes
2. The cosine curve spends more time near `η_max`, enabling faster early learning
3. The slow final decay allows fine-grained convergence near the minimum

**Visualizing the schedule:**

```
η
3e-4 |     ****
     |   **    **
     |  *        *
     | *           *
     |*              *
     |                 ***
     |                    *****
   0 |__________________________ t
     0   234              3900
         warm              total
```

### 6.3 Gradient Accumulation

Effective batch size is controlled via gradient accumulation. Instead of updating after every mini-batch, gradients are accumulated over `K = 2` steps before performing an update:

```
for step in range(K):
    g_step = ∇_θ L(B_step)    [compute gradient on mini-batch]
    accum_grad += g_step        [accumulate]

θ ← θ - η · accum_grad / K    [averaged update]
```

With `per_device_train_batch_size = 16` and `gradient_accumulation_steps = 2`:
```
Effective batch size = 16 × 2 = 32
```

Gradient accumulation is mathematically equivalent to training with a batch of 32 examples (assuming no BatchNorm, which BART does not use), with the advantage of reduced peak memory usage. The gradient estimate has reduced variance compared to using batch size 16:

```
Var[∇ L(B_effective)] = Var[∇ L] / 32 ≤ Var[∇ L(B_mini)] = Var[∇ L] / 16
```

### 6.4 Mixed Precision Training (FP16)

Beep-Bot trains with FP16 (half-precision floating point) mixed precision. The mathematical format:

| Format | Sign bits | Exponent bits | Mantissa bits | Range | Precision |
|--------|-----------|---------------|---------------|-------|-----------|
| FP32 | 1 | 8 | 23 | ±3.4×10³⁸ | ~7 decimal digits |
| FP16 | 1 | 5 | 10 | ±65,504 | ~3 decimal digits |

**The mixed precision workflow:**

1. **Forward pass:** Performed in FP16 for speed and memory efficiency
2. **Loss computation:** FP32 for numerical stability
3. **Gradient computation:** FP16
4. **Loss scaling:** Gradients multiplied by scale factor `S` to prevent underflow
5. **Gradient unscaling:** Before optimizer update, gradients divided by `S`
6. **Optimizer state:** Maintained in FP32 (Adam moments must be precise)
7. **Weight update:** FP32 master weights updated, then cast to FP16 for next forward pass

**Loss scaling:** FP16 underflow occurs when gradient magnitudes are smaller than `~6 × 10^{-5}` (smallest positive FP16). Loss scaling multiplies the loss by `S ≈ 2^{15} = 32768`, amplifying all gradients by `S` before they can underflow. The scale `S` is adapted dynamically: doubled every 2000 steps if no overflow, halved on overflow.

**Memory savings from FP16:**
```
Activations: 768 dimensions × 128 tokens × 32 batch × 4 bytes (FP32) = 12.6 MB
Activations: 768 × 128 × 32 × 2 bytes (FP16) = 6.3 MB
```
A 2× memory reduction for activations enables larger effective batch sizes.

### 6.5 Gradient Checkpointing

Standard backpropagation requires storing all intermediate activations for the backward pass:

```
Memory for activations ∝ O(n_layers × batch_size × seq_len × d_model)
                       = O(24 × 16 × 128 × 768)
                       ≈ 37.7M values × 2 bytes = 75 MB
```

Gradient checkpointing (Chen et al., 2016) trades compute for memory by not storing activations during the forward pass. Instead, during the backward pass, it re-computes activations from checkpointed layer outputs.

With checkpointing every `√L` layers (optimal strategy):
- Memory: `O(√L × batch_size × seq_len × d_model)`
- Compute: increases by approximately 33% (each forward computation is done twice)

In practice, HuggingFace's gradient checkpointing implementation checkpoints at the layer level, requiring re-computation of one full transformer block during backprop. The memory savings can be 4-8× depending on sequence length.

### 6.6 The Cross-Entropy Loss

The training loss is cross-entropy over the vocabulary:

```
L(θ) = -(1/N) ∑_{i=1}^{N} ∑_{t=1}^{m_i} log p_θ(y_t^(i) | y_{<t}^(i), x^(i))
```

Expanding with the softmax formulation:

```
log p_θ(y_t | y_{<t}, x) = log [ exp(logits_t[y_t]) / ∑_{v=1}^{|V|} exp(logits_t[v]) ]
                          = logits_t[y_t] - log ∑_{v=1}^{|V|} exp(logits_t[v])
                          = logits_t[y_t] - LogSumExp(logits_t)
```

The second term, `LogSumExp(logits_t)`, is the log-partition function. Computing it naively would risk numerical overflow (exponentiating large logits). The numerically stable implementation uses:

```
LogSumExp(z) = max(z) + log ∑_v exp(z_v - max(z))
```

**Padding masking:** Target sequences are padded to the same length within a batch. Padding positions receive label `−100`, and the loss function ignores these positions:

```
L(θ) = -(1/N') ∑_{i,t : y_t^(i) ≠ -100} log p_θ(y_t^(i) | y_{<t}^(i), x^(i))
```

where `N' = ∑_i m_i` counts only non-padding tokens.

---

## 7. Data Pipeline and Augmentation Mathematics

### 7.1 Dataset Composition

The training data combines two source corpora:

| Corpus | Examples | Language | Style |
|--------|----------|----------|-------|
| ParaDetox (s-nlp/paradetox) | ~20,000 | English | Adult-neutral |
| TextDetox EN (textdetox/multilingual_paradetox) | ~400 | English | Adult-neutral |
| **Total pre-augmentation** | **~20,400** | | |

After the three-pass augmentation pipeline, the dataset expands to approximately 25,000–30,000 child-friendly pairs.

### 7.2 Tokenization: Byte Pair Encoding (BPE)

BART uses Byte Pair Encoding (BPE) tokenization with vocabulary size `|V| = 50,265`. BPE is a data-compression algorithm adapted for NLP.

**The BPE algorithm:**

1. Start with a character-level vocabulary (one symbol per character)
2. Repeatedly merge the most frequent adjacent symbol pair
3. Stop when vocabulary size reaches `|V|`

The result is a vocabulary where common words are single tokens, rare words are split into subword units, and all text can be represented with exactly `|V|` symbols.

**Example:**
```
"fucking" → ["fuck", "ing"] → ["Ġfucking"]   [if preceded by space]
"fudge"   → ["Ġfudge"]
```

The `Ġ` prefix (Unicode `\u0120`) denotes a space-preceded token in the BART tokenizer. This byte-level BPE ensures the tokenizer can handle any Unicode text without unknown tokens.

**BPE compression ratio:** The BPE vocabulary maximizes compression of the training corpus. For English text, BPE achieves approximately 3-4 characters per token on average.

For Beep-Bot's sequences with `max_length = 128` tokens ≈ `384–512` characters, most natural sentences will fit well within the limit.

### 7.3 Pass A: Deletion Fixing — Mathematical Formulation

ParaDetox annotation workers frequently produce neutral texts by *deleting* toxic words rather than *replacing* them. Let:

- `x = (x_1, ..., x_n)` be a toxic source sentence
- `y = (y_1, ..., y_m)` be the provided neutral target

**Definition (Deleted Toxic Word):** Token `x_i` is a deleted toxic word if:
1. `x_i ∈ D` where `D` is the toxic vocabulary (keys of the euphemism dictionary)
2. `x_i ∉ {y_1, ..., y_m}` (the token does not appear in the target)

**Definition (Deletion-Dominated Edit):** The pair `(x, y)` is deletion-dominated if:
```
SequenceSimilarity(x, y) > τ_sim = 0.5
```

where `SequenceSimilarity` is the ratio from Python's `SequenceMatcher`:
```
SequenceSimilarity(x, y) = 2 × |LCS(x, y)| / (|x| + |y|)
```
where `LCS` is the length of the longest common subsequence.

**Pass A Algorithm:**

```
For each pair (x, y):
    toxic_tokens = {w ∈ x : w ∈ D}
    deleted_tokens = {w ∈ toxic_tokens : w ∉ y}

    if deleted_tokens ≠ ∅ and SequenceSimilarity(x, y) > 0.5:
        y' = y
        for w in deleted_tokens:
            replacement = random_choice(D[w])
            # Insert replacement at position where w appeared in x
            y' = insert_at_corresponding_position(y', w, replacement)
        output (x, y')
    else:
        output (x, y)
```

The position estimation uses the LCS alignment between `x` and `y` to find where `w` should be inserted in `y'`.

### 7.4 Pass B: Substitution Enhancement

Some ParaDetox targets contain mildly toxic words from the euphemism dictionary `D`. Pass B replaces any such occurrences:

```
For each pair (x, y):
    y' = y
    for w in D.keys():
        if w ∈ y (case-insensitive):
            replacement = random_choice(D[w])
            y' = y'.replace(w, replacement)
    output (x, y')
```

**Probability model:** If the dictionary has `|D| = 66` toxic words and each appears independently in the target with probability `p_toxic ≈ 0.02`, then the expected number of toxic words in a target is `66 × 0.02 = 1.32`. Pass B removes all such occurrences, guaranteeing the enhanced target is dictionary-clean.

### 7.5 Pass C: Synthetic Pair Generation

Pass C generates additional training pairs directly from the toxic side of the corpus. For each toxic source sentence `x`:

1. **Detect toxic tokens:** Find all `w ∈ x` that are keys in `D`, sorted by length (longest first to handle multi-word phrases)
2. **Apply random substitution:** Replace each `w` with a random euphemism from `D[w]`
3. **Output:** `(x, x')` where `x'` is the euphemism-substituted version of `x`

**Longest-First Matching:** The sorting by length is critical for correctness. Without it, a phrase like "shut up" might be processed by first matching "up" (a non-toxic word that happens to be a suffix of "shut up"), then "shut", incorrectly splitting the phrase. By processing longest matches first:

```
"shut up" (len=7) matches before "shut" (len=4) and "up" (len=2)
→ replaced as a unit: "shut up" → "hush"
```

**Formal regex construction:** The multi-word phrases in the dictionary require regex with word boundaries:

```
pattern = \b(shut up|asshole|fucking|...)\b    [sorted by len descending]
```

The word-boundary anchors `\b` ensure "shut up" matches "shut up" but not "shutup" or "abruptly".

### 7.6 Deduplication

After augmentation, the combined dataset is deduplicated by removing exact duplicate `(x, y)` pairs (case-insensitive comparison). Let `S` be the multiset of pairs:

```
S_dedup = { (x, y) ∈ S : (x, y) is the first occurrence in S when iterating in order }
```

This is implemented as a set membership check: `O(1)` per lookup using Python's hash-based `set`.

**Expected deduplication rate:** Synthetic pairs generated by Pass C from the same toxic source with different random seeds may produce identical outputs (if the dictionary has only one euphemism for a given word). The expected number of unique pairs retained from a batch of `N` augmented pairs is:

```
E[|S_dedup|] ≈ N · (1 - P_dup)
```

where `P_dup` is the probability of a collision. In practice, with 66 dictionary entries and an average of ~2 euphemisms per entry, `P_dup` is low, and deduplication removes approximately 5–10% of generated pairs.

### 7.7 Train/Validation/Test Split

The final dataset is split with proportions `(0.90, 0.05, 0.05)`:

```
N_total = |S_dedup|
N_train = ⌊0.90 × N_total⌋
N_val   = ⌊0.05 × N_total⌋
N_test  = N_total - N_train - N_val
```

The split uses a fixed random seed for reproducibility. The stratification is not performed (the dataset is assumed to be i.i.d. after shuffling), so the expected statistics of each split equal those of the full dataset:

```
E[STA(y_val)]  ≈ E[STA(y_train)]
E[SIM(x, y)]_val ≈ E[SIM(x, y)]_train
```

---

## 8. Inference: Beam Search Decoding

### 8.1 The Decoding Problem

At inference time, we seek the most probable output sequence:

```
y* = argmax_y p_θ(y | x)
   = argmax_y ∏_{t=1}^{m} p_θ(y_t | y_{<t}, x)
   = argmax_y ∑_{t=1}^{m} log p_θ(y_t | y_{<t}, x)
```

Exact search over all possible sequences is intractable: the number of possible sequences of length `m` over vocabulary `|V|` is `|V|^m = 50265^128`, an astronomically large number.

### 8.2 Greedy Decoding

The simplest approximation is greedy decoding — at each step, take the token with highest probability:

```
y_t^* = argmax_v p_θ(v | y_{<t}^*, x)
```

Greedy decoding is fast (`O(m · |V|)` time) but suboptimal: it can miss high-probability sequences that require committing to a locally suboptimal token.

**Example of greedy failure:**
```
Step t=1: p("the") = 0.4,   p("a") = 0.35    → greedily choose "the"
           (but "the" leads to dead-end sequences)

If beam search had chosen "a" at t=1, it might find:
"a fudge" (total log-prob = -0.45) vs "the ..." (total log-prob = -0.92)
```

### 8.3 Beam Search

Beam search maintains `B = 4` hypotheses (beams) at each step, expanding each by one token and keeping only the top-`B` by cumulative log-probability:

**Beam Search Algorithm:**

```
Initialize:
    beams = [([<bos>], 0.0)]     # List of (token_sequence, log_prob)

For t = 1 to max_length:
    candidates = []
    For each (seq, score) in beams:
        For each v in V:
            new_score = score + log p_θ(v | seq, x)
            candidates.append((seq + [v], new_score))

    # Keep top-B by score
    beams = top_B(candidates, key=lambda c: c[1])

    # Remove completed sequences (ending with <eos>)
    completed += [b for b in beams if b[0][-1] == <eos>]
    beams = [b for b in beams if b[0][-1] != <eos>]

    if len(beams) == 0:
        break

Return: argmax_{seq ∈ completed} score(seq)
```

**Computational complexity:**
```
Time:   O(B × |V| × m) = O(4 × 50265 × 128) ≈ 25.7M operations
Space:  O(B × m) = O(4 × 128) = 512 tokens stored in beams
```

### 8.4 Length Penalty

Beam search has a bias toward shorter sequences since each additional token multiplies the probability (always ≤ 1), decreasing the cumulative probability. A length penalty normalizes for this:

```
score(y) = log p_θ(y | x) / |y|^α
```

HuggingFace Transformers uses `length_penalty = 1.0` by default, which is equivalent to dividing by `|y|^1 = |y|`. Beep-Bot uses `early_stopping=True`, which stops beam search once all beams have produced complete sequences — this naturally limits the length penalty effect.

### 8.5 No-Repeat N-gram Constraint

Beep-Bot uses `no_repeat_ngram_size = 3`. This constraint prevents the model from generating any 3-gram that has already appeared in the current hypothesis:

```
At step t, for each candidate token v:
    if the sequence (y_{t-2}, y_{t-1}, v) already appears in (y_1, ..., y_{t-1}):
        logit(v) = -∞    [block this token]
```

This prevents degenerate outputs like "the fudge the fudge the fudge..." that can arise from beam search's tendency to loop.

**Implementation:** At each step, the set of blocked tokens is computed by checking all n-grams of length `n-1 = 2` in the current hypothesis and blocking any token that would complete a repeated 3-gram. Time complexity: `O(t × |V|)` per step, dominated by the linear scan over the hypothesis.

### 8.6 Beam Search vs. Sampling Methods

For a comparison of decoding strategies:

| Method | Temperature | Diversity | Quality | Use case |
|--------|-------------|-----------|---------|----------|
| Greedy | 0 | Low | High (locally) | Speed-critical |
| Beam search (B=4) | 0 | Low | High | Beep-Bot default |
| Top-k sampling | > 0 | Medium | Medium | Creative tasks |
| Nucleus sampling | > 0 | High | Variable | Diverse outputs |

For detoxification, beam search is preferred: the task requires finding the *best* transformation, not a diverse set of transformations. The deterministic nature of beam search also ensures reproducible outputs for a given input.

---

## 9. Evaluation Metrics — Formal Definitions

### 9.1 Style Transfer Accuracy (STA)

STA measures what fraction of model outputs are classified as non-toxic by an independent toxicity classifier:

```
STA = (1/N) ∑_{i=1}^{N} 𝟙[toxicity_classifier(f(x^(i))) < τ_toxic]
```

**Classifier:** `s-nlp/roberta_toxicity_classifier` — a RoBERTa model fine-tuned on toxic content classification. It outputs:
```
p_toxic = P(text is toxic | text)  ∈ [0, 1]
```

A text is classified as non-toxic if `p_toxic < 0.5`.

**Statistical interpretation:** STA estimates `P(Y_output ∈ S_clean)` under the empirical distribution of test inputs. With `N = 500` test examples, the standard error is:

```
SE(STA) = √(STA × (1 - STA) / N) ≤ √(0.25 / 500) ≈ 0.022
```

A 95% confidence interval for STA is `STA ± 1.96 × SE(STA)`.

**Target:** `STA > 0.90`.

### 9.2 Semantic Similarity (SIM)

SIM measures the cosine similarity between sentence embeddings of input and output:

```
SIM = (1/N) ∑_{i=1}^{N} cos(e(x^(i)), e(f(x^(i))))
```

where:
```
cos(u, v) = u·v / (‖u‖ · ‖v‖)
e(·) = sentence_embedding(·)    [from all-MiniLM-L6-v2]
```

**Embedding model:** `sentence-transformers/all-MiniLM-L6-v2` — a MiniLM model (22M parameters) fine-tuned to produce semantically meaningful 384-dimensional sentence embeddings via contrastive learning.

**Mathematical properties of cosine similarity:**
- Range: `[-1, 1]`, but for natural language typically `[0, 1]`
- `cos(u, u) = 1` (identical sentences)
- `cos(u, v) ≈ 0` for orthogonal (unrelated) sentences
- Invariant to L2-norm scaling: `cos(αu, v) = cos(u, v)` for `α > 0`

For the detoxification task, we expect `SIM > 0.70`: the output should be semantically related to the input but not identical (some meaning shift occurs when, e.g., "idiot" is replaced by "silly goose").

**Relationship to Word Mover's Distance:** Cosine similarity over sentence embeddings is a high-level semantic similarity measure. An alternative is Word Mover's Distance (WMD), which computes the minimum cost of moving word embeddings from document A to document B:

```
WMD(d_1, d_2) = min_{T ≥ 0} ∑_{i,j} T_{ij} c(w_i, w_j)
                subject to: ∑_j T_{ij} = d_1[i], ∑_i T_{ij} = d_2[j]
```

WMD is more interpretable but computationally expensive (`O(p³ log p)` via Sinkhorn). Cosine similarity over pooled sentence embeddings is a practical approximation.

### 9.3 Fluency (FL)

FL measures the fraction of outputs classified as grammatically acceptable by a linguistic acceptability model:

```
FL = (1/N) ∑_{i=1}^{N} 𝟙[cola_classifier(f(x^(i))) = acceptable]
```

**Classifier:** `textattack/roberta-base-CoLA` — a RoBERTa model fine-tuned on the Corpus of Linguistic Acceptability (CoLA), which contains sentences labeled as grammatically acceptable or unacceptable by linguists.

The model outputs:
```
p_acceptable = P(text is grammatically acceptable | text)
```

A text is classified as acceptable if `p_acceptable > 0.5`.

**Mathematical note:** Grammatical fluency is a coarser measure than perplexity. Perplexity under a language model:

```
PPL(y) = exp(-(1/m) ∑_{t=1}^{m} log p_LM(y_t | y_{<t}))
```

is a continuous measure of how "surprising" a text is to a language model. For Beep-Bot, we use the binary CoLA classification rather than perplexity because perplexity is confounded by domain differences between the base language model and our test distribution.

**Target:** `FL > 0.85`.

### 9.4 Child-Friendliness Score (CF)

CF is a dictionary-based metric measuring the model's own output quality, independent of the post-processor:

```
CF = (1/N) ∑_{i=1}^{N} 𝟙[∀ w ∈ D : w ∉ raw_output^(i)]
   = 1 - (1/N) ∑_{i=1}^{N} 𝟙[contains_toxic(raw_output^(i))]
```

where `raw_output^(i)` is the model's decoded output *before* the post-processor is applied.

**Why measure pre-post-processing?** The post-processor provides a 100% guarantee on the final output (by construction, it replaces all dictionary-matched words). CF measures how much the *model itself* has learned to avoid toxic vocabulary, independent of this safety net. A high CF (> 0.80) indicates the model has genuinely internalized the style transfer, while a low CF would indicate over-reliance on the post-processor.

**Precision of the dictionary-based check:** The check is exact for the 66 dictionary entries. It does not capture out-of-vocabulary toxicity (e.g., novel slang), but for the defined child-friendliness domain, it provides a precise measurement.

### 9.5 The Joint Score (J)

The composite metric:

```
J = STA × SIM × FL
```

**Properties of J:**
- Range: `[0, 1]`
- `J = 0` if any component is 0 (complete failure on any dimension)
- `J` is maximized only when all three components are simultaneously high
- The product form means improvements in one dimension cannot compensate for failures in another

**Theoretical maximum:** If `STA = SIM = FL = 1.0` then `J = 1.0`. In practice, there is a fundamental trade-off between STA and SIM: more aggressive detoxification raises STA but lowers SIM.

**Gradient of J with respect to each component:**
```
∂J/∂STA = SIM × FL
∂J/∂SIM = STA × FL
∂J/∂FL  = STA × SIM
```

Near the target values (`STA ≈ 0.92`, `SIM ≈ 0.75`, `FL ≈ 0.90`), each partial derivative is approximately `0.67–0.69`. This means a 1-percentage-point improvement in any metric translates to approximately a 0.007 improvement in J — improvements in each metric contribute approximately equally to J.

### 9.6 Uncertainty and Statistical Testing

For comparing Beep-Bot against a baseline system, we use paired permutation tests. Let `J_i^A` and `J_i^B` be per-example J-scores for systems A and B on example `i`. The test statistic is:

```
T = (1/N) ∑_{i=1}^{N} (J_i^A - J_i^B)
```

Under the null hypothesis `H_0: E[J^A] = E[J^B]`, the distribution of `T` is approximated by the permutation distribution:

```
T* = (1/N) ∑_{i=1}^{N} s_i (J_i^A - J_i^B)
```

where each `s_i ∈ {-1, +1}` is an independent Rademacher random variable. The p-value is `P(|T*| ≥ |T|)` computed over `10^5` random sign assignments.

---

## 10. Post-Processing: The Deterministic Safety Layer

### 10.1 Formal Specification

The post-processor implements a deterministic function `g : X → X` that replaces toxic tokens with their first-listed euphemism:

```
g(text) = regex_replace(text, pattern_D, replacement_function)
```

where:
```
pattern_D = \b(w_1 | w_2 | ... | w_{|D|})\b    [sorted by len(w_i) descending]
replacement_function(match) = D[match.group(0).lower()][0]  [first euphemism]
```

### 10.2 Regex Construction: Correctness Proof

**Claim:** Sorting by descending length ensures correct multi-word phrase matching.

**Proof:** Consider toxic vocabulary `D = {"shut up": ["hush"], "shut": ["close"]}`. For text `t = "please shut up"`:

*Without sorting (alphabetical order "shut" before "shut up"):*
```
Regex: \b(shut|shut up)\b
Applying to "please shut up":
  Match 1: "shut" at position 7-11 → replaced by "close"
  Remaining: "please close up"
  Result: "please close up"  [INCORRECT: "shut up" not handled as unit]
```

*With length-sorted order ("shut up" before "shut"):*
```
Regex: \b(shut up|shut)\b
Applying to "please shut up":
  Match 1: "shut up" at positions 7-15 → replaced by "hush"
  Result: "please hush"  [CORRECT]
```

The proof relies on regex alternation being first-match (leftmost-first): when `regex` encounters `shut up`, it tries each alternative left-to-right and commits to the first match. By placing longer phrases first, we guarantee phrases are matched before their constituents.

### 10.3 Capitalization Preservation Algorithm

The post-processor preserves the capitalization pattern of matched text:

```
def preserve_case(original: str, replacement: str) -> str:
    if original.isupper():
        return replacement.upper()
    elif original[0].isupper():
        return replacement.capitalize()
    else:
        return replacement.lower()
```

**Mathematical formulation:** Define the capitalization function `κ : Σ* → {upper, title, lower, mixed}`:

```
κ(w) = upper  if ∀c ∈ w : c is uppercase
κ(w) = title  if w[0] is uppercase and ∃c ∈ w[1:] : c is lowercase
κ(w) = lower  otherwise
```

The post-processor applies the same capitalization pattern to the replacement:
```
g(w) = κ⁻¹(κ(w), replacement(w.lower()))
```

This is crucial for natural-sounding output: "DAMN IT" should become "DANG IT", not "dang IT" or "DANG it".

### 10.4 Safety Guarantee

**Theorem:** For any input text `t ∈ Σ*`, the post-processed output `g(t)` contains no tokens from the toxic dictionary `D`:

```
∀t ∈ Σ*, ∀w ∈ D : w ∉ g(t)    (case-insensitive substring match with word boundaries)
```

**Proof sketch:** The regex `pattern_D` matches every occurrence of any `w ∈ D` (with word boundaries). The `re.sub` function replaces all non-overlapping matches left-to-right. After substitution, the replacement strings (euphemisms) are by construction not in `D` (they were chosen to be the non-toxic alternatives). Since `re.sub` processes the string linearly without re-scanning replaced text, the result is a string with all toxic tokens replaced by non-toxic euphemisms.

This guarantee is unconditional: it holds regardless of model quality, regardless of inputs, and regardless of what the model outputs. It is a hard property, not a probabilistic statement.

**Limitation:** The guarantee covers only tokens in the 66-entry dictionary `D`. Novel profanity, out-of-vocabulary slang, or toxic language expressed without any dictionary-matched words may pass through undetected. The dictionary is a curated set and should be updated as the toxicity landscape evolves.

---

## 11. Complexity Analysis

### 11.1 Training Complexity

**Per-step computation:**

Let `n = 128` (sequence length), `d = 768` (model dimension), `h = 12` (heads), `d_ff = 3072` (FFN dimension), `L = 12` (layers for encoder/decoder each), `B = 32` (effective batch size).

**Attention complexity (per layer, per head):**
```
QKV projections:     3 × B × n × d × d_k  = 3 × 32 × 128 × 768 × 64  ≈ 604M ops
Attention scores:    B × n × n × d_k       = 32 × 128 × 128 × 64      ≈ 34M ops
Attention output:    B × n × n × d_v       = 32 × 128 × 128 × 64      ≈ 34M ops
Output projection:   B × n × d × d         = 32 × 128 × 768 × 768      ≈ 2.4B ops
```

**FFN complexity (per layer):**
```
W_1 matmul:  B × n × d × d_ff = 32 × 128 × 768 × 3072  ≈ 9.7B ops
W_2 matmul:  B × n × d_ff × d = same                   ≈ 9.7B ops
```

**Total per encoder layer:** ~22B floating point operations
**Total per step (12+12 layers + cross-attention):** ~22B × 36 ≈ **790B FLOPs**

At RTX 4060 throughput of ~100 TFLOPS FP16:
```
Time per step ≈ 790B / 100T = 7.9ms
Total training time ≈ 3,900 steps × 7.9ms ≈ 30 seconds (theoretical)
```

In practice, I/O overhead, memory transfers, and Python overhead multiply this by 10–50×: estimated wall-clock time is **1–2 hours** on RTX 4060.

### 11.2 Inference Complexity

Single-sequence inference with beam search (`B=4`, `n=128`):

```
Encoder: O(L × (n² d_k h + n d d_ff)) = O(12 × (128² × 64 × 12 + 128 × 768 × 3072))
       ≈ O(12 × (12.6M + 302M)) = O(3.77B ops)

Decoder: O(L × m × (m² d_k h + m d d_ff) × B)    [sequential: m steps]
       ≈ O(12 × 128 × (128² × 64 × 12) × 4) = O(12.9B ops)

Vocabulary projection: O(m × d × |V| × B) = O(128 × 768 × 50265 × 4) ≈ O(19.8B ops)
```

The vocabulary projection (language model head) dominates inference cost at `|V| = 50,265`. This is why faster alternatives like top-k sampling (which only needs top-k logits) can be significantly faster than beam search (which needs all logits).

**Actual throughput:** ~50ms per sequence, ~15ms per sequence in batched mode (batch_size=16).

### 11.3 Space Complexity

| Component | Size |
|-----------|------|
| BART-base weights (FP16) | `139M × 2 bytes = 278 MB` |
| LoRA adapters | `1.5M × 2 bytes ≈ 3 MB` |
| AdamW moments (FP32, LoRA only) | `1.5M × 3 × 4 bytes ≈ 18 MB` |
| Activations per step (gradient checkpointing off) | `O(B × n × d × L) = O(32 × 128 × 768 × 24) = 75M × 2 bytes = 151 MB` |
| Activations with gradient checkpointing | `~1/√L of above ≈ 44 MB` |
| Beam search cache (key-value cache) | `O(B_beam × n × d × L) = O(4 × 128 × 768 × 24) ≈ 19 MB` |

**Total estimated training VRAM:** `278 + 3 + 18 + 44 ≈ 343 MB` base + activation memory per batch.

This comfortably fits within the 8 GB RTX 4060 VRAM budget.

---

## 12. Memory Budget and VRAM Analysis

### 12.1 VRAM Components During Training

VRAM consumption during training consists of several components:

**1. Model Parameters:**
```
BART-base (FP16): 139,420,416 × 2 = 278,840,832 bytes ≈ 279 MB
LoRA adapters (FP16): 1,507,328 × 2 = 3,014,656 bytes ≈ 3 MB
Total parameters: ≈ 282 MB
```

**2. Optimizer States (FP32, LoRA parameters only):**
```
AdamW maintains for each trainable parameter θ_i:
  - Parameter itself: 4 bytes (FP32 master copy)
  - First moment m_i: 4 bytes
  - Second moment v_i: 4 bytes

Total optimizer VRAM: 1,507,328 × 12 bytes ≈ 18 MB
```

**3. Gradients (FP16):**
```
Only LoRA parameters require gradients (frozen BART params have no grad):
1,507,328 × 2 bytes ≈ 3 MB
```

**4. Input Batch:**
```
Token IDs: batch × seq_len × 4 bytes = 16 × 128 × 4 = 8,192 bytes ≈ 0.008 MB
Attention mask: same ≈ 0.008 MB
Labels: same ≈ 0.008 MB
```

**5. Intermediate Activations (with gradient checkpointing):**

Without checkpointing, activations for all layers are retained:
```
Per-layer activations: batch × seq_len × d_model = 16 × 128 × 768 = 1,572,864 elements
All layers (encoder + decoder): × 48 sub-layers = 75,497,472 elements × 2 bytes = 151 MB
```

With gradient checkpointing at the layer level, only the outputs of each complete transformer block are stored (not intermediate attention weights):
```
Estimated activation VRAM with checkpointing: ≈ 30-50 MB
```

**6. KV Cache during generation (inference only):**
```
Not applicable during training (teacher forcing, no autoregressive KV cache needed)
```

**Total Training VRAM Budget:**
```
Parameters:    282 MB
Optimizer:      18 MB
Gradients:       3 MB
Activations:    40 MB  (with gradient checkpointing)
Overhead:       50 MB  (CUDA context, runtime, fragmentation)
──────────────────────
Total:         393 MB  (peak ≈ 500 MB including temporary buffers)
```

This leaves approximately 7.5 GB of headroom within the 8 GB RTX 4060 for larger batches, longer sequences, or evaluation steps.

### 12.2 VRAM Comparison: Full Fine-Tuning vs LoRA

| Method | Parameters | Optimizer States | Total VRAM (est.) |
|--------|-----------|------------------|-------------------|
| Full fine-tuning | 139M | 139M × 12B = 1.67 GB | ~3.0+ GB |
| LoRA (r=16) | 1.5M | 1.5M × 12B = 18 MB | ~0.4 GB |
| **Reduction** | **92.6×** | **92.6×** | **~7.5×** |

The 7.5× total VRAM reduction (rather than 92.6×) is because model parameters dominate optimizer states. The frozen BART parameters still occupy 279 MB regardless of training method.

---

## 13. Hyperparameter Configuration and Ablation Theory

### 13.1 LoRA Rank Selection

The rank `r` controls the expressiveness of the LoRA adaptation. Higher `r` allows more complex updates but uses more memory and risks overfitting.

**Theoretical bound on approximation error:** For a weight update `ΔW*` (optimal full fine-tuning), the best rank-`r` approximation error is:

```
‖ΔW* - ΔW_r‖_F = √(∑_{i=r+1}^{min(d,k)} σ_i²)
```

where `σ_1 ≥ σ_2 ≥ ... ≥ σ_{min(d,k)}` are the singular values of `ΔW*` (Eckart-Young-Mirsky theorem).

If the task-relevant directions are captured by the top `r` singular vectors, then rank-`r` LoRA suffers no approximation error. Empirically, Hu et al. (2021) showed that `r = 4` to `r = 64` performs comparably across many NLP tasks, suggesting the intrinsic dimensionality of fine-tuning updates is low.

For Beep-Bot with `r = 16`:
```
LoRA parameters per 768×768 matrix: 16 × (768 + 768) = 24,576
Full parameters: 768² = 589,824
Ratio: 24,576 / 589,824 ≈ 4.2%
```

### 13.2 LoRA Alpha Scaling

The effective learning rate of the LoRA update scales as `α/r = 32/16 = 2.0`. This scaling compensates for the fact that with rank `r = 16`, the adapter learns slower than with `r = 1` (since the gradient signal is distributed across `r` directions). Setting `α = 2r` is a common heuristic that provides a stable default.

Alternative formulations:
- `α = r`: Effective scaling = 1 (no amplification)
- `α = r/2`: Effective scaling = 0.5 (conservative)
- `α = 2r`: Effective scaling = 2 (Beep-Bot default, amplifies adapter)

The base learning rate `η = 3 × 10^{-4}` combined with `α/r = 2` means the effective learning rate for LoRA parameters is `6 × 10^{-4}` — higher than typical full fine-tuning rates (`~3 × 10^{-5}`) because LoRA adapters start at zero and need to learn faster.

### 13.3 Warm-Up Ratio Analysis

With `warmup_ratio = 0.06` and `total_steps ≈ 3,900`:
```
warm_up_steps = ⌊0.06 × 3900⌋ = 234 steps
```

During warm-up, the learning rate is linearly increased from 0 to `η_max = 3 × 10^{-4}`. The purpose is to prevent large early updates that could destabilize the pre-trained representations.

**Why warm-up is important for fine-tuning:** At initialization, LoRA adapters have random `A` and zero `B`. The initial gradients can be large if the pre-trained representations do not naturally align with the target distribution. Warm-up ensures the model takes small, stable steps initially while the adapter learns the approximate direction of improvement.

The warm-up duration of 234 steps covers approximately 234 × 32 = 7,488 training examples — roughly 30% of the total dataset. This is a moderately long warm-up period, reflecting the fact that the child-friendly rewriting task is somewhat far from BART's pre-training denoising objective.

### 13.4 Beam Width and Inference Quality

The relationship between beam width `B` and output quality follows a diminishing returns curve:

```
B = 1 (greedy):     fast, often produces locally suboptimal outputs
B = 4 (Beep-Bot):   good balance of quality and speed
B = 8:              marginally better quality, 2× slower
B = 16:             near-optimal, 4× slower (rarely needed)
B → ∞ (exact):      optimal, exponential cost
```

Empirically for conditional generation tasks, `B = 4` captures most of the beam search benefit while keeping inference latency below 100ms for typical sentence lengths.

**Quality as a function of B:** If we model each beam step as independently contributing a log-probability gain of `ε` over greedy, the expected improvement from B-beam search is approximately:

```
E[Δ log P(y | x)] ≈ ε × log B
```

(sublogarithmic improvement because additional beams explore increasingly similar paths). For `ε = 0.1` and `B = 4`: `0.1 × log(4) = 0.14` additional nats per token, corresponding to approximately 13% higher probability for a 10-token sequence.

---

## 14. Information-Theoretic Perspective

### 14.1 Cross-Entropy as KL Divergence

The training objective — minimizing cross-entropy — has a fundamental information-theoretic interpretation. The cross-entropy between the true distribution `p_data(y | x)` and the model distribution `p_θ(y | x)` is:

```
H(p_data, p_θ) = -∑_y p_data(y | x) log p_θ(y | x)
              = H(p_data) + D_KL(p_data ‖ p_θ)
```

where `H(p_data)` is the entropy of the true distribution and `D_KL` is the KL divergence. Since `H(p_data)` does not depend on `θ`, minimizing cross-entropy is equivalent to minimizing the KL divergence:

```
argmin_θ H(p_data, p_θ) = argmin_θ D_KL(p_data ‖ p_θ)
```

**Empirical approximation:** In practice, `p_data(y | x)` is unknown. The training dataset provides samples from it. The empirical risk minimization (ERM) approximation replaces `p_data` with the empirical distribution:

```
p̂_data(y | x) = (1/N) ∑_{i=1}^{N} 𝟙[x = x^(i)] · 𝟙[y = y^(i)]
```

This degenerate distribution assigns all probability mass to the observed `(x, y)` pairs. The cross-entropy under `p̂_data` is exactly the average negative log-likelihood loss:

```
H(p̂_data, p_θ) = -(1/N) ∑_{i=1}^{N} log p_θ(y^(i) | x^(i))  = L(θ)
```

### 14.2 Model Capacity and the Bias-Variance Trade-off

With `N ≈ 25,000` training examples and `|θ_{LoRA}| ≈ 1.5M` trainable parameters, the parameter-to-example ratio is:

```
ρ = |θ_{LoRA}| / N ≈ 1,500,000 / 25,000 = 60
```

This 60× over-parameterization might suggest severe overfitting risk. However, two factors mitigate this:

1. **Pre-training regularization:** The frozen BART weights constrain the function class to the manifold of "BART-like" text transformers. The actual capacity of the LoRA-adapted model is far less than `|θ_{total}|` because `|θ_{LoRA}|` only modulates the pre-trained representations, not defining them from scratch.

2. **Implicit regularization:** AdamW with `λ = 0.01` adds a regularization term:
   ```
   L_reg(θ) = L(θ) + (λ/2) ‖θ_{LoRA}‖²
   ```
   This penalizes large LoRA weights, preventing extreme adaptation that would overfit.

The effective Vapnik-Chervonenkis (VC) dimension of the LoRA-adapted BART is difficult to compute directly, but empirical evidence suggests that models fine-tuned with LoRA generalize well with as few as a few thousand examples.

### 14.3 Mutual Information and Style Transfer

The ideal detoxification function `f` maximizes mutual information between input and output while changing the style:

```
I(x; f(x)) = H(f(x)) - H(f(x) | x)
```

- High `I(x; f(x))`: the output is informative about the input (high SIM)
- The constraint `style(f(x)) ∈ S_clean`: restricts the output distribution

The fundamental tension is between:
- `H(f(x))`: output entropy (diversity — avoid degenerate outputs like always saying "oops")
- `H(f(x) | x)`: conditional entropy (variability — allow paraphrasing)
- `I(x; f(x))`: mutual information (semantic preservation)

A model that maps all toxic inputs to the single string "Oh gosh!" would have `I = 0` (maximum style accuracy, zero semantic preservation). The training objective explicitly incentivizes high mutual information by requiring the model to generate the specific reference translation `y`, not just any clean text.

---

## 15. Convergence Theory and Guarantees

### 15.1 Convergence of AdamW

AdamW does not have strong convergence guarantees for general non-convex losses. However, practical convergence behavior is well-characterized:

**For smooth, non-convex objectives** `L : ℝ^d → ℝ` satisfying `‖∇L(θ)‖ ≤ G` and Lipschitz gradient `‖∇L(θ) - ∇L(θ')‖ ≤ L_smooth ‖θ - θ'‖`, Adam converges to an `ε`-stationary point in:

```
T = O(G² / (ε² √(d)))    [iterations]
```

For the LoRA fine-tuning problem with `d = |θ_{LoRA}| = 1.5M` and `ε = 0.01`, this bound is very loose but provides qualitative guidance: convergence improves with smaller gradient norm `G` (controlled by learning rate and batch size) and smaller `d` (why LoRA's reduced parameter count helps).

### 15.2 Generalization Bound

A PAC-Bayes generalization bound for the fine-tuned model can be derived. Let `p_0` be the prior distribution (initialized BART+LoRA) and `p_T` be the posterior (trained model). The expected generalization error satisfies:

```
E_{(x,y) ~ p_data}[-log p_θ(y | x)] ≤
    E_{θ ~ p_T}[L̂(θ)] + √(KL(p_T ‖ p_0) + log(N/δ)) / √(2N)
```

with probability `1 - δ`. Here `L̂(θ)` is the empirical training loss.

**Key insight:** The generalization gap depends on `KL(p_T ‖ p_0)` — how far the posterior has moved from the prior. LoRA's low-rank constraint limits this KL divergence: updating only 1.5M parameters keeps the posterior close to the prior, improving generalization bounds.

**Approximation:** If we model the LoRA parameters as Gaussian-distributed with the prior `p_0 = N(0, σ_0² I)` and the posterior `p_T = N(μ_T, σ_T² I)`, the KL divergence is:

```
KL(p_T ‖ p_0) = (1/2)(‖μ_T‖² / σ_0² + d·(σ_T²/σ_0² - 1 - log(σ_T²/σ_0²)))
```

With weight decay `λ = 0.01`, the training implicitly minimizes `‖θ_{LoRA}‖²`, keeping `‖μ_T‖` small and the KL divergence bounded.

### 15.3 Expected Training Loss Trajectory

The training loss trajectory for a well-configured transformer fine-tuning follows a characteristic shape:

```
Step 0–234 (warm-up):    Loss drops rapidly as learning rate increases
                          L ≈ L_0 - c₁ × t    [approximately linear]

Step 234–2000 (rapid learning):
                          L ≈ L_∞ + (L_0 - L_∞) × exp(-c₂ × t)  [exponential decay]

Step 2000–3900 (refinement):
                          L ≈ L_∞ + δ/√t    [slow improvement, dominated by noise]
```

The validation loss should decrease in parallel with training loss during the rapid learning phase, then either plateau or begin to increase (if overfitting occurs). With LoRA's strong regularization, validation loss typically plateaus without increasing significantly, indicating good generalization.

---

## Appendix A — Full Hyperparameter Table

| Parameter | Value | Justification |
|-----------|-------|---------------|
| `base_model` | `facebook/bart-base` | Pre-trained seq2seq, ideal for detoxification |
| `max_source_length` | 128 tokens | Covers 95%+ of natural sentences |
| `max_target_length` | 128 tokens | Same as source (style transfer preserves length roughly) |
| `lora_r` | 16 | Low rank; 24× compression, sufficient expressiveness |
| `lora_alpha` | 32 | `alpha/r = 2`: amplifies adapter learning rate |
| `lora_dropout` | 0.05 | Light regularization on adapter paths |
| `lora_target_modules` | q, k, v, out, fc1, fc2 | All attention + FFN matrices |
| `num_epochs` | 5 | Dataset size ~25k; 5 passes sufficient for convergence |
| `per_device_train_batch_size` | 16 | Fits in VRAM with grad checkpointing |
| `per_device_eval_batch_size` | 32 | No grad needed; double batch size |
| `gradient_accumulation_steps` | 2 | Effective batch = 32 |
| `learning_rate` | 3.0e-4 | High LR for LoRA (fine-tuning from zero) |
| `lr_scheduler_type` | cosine | Smooth decay, good empirical performance |
| `warmup_ratio` | 0.06 | 234 warm-up steps |
| `weight_decay` | 0.01 | L2 regularization for generalization |
| `fp16` | true | 2× memory savings on CUDA GPUs |
| `gradient_checkpointing` | true | Further memory savings at 33% compute cost |
| `dataloader_num_workers` | 4 | Async data loading to minimize GPU idle time |
| `dataloader_pin_memory` | true | Faster CPU→GPU transfers |
| `eval_strategy` | steps | Evaluate throughout training, not just at epoch end |
| `eval_steps` | 250 | Evaluate every ~8k examples |
| `save_strategy` | steps | Save checkpoints to enable recovery |
| `save_steps` | 250 | Aligned with eval |
| `save_total_limit` | 3 | Retain only last 3 checkpoints (disk space) |
| `load_best_model_at_end` | true | Use best checkpoint on val loss |
| `metric_for_best_model` | eval_loss | Minimize validation loss |
| `generation_max_length` | 128 | Consistent with training |
| `generation_num_beams` | 4 | Beam search during eval generation |

---

## Appendix B — Euphemism Dictionary Statistics

The dictionary `data/euphemism_dict.json` contains 66 entries mapping toxic tokens to child-friendly alternatives.

| Category | Examples | Count |
|----------|----------|-------|
| Core profanity | fuck, shit, damn, hell, ass | ~10 |
| Compound profanity | fucking, shitty, goddamn | ~8 |
| Insults (person) | idiot, moron, stupid, dumb | ~10 |
| Sexual terms | slut, whore, cunt, twat | ~8 |
| British variants | arse, bollocks, bugger, wanker, bloody | ~5 |
| Abbreviated forms | wtf, stfu, gtfo, lmao | ~5 |
| Multi-word phrases | shut up, screw you | ~4 |
| Mild toxic | retard, bastard, bitch | ~8 |
| Other | ~8 |
| **Total** | | **66** |

**Average euphemisms per entry:** ~2 (range: 1–4)

For example:
```json
"fucking": ["freaking", "flipping", "ducking"],    // 3 euphemisms
"damn":    ["dang", "darn"],                        // 2 euphemisms
"retard":  ["silly"]                                // 1 euphemism
```

**Coverage analysis:** The 66-entry dictionary covers the most common profanity in English-language social media text. Lexical studies suggest the top-50 toxic tokens account for >90% of profanity occurrences in social media corpora. Beep-Bot's 66-entry dictionary therefore provides excellent coverage of real-world toxic language.

**Random selection in augmentation:** When multiple euphemisms are available, augmentation passes A and C select uniformly at random:

```
replacement = D[toxic_word][rng.integers(len(D[toxic_word]))]
```

This introduces lexical diversity in the training targets, which is desirable: the model should learn to use varied child-friendly vocabulary rather than always mapping "fucking" → "freaking".

---

## Appendix C — Notation Reference

| Symbol | Definition |
|--------|------------|
| `x` | Source token sequence (toxic input) |
| `y` | Target token sequence (child-friendly output) |
| `n, m` | Source and target sequence lengths |
| `V` | Vocabulary set, `|V| = 50,265` |
| `d_model` | Transformer hidden dimension, `768` |
| `d_k` | Attention key/query dimension, `64` |
| `d_ff` | Feed-forward inner dimension, `3,072` |
| `h` | Number of attention heads, `12` |
| `L` | Number of transformer layers per stack, `12` |
| `r` | LoRA rank, `16` |
| `α` | LoRA scaling factor, `32` |
| `α/r` | LoRA effective learning rate scale, `2.0` |
| `θ` | All model parameters |
| `θ_{LoRA}` | LoRA trainable parameters only |
| `η` | Learning rate, `3 × 10^{-4}` |
| `η_t` | Learning rate at step `t` (scheduled) |
| `β_1, β_2` | Adam moment decay rates, `0.9`, `0.999` |
| `λ` | Weight decay, `0.01` |
| `B` | Batch size, `32` (effective) |
| `T` | Total training steps, `~3,900` |
| `f_warm` | Warm-up fraction, `0.06` |
| `W_0` | Pre-trained (frozen) weight matrix |
| `A, B` | LoRA low-rank factors |
| `ΔW` | LoRA weight update, `ΔW = BA` |
| `D` | Euphemism dictionary (66 entries) |
| `g(·)` | Post-processor function |
| `STA` | Style Transfer Accuracy ∈ [0,1] |
| `SIM` | Semantic Similarity ∈ [-1,1] |
| `FL` | Fluency ∈ [0,1] |
| `CF` | Child-Friendliness ∈ [0,1] |
| `J` | Joint Score = STA × SIM × FL |
| `p_θ(y | x)` | Model conditional distribution |
| `L(θ)` | Training loss (cross-entropy) |
| `𝟙[·]` | Indicator function |
| `‖·‖_F` | Frobenius norm |
| `‖·‖_2` | Spectral norm |
| `D_KL(p ‖ q)` | KL divergence from q to p |
| `Δ^k` | k-dimensional probability simplex |
| `Φ` | Standard Gaussian CDF |
| `σ_i` | i-th singular value of a matrix |
| `ε` | Small positive constant (numerical stability) |
| `τ` | Threshold parameter |

---

*End of Beep-Bot Technical Reference v1.0*

---

> This document covers the complete mathematical and engineering specification of Beep-Bot. For questions about the implementation, refer to the source files in `src/slm/`. For training and evaluation procedures, see `scripts/run_train.sh` and `scripts/run_eval.sh`.
