ε_T ~ N(0, I_5)           # 5-dimensional standard normal (one per topic)
ε_S ~ N(0, σ_S²)          # scalar normal, σ_S = 0.1


## Endogenous Variables (Structural Equations)

### 1. Topic (T)

**Logit space:**
```
Z_T := f_Z(ε_T) = ε_T
```

**Simplex normalization:**
```
T := f_T(ε_T) = softmax(Z_T) = softmax(ε_T)
```

where `softmax(z)_i = exp(z_i) / Σ_j exp(z_j)`, so `T ∈ Δ⁴` (5-topic simplex).

### 2. Sentiment (S)
```
S := f_S(T, ε_S) = clip(α^T T + ε_S, -1, 1)
```

where:
- `α = [-0.9, -0.4, 0.0, 0.5, 0.9]^T` (topic sentiment profile)
- `α^T T` is the dot product (linear combination)
- `clip(·, -1, 1)` bounds sentiment to [-1, 1]

### 3. Text (X)
```
X := f_X(T, S, ε_lex) = render(T, S; ε_lex)
```

where `render` is a **stochastic** function:

1. **Select dominant topic:**
```
   topic_idx := argmax(T)
   topic_name := topics[topic_idx]
```

2. **Select subject deterministically:**
```
   subject_list := subjects[topic_name]
   subject_idx := ⌊|S| × 1000⌋ mod |subject_list|
   subject := subject_list[subject_idx]
```

3. **Select sentiment word (binned):**
```
   sent_idx := Σ_{i=1}^4 𝟙{S > threshold_i}
   feeling := sentiment_words[sent_idx]
```
   where `thresholds = [-0.6, -0.2, 0.2, 0.6]`.

4. **Select template deterministically:**
```
   template_idx := hash((T, S)) mod |templates|
   template := templates[template_idx]
```

5. **Compose:**
```
   X := template.format(subject=subject, feeling=feeling)
```

Note: `ε_lex` represents implicit lexical variation but is absorbed into the deterministic hash function here (no additional stochasticity).

---

## Full SCM in Compact Form
```
Exogenous:
  ε_T ~ N(0, I_5)
  ε_S ~ N(0, 0.1²)

Endogenous:
  T := softmax(ε_T)
  S := clip(α^T T + ε_S, -1, 1)
  X := render(T, S)

Parameters:
  α = [-0.9, -0.4, 0.0, 0.5, 0.9]^T
```

---

## Intervention Operators

### do(T) - Hard intervention on topic

**Operation:**
```
do(T = t*):
  T := t*                              # override T
  S := clip(α^T t* + ε_S', -1, 1)     # recompute S with fresh ε_S' ~ N(0, 0.1²)
  X := render(t*, S)                   # recompute X
```

In practice, we set `t* = one_hot(j)` for target topic `j`.

### do(S) - Hard intervention on sentiment

**Operation:**
```
do(S = s*):
  T := T                               # keep original T
  S := s*                              # override S
  X := render(T, s*)                   # recompute X
```

In practice, we set `s* = S_base + δ_S` where `δ_S ~ Uniform(-0.8, 0.8)`.

---

## Causal Graph
```
    ε_T ──→ T ──→ S ──→ X
            │         ↗
            └────────┘
            
    ε_S ──────────→ S
```

**Adjacency matrix (latent variables only):**
```
W = [[0, 1],    # T → S (row 0 causes column 1)
     [0, 0]]    # S → ∅
```

**Structural equations in function notation:**
```
T = f_T(ε_T)
S = f_S(T, ε_S) = clip(α^T f_T(ε_T) + ε_S, -1, 1)
X = f_X(T, S)   = render(f_T(ε_T), f_S(T, ε_S))
```

---

## Distribution Notation

**Joint observational distribution:**
```
P(T, S, X) = P(ε_T) P(ε_S) δ(T - softmax(ε_T)) 
             × δ(S - clip(α^T T + ε_S, -1, 1))
             × δ(X - render(T, S))
```

**Interventional distributions:**
```
P^{do(T=t*)}(S, X) = P(ε_S) δ(S - clip(α^T t* + ε_S, -1, 1))
                      × δ(X - render(t*, S))

P^{do(S=s*)}(T, X) = P(ε_T) δ(T - softmax(ε_T))
                      × δ(X - render(T, s*))