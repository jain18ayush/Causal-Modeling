Each entry of W is NOT a probability. Not even close.

Each 
𝑊
𝑖
𝑗
W
ij
	​

 is:

✔️ A regression coefficient

How much latent variable j helps predict latent variable i

Under the constraints:

No cycles

Sparsity enforced by L1

Interventions mask out the effect of predicting intervened variables

✔️ Signed

Positive or negative slope from regression

Sign has no causal interpretation

Only the magnitude matters

✔️ Soft evidence of edge strength

Large |W| = strong dependency

Small |W| = weak/no dependency

❌ NOT

Not a probability

Not a confidence score

Not calibrated

Not comparable across datasets without normalization

Instead, you treat |W| as a score, then evaluate via PR curve, then threshold.

Let me summarize the full NOTEARS algorithm:

Initialize W randomly (or zeros)
Repeat until convergence:

Compute gradient of data fitting loss + penalty for h(W)
Update W using gradient descent
Adjust penalty weight if h(W) isn't close enough to zero


Output final graph (threshold small weights to exactly zero)



```
Each NOTEARS weight is a regression coefficient indicating how strongly one latent variable helps predict another in a linear surrogate model; it is not a probability or causal effect size, and only its magnitude (not its value) matters for determining edges.

```