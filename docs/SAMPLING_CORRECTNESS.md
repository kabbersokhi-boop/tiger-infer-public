# Sampling correctness

Temperature sampling uses the full assigned vocabulary. The smallest ID
breaks greedy ties when temperature is zero. Otherwise, FP64 softmax
subtracts the maximum finite assigned logit before dividing by positive
temperature, exponentiating and normalizing. Masked slots have exactly
zero probability. Nonfinite assigned inputs and invalid temperatures
fail. Tiny weights may underflow to zero under FP64 arithmetic.

For each prefix, the draft samples from its normalized distribution q and
retains that same array for verification. The target distribution p uses
the logits for the identical prefix, including a prior emitted pending
token when applicable. Independent uniform draws accept proposal x with
probability min(1, p(x)/q(x)). Each token x contributes accepted
probability min(p(x), q(x)). The probability left after rejection equals
the total positive part of p−q. Drawing from that positive residual
contributes max(0, p(x)−q(x)), leaving marginal p(x). The first mismatch
ends verification of candidate IDs. Complete acceptance uses the
following p to draw the bonus. Identical p and q accept all sampled
candidates. A zero residual on a rejection fails the request.

The request-local MT19937-64 uses its high 53 bits for exactly
representable draws in [0,1). Categorical selection uses cumulative
FP64 mass with strict upper endpoints and never selects zero-weight
intervals. Finite precision in the CDF, logits and KV cache limits the
implementation to the intended FP64-normalized FP32 model distribution.
A seed is reproducible for an identical inference policy, prompt and
hardware environment. Different schedules or baseline sampling can
consume a different sequence of draws. No top-k or top-p transforms apply.

The independent native tests draw 100,000 samples each from unequal,
identical, disjoint and partially overlapping categorical pairs. The
declared criterion is six binomial standard deviations for each
category, with exact zero counts where the target assigns zero mass.
Separate fixtures cover tiny residuals, overflow-resistant softmax,
masks, RNG endpoints and invalid probabilities.

[Leviathan, Kalman and Matias, Fast Inference from Transformers via Speculative Decoding, ICML 2023](https://proceedings.mlr.press/v202/leviathan23a.html)
