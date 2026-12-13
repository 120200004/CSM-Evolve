# FirstAutocorrIneq

Improve search_for_best_sequence() so it returns a nonempty Python list of finite, nonnegative real coefficients. Keep every coefficient within [0, 1000] and the sum at least 0.01; invalid outputs and execution errors are not improvements.

For a returned sequence a of length n, let b be its full self-convolution. Minimize C1 = 2n * max(b) / (sum(a))^2. The evaluator reports inv_c1 = 1/C1 and benchmark_ratio = 1.5031/C1; higher benchmark_ratio means lower C1. The reference 1.5031 is context, not a stopping point. Improve valid solution quality first, then consider runtime within the 600-second evaluation limit. Preserve the callable interface and avoid unsupported performance claims.
