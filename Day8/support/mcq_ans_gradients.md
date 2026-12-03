# Session 9 — MCQ Answers & Examples (Gradients & Gradient Checking)

**Track:** Next-Gen AI: Deep Neural Networks | **Topics:** Vanishing & Exploding Gradients, Numerical Gradient Checking & Lab Diagnosis

---

### Q1. Vanishing Gradients & Chain-Rule Decay
**Answer:** **A) Because each layer multiplies gradient terms by factors consistently smaller than $1$**

- **Explanation:** By the chain rule, the gradient at layer $1$ is a product of Jacobians/derivatives from layers $L$ down to $1$. Since $\sigma'(z) \le 0.25$ for `sigmoid` (and near $0$ when saturated), multiplying many factors $< 1$ causes exponential decay.
- **Example:** In a 10-layer sigmoid network where each layer contributes a factor of $\sim 0.25$, the gradient reaching layer 1 scales by $0.25^{10} \approx 9.5 \times 10^{-7}$.

---

### Q2. Effect of Vanishing Gradients on Learning
**Answer:** **A) Early layers update very slowly or stall while deeper layers adapt more readily**

- **Explanation:** Gradients near the output layer have fewer chain-rule multiplications, so they remain large enough to update weights. Early layers receive near-zero gradients, so their weights barely move.
- **Example:** After 50 epochs, `||dW[5]||` might be `0.05` while `||dW[1]||` is `1e-8`, leaving early feature extractors essentially frozen at their random initialization.

---

### Q3. Exploding Gradients & Instabilities
**Answer:** **B) Gradient norms grow exponentially with depth, causing wild parameter updates, oscillating loss, or `NaN` / `inf` values**

- **Explanation:** When weight matrices have singular values $> 1$ (or large initialization), repeated multiplication across layers causes gradients to grow exponentially, leading to huge updates that overshoot and overflow floating-point limits.
- **Example:** If each layer amplifies gradients by $2.0$ across 20 layers, the gradient scales by $2^{20} \approx 10^6$, causing loss to jump from `0.7` to `inf` or `NaN`.

---

### Q4. Silent `NaN` Propagation
**Answer:** **A) It can silently poison parameter updates across subsequent iterations**

- **Explanation:** In IEEE 754 floating-point arithmetic, any operation involving `NaN` produces `NaN`. Once a single `NaN` enters `W` via `W -= lr * dW`, all subsequent forward passes, losses, and gradients become `NaN`.
- **Example:** If `dW[2][0, 3] = NaN`, then `W[2][0, 3]` becomes `NaN`, which makes `Z[2]`, `A[2]`, `loss`, and every downstream gradient `NaN` on the very next step.

---

### Q5. Central Finite-Difference Formula
**Answer:** **A) $\frac{J(\theta_i + \varepsilon) - J(\theta_i - \varepsilon)}{2\varepsilon}$**

- **Explanation:** Central difference evaluates $J$ symmetrically around $\theta_i$, canceling the first-order Taylor error term and achieving $O(\varepsilon^2)$ accuracy (much more accurate than forward difference $O(\varepsilon)$).
- **Example:** For $J(\theta) = \theta^2$ at $\theta = 3$ with $\varepsilon = 10^{-5}$: $\frac{(3.00001)^2 - (2.99999)^2}{2 \times 10^{-5}} = \frac{9.0000600001 - 8.9999400001}{2 \times 10^{-5}} = 6.0$, matching $J'(3) = 2(3) = 6$.

---

### Q6. Choosing Step Size $\varepsilon$ in Gradient Checking
**Answer:** **A) Too-small $\varepsilon$ suffers floating-point cancellation error; too-large $\varepsilon$ increases truncation error**

- **Explanation:** When $\varepsilon$ is too small (e.g., $10^{-15}$), $J(\theta + \varepsilon)$ and $J(\theta - \varepsilon)$ are nearly identical in float64, losing significant digits upon subtraction. When $\varepsilon$ is too large (e.g., $10^{-1}$), higher-order Taylor terms distort the linear approximation.
- **Example:** In `float64` (~15–17 digits of precision), $\varepsilon = 10^{-7}$ balances both errors, whereas $\varepsilon = 10^{-16}$ gives $J(\theta + \varepsilon) - J(\theta - \varepsilon) = 0.0$.

---

### Q7. Relative Error Target
**Answer:** **A) Around $10^{-7}$ or smaller**

- **Explanation:** Relative error is defined as $\text{rel\_err} = \frac{\|\nabla_{\text{ana}} - \nabla_{\text{num}}\|_2}{\|\nabla_{\text{ana}}\|_2 + \|\nabla_{\text{num}}\|_2}$. A value $\le 10^{-7}$ confirms your analytical backpropagation matches numerical differentiation.
- **Example:** `rel_err = 3.2e-9` -> backprop is correct; `rel_err = 1.5e-2` -> likely a bug in backprop (e.g., missing transpose, wrong activation derivative, or missing `1/m` factor).

---

### Q8. Practical Lab Workflow for Gradient Checking
**Answer:** **A) Finite differences perturb parameters one by one, so keeping dimensions small keeps checks fast, clear, and easy to debug**

- **Explanation:** Numerical gradient checking requires $2N$ forward passes for $N$ parameters. On a 1-million-parameter network, that's 2 million forward passes, whereas a tiny 10-parameter slice finishes in milliseconds.
- **Example:** Testing on a `2 -> 3 -> 1` network with `batch_size = 4` (~13 parameters) takes 26 fast forward passes and immediately exposes any shape or sign bug.
