# Day 7 Revision & Self-Test (Sessions 7 & 8)

> **Covers:** Parameters vs. Hyperparameters, Overfitting/Underfitting, L1/L2/Elastic Net, Frobenius Norm, Dropout (Inverted Dropout), Early Stopping, and Data Augmentation.

---

## Part 1: Quick Concept Summary

### 1. Parameters vs. Hyperparameters & Data Hygiene
| Concept | What It Is | Examples |
| :--- | :--- | :--- |
| **Parameters** | Learned automatically from `X_train` via backprop | Weights $W^{[l]}$, biases $b^{[l]}$ |
| **Hyperparameters** | Set by you before training starts | Learning rate $\alpha$, $\lambda$, hidden units, epochs, batch size, dropout $p$ |
| **Train / Val / Test** | **Train** = learn weights; **Val** = tune settings & early stopping; **Test** = final exam | Fit `StandardScaler` on **Train only**; never tune on Test |

---

### 2. Generalization: Overfitting vs. Underfitting
- **Overfitting (High Variance):** Very low training loss, high validation/test error — model memorized noise.
  - *Fixes:* L1/L2 regularization, Dropout, Early Stopping, Data Augmentation, smaller network, more data.
- **Underfitting (High Bias):** High training loss **and** high validation loss — model is too simple or $\lambda$ / dropout $p$ is too strong.

---

### 3. L1, L2, Elastic Net & Frobenius Norm
| Method | Penalty Term | Gradient Added to $dW_{\text{data}}^{[l]}$ | Effect on Weights |
| :--- | :--- | :--- | :--- |
| **L2 (Weight Decay)** | $\frac{\lambda}{2m} \sum \|W^{[l]}\|_F^2$ | $+\frac{\lambda}{m} W^{[l]}$ | Smoothly shrinks all weights proportionally; keeps correlated features balanced |
| **L1 (Lasso)** | $\frac{\lambda}{m} \sum \|W^{[l]}\|_1$ | $+\frac{\lambda}{m} \operatorname{sign}(W^{[l]})$ | Pushes weak/useless weights to **exact `0`** (sparsity / feature selection) |
| **Elastic Net** | $\lambda_1 \|W\|_1 + \frac{\lambda_2}{2}\|W\|_F^2$ | Combined L1 + L2 | Sparsity (L1) + smooth grouping for correlated features (L2) |

- **Frobenius Norm Squared:** $\|W\|_F^2 = \sum_{i,j} w_{ij}^2$ (no square root so it's smooth to differentiate; the $\frac{1}{2}$ cancels the exponent `2`).
- **Why Biases ($b^{[l]}$) Are NOT Regularized:** $W$ controls steepness/wiggles (complexity), whereas $b$ only shifts the boundary left/right to the right baseline. Penalizing $b \to 0$ causes underfitting without simplifying the curve.
- **Scale & Stability Pitfalls:**
  - Always scale features first (`StandardScaler`), otherwise small-scale features get penalized unfairly.
  - Watch for $\frac{\alpha \lambda}{m} > 1$ in L2 updates ($1 - \frac{\alpha \lambda}{m} < 0$ flips weight signs and diverges).
  - Log **both** $J_{\text{data}}$ and $J_{\text{total}}$ when comparing different $\lambda$ values.

---

### 4. Dropout, Early Stopping & Data Augmentation
| Technique | How It Works | Key Rule / Pitfall |
| :--- | :--- | :--- |
| **Inverted Dropout** | Training: drop fraction $p$ using mask $D^{[l]}$ and scale survivors by $\frac{1}{1-p}$: $\tilde{A}^{[l]} = \frac{A^{[l]} \odot D^{[l]}}{1-p}$. Backprop reuses the **same** $D^{[l]}$. | Turn **off** at eval/test (`model.eval()`). Never apply to output logits. |
| **Early Stopping** | Monitor **validation loss**; stop after `patience` checks with no improvement and **restore best checkpoint weights**. | Never stop on train loss or test loss; use `patience > 0` so noise doesn't stop training too early. |
| **Data Augmentation** | Add **label-preserving** variations (e.g. small noise, horizontal flips for cats/dogs) to **training data only**. | **Split first, augment second** (otherwise leaked near-duplicates corrupt val/test). Don't flip `6` into `9`! |

---

## Part 2: Self-Test (Try Before Expanding!)

**Q1.** You get `Train Acc = 99.6%` and `Val Acc = 71.0%`. Which problem is this, and name 3 fixes from Day 7?
<details>
<summary>Show Answer</summary>

- **Problem:** **Overfitting (High Variance)**.
- **Fixes:** L2/L1 weight regularization, Dropout, Early Stopping, or Data Augmentation (on training data only).
</details>

---

**Q2.** You fit `StandardScaler` on the full dataset (`X`) before calling `train_test_split`. Why is that wrong?
<details>
<summary>Show Answer</summary>

- **Data leakage:** Validation/test means and standard deviations leak into training preprocessing. Always **split first**, then `fit_transform(X_train)` and `transform(X_val)` / `transform(X_test)`.
</details>

---

**Q3.** In `L2` regularization, why is there a `1/2` in $\frac{\lambda}{2m} \|W\|_F^2$?
<details>
<summary>Show Answer</summary>

- Differentiating $W^2$ brings down a factor of `2`, which cancels the `1/2` to give the clean gradient term $\frac{\lambda}{m} W$.
</details>

---

**Q4.** You want a model that automatically sets weights of useless features to **exact `0.0`**. Should you use L1 or L2?
<details>
<summary>Show Answer</summary>

- **L1 regularization** (adds constant-magnitude nudge $\frac{\lambda}{m}\operatorname{sign}(W)$, driving weak weights to exact `0`). L2 shrinks weights smoothly toward `0` without forcing exact zeros.
</details>

---

**Q5.** Why do we normally exclude bias terms $b^{[l]}$ from L2 regularization?
<details>
<summary>Show Answer</summary>

- Bias only shifts the activation/decision boundary left or right (baseline offset), not the slope/complexity. Penalizing $b \to 0$ forces the boundary toward `0` and causes **underfitting**.
</details>

---

**Q6.** With $\alpha = 0.5$, $\lambda = 30$, and $m = 10$, what happens in the L2 update $W \leftarrow \left(1 - \frac{\alpha\lambda}{m}\right)W - \alpha\, dW_{\text{data}}$?
<details>
<summary>Show Answer</summary>

- $\frac{\alpha\lambda}{m} = \frac{15}{10} = 1.5 > 1$, so $1 - 1.5 = -0.5$ (negative multiplier). Every step flips the sign of $W$, causing oscillation/divergence.
</details>

---

**Q7.** In Inverted Dropout with drop probability $p = 0.25$, by what factor are surviving activations multiplied during **training**, and by what factor during **testing**?
<details>
<summary>Show Answer</summary>

- **Training:** Multiplied by $\frac{1}{1 - p} = \frac{1}{0.75} \approx 1.333$ (keeps expected activation magnitude unchanged).
- **Testing (`model.eval()`):** Dropout is off ($p = 0$), so factor is **`1.0`** (no scaling needed).
</details>

---

**Q8.** During backprop with Inverted Dropout, you generate a brand-new random mask `D_new` instead of reusing the forward mask `D`. What breaks?
<details>
<summary>Show Answer</summary>

- Gradients get sent through neurons that were zeroed out (`0`) in the forward pass and blocked from neurons that actually produced the output — corrupting gradient updates.
</details>

---

**Q9.** Your Early Stopping loop triggers at epoch 42 with `patience = 5`. Which weights should you keep: epoch 42 or epoch 37?
<details>
<summary>Show Answer</summary>

- **Epoch 37** (the **best validation checkpoint** saved when validation loss reached its minimum, not the final epoch after 5 checks of worsening/stalled loss).
</details>

---

**Q10.** Why is horizontal flipping safe for a cat-vs-dog classifier, but **not** safe for MNIST digit `6` vs `9` or left/right turn road signs?
<details>
<summary>Show Answer</summary>

- Data augmentation must be **label-preserving**. Flipping cats/dogs keeps the same class, whereas flipping digits or directional road signs changes the true label!
</details>

---

**Q11.** Why should you log **both** $J_{\text{data}}$ and $J_{\text{total}}$ when comparing $\lambda = 0.0$ vs $\lambda = 0.1$?
<details>
<summary>Show Answer</summary>

- $J_{\text{total}} = J_{\text{data}} + \text{penalty}$ automatically rises as $\lambda$ increases, so comparing $J_{\text{total}}$ alone hides whether actual data fit improved or worsened.
</details>

---

**Q12.** What happens if you apply `A * B` vs `A @ B` in NumPy?
<details>
<summary>Show Answer</summary>

- `A * B` is **element-wise (Hadamard) multiplication** (e.g., applying a dropout mask $A \odot D$).
- `A @ B` is **matrix multiplication** (e.g., $W X$).
</details>
