# Session 7 — Multiple-Choice Questions (Parameters vs. Hyperparameters & Regularization)

## 1. Parameters vs. Hyperparameters & Data Split Hygiene

**Q1.** Which items are classified as **parameters** rather than **hyperparameters** in a neural network?

* A) Learning rate ($\alpha$), number of epochs, and regularization strength ($\lambda$)
* B) Weights ($W^{[l]}$) and biases ($b^{[l]}$) learned from training data via forward and backward propagation
* C) Hidden layer width ($n^{[l]}$), layer count ($L$), and optimizer choice
* D) Batch size and activation function selection

> **Answer:** **B** — Weights $W^{[l]}$ and biases $b^{[l]}$ are learned automatically during training, whereas $\alpha$, $\lambda$, epochs, batch size, and layer widths are hyperparameters.
> **Example:** In a 2-layer network, `W1` and `b1` are updated by `optimizer.step()`, while `lr=0.01` and `hidden_dim=16` are set before training starts.

**Q2.** Which dataset split is used to compare hyperparameter configurations ($\alpha$, $\lambda$, network depth/width) and guide early stopping before final evaluation?

* A) Training set only
* B) Validation (dev) set
* C) Test set
* D) Unscaled raw input array

> **Answer:** **B** — The validation (dev) set is used to compare hyperparameter settings and decide when to trigger early stopping.
> **Example:** Testing $\lambda \in \{0.001, 0.01, 0.1\}$ on `X_val` picks the best $\lambda$ without touching `X_test`.

**Q3.** What is a key risk of repeatedly tuning hyperparameters directly on the **test set**?

* A) It prevents gradient descent from updating biases
* B) It leaks test signal into model selection and produces overly optimistic generalization estimates
* C) It forces all weights to become exact zeros
* D) It eliminates the need for a cost function

> **Answer:** **B** — Tuning on the test set leaks test information into model choices, making final test accuracy overly optimistic.
> **Example:** If you pick the checkpoint with highest `X_test` accuracy after 20 runs, `X_test` no longer measures unseen generalization.

**Q4.** How should standardization statistics (training feature means $\mu$ and standard deviations $\sigma$) be handled across splits?

* A) Recomputed separately on validation and test sets before prediction
* B) Fitted strictly on the training split and reused unchanged on validation and test sets
* C) Treated as hyperparameters tuned via grid search on test data
* D) Set to zero before every forward pass

> **Answer:** **B** — Fit `StandardScaler` on `X_train` only, then call `.transform()` on `X_val` and `X_test` with those same $\mu$ and $\sigma$.
> **Example:** `scaler.fit_transform(X_train)` followed by `scaler.transform(X_val)` and `scaler.transform(X_test)`.

---

## 2. Generalization, Overfitting & Underfitting

**Q5.** What typically characterizes a high-capacity neural network that is **overfitting** (high variance)?

* A) High training loss and high validation loss
* B) Very low training loss paired with noticeably higher validation/test error
* C) Zero parameters in all hidden layers
* D) Identical predictions across every input sample

> **Answer:** **B** — Overfitting (high variance) shows near-zero training error alongside much higher validation/test error.
> **Example:** A model with 99.5% training accuracy but 72% validation accuracy has memorized training noise.

**Q6.** What happens if regularization strength $\lambda$ is set **too high**?

* A) Weights are shrunk excessively, flattening capacity and risking **underfitting** (high bias) on both train and validation data
* B) Training loss automatically drops to zero in one epoch
* C) Validation data becomes part of the gradient update step
* D) Backpropagation skips the chain rule

> **Answer:** **A** — Excessively large $\lambda$ forces weights near zero, flattening the model and causing underfitting (high bias).
> **Example:** Setting $\lambda = 100$ shrinks $W^{[l]} \approx 0$ so the network predicts nearly a constant value on both train and val sets.

**Q7.** Why are bias terms ($b^{[l]}$) typically left **unregularized** in neural networks?

* A) Biases cannot be differentiated with respect to cost
* B) Biases act as baseline shifts/offsets rather than feature slopes, so penalizing them rarely reduces variance and can cause unnecessary underfitting
* C) Biases are always larger than weights in every layer
* D) Regularizing biases makes the Frobenius norm undefined

> **Answer:** **B** — Biases only shift activation thresholds rather than scaling input features, so regularizing them risks underfitting without helping variance.
> **Example:** In PyTorch `AdamW` / weight decay setups, `bias` parameters are commonly excluded from weight decay while `weight` matrices are decayed.

---

## 3. L1, L2 Regularization, Elastic Net & Frobenius Norm

**Q8.** For a layer weight matrix $W^{[l]}$, what is the **L2 regularization** gradient term added to $dW_{\text{data}}^{[l]}$ in the regularized cost $J_{\text{L2}} = J_{\text{data}} + \frac{\lambda}{2m}\sum_{l=1}^{L}\Vert{}W^{[l]}\Vert{}_F^2$?

* A) $\frac{\lambda}{m} \operatorname{sign}(W^{[l]})$
* B) $\frac{\lambda}{m} W^{[l]}$
* C) $\frac{\lambda}{2m} \Vert{}W^{[l]}\Vert{}_1$
* D) $\alpha \cdot dW_{\text{data}}^{[l]}$

> **Answer:** **B** — Differentiating $\frac{\lambda}{2m}\|W^{[l]}\|_F^2$ with respect to $W^{[l]}$ gives $\frac{\lambda}{m}W^{[l]}$.
> **Example:** If $W = 2.0$, $\lambda = 0.1$, and $m = 10$, L2 adds $\frac{0.1}{10}(2.0) = 0.02$ to $dW$.

**Q9.** How does **L1 regularization** differ in its effect on weights compared to **L2 regularization**?

* A) L1 smoothly shrinks all weights proportionally without exact zeros, whereas L1 pushes weak weights toward **exact zero** (sparsity)
* B) L1 pushes weak or redundant weights toward **exact zero** (inducing sparsity), whereas L2 shrinks weights smoothly proportionally without forcing exact zeros
* C) L1 increases weight magnitudes exponentially
* D) L2 is only defined for non-differentiable step functions

> **Answer:** **B** — L1 adds a constant-magnitude nudge $\frac{\lambda}{m}\operatorname{sign}(W^{[l]})$ that drives weak weights to exact `0` (sparsity), while L2 shrinks weights proportionally.
> **Example:** On a noisy feature, L1 can push its weight to `0.0` (feature selection), whereas L2 shrinks it to something small like `0.003`.

**Q10.** What does **Elastic Net** combine?

* A) Batch normalization and dropout
* B) Both L1 ($\lambda_1 \Vert{}W\Vert{}_1$) and L2 ($\frac{\lambda_2}{2}\Vert{}W\Vert{}_F^2$) penalties
* C) Momentum and early stopping without a loss function
* D) Forward pass only and zero backward passes

> **Answer:** **B** — Elastic Net combines both L1 ($\lambda_1\|W\|_1$) and L2 ($\frac{\lambda_2}{2}\|W\|_F^2$) penalties.
> **Example:** Using $\lambda_1 = 0.01$ and $\lambda_2 = 0.05$ drops useless features to `0` while keeping correlated features balanced.

**Q11.** For a matrix $W \in \mathbb{R}^{a \times b}$, which expression equals the **squared Frobenius norm** $\Vert{}W\Vert{}_F^2$?

* A) $\sqrt{\sum_{i=1}^{a}\sum_{j=1}^{b} W_{ij}^2}$
* B) $\sum_{i=1}^{a}\sum_{j=1}^{b} W_{ij}^2 = \operatorname{tr}(W^\top W)$
* C) $\sum_{i=1}^{a}\sum_{j=1}^{b} \vert{}W_{ij}\vert{}$
* D) $\max_{i,j} \vert{}W_{ij}\vert{}$

> **Answer:** **B** — The squared Frobenius norm sums all squared entries: $\sum_{i,j} W_{ij}^2 = \operatorname{tr}(W^\top W)$.
> **Example:** For $W = [[1, 2], [3, 4]]$, $\|W\|_F^2 = 1^2 + 2^2 + 3^2 + 4^2 = 30$ (no square root).

**Q12.** Why is the squared Frobenius norm $\Vert{}W^{[l]}\Vert{}_F^2$ (often with $\frac{1}{2m}$) convenient in L2 regularization?

* A) Squaring removes the square root so the penalty is smooth and differentiable, and $\frac{1}{2}$ cancels the exponent $2$ on differentiation to yield $\frac{\lambda}{m}W^{[l]}$
* B) It makes weight matrices non-square automatically
* C) It replaces the need for a learning rate $\alpha$
* D) It prevents any weight updates during training

> **Answer:** **A** — Squaring removes the square root for smooth differentiation, and $\frac{1}{2}$ cancels the factor of $2$ in the derivative.
> **Example:** $\frac{d}{dW}\left(\frac{\lambda}{2m} W^2\right) = \frac{\lambda}{2m}(2W) = \frac{\lambda}{m}W$.

---

## 4. Training Dynamics, Edge Cases & Lab Workflow

**Q13.** In the L2 weight update $W^{[l]} \leftarrow \left(1 - \frac{\alpha \lambda}{m}\right)W^{[l]} - \alpha\, dW_{\text{data}}^{[l]}$, what edge case occurs if $\frac{\alpha \lambda}{m} > 1$?

* A) The weight-decay multiplier becomes negative, causing oscillation or divergence
* B) Validation accuracy is guaranteed to equal $100\%$
* C) Batch size $m$ automatically doubles
* D) Gradients become identical across all epochs

> **Answer:** **A** — When $\frac{\alpha\lambda}{m} > 1$, the factor $\left(1 - \frac{\alpha\lambda}{m}\right)$ becomes negative, flipping weight signs every step and causing oscillation or divergence.
> **Example:** If $\alpha = 0.5$, $\lambda = 30$, and $m = 10$, then $1 - \frac{15}{10} = -0.5$, reversing the weight sign on every update.

**Q14.** Why should you log **both** unregularized data loss ($J_{\text{data}}$) and total regularized cost ($J_{\text{total}}$) during experiments across different $\lambda$ values?

* A) Because $J_{\text{total}}$ includes the penalty term and increases with $\lambda$, making raw $J_{\text{total}}$ misleading when comparing classification/data fit across different $\lambda$ settings
* B) Because $J_{\text{data}}$ is only computed on the test set
* C) Because L1 penalty is always negative
* D) Because gradient checking cannot run when $\lambda = 0$

> **Answer:** **A** — $J_{\text{total}}$ includes the $\lambda$-scaled penalty, so larger $\lambda$ raises $J_{\text{total}}$ even when data fit is unchanged.
> **Example:** Comparing $J_{\text{data}}$ separately lets you see whether higher $\lambda$ actually improved or hurt fit on the dataset.

**Q15.** What happens if input features have widely different numeric scales (e.g., one feature in thousands and another near $0$–$1$) when applying weight regularization?

* A) Regularization applies equally to all weight entries regardless of feature scale, penalizing weights on smaller-scale features disproportionately unless features are scaled first
* B) Unscaled features make backpropagation unnecessary
* C) L2 regularization automatically rescales input columns to unit variance
* D) Gradient descent stops after one epoch

> **Answer:** **A** — A feature in thousands needs tiny weights while a $[0, 1]$ feature needs larger weights, so uniform regularization penalizes the small-scale feature's weights much harder.
> **Example:** If salary is in `[20000, 100000]` and age ratio is in `[0, 1]`, standardize both with `StandardScaler` before applying L2 regularization.
