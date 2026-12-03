# Session 8 — MCQ Answers & Examples

**Track:** Next-Gen AI: Deep Neural Networks | **Topics:** Inverted Dropout, Early Stopping, Data Augmentation & Ablation Workflows

---

### Q1. Purpose of Inverted Dropout Scaling
**Answer:** **B) To keep expected activation magnitudes consistent between training and deterministic test-time inference without rescaling weights at test time**

- **Explanation:** During training with drop probability $p$, each neuron is kept with probability $1 - p$. Dividing surviving activations by $(1 - p)$ ensures $\mathbb{E}[\tilde{a}] = (1 - p) \cdot \frac{a}{1 - p} + p \cdot 0 = a$, so at test time you can run the network as-is without multiplying weights by $(1 - p)$.
- **Example:** If $a = 10$ and $p = 0.5$ (keep_prob $= 0.5$), surviving activations are scaled to $10 / 0.5 = 20$. Half the time it's $20$ and half the time $0$, so the expected value is $0.5 \times 20 + 0.5 \times 0 = 10$, matching test time.

---

### Q2. Backward Pass Mask Alignment
**Answer:** **B) $d\tilde{A}^{[l]} = \frac{dA^{[l]} \odot D^{[l]}}{1 - p}$**

- **Explanation:** In the forward pass, $\tilde{A}^{[l]} = \frac{A^{[l]} \odot D^{[l]}}{1 - p}$. By the chain rule, the same cached mask $D^{[l]}$ and scaling factor $\frac{1}{1 - p}$ must be applied to the upstream gradient $dA^{[l]}$. Dropped units ($D^{[l]} = 0$) receive zero gradient, and kept units receive scaled gradients.
- **Example:** If $A = [4, 6]$, $D = [1, 0]$, $p = 0.5$, then forward $\tilde{A} = [8, 0]$. If upstream gradient $dA = [2, 3]$, then $d\tilde{A} = \frac{[2, 3] \odot [1, 0]}{0.5} = [4, 0]$.

---

### Q3. Evaluation Mode & Determinism
**Answer:** **A) Validation predictions become stochastic and non-deterministic across repeated passes over the same data**

- **Explanation:** With dropout active, each forward pass samples a different random binary mask, causing the same validation sample to produce different outputs and noisy validation loss/accuracy. Always call `model.eval()` in PyTorch (or `training=False` in TensorFlow/Keras) during evaluation.
- **Example:** Running `model(X_val)` twice in `model.train()` mode might output `[0.78, 0.22]` on the first pass and `[0.64, 0.36]` on the second pass for the exact same input.

---

### Q4. Early Stopping & Checkpoint Restoration
**Answer:** **A) Because the final epoch after `patience` non-improving checks typically has higher validation loss than the earlier best epoch**

- **Explanation:** Early stopping waits `patience` epochs *after* the best validation loss to confirm it isn't just temporary noise. By the time training stops, the model has usually begun to overfit, so restoring the saved best-epoch weights gives the optimal generalization performance.
- **Example:** If best `val_loss = 0.21` occurs at epoch 15 with `patience = 5`, training stops at epoch 20 when `val_loss = 0.29`. Restoring the epoch 15 checkpoint recovers the `0.21` model.

---

### Q5. Early Stopping & Data Leakage
**Answer:** **C) Monitoring test loss to choose the stopping epoch and best checkpoint**

- **Explanation:** The test set must remain completely unseen during training and model selection. Using test loss to decide when to stop or which checkpoint to keep leaks test-set information into the model selection process, producing an overly optimistic test score.
- **Example:** Stopping at epoch 12 because `test_loss` was lowest there means your reported test accuracy is tuned to that specific test set rather than measuring true unseen generalization.

---

### Q6. Strict Split Isolation for Data Augmentation
**Answer:** **B) Apply label-preserving augmentation strictly to the training split after splitting, keeping validation and test sets unmodified**

- **Explanation:** Augmenting *before* splitting allows near-duplicate augmented variants of the same original sample to land in both train and validation/test sets, causing data leakage and inflated evaluation metrics.
- **Example:** Split `X, y` into `X_train, X_val, X_test` first, then add Gaussian jitter `X_train + noise` only to `X_train`. Leave `X_val` and `X_test` untouched.

---

### Q7. Label-Preserving vs. Label-Destroying Augmentation
**Answer:** **C) Horizontally flipping or vertically inverting handwritten digits where orientation distinguishes classes (such as `6` vs. `9`)**

- **Explanation:** Data augmentation must preserve the true label. Flipping or rotating orientation-sensitive classes changes their semantic meaning, which teaches the model incorrect labels.
- **Example:** Vertically/horizontally flipping an image of `6` turns it into `9`, yet its label remains `6`—corrupting the training signal.

---

### Q8. Over-Regularization in Controlled Ablations
**Answer:** **A) Severe underfitting caused by overly aggressive regularization restricting effective capacity and training progress**

- **Explanation:** Dropping 60% of units ($p = 0.6$), adding heavy input noise, and stopping after only `patience = 2` epochs starves a compact network of capacity and training time, so it fails to fit even the training data.
- **Example:** Both `train_acc` and `val_acc` plateau around 55% (near random guessing for binary classification) instead of `train_acc` climbing toward 90%+.
