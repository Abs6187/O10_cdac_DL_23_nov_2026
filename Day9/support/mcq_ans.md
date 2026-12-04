# Session 10 — MCQ Answers & Examples

**Track:** Next-Gen AI: Deep Neural Networks | **Topics:** Input/Feature Normalization, Batch Normalization, LayerNorm/GroupNorm/InstanceNorm & Lab Practices

---

### Q1. Input Normalization vs. Activation Normalization
**Answer:** **A) Because as earlier layer weights update during training, intermediate pre-activations and activations inside deeper layers can still shift in scale and distribution**

- **Explanation:** Standardizing raw inputs only stabilizes the entry layer. During training, every gradient step changes earlier-layer weights, which shifts the distribution of inputs seen by deeper layers (Internal Covariate Shift).
- **Example:** Even if `X_train` is standardized to mean `0` and std `1`, after 10 epochs `W[1]` and `W[2]` may grow large, pushing `Z[3]` to values like `[-50, +80]` and saturating activations.

---

### Q2. Fitting Input Scalers Safely
**Answer:** **A) Fit the scaler strictly on the training set and apply the learned scaling parameters to the validation and test sets**

- **Explanation:** Computing mean/std on validation or test data leaks information about unseen samples into the training pipeline. Always `fit_transform` on `X_train`, and `transform` only on `X_val` and `X_test`.
- **Example:**
  ```python
  scaler.fit(X_train)
  X_train_s = scaler.transform(X_train)
  X_val_s   = scaler.transform(X_val)
  X_test_s  = scaler.transform(X_test)
  ```

---

### Q3. Batch Normalization Affine Transform
**Answer:** **A) They allow the network to learn an appropriate scale and shift so normalized activations are not forced into a rigid unit-variance, zero-mean representation if another scale is helpful**

- **Explanation:** Forcing every layer's output to mean `0`, variance `1` can restrict representational power (e.g., confining inputs to the linear region of `sigmoid`/`tanh`). Learnable $\gamma$ and $\beta$ let the network recover any optimal scale and shift—even the identity transform if needed.
- **Example:** If $\hat{x} = [-1, 0, 1]$ and the network learns $\gamma = 3, \beta = 2$, the output becomes $y = [-1, 2, 5]$.

---

### Q4. Running Population Statistics at Inference Time
**Answer:** **A) So evaluation and inference can use fixed population statistics deterministically when mini-batches are absent or small**

- **Explanation:** At test time you often predict on a single sample (`batch_size = 1`), where mini-batch mean/variance is undefined or noisy. Tracking running $\mu_{\text{pop}}$ and $\sigma_{\text{pop}}^2$ during training makes inference deterministic and batch-independent.
- **Example:** Running `model(x_single)` in `model.eval()` uses the saved `running_mean` and `running_var` rather than computing variance over 1 sample.

---

### Q5. Small Mini-Batch Size Edge Case in BatchNorm
**Answer:** **A) Batch variance $\sigma_B^2$ can become noisy or zero-variance, making careful $\epsilon$ handling and running statistics important**

- **Explanation:** With `batch_size = 1`, $\sigma_B^2 = 0$, so without $\epsilon$ you would divide by zero; with very small batches (`batch_size = 2..4`), $\mu_B$ and $\sigma_B^2$ fluctuate wildly.
- **Example:** For a single-item batch `[50]`, $\mu_B = 50$ and $\sigma_B^2 = 0$. Without $\epsilon$, $\frac{50 - 50}{\sqrt{0}}$ is `NaN`; with $\epsilon = 10^{-5}$, it stays finite, and `LayerNorm` avoids batch-size dependence altogether.

---

### Q6. LayerNorm vs. BatchNorm
**Answer:** **A) LayerNorm normalizes across features within each individual sample independently of batch size, whereas BatchNorm computes statistics across samples in a mini-batch**

- **Explanation:** BatchNorm normalizes each feature across the batch dimension $(N)$, whereas LayerNorm normalizes across the feature dimension $(D)$ for each sample independently—making LayerNorm ideal for Transformers, RNNs, and small-batch training.
- **Example:** For a batch of 2 samples with 3 features `[[1, 2, 3], [10, 20, 30]]`:
  - **BatchNorm** computes means per column: `[5.5, 11.0, 16.5]`.
  - **LayerNorm** computes means per row: `[2.0]` for sample 1 and `[20.0]` for sample 2.

---

### Q7. GroupNorm and InstanceNorm Use Cases
**Answer:** **A) GroupNorm divides channels into groups and normalizes within each group per sample, while InstanceNorm normalizes per channel per single sample (common in style transfer and image generation)**

- **Explanation:** Both normalize per sample (independent of batch size). GroupNorm groups channels (e.g., 32 channels into 8 groups of 4), while InstanceNorm normalizes each individual channel $(H \times W)$ separately.
- **Example:** For a single image of shape `(1, 64, 32, 32)`:
  - **InstanceNorm** computes 64 separate `(mean, var)` pairs (one per channel).
  - **GroupNorm** with `num_groups=8` computes 8 `(mean, var)` pairs (each over 8 channels).

---

### Q8. Evaluation Mode Mistake in Normalization Labs
**Answer:** **A) Predictions can become inconsistent or dependent on the evaluation batch rather than using steady learned population statistics**

- **Explanation:** Leaving `training=True` during evaluation makes each sample's prediction depend on whatever other samples happen to be in that validation/test batch, breaking determinism.
- **Example:** Evaluating the same image `x` alongside `[x, imgA, imgB]` vs. `[x, imgC, imgD]` in `model.train()` mode produces different logits for `x` because the batch mean/variance changes.

---

## Quick Practice Questions (`assignment.md`)

- **Q1 (Recipe Scaling):** **A)** Input / feature normalization
- **Q2 (Running Averages at Inference):** **A)** So evaluation and inference can use steady learned statistics instead of noisy or missing mini-batch stats
- **Q3 (Single-Item Batch `[50]`):** **A)** Variance is noisy or zero, making $\epsilon$ and running statistics (or batch-independent normalization) important
