# Session 10 — Questions, Answers & Explanations

**Track:** Next-Gen AI: Deep Neural Networks | **Topics:** Input/Feature Normalization, Batch Normalization, LayerNorm/GroupNorm/InstanceNorm & Lab Practices

---

## Part 1: Multiple Choice Questions (`mcq_q.md`)

### Q1. Input Normalization vs. Activation Normalization
Why does normalizing raw input features before training alone not completely prevent shifting distributions inside a deep neural network?

- **A)** Because as earlier layer weights update during training, intermediate pre-activations and activations inside deeper layers can still shift in scale and distribution
- **B)** Because input standardization sets all hidden layer biases to zero permanently
- **C)** Because activation normalization disables backpropagation across hidden layers
- **D)** Because raw inputs cannot be standardized when using gradient descent

**Answer:** **A**
- **Explanation:** Standardizing raw inputs only stabilizes the entry layer. During training, every gradient step changes earlier-layer weights, which shifts the distribution of inputs seen by deeper layers (Internal Covariate Shift).
- **Example:** Even if `X_train` is standardized to mean `0` and std `1`, after 10 epochs `W[1]` and `W[2]` may grow large, pushing `Z[3]` to values like `[-50, +80]` and saturating activations.

---

### Q2. Fitting Input Scalers Safely
When preparing train, validation, and test splits with a feature scaler (such as standardization to zero mean and unit variance), which practice prevents data leakage?

- **A)** Fit the scaler strictly on the training set and apply the learned scaling parameters to the validation and test sets
- **B)** Fit the scaler on the combined train, validation, and test data together before splitting
- **C)** Fit a separate scaler on the test set during final evaluation
- **D)** Skip scaling the training set and scale only the validation set

**Answer:** **A**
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
In Batch Normalization over a mini-batch $B = \{x_1, \dots, x_m\}$, after normalizing $\hat{x}_i = \frac{x_i - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}$, what do the learnable parameters $\gamma$ and $\beta$ do in $y_i = \gamma \hat{x}_i + \beta$?

- **A)** They allow the network to learn an appropriate scale and shift so normalized activations are not forced into a rigid unit-variance, zero-mean representation if another scale is helpful
- **B)** They replace the loss function with L1 regularization
- **C)** They convert mini-batch gradients into exact second-order Hessians
- **D)** They drop random neurons with probability $p$ during inference

**Answer:** **A**
- **Explanation:** Forcing every layer's output to mean `0`, variance `1` can restrict representational power (e.g., confining inputs to the linear region of `sigmoid`/`tanh`). Learnable $\gamma$ and $\beta$ let the network recover any optimal scale and shift—even the identity transform if needed.
- **Example:** If $\hat{x} = [-1, 0, 1]$ and the network learns $\gamma = 3, \beta = 2$, the output becomes $y = [-1, 2, 5]$.

---

### Q4. Running Population Statistics at Inference Time
Why does Batch Normalization track running population estimates $\mu_{\text{pop}}$ and $\sigma_{\text{pop}}^2$ (via momentum/moving averages) during training?

- **A)** So evaluation and inference can use fixed population statistics deterministically when mini-batches are absent or small
- **B)** So training loss is computed exclusively on the test split
- **C)** So $\epsilon$ can be removed from the variance denominator during training
- **D)** So learning rate is automatically set to zero after epoch 1

**Answer:** **A**
- **Explanation:** At test time you often predict on a single sample (`batch_size = 1`), where mini-batch mean/variance is undefined or noisy. Tracking running $\mu_{\text{pop}}$ and $\sigma_{\text{pop}}^2$ during training makes inference deterministic and batch-independent.
- **Example:** Running `model(x_single)` in `model.eval()` uses the saved `running_mean` and `running_var` rather than computing variance over 1 sample.

---

### Q5. Small Mini-Batch Size Edge Case in BatchNorm
What issue can arise when applying Batch Normalization with a mini-batch size of $1$ or very small batches?

- **A)** Batch variance $\sigma_B^2$ can become noisy or zero-variance, making careful $\epsilon$ handling and running statistics important
- **B)** The network automatically switches to Layer Normalization without warning
- **C)** Learnable parameters $\gamma$ and $\beta$ are deleted from the layer
- **D)** Forward propagation skips matrix multiplication completely

**Answer:** **A**
- **Explanation:** With `batch_size = 1`, $\sigma_B^2 = 0$, so without $\epsilon$ you would divide by zero; with very small batches (`batch_size = 2..4`), $\mu_B$ and $\sigma_B^2$ fluctuate wildly.
- **Example:** For a single-item batch `[50]`, $\mu_B = 50$ and $\sigma_B^2 = 0$. Without $\epsilon$, $\frac{50 - 50}{\sqrt{0}}$ is `NaN`; with $\epsilon = 10^{-5}$, it stays finite, and `LayerNorm` avoids batch-size dependence altogether.

---

### Q6. LayerNorm vs. BatchNorm
How does **Layer Normalization (LayerNorm)** differ from **Batch Normalization**?

- **A)** LayerNorm normalizes across features within each individual sample independently of batch size, whereas BatchNorm computes statistics across samples in a mini-batch
- **B)** LayerNorm requires `batch_size = 128` or larger to work
- **C)** BatchNorm normalizes within a single feature across time only, ignoring sample batches
- **D)** LayerNorm is only used when input features have negative values

**Answer:** **A**
- **Explanation:** BatchNorm normalizes each feature across the batch dimension $(N)$, whereas LayerNorm normalizes across the feature dimension $(D)$ for each sample independently—making LayerNorm ideal for Transformers, RNNs, and small-batch training.
- **Example:** For a batch of 2 samples with 3 features `[[1, 2, 3], [10, 20, 30]]`:
  - **BatchNorm** computes means per column: `[5.5, 11.0, 16.5]`.
  - **LayerNorm** computes means per row: `[2.0]` for sample 1 and `[20.0]` for sample 2.

---

### Q7. GroupNorm and InstanceNorm Use Cases
Which pairing accurately describes **Group Normalization (GroupNorm)** and **Instance Normalization (InstanceNorm)**?

- **A)** GroupNorm divides channels into groups and normalizes within each group per sample, while InstanceNorm normalizes per channel per single sample (common in style transfer and image generation)
- **B)** GroupNorm normalizes across the entire training set at once, while InstanceNorm normalizes across all layers simultaneously
- **C)** GroupNorm is only for text embeddings, while InstanceNorm is only for decision trees
- **D)** Neither GroupNorm nor InstanceNorm works per sample

**Answer:** **A**
- **Explanation:** Both normalize per sample (independent of batch size). GroupNorm groups channels (e.g., 32 channels into 8 groups of 4), while InstanceNorm normalizes each individual channel $(H \times W)$ separately.
- **Example:** For a single image of shape `(1, 64, 32, 32)`:
  - **InstanceNorm** computes 64 separate `(mean, var)` pairs (one per channel).
  - **GroupNorm** with `num_groups=8` computes 8 `(mean, var)` pairs (each over 8 channels).

---

### Q8. Evaluation Mode Mistake in Normalization Labs
During a normalization lab, you evaluate a BatchNorm model on validation/test data while leaving training/mini-batch statistics active instead of using inference mode (`training=False` / running population stats). What is the likely consequence?

- **A)** Predictions can become inconsistent or dependent on the evaluation batch rather than using steady learned population statistics
- **B)** The test set labels are automatically updated to match predictions
- **C)** `gamma` and `beta` are reset to `1.0` and `0.0`
- **D)** Gradient descent runs an extra epoch on the test set

**Answer:** **A**
- **Explanation:** Leaving `training=True` during evaluation makes each sample's prediction depend on whatever other samples happen to be in that validation/test batch, breaking determinism.
- **Example:** Evaluating the same image `x` alongside `[x, imgA, imgB]` vs. `[x, imgC, imgD]` in `model.train()` mode produces different logits for `x` because the batch mean/variance changes.

---

## Part 2: Quick Practice Questions (`assignment.md`)

### Q1. Recipe Scaling
Scaling `200` grams of flour and `2` grams of salt before mixing is most like:
- **A)** Input / feature normalization
- **B)** Pruning layers during inference
- **C)** Removing all biases from the network

**Answer:** **A**
- **Explanation:** Putting raw input features on a comparable scale before feeding them into the model is input/feature normalization.

---

### Q2. Running Averages at Inference
Why keep a running population average while training with mini-batches like `[4, 10, 16]`?
- **A)** So evaluation and inference can use steady learned statistics instead of noisy or missing mini-batch stats
- **B)** So training stops after the first mini-batch
- **C)** So test labels are used to update weights

**Answer:** **A**
- **Explanation:** At inference time, you may only have 1 sample, so using the running population mean and variance keeps predictions stable and deterministic.

---

### Q3. Single-Item Batch (`[50]`)
What happens when a batch has only one item like `[50]` and variance is tiny or zero?
- **A)** Variance is noisy or zero, making $\epsilon$ and running statistics (or batch-independent normalization) important
- **B)** The network automatically doubles the learning rate
- **C)** All weights become negative integers

**Answer:** **A**
- **Explanation:** A single-item batch has zero variance, so $\epsilon$ prevents division by zero, and running statistics or `LayerNorm` prevent instability.
