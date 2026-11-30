## Multiple-Choice Questions: Sessions 2–4 (Shallow Neural Networks, Logistic Regression, TensorFlow & PyTorch)

### Section A: Shallow Neural Networks & Logistic Regression (Sessions 2 & 3)

**Q1.** In binary logistic regression viewed as a single-neuron neural network, what do the model outputs represent after applying the sigmoid activation to $z = w^T x + b$?

* A) Raw unnormalized logits on $(-\infty, +\infty)$
* B) Estimated class probabilities $\hat{y} = P(y = 1 \mid x)$ on $(0, 1)$
* C) Squared prediction errors averaged across $m$ samples
* D) Gradients of the cost function with respect to $w$

> **Answer:** **B** — Sigmoid maps real-valued logits $z$ into $(0, 1)$, interpreted as estimated probability $P(y = 1 \mid x)$.
> **Example:** If $z = 1.5$, then $\hat{y} = \sigma(1.5) \approx 0.818$, meaning an 81.8% estimated probability that $y = 1$.

**Q2.** For a binary logistic regression model with linear score $z = w^T x + b$, what is the shape of the decision boundary in feature space where $\hat{y} = 0.5$?

* A) A curved parabola in feature space
* B) A step function jumping at every feature value
* C) A straight line or hyperplane ($w^T x + b = 0$) in feature space
* D) A circle centered at the origin

> **Answer:** **C** — Setting $w^T x + b = 0$ defines a linear boundary (line in 2D, hyperplane in higher dimensions).
> **Example:** With $z = 2x_1 + x_2 - 3$, the boundary $2x_1 + x_2 - 3 = 0$ is a straight line in 2D separating $\hat{y} \ge 0.5$ from $\hat{y} < 0.5$.

**Q3.** Why is Binary Cross-Entropy (Log Loss) generally preferred over Mean Squared Error (MSE) when training logistic regression with a sigmoid output?

* A) Binary cross-entropy avoids computing derivatives during training
* B) MSE with sigmoid creates a non-convex loss surface with flat plateaus that slow gradient descent
* C) Binary cross-entropy automatically standardizes input features to zero mean and unit variance
* D) MSE cannot be evaluated on floating-point predictions

> **Answer:** **B** — MSE composed with sigmoid produces a non-convex surface with flat regions where gradients become very small.
> **Example:** If $y = 1$ and $\hat{y} = 0.001$, MSE gives small gradient $2(\hat{y}-y)\hat{y}(1-\hat{y}) \approx -0.002$, whereas BCE gives steep gradient $\hat{y} - y = -0.999$.

**Q4.** How does clipping predicted probabilities $\hat{y}$ to $[\epsilon, 1 - \epsilon]$ (e.g., $\epsilon = 10^{-15}$) prevent numerical instability in Binary Cross-Entropy?

* A) It speeds up matrix multiplication on CPUs
* B) It prevents $\log(0)$ from evaluating to `-inf` or `NaN` when probabilities round to `0.0` or `1.0`
* C) It forces the decision threshold from `0.5` to `0.0`
* D) It removes the need for a learning rate $\alpha$ during gradient descent

> **Answer:** **B** — $\log(0)$ is undefined (`-inf`); clipping keeps inputs to $\log$ strictly positive inside $[\epsilon, 1 - \epsilon]$.
> **Example:** Clipping $\hat{y} = 0.0$ to $\epsilon = 10^{-15}$ makes $-\ln(10^{-15}) \approx 34.54$ instead of `-ln(0) = inf`.

**Q5.** Which statement accurately compares activation functions in shallow neural networks?

* A) ReLU squashes outputs strictly into $(0, 1)$ like sigmoid
* B) Tanh is centered around zero, while ReLU avoids saturation for positive inputs ($z > 0$)
* C) Sigmoid never saturates when $\vert{}z\vert{}$ is very large
* D) Hidden layers in shallow networks only work if they use linear activations

> **Answer:** **B** — Tanh outputs span $(-1, 1)$ centered around `0`, while ReLU is linear with slope `1` for $z > 0$.
> **Example:** $\tanh(-1) \approx -0.76$ and $\tanh(1) \approx +0.76$ (zero-centered), while $\text{ReLU}(5) = 5$ keeps gradient `1` without saturating.

**Q6.** In vectorized gradient descent for logistic regression with sigmoid and binary cross-entropy (where $A = \hat{y}$ is the prediction vector/matrix and $Y$ is the target), what is the error term $dz$?

* A) $A + Y$
* B) $A \odot (1 - A)$
* C) $A - Y$
* D) $\frac{1}{m}(A - Y)^2$

> **Answer:** **C** — For sigmoid + binary cross-entropy, the derivative of loss with respect to pre-activation $z$ simplifies cleanly to $A - Y$.
> **Example:** If predicted $\hat{y} = 0.8$ and actual $y = 1$, then $dz = 0.8 - 1 = -0.2$ (negative, pushing $z$ upward).

**Q7.** What happens during gradient descent when input features have vastly different scales (e.g., `50000` vs. `0.2`) or the learning rate $\alpha$ is set too large?

* A) Feature scaling becomes unnecessary because weights automatically normalize inputs
* B) Cost contours can elongate causing zig-zagging updates, and a high $\alpha$ can overshoot and diverge to `NaN`
* C) A large $\alpha$ guarantees reaching the global minimum in a single step
* D) Derivatives become exactly `1.0` across all iterations

> **Answer:** **B** — Disparate feature scales distort the loss landscape, and an overly large learning rate $\alpha$ can cause oscillation or divergence (`NaN`).
> **Example:** If feature 1 is salary (`50000`) and feature 2 is age (`0.2`), `lr = 0.1` causes huge updates on salary's weight and can diverge to `NaN`.

**Q8.** During backpropagation in a shallow network with a hidden layer, why must error signals pass through the hidden layer's activation derivative $g'(z)$?

* A) Because the chain rule multiplies local derivatives along each path from the cost $J$ back to earlier parameters
* B) Because $g'(z)$ converts training labels into one-hot vectors
* C) Because without $g'(z)$, the forward pass cannot cache intermediate activations
* D) Because $g'(z)$ replaces the learning rate $\alpha$

> **Answer:** **A** — By the chain rule, error sensitivity propagates backward through each layer's local derivative $g'(z)$.
> **Example:** For a ReLU hidden unit with $z_1 = -2$, $g'(z_1) = 0$, so multiplying by $g'(z_1)$ blocks gradient flow back to its weights.

**Q9.** When preparing a dataset in the lab workflow, where should scalers and missing-value imputers be fit?

* A) On the combined full dataset before splitting so all statistics match
* B) On the test set first so validation scores stay high
* C) Strictly on the training split, then applied to validation and test splits to prevent data leakage
* D) Only after training finishes on unscaled features

> **Answer:** **C** — Fitting preprocessing transformations only on training data avoids leaking test/validation distribution information.
> **Example:** Use `scaler.fit_transform(X_train)` and then `scaler.transform(X_test)`—never `fit` on `X_test`.

**Q10.** During training and evaluation, which diagnostic helps distinguish a bad learning rate/scaling issue from overfitting?

* A) Checking whether the cost curve rises, diverges to `NaN`, or stalls early versus comparing training performance against held-out test performance
* B) Shuffling the test labels at every epoch
* C) Removing all bias terms $b$ from every layer
* D) Setting the learning rate $\alpha = 0$ after epoch 1

> **Answer:** **A** — Optimization/scaling/learning-rate issues show up in training cost behavior, whereas overfitting shows up as a gap between strong train scores and weaker test scores.
> **Example:** If train loss drops from `0.70` to `0.02` while test accuracy stays at `55%`, the issue is overfitting rather than learning rate.

---

### Section B: Introduction to TensorFlow and PyTorch (Session 4)

**Q11.** What is the primary advantage of moving from hand-coded NumPy forward/backward passes to frameworks like TensorFlow/Keras and PyTorch as models grow more complex?

* A) Automatic differentiation (`autograd` / `GradientTape`), hardware acceleration across CPUs/accelerators, and modular layers/optimizers
* B) Elimination of the need to define loss functions or training loops
* C) Automatic immunity to shape mismatches or data leakage
* D) Conversion of all `float32` tensors into exact symbolic algebra expressions

> **Answer:** **A** — Frameworks automate reverse-mode AD, accelerate tensor ops on hardware, and provide modular layers, losses, and optimizers.
> **Example:** Instead of deriving and coding `dW1`, `db1`, `dW2`, `db2` in NumPy, `loss.backward()` in PyTorch computes all parameter gradients automatically.

**Q12.** Which three metadata attributes define a tensor's structure, numeric representation, and execution location in deep learning frameworks?

* A) `epoch`, `batch_size`, and `learning_rate`
* B) `shape`, `dtype`, and `device`
* C) `optimizer`, `metric`, and `checkpoint`
* D) `gradient`, `bias`, and `threshold`

> **Answer:** **B** — Every tensor has a `shape` (dimensions), `dtype` (numeric type such as `float32`), and `device` (`cpu` or accelerator like `cuda`).
> **Example:** A tensor created with `torch.zeros((32, 10), dtype=torch.float32, device='cpu')` has `shape=(32, 10)`, `dtype=float32`, and `device=cpu`.

**Q13.** Which runtime issue occurs when combining a tensor on `cpu` with a tensor on `cuda` (GPU), or mixing incompatible `dtype`s in an operation?

* A) Automatic conversion to string arrays without error
* B) Runtime errors or unintended memory/copy overhead due to device or dtype mismatch
* C) Faster convergence of gradient descent
* D) Automatic disabling of all gradients permanently

> **Answer:** **B** — Operations across mismatched devices or incompatible dtypes fail at runtime or require explicit transfers/casts.
> **Example:** Adding `x_cpu + y_cuda` raises `RuntimeError: Expected all tensors to be on the same device` unless moved with `.to(device)`.

**Q14.** How does eager execution differ from graph / compiled execution (`@tf.function` or `torch.compile`)?

* A) Eager execution compiles static graphs ahead of time, while graph mode forbids `print()` statements
* B) Eager execution evaluates operations immediately as Python runs for easy debugging, whereas compiled graph mode optimizes and fuses operations for higher throughput
* C) Graph mode only runs on CPUs and never uses accelerators
* D) Eager execution cannot compute gradients

> **Answer:** **B** — Eager mode runs ops immediately for easy inspection/debugging; compiled graphs optimize execution once shapes stabilize.
> **Example:** In eager mode you can `print(x.shape)` anywhere; wrapping a step in `@tf.function` or `torch.compile` fuses ops for faster repeated runs.

**Q15.** What can happen inside a compiled graph (`@tf.function` or `torch.compile`) if tensor shapes change repeatedly across calls?

* A) It automatically deletes the model weights
* B) It can trigger repeated graph retracing or compilation errors
* C) It converts dynamic tensors into static Python integers permanently
* D) It bypasses the loss function

> **Answer:** **B** — Changing input shapes can force repeated tracing/recompilation or cause errors in compiled graphs.
> **Example:** Calling `@tf.function` with batch sizes `32`, `17`, `9`, `4` on each step forces TensorFlow to retrace a new graph repeatedly.

**Q16.** In PyTorch, what happens if you forget to call `optimizer.zero_grad()` between training steps?

* A) Gradients are reset to `1.0` automatically
* B) New gradients accumulate on top of stale `.grad` values from previous steps
* C) `loss.backward()` raises a syntax error
* D) Model parameters freeze and stop updating

> **Answer:** **B** — PyTorch accumulates `.grad` across calls unless explicitly zeroed each iteration.
> **Example:** If step 1 has `grad = 2.0` and step 2 has `grad = 1.5` without `zero_grad()`, `.grad` becomes `3.5` instead of `1.5`.

**Q17.** In TensorFlow's `GradientTape` workflow, what does `with tf.GradientTape() as tape:` accomplish?

* A) It splits the dataset into training and validation batches
* B) It records operations during the forward pass so `tape.gradient(loss, params)` can compute derivatives via reverse-mode AD
* C) It plots the training loss curve automatically
* D) It converts Keras models into NumPy arrays

> **Answer:** **B** — `GradientTape` tracks forward operations to compute reverse-mode gradients with respect to watched/trainable variables.
> **Example:** Inside `with tf.GradientTape() as tape: loss = mse(y, model(x))`, `tape.gradient(loss, model.trainable_variables)` returns all gradients.

**Q18.** What is a **logit** in the context of model outputs and loss functions?

* A) The final evaluation metric printed after testing
* B) A raw, unnormalized output score produced before applying an activation like sigmoid or softmax
* C) A batch of shuffled training labels
* D) A random seed used for reproducibility

> **Answer:** **B** — Logits are unnormalized linear outputs prior to sigmoid/softmax normalization.
> **Example:** If `nn.Linear` outputs `z = 2.2`, `2.2` is the raw logit; applying `torch.sigmoid(2.2)` turns it into probability `0.90`.

**Q19.** Why is "double sigmoid / logit mismatch" a common bug when configuring classification models and losses?

* A) Applying sigmoid inside the network and then passing those probabilities into a loss that already expects raw logits (or vice versa) distorts probabilities and gradients
* B) Using `float32` instead of `float64` always causes a double sigmoid
* C) `DataLoader` cannot batch outputs after sigmoid
* D) `model.eval()` removes the final layer

> **Answer:** **A** — Matching output representation (logits vs. probabilities) to the loss function's expected input prevents double-transformation bugs.
> **Example:** Passing `torch.sigmoid(logits)` into `nn.BCEWithLogitsLoss()` applies sigmoid twice, squashing predictions toward `[0.5, 0.73]`.

**Q20.** Why should you call `model.eval()` and use `with torch.no_grad()` (or `tf.stop_gradient`) during inference/evaluation?

* A) To increase model depth by adding hidden layers
* B) To switch layers like Dropout/BatchNorm to inference behavior and avoid storing gradient graphs, saving memory and speeding up evaluation
* C) To shuffle the test dataset randomly every batch
* D) To convert `float32` weights into `float64`

> **Answer:** **B** — Inference mode disables training-specific layer behaviors and skips building gradient tapes, reducing memory use and overhead.
> **Example:** Before scoring `X_test`, run `model.eval()` and `with torch.no_grad(): preds = model(X_test)` so Dropout is off and no graph is stored.
