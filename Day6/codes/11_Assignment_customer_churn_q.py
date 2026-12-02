"""
Assignment: Train a Shallow Neural Network for Customer Churn Prediction

Problem Statement:
You are given 24 customer records containing two features:
  1. monthly_spend_inr (average monthly spend in INR)
  2. support_tickets (number of support tickets opened last quarter)
The target label `y` is binary:
  - 1.0 -> Churned
  - 0.0 -> Retained

Your Task:
1. Standardize the input features `X` using mean and standard deviation along dim=0.
2. Complete `ShallowNet` as a shallow neural network (1 hidden layer + 1 output
   linear layer):
     - Hidden layer: Linear(input_dim -> hidden_dim) followed by ReLU or tanh
     - Output layer: Linear(hidden_dim -> 1) returning raw logits (no sigmoid inside forward)
3. Train the model for `epochs` using `nn.BCEWithLogitsLoss()` and a PyTorch optimizer.
4. Print training loss and training accuracy periodically, then evaluate on two new
   unseen customer records using `torch.sigmoid(logits)` and threshold `0.5`.

Rules:
- Do NOT replace the dataset with random or linspace data.
- Do NOT apply sigmoid inside `ShallowNet.forward()` when using `BCEWithLogitsLoss()`.
- Wrap inference code in `model.eval()` and `with torch.no_grad():`.
"""

import torch
import torch.nn as nn

torch.manual_seed(42)

# 24 explicit records: [monthly_spend_inr, support_tickets]
rows = [
    [4500.0, 0.0], [5200.0, 0.0], [4800.0, 1.0], [6000.0, 0.0], [5500.0, 1.0], [6200.0, 1.0],
    [4100.0, 1.0], [5800.0, 0.0], [4300.0, 2.0], [5100.0, 1.0], [3900.0, 2.0], [4700.0, 2.0],
    [2200.0, 4.0], [1800.0, 5.0], [2600.0, 3.0], [1500.0, 6.0], [2400.0, 4.0], [1900.0, 5.0],
    [2800.0, 3.0], [1400.0, 6.0], [2100.0, 5.0], [1700.0, 5.0], [2500.0, 4.0], [1200.0, 7.0],
]

# Target labels: 1.0 = Churned, 0.0 = Retained
labels = [
    [0.0], [0.0], [0.0], [0.0], [0.0], [0.0],
    [0.0], [0.0], [0.0], [0.0], [0.0], [0.0],
    [1.0], [1.0], [1.0], [1.0], [1.0], [1.0],
    [1.0], [1.0], [1.0], [1.0], [1.0], [1.0],
]

X = torch.tensor(rows, dtype=torch.float32)
Y = torch.tensor(labels, dtype=torch.float32)

# TODO 1: Standardize X using mean and std along dim=0 (keepdim=True)
# keepdim=True preserves shape (1, 2) so broadcasting subtracts/divides column-wise cleanly.
mean = X.mean(dim=0, keepdim=True)
std = X.std(dim=0, keepdim=True) + 1e-8  # small epsilon guards against division by zero
X_scaled = (X - mean) / std


class ShallowNet(nn.Module):
    """Shallow neural network: input_dim -> hidden_dim (activation) -> 1 logit."""

    def __init__(self, input_dim=2, hidden_dim=8):
        super().__init__()
        # TODO 2: Define hidden linear layer, hidden activation, and output linear layer
        # Hidden layer learns non-linear feature combinations; output layer emits 1 raw logit.
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        # TODO 3: Compute hidden activation and return raw output logits (shape: batch_size x 1)
        # Do NOT apply torch.sigmoid here because BCEWithLogitsLoss applies log-sigmoid internally.
        h = self.act(self.fc1(x))
        return self.fc2(h)


model = ShallowNet(input_dim=2, hidden_dim=8)

# TODO 4: Choose BCEWithLogitsLoss and an optimizer (e.g., SGD or Adam)
# BCEWithLogitsLoss combines Sigmoid + Binary Cross-Entropy in one numerically stable step.
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.05)

epochs = 400
for epoch in range(1, epochs + 1):
    # TODO 5: Implement zero_grad -> forward -> loss -> backward -> step
    model.train()
    optimizer.zero_grad()          # Clear gradients from the previous step
    logits = model(X_scaled)       # Forward pass -> raw logits
    loss = criterion(logits, Y)    # Compute BCE loss against binary targets
    loss.backward()                # Backpropagate gradients via autograd
    optimizer.step()               # Update weights and biases

    if epoch % 100 == 0 or epoch == 1:
        with torch.no_grad():
            logits = model(X_scaled)
            probs = torch.sigmoid(logits)
            preds = (probs >= 0.5).float()
            acc = (preds == Y).float().mean().item()
            loss_val = criterion(logits, Y).item()
        print(f"Epoch {epoch:3d} | Loss: {loss_val:.4f} | Train Acc: {acc * 100:.1f}%")

# Unseen test records: [monthly_spend_inr, support_tickets]
new_customers = torch.tensor(
    [
        [5000.0, 1.0],
        [1850.0, 5.0],
    ],
    dtype=torch.float32,
)

# TODO 6: Scale `new_customers` using training `mean` and `std`, run inference in eval/no_grad
# mode, convert logits to probabilities with torch.sigmoid(), and print Churned/Retained predictions.
model.eval()  # Switch to evaluation mode
with torch.no_grad():  # Disable gradient tracking during inference
    new_scaled = (new_customers - mean) / std
    test_logits = model(new_scaled)
    test_probs = torch.sigmoid(test_logits)
    for row, prob in zip(new_customers, test_probs):
        p = prob.item()
        label = "Churned" if p >= 0.5 else "Retained"
        print(f"Customer {row.tolist()} -> P(Churn)={p:.4f} -> {label}")