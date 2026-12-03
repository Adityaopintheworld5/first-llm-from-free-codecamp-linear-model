
import torch
from torch import nn
import matplotlib.pyplot as plt


# =========================
# 1. CREATE DATA
# =========================

weight = 0.7
bias = 0.3

start = 0
end = 1
step = 0.002

X = torch.arange(start, end, step).unsqueeze(dim=1)

y = weight * X + bias

torch.manual_seed(42)

# =========================
# 2. SPLIT DATA
# =========================

train_split = int(0.8 * len(X))

train_X = X[:train_split]
train_y = y[:train_split]

test_X = X[train_split:]
test_y = y[train_split:]


# =========================
# 3. VISUALIZE DATA
# =========================

def plot_predictions(
    train_data=train_X,
    train_labels=train_y,
    test_data=test_X,
    test_labels=test_y,
    predictions=None
):

    plt.figure(figsize=(10, 7))

    plt.scatter(
        train_data,
        train_labels,
        c="b",
        s=4,
        label="Training data"
    )

    plt.scatter(
        test_data,
        test_labels,
        c="g",
        s=4,
        label="Testing data"
    )

    if predictions is not None:

        plt.scatter(
            test_data,
            predictions,
            c="r",
            s=4,
            label="Predictions"
        )

    plt.legend(prop={"size": 14})
    plt.show()


plot_predictions()


# =========================
# 4. BUILD MODEL
# =========================

class LinearRegressionModel(nn.Module):

    def __init__(self):
        super().__init__()

        # Manually initialize weight and bias
        self.weight = nn.Parameter(
            torch.randn(1, dtype=torch.float)
        )

        self.bias = nn.Parameter(
            torch.randn(1, dtype=torch.float)
        )

    # Forward pass
    def forward(self, x):

        return self.weight * x + self.bias


# Create model
model_0 = LinearRegressionModel()


# =========================
# 5. LOSS FUNCTION
# =========================

loss_fn = nn.L1Loss()


# =========================
# 6. OPTIMIZER
# =========================

optimizer = torch.optim.SGD(
    params=model_0.parameters(),
    lr=0.01
)


# =========================
# 7. TRAINING LOOP
# =========================



epoch_counts = []
loss_values = []
test_loss_values = []
epoch_counts,loss_values,test_loss_values
