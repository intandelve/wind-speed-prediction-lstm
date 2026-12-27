
# import numpy as np
# import torch
# import torch.nn as nn
# from torch.utils.data import TensorDataset, DataLoader
# from pathlib import Path

# from model import WindSpeedLSTM

# # Configuration
# BATCH_SIZE = 64
# EPOCHS = 50
# LEARNING_RATE = 0.001
# PATIENCE = 10

# # Device
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print("Using device:", device)

# # Load prepared data
# data = np.load("data/processed/lstm_data.npz")

# X_train = torch.tensor(data["X_train"], dtype=torch.float32)
# y_train = torch.tensor(data["y_train"], dtype=torch.float32).unsqueeze(1)

# X_val = torch.tensor(data["X_val"], dtype=torch.float32)
# y_val = torch.tensor(data["y_val"], dtype=torch.float32).unsqueeze(1)

# # DataLoaders
# train_dataset = TensorDataset(X_train, y_train)
# val_dataset = TensorDataset(X_val, y_val)

# train_loader = DataLoader(
#     train_dataset, batch_size=BATCH_SIZE, shuffle=True
# )
# val_loader = DataLoader(
#     val_dataset, batch_size=BATCH_SIZE, shuffle=False
# )

# # Model
# model = WindSpeedLSTM().to(device)

# criterion = nn.MSELoss()
# optimizer = torch.optim.Adam(
#     model.parameters(), lr=LEARNING_RATE
# )

# # Training
# best_val_loss = float("inf")
# patience_counter = 0

# Path("models").mkdir(exist_ok=True)

# for epoch in range(EPOCHS):
#     model.train()
#     train_loss = 0.0

#     for X_batch, y_batch in train_loader:
#         X_batch = X_batch.to(device)
#         y_batch = y_batch.to(device)

#         optimizer.zero_grad()

#         predictions = model(X_batch)
#         loss = criterion(predictions, y_batch)

#         loss.backward()
#         optimizer.step()

#         train_loss += loss.item() * X_batch.size(0)

#     train_loss /= len(train_dataset)

#     # Validation
#     model.eval()
#     val_loss = 0.0

#     with torch.no_grad():
#         for X_batch, y_batch in val_loader:
#             X_batch = X_batch.to(device)
#             y_batch = y_batch.to(device)

#             predictions = model(X_batch)
#             loss = criterion(predictions, y_batch)

#             val_loss += loss.item() * X_batch.size(0)

#     val_loss /= len(val_dataset)

#     print(
#         f"Epoch [{epoch + 1}/{EPOCHS}] "
#         f"Train Loss: {train_loss:.6f} "
#         f"Val Loss: {val_loss:.6f}"
#     )

#     # Save best model
#     if val_loss < best_val_loss:
#         best_val_loss = val_loss
#         patience_counter = 0

#         torch.save(model.state_dict(), "models/best_lstm.pth")
#     else:
#         patience_counter += 1

#     # Early stopping
#     if patience_counter >= PATIENCE:
#         print("Early stopping triggered.")
#         break

# print("\nTraining completed!")
# print("Best validation loss:", best_val_loss)
# print("Best model saved to models/best_lstm.pth")

# data.close()






import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import TensorDataset, DataLoader
from pathlib import Path
import pandas as pd
from model import WindSpeedLSTM

# =========================
# 1. Configuration
# =========================

BATCH_SIZE = 64
EPOCHS = 50
LEARNING_RATE = 0.001
PATIENCE = 10

# =========================
# 2. Device
# =========================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# =========================
# 3. Load prepared data
# =========================

data = np.load("data/processed/lstm_data.npz")

X_train = torch.tensor(data["X_train"], dtype=torch.float32)
y_train = torch.tensor(data["y_train"], dtype=torch.float32).unsqueeze(1)

X_val = torch.tensor(data["X_val"], dtype=torch.float32)
y_val = torch.tensor(data["y_val"], dtype=torch.float32).unsqueeze(1)

train_dataset = TensorDataset(X_train, y_train)
val_dataset = TensorDataset(X_val, y_val)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

# =========================
# 4. Initialize model
# =========================

model = WindSpeedLSTM().to(device)

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

# =========================
# 5. Training preparation
# =========================

best_val_loss = float("inf")
patience_counter = 0

train_losses = []
val_losses = []

Path("models").mkdir(exist_ok=True)
Path("data/processed").mkdir(parents=True, exist_ok=True)

# =========================
# 6. Training loop
# =========================

for epoch in range(EPOCHS):

    # Training phase
    model.train()
    train_loss = 0.0

    for X_batch, y_batch in train_loader:

        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()

        predictions = model(X_batch)
        loss = criterion(predictions, y_batch)

        loss.backward()
        optimizer.step()

        train_loss += loss.item() * X_batch.size(0)

    train_loss /= len(train_dataset)

    # Validation phase
    model.eval()
    val_loss = 0.0

    with torch.no_grad():

        for X_batch, y_batch in val_loader:

            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            predictions = model(X_batch)
            loss = criterion(predictions, y_batch)

            val_loss += loss.item() * X_batch.size(0)

    val_loss /= len(val_dataset)

    # Save loss history
    train_losses.append(train_loss)
    val_losses.append(val_loss)

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.6f} "
        f"Val Loss: {val_loss:.6f}"
    )

    # Save best model
    if val_loss < best_val_loss:

        best_val_loss = val_loss
        patience_counter = 0

        torch.save(
            model.state_dict(),
            "models/best_lstm.pth"
        )

    else:
        patience_counter += 1

    # Early stopping
    if patience_counter >= PATIENCE:

        print("\nEarly stopping triggered.")
        break

    # Save training history
history_df = pd.DataFrame({
    "epoch": range(1, len(train_losses) + 1),
    "training_loss": train_losses,
    "validation_loss": val_losses
})

history_df.to_csv(
    "data/processed/training_history.csv",
    index=False
)

print("- data/processed/training_history.csv")

# =========================
# 7. Plot training history
# =========================

plt.figure(figsize=(10, 5))

plt.plot(
    range(1, len(train_losses) + 1),
    train_losses,
    label="Training Loss"
)

plt.plot(
    range(1, len(val_losses) + 1),
    val_losses,
    label="Validation Loss"
)

plt.title("LSTM Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")

plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    "data/processed/training_loss.png",
    dpi=300
)

plt.close()

# =========================
# 8. Final results
# =========================

print("\nTraining completed!")
print(f"Best validation loss: {best_val_loss:.6f}")
print(f"Epochs completed: {len(train_losses)}")

print("\nSaved files:")
print("- models/best_lstm.pth")
print("- data/processed/training_loss.png")

data.close()
