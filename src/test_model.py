
import torch
from model import WindSpeedLSTM

model = WindSpeedLSTM()

# Batch of 32 sequences
sample_input = torch.randn(32, 28, 3)

prediction = model(sample_input)

print("Input shape:", sample_input.shape)
print("Output shape:", prediction.shape)
print("Total parameters:", sum(p.numel() for p in model.parameters()))
