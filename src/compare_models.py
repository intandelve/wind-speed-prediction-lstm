
import matplotlib.pyplot as plt
import numpy as np

models = ["Persistence", "LSTM"]

mae = [0.8163, 0.7088]
rmse = [1.0641, 0.9153]
r2 = [0.3936, 0.5513]

metrics = {
    "MAE (m/s)": mae,
    "RMSE (m/s)": rmse,
    "R²": r2
}

fig, axes = plt.subplots(1, 3, figsize=(13, 4))

for ax, (metric_name, values) in zip(axes, metrics.items()):

    bars = ax.bar(models, values)

    ax.set_title(metric_name)
    ax.set_ylabel("Score")
    ax.grid(axis="y", alpha=0.3)

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.4f}",
            ha="center",
            va="bottom"
        )

plt.suptitle("LSTM vs. Persistence Baseline")
plt.tight_layout()

plt.savefig(
    "data/processed/model_comparison.png",
    dpi=300
)

plt.close()

print("Model comparison chart saved!")
