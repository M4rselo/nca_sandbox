import matplotlib.pyplot as plt
import numpy as np
import torch
from IPython.display import clear_output

from nca.model import ALPHA_CHANNEL


def to_rgb(x: torch.Tensor) -> np.ndarray:
    """Nakłada premultiplikowany stan RGBA na białe tło do wyświetlenia."""
    rgb, alpha = x[:ALPHA_CHANNEL], x[ALPHA_CHANNEL : ALPHA_CHANNEL + 1]
    return (rgb + 1 - alpha).clamp(0, 1).permute(1, 2, 0).cpu().numpy()


class Plotter:
    def __init__(self, title: str):
        self.title = title
        self.losses = []

    def update_stats(self, loss: float) -> None:
        self.losses.append(loss)

    def plot(self, loss: float, state: torch.Tensor) -> None:
        self.update_stats(loss)
        iterations = range(1, len(self.losses) + 1)
        clear_output(wait=True)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

        ax1.plot(iterations, self.losses, label=f"Loss: {self.losses[-1]:.4f}")
        ax1.set_xlabel("Iteration")
        ax1.set_yscale("log")
        ax1.set_title(self.title)
        ax1.legend()

        ax2.imshow(to_rgb(state[0]))
        ax2.axis("off")
        plt.show()
        