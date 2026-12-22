import matplotlib.pyplot as plt
import numpy as np
import torch
import math
from matplotlib.axes import Axes
from itertools import zip_longest
from collections.abc import Sequence
from IPython.display import clear_output

from nca.model import ALPHA_CHANNEL


def to_rgb(x: torch.Tensor) -> np.ndarray:
    """Nakłada premultiplikowany stan RGBA na białe tło do wyświetlenia."""
    rgb, alpha = x[:ALPHA_CHANNEL], x[ALPHA_CHANNEL : ALPHA_CHANNEL + 1]
    return (rgb + 1 - alpha).clamp(0, 1).permute(1, 2, 0).cpu().numpy()


def draw_state(ax: Axes, state: torch.Tensor, title: str | None = None) -> Axes:
    """Rysuje pojedynczy stan jako obraz RGB na białym tle.

    Args:
        ax: osie do rysowania.
        state: stan o kształcie (C, H, W), gdzie C >= 4.
        title: podpis obrazu. Domyślnie bez podpisu.
 
    Returns:
        Osie z narysowanym stanem.
    """
    
    ax.imshow(to_rgb(state))
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    
    return ax


def show_states(states: torch.Tensor, titles: Sequence[str] | None = None,
                ncols: int | None = None, panel_size: float = 2.0) -> plt.Figure:
    """Rysuje siatkę stanów jako obrazy RGB na białym tle.

    Args:
        states: stany o kształcie (N, C, H, W), gdzie C >= 4.
        titles: podpisy kolejnych obrazów. Domyślnie indeksy stanów.
        ncols: liczba kolumn siatki. Domyślnie wszystkie stany w jednym rzędzie.
        panel_size: rozmiar jednego obrazu w calach.

    Returns:
        Figura z narysowaną siatką.

    Raises:
        ValueError: gdy liczba podpisów różni się od liczby stanów.
    """
    
    num_states = states.shape[0]
    if ncols is None:
        ncols = num_states
    if titles is None:
        titles = [f"[{i}]" for i in range(num_states)]
    if len(titles) != num_states:
        raise ValueError(f"Expected {num_states} titles, got {len(titles)}.")
        
    nrows = math.ceil(num_states / ncols)
    figsize = (panel_size * ncols, panel_size * nrows)
    fig, axes = plt.subplots(nrows, ncols, squeeze=False, figsize=figsize,
                             layout="constrained")
    
    for ax, state, title in zip_longest(axes.flat, states, titles):
        if state is not None:
            draw_state(ax, state, title)
        else:
            ax.set_visible(False)
    
    return fig


def show_channels(state: torch.Tensor, ncols: int = 8,
                  panel_size: float = 1.6, cmap: str = "gray",
                  vmin: float | None = None, vmax: float | None = None) -> plt.Figure:
    """Rysuje każdy kanał stanu osobno jako mapę wartości.

    Args:
        state: stan o kształcie (C, H, W).
        ncols: liczba kolumn siatki.
        panel_size: rozmiar jednego pola w calach.
        cmap: mapa kolorów.
        vmin: dolna granica skali kolorów. Domyślnie dobierana dla każdego kanału.
        vmax: górna granica skali kolorów. Domyślnie dobierana dla każdego kanału.

    Returns:
        Figura z narysowaną siatką kanałów.
    """
    num_channels = state.shape[0]
    names = ["R", "G", "B", "alfa"] + [
        f"ukryty {i}" for i in range(1, num_channels - ALPHA_CHANNEL)
    ]

    nrows = math.ceil(num_channels / ncols)
    figsize = (panel_size * ncols, panel_size * nrows)
    fig, axes = plt.subplots(
        nrows, ncols, squeeze=False, figsize=figsize, layout="constrained"
    )

    for i, (ax, channel, name) in enumerate(zip(axes.flat, state, names)):
        ax.imshow(channel.cpu(), cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(f"{i}: {name}", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes.flat[num_channels:]:
        ax.set_visible(False)

    return fig


def plot_loss(losses: Sequence[float], window: int | None = None, ax: Axes | None = None) -> Axes:
    """Rysuje krzywą lossu w skali logarytmicznej.

    Args:
        losses: wartości lossu z kolejnych iteracji.
        window: szerokość średniej kroczącej. Jeśli `None` albo większa
            niż liczba punktów, średnia nie jest rysowana.
        ax: osie do rysowania. Domyślnie tworzona jest nowa figura.

    Returns:
        Osie z narysowanym wykresem.
    """
    
    if ax is None:
        _, ax = plt.subplots()
    
    smooth = window is not None and window <= len(losses)
    if smooth:
        ax.plot(losses, alpha=0.3, lw=0.8, label=f"loss: {losses[-1]:.4f}")
        averaged = np.convolve(losses, np.ones(window) / window, mode="valid")
        ax.plot(np.arange(window - 1, len(losses)), averaged, lw=2,
                label=f"średnia krocząca ({window})")
        ax.legend()
    else:
        ax.plot(losses, lw=1)

    ax.set_yscale("log")
    ax.set_xlabel("iteracja")
    ax.set_ylabel("loss")
    return ax


class TrainPlotter:
    """Podgląd treningu na żywo w notebooku: krzywa lossu i próbki z batcha.

    Loss jest zapisywany w każdej iteracji przez `log`, a `show` rysuje
    od nowa całą figurę w miejscu poprzedniej (przez `clear_output`),
    więc klasa działa tylko w Jupyterze.

    Args:
        title: tytuł figury, uzupełniany o numer iteracji.
        window: szerokość średniej kroczącej lossu.
        num_samples: liczba próbek z batcha pokazywanych pod wykresem.
        panel_size: rozmiar pola jednej próbki w calach.
    """
    
    def __init__(self, title: str, window: int = 100, num_samples: int = 4, panel_size: float = 3.0):
        self.title = title
        self.window = window
        self.num_samples = num_samples
        self.panel_size = panel_size
        self.figsize = (panel_size * num_samples, panel_size * 2)
        self.losses = []

        loss_cols = max(1, num_samples // 2)
        self.mosaic = [
            ["loss"] * loss_cols + ["."] * (num_samples - loss_cols),
            [f"s{i}" for i in range(num_samples)],
        ]

        
    def log(self, loss: float) -> None:
        self.losses.append(loss)

        
    def show(self, states: torch.Tensor) -> None:
        clear_output(wait=True)
        fig, axes = plt.subplot_mosaic(self.mosaic, figsize=self.figsize,
                                       layout="constrained")
        fig.suptitle(f"{self.title}, iteracja {len(self.losses)}")

        plot_loss(self.losses, self.window, ax=axes["loss"])

        sample_ids = self.mosaic[1]
        for ax_id, state in zip(sample_ids, states):
            draw_state(axes[ax_id], state)
        for ax_id in sample_ids[len(states):]:
            axes[ax_id].set_visible(False)

        plt.show()
        