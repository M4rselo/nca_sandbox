import random

import torch
import torch.nn.functional as F
from torch import nn

from nca.model import ALPHA_CHANNEL
#from nca.viz import Plotter
#do odkomentowania i zmienienia na TrainPlotter po teście

class Trainer:
    """Trenuje NCA do wyrastania z seeda w obraz docelowy.

    W każdej iteracji batch seedów jest rozwijany przez losową liczbę
    kroków z `steps_range`, a loss porównuje kanały RGBA wyniku z celem.

    Args:
        model: model wykonujący jeden krok automatu.
        target: obraz docelowy o kształcie (4, H, W).
        seed: stan początkowy o kształcie (C, H, W).
        optimizer: optymalizator parametrów modelu.
        batch_size: liczba seedów w batchu.
        device: urządzenie, na które trafiają cel i seed.
        steps_range: zakres liczby kroków rolloutu (włącznie).
        plotter: obiekt do wizualizacji przebiegu treningu.
        plot_every: co ile iteracji rysować stan.
    """
    # do zmiany ustawienie plottera i type hint
    def __init__(self, model: nn.Module, target: torch.Tensor, seed: torch.Tensor,
                 optimizer: torch.optim.Optimizer, *, batch_size: int,
                 device: torch.device | str, steps_range: tuple[int, int] = (64, 96),
                 plot_every: int = 20, plotter):

        self.model = model
        self.optimizer = optimizer
        self.plotter = plotter

        self.target = target.to(device)
        self.seed = seed.to(device)

        self.batch_size = batch_size
        self.steps_range = steps_range
        self.plot_every = plot_every
        
                
    def train(self, num_iterations: int) -> None:
        """Wykonuje `num_iterations` iteracji treningu."""
        self.model.train()
        for i in range(num_iterations):
            loss, state = self._train_step()

            self.plotter.log(loss)
            if i % self.plot_every == 0:
                self.plotter.show(state)



    def _train_step(self) -> tuple[float, torch.Tensor]:
        batch = self.seed.expand(self.batch_size, -1, -1, -1)
        
        # Losowa długość rolloutu uczy model stabilnego wzorca w całym zakresie
        # kroków, a nie tylko po ich konkretnej liczbie.
        num_steps = random.randint(*self.steps_range)
        state = self._rollout(batch, num_steps)

        target = self.target.expand(self.batch_size, -1, -1, -1)
        
        # Loss obejmuje tylko RGBA, a kanały ukryte model wykorzystuje dowolnie.
        loss = F.mse_loss(state[:, : ALPHA_CHANNEL + 1], target)

        self.optimizer.zero_grad()
        loss.backward()
        self._normalize_grads()
        self.optimizer.step()

        return loss.item(), state.detach()
    
    
    def _rollout(self, x: torch.Tensor, num_steps: int) -> torch.Tensor:
        for _ in range(num_steps):
            x = self.model(x)
        return x

    
    def _normalize_grads(self) -> None:
        # Normalizacja gradientu każdego parametru do normy 1 stabilizuje
        # trening przy długich rolloutach, w których gradienty łatwo
        # eksplodują albo zanikają.
        for p in self.model.parameters():
            if p.grad is not None:
                p.grad.div_(p.grad.norm() + 1e-8)
                