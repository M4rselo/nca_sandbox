import random

import torch
from torch import nn

from nca.model import ALPHA_CHANNEL
from nca.viz import TrainPlotter
from nca.simulate import damage_circles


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
        scheduler: opcjonalny harmonogram learning rate, wywoływany po
            każdym kroku optymalizatora.
    """

    def __init__(
        self,
        model: nn.Module,
        target: torch.Tensor,
        seed: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        *,
        batch_size: int,
        device: torch.device | str,
        steps_range: tuple[int, int] = (64, 96),
        plotter: TrainPlotter,
        plot_every: int = 20,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    ):

        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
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
        state, loss = self._optimize(batch)
        return loss, state

    def _optimize(self, batch: torch.Tensor) -> tuple[torch.Tensor, float]:
        """Rozwija batch, liczy loss i wykonuje krok optymalizatora.

        Wspólna część treningu dla wszystkich trenerów: podklasy różnią się
        tylko tym, skąd biorą batch i co robią z wynikiem.
        """
        # Losowa długość rolloutu uczy model stabilnego wzorca w całym zakresie
        # kroków, a nie tylko po ich konkretnej liczbie.
        num_steps = random.randint(*self.steps_range)
        state = self._rollout(batch, num_steps)

        loss = self._per_sample_loss(state).mean()

        self.optimizer.zero_grad()
        loss.backward()
        self._normalize_grads()
        self.optimizer.step()
        if self.scheduler is not None:
            self.scheduler.step()

        return state.detach(), loss.item()

    def _per_sample_loss(self, state: torch.Tensor) -> torch.Tensor:
        """Zwraca MSE kanałów RGBA dla każdej próbki osobno, kształt (B,).

        Loss obejmuje tylko RGBA, a kanały ukryte model wykorzystuje dowolnie.
        Średnia z wyniku jest równa `F.mse_loss` liczonemu na całym batchu.
        """
        diff = state[:, : ALPHA_CHANNEL + 1] - self.target
        return diff.pow(2).mean(dim=(1, 2, 3))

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


class PoolTrainer(Trainer):
    """Trener z pulą próbek (eksperymenty 2 i 3).

    Zamiast zaczynać każdy batch od seeda, trener trzyma pulę `pool_size`
    stanów. W każdej iteracji:

    1. losuje batch z puli,
    2. sortuje go malejąco po lossie i zastępuje najgorszą próbkę seedem,
       żeby model nie zapomniał, jak wyrosnąć od zera,
    3. uszkadza `num_damaged` najlepszych próbek, żeby model uczył się
       regenerować wzorzec (eksperyment 3),
    4. rozwija batch i wykonuje krok optymalizatora, jak `Trainer`,
    5. zapisuje wyniki z powrotem do puli w tych samych miejscach.

    Args:
        pool_size: liczba stanów w puli.
        num_damaged: liczba najlepszych próbek uszkadzanych w każdym batchu.
            0 oznacza trening bez uszkodzeń (eksperyment 2).
        Pozostałe argumenty jak w `Trainer`.
    """

    def __init__(self, *args, pool_size: int = 1024, num_damaged: int = 0, **kwargs):
        super().__init__(*args, **kwargs)
        if pool_size < self.batch_size:
            raise ValueError("pool_size must be at least batch_size")
        if not 0 <= num_damaged < self.batch_size:
            raise ValueError("num_damaged must be in [0, batch_size)")

        self.num_damaged = num_damaged
        # Pula startuje z samych seedów, kształt (P, C, H, W).
        self.pool = self.seed.repeat(pool_size, 1, 1, 1)

    def _train_step(self) -> tuple[float, torch.Tensor]:
        idx = torch.randperm(len(self.pool), device=self.pool.device)[: self.batch_size]
        # clone(): bez niego zapis seeda niżej trafiłby od razu do puli.
        batch = self.pool[idx].clone()

        # Najgorsza próbka na początek i podmiana na świeży seed.
        with torch.no_grad():
            order = self._per_sample_loss(batch).argsort(descending=True)
        idx, batch = idx[order], batch[order]
        batch[0] = self.seed

        # Najlepsze próbki (koniec posortowanego batcha) dostają uszkodzenie.
        if self.num_damaged > 0:
            batch[-self.num_damaged :] = damage_circles(batch[-self.num_damaged :])
            
        state, loss = self._optimize(batch)

        # Wyniki wracają do puli.
        self.pool[idx] = state
        return loss, state
