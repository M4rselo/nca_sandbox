from collections import OrderedDict

import torch
import torch.nn.functional as F
from torch import nn

ALPHA_CHANNEL = 3


class SobelPerception(nn.Module):
    """Warstwa percepcji dla Growing Neural Cellular Automata.
    
    Dla każdej komórki liczy gradienty Sobela 3x3 w osiach x i y,
    oddzielnie dla wszystkich kanałów. Do gradientów dołączany
    jest wejściowy stan komórki, co odpowiada konwolucji z jądrem
    `cell identity`.
    
    Wejściowy stan jest uzupełniany zerami (padding='same'), aby
    zachować wymiary H oraz W.
    
    Kanały wyjścia są ułożone blokami, tj.:
        [:, 0:C]   - gradienty x dla wszystkich C kanałów
        [:, C:2C]  - gradienty y
        [:, 2C:3C] - stan wejściowy
    
    Args:
        in_channels: liczba kanałów stanu komórki
    
    Shape:
        - Input:  (B,   C, H, W)
        - Output: (B,  3C, H, W)
    
    References:
        Mordvintsev, et al., "Growing Neural Cellular Automata",
        Distill, 2020.
        https://distill.pub/2020/growing-ca/
    """
    
    def __init__(self, in_channels: int):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = in_channels * 3
        self._groups = in_channels * 2
        
        sobel_x = torch.tensor([[-1., 0, 1],
                                [-2,  0, 2],
                                [-1,  0, 1]]).expand(in_channels, 1, 3, 3)
        
        # Sobel y to transpozycja Sobela x, więc zamieniamy tylko wymiary przestrzenne.
        sobel_y = sobel_x.permute(0, 1, 3, 2)
        
        sobel_xy = torch.cat((sobel_x, sobel_y), dim=0)

        self.register_buffer("sobel_xy", sobel_xy, persistent=False)
        
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Aby oddzielnie wyliczyć gradient odpowiednio dla osi x i y, duplikujemy
        # stan wejściowy na wymiarze kanałów oraz rozdzielamy konwolucję na grupy,
        # więc każdy kanał jest splatany tylko ze swoim jądrem.
        grad_xy = F.conv2d(x.repeat(1, 2, 1, 1), self.sobel_xy,
                           padding="same", groups=self._groups)
        
        return torch.cat((grad_xy, x), dim=1)
    
    
    def extra_repr(self) -> str:
        return f"in_channels={self.in_channels}, out_channels={self.out_channels}"
    
    
class DenseLayer(nn.Module):
    """Warstwa gęsta stosowana niezależnie do każdej komórki.

    Dla każdej komórki mnoży wektor jej kanałów przez macierz wag i dodaje
    bias, tj. `y = W x + b`. Wagi są wspólne dla wszystkich komórek, a komórki
    nie widzą swoich sąsiadów, więc warstwa jest zaimplementowana jako
    konwolucja 1x1 działająca na całym tensorze naraz.

    Wagi są inicjalizowane metodą He (Kaiming, rozkład normalny, `fan_in`),
    dobraną do aktywacji ReLU, a bias zerami. Inicjalizację można powtórzyć,
    wywołując `reset_parameters`.

    Args:
        in_channels: liczba kanałów wejściowych
        out_channels: liczba kanałów wyjściowych

    Shape:
        - Input:  (B, in_channels,  H, W)
        - Output: (B, out_channels, H, W)

    References:
        Mordvintsev, et al., "Growing Neural Cellular Automata",
        Distill, 2020.
        https://distill.pub/2020/growing-ca/

        He, et al., "Delving Deep into Rectifiers", ICCV, 2015.
        https://arxiv.org/abs/1502.01852
    """
    
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels

        self.kernel = nn.Parameter(torch.empty(out_channels, in_channels, 1, 1))
        self.bias = nn.Parameter(torch.empty(out_channels, 1, 1))

        self.reset_parameters()

        
    def reset_parameters(self) -> None:
        nn.init.kaiming_normal_(self.kernel, mode="fan_in", nonlinearity="relu")
        nn.init.zeros_(self.bias)

        
    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return F.conv2d(X, self.kernel) + self.bias

    
    def extra_repr(self) -> str:
        return f"in_channels={self.in_channels}, out_channels={self.out_channels}"
    
    
class NCA(nn.Module):
    """Growing Neural Cellular Automata: jeden krok aktualizacji siatki.
    
    Każda komórka postrzega swoje otoczenie przez `SobelPerception`,
    a wspólna dla wszystkich komórek reguła aktualizacji wylicza zmianę
    jej stanu. Zmiana jest stosowana losowo, z prawdopodobieństwem
    `fire_rate` dla każdej komórki, i dodawana do bieżącego stanu.

    Komórka przeżywa krok, jeśli przed i po aktualizacji w jej
    otoczeniu 3x3 istnieje komórka z wartością w kanale alfa
    powyżej `alive_threshold`. Pozostałe komórki są zerowane.

    Args:
        num_channels: liczba kanałów stanu komórki (RGBA + ukryte).
        hidden_channels: liczba kanałów warstwy ukrytej.
        fire_rate: prawdopodobieństwo aktualizacji komórki w danym kroku.
        alive_threshold: minimalna alfa, przy której komórka jest dojrzała.

    Shape:
        - Input:  (B, C, H, W)
        - Output: (B, C, H, W)

    References:
        Mordvintsev, et al., "Growing Neural Cellular Automata",
        Distill, 2020.
        https://distill.pub/2020/growing-ca/
    """
    
    def __init__(self, num_channels: int, hidden_channels: int,
                 fire_rate: float = 0.5, alive_threshold: float = 0.1):
        
        super().__init__()
        self.fire_rate = fire_rate
        self.alive_threshold = alive_threshold
        
        self.perception = SobelPerception(in_channels=num_channels)
        self.update = nn.Sequential(
            OrderedDict(
                [
                    ("dense1", DenseLayer(self.perception.out_channels, hidden_channels)),
                    ("relu", nn.ReLU()),
                    ("dense2", DenseLayer(hidden_channels, num_channels)),
                ]
            )
        )
        # Wyzerowanie wag ostatniej warstwy zapewnia brak zmiany stanu w
        # pierwszej iteracji treningu, co stabilizuje jego początek.
        nn.init.zeros_(self.update.dense2.kernel)
        
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pre_alive = self._alive_mask(x)

        dx = self.update(self.perception(x))
        x = x + dx * self._stochastic_mask(x)

        alive = pre_alive & self._alive_mask(x)
        return x * alive 
    
    
    def _stochastic_mask(self, x: torch.Tensor) -> torch.Tensor:
        return torch.rand_like(x[:, :1]) < self.fire_rate        
        
        
    def _alive_mask(self, x: torch.Tensor) -> torch.Tensor:
        alpha = x[:, ALPHA_CHANNEL:ALPHA_CHANNEL + 1]
        
        neighbors_max = F.max_pool2d(alpha, kernel_size=3, stride=1, padding=1)
        
        return neighbors_max > self.alive_threshold
    
    
    def extra_repr(self) -> str:
        return f"fire_rate={self.fire_rate}, alive_threshold={self.alive_threshold}"