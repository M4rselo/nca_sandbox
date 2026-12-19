from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from nca.model import ALPHA_CHANNEL


def make_seed(num_channels: int, height: int, width: int) -> torch.Tensor:
    """Tworzy stan początkowy z jedną żywą komórką na środku siatki.

    W środkowej komórce wszystkie kanały mają wartość 1, poza 
    kanałami RGB które pozostają zerowe, więc seed jest żywy, ale
    niewidoczny na początkowym kroku. Przy parzystych wymiarach
    wybierana jest komórka o indeksie (height // 2, width // 2).

    Args:
        num_channels: liczba kanałów stanu komórki (RGBA + ukryte).
        height: wysokość siatki.
        width: szerokość siatki.

    Returns:
        Tensor o kształcie (num_channels, height, width).
    """

    seed = torch.zeros(num_channels, height, width)
    
    seed[ALPHA_CHANNEL:, height//2, width//2] = 1.0
    
    return seed


def load_target(path: str | Path, size: tuple[int, int] = (40, 40), pad: int = 12) -> torch.Tensor:
    """Wczytuje obraz docelowy jako tensor RGBA.
    
    Wartości kanałów zwracanego tensora leżą w przedziale [0, 1],
    a kanały RGB są przemnożone przez alfę. Obraz jest dopełniony
    marginesem (zerami we wszystkich kanałach), co odpowiada 
    martwym komórkom wokół wzorca.

    Args:
        path: ścieżka do pliku obrazu.
        size: rozmiar obrazu bez marginesu (width, height).
        pad: szerokość marginesu w pikselach z każdej strony.

    Returns:
        Tensor o kształcie (4, height + 2*pad, width + 2*pad).
    """
    
    img = Image.open(path).convert("RGBA")
    
    # Filtr Hamminga daje ostre krawędzie i zachowuje detale przy
    # zmniejszaniu do małych rozmiarów.
    # https://pillow.readthedocs.io/en/latest/handbook/concepts.html#filters
    img = img.resize(size, resample=Image.Resampling.HAMMING)
    
    target = torch.from_numpy(np.array(img)).permute(2, 0, 1).to(torch.float32)
    
    target /= 255.0
    target[:ALPHA_CHANNEL] *= target[ALPHA_CHANNEL]
    
    return F.pad(target, pad=(pad,)*4)