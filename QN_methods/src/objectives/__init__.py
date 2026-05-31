"""Simple objectives for verification and optimizer experiments."""

from .beale import beale_loss, beale_loss_and_grad
from .himmelblau import himmelblau_loss, himmelblau_loss_and_grad
from .powell import powell_loss, powell_loss_and_grad
from .rastrigin import rastrigin_loss, rastrigin_loss_and_grad
from .rosenbrock import rosenbrock_loss, rosenbrock_loss_and_grad
from .styblinski_tang import styblinski_tang_loss, styblinski_tang_loss_and_grad

__all__ = [
    "beale_loss",
    "beale_loss_and_grad",
    "himmelblau_loss",
    "himmelblau_loss_and_grad",
    "powell_loss",
    "powell_loss_and_grad",
    "rastrigin_loss",
    "rastrigin_loss_and_grad",
    "rosenbrock_loss",
    "rosenbrock_loss_and_grad",
    "styblinski_tang_loss",
    "styblinski_tang_loss_and_grad",
]
