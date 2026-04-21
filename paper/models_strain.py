"""
Neural-network architectures for the strain-based pipeline.

EnrichedPINN is reused from models.py (predicts displacements u, v).
BaselineStrainNN is new: directly predicts strains (ε_xx, ε_yy).
"""

import torch.nn as nn

from models import EnrichedPINN, Swish  # noqa: F401  — re-export


class BaselineStrainNN(nn.Module):
    """Pure data-driven network that directly predicts scaled strains (ε_xx, ε_yy).

    Architecture matches the EnrichedPINN in width, depth, and activation
    so that any performance difference is due to physics constraints and
    enrichment, NOT network capacity.

    This network has NO displacement → strain pathway.  It cannot:
      - enforce equilibrium (PDE)
      - derive stress via the constitutive law in a physics-consistent way
      - recover K_I or capture the 1/√r singularity
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        num_hidden_layers: int = 4,
    ):
        super().__init__()

        layers: list[nn.Module] = [nn.Linear(2, hidden_dim), Swish()]
        for _ in range(num_hidden_layers):
            layers += [nn.Linear(hidden_dim, hidden_dim), Swish()]
        layers.append(nn.Linear(hidden_dim, 2))  # outputs ε_xx, ε_yy (scaled)
        self.net = nn.Sequential(*layers)

    def forward(self, x_scaled):
        """
        Parameters
        ----------
        x_scaled : (N, 2) normalised coordinates.

        Returns
        -------
        strains_scaled : (N, 2) predicted [ε_xx, ε_yy] in scaled space.
        """
        return self.net(x_scaled)
