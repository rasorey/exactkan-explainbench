"""Run a complete MLP -> KAN -> MLP conversion."""

from __future__ import annotations

import torch
from torch import nn

from exact_kan import compare_models, kan_to_mlp, mlp_to_kan


def main() -> None:
    torch.manual_seed(23)
    dtype = torch.float64
    mlp = nn.Sequential(
        nn.Linear(3, 5, dtype=dtype),
        nn.ReLU(),
        nn.Linear(5, 4, dtype=dtype),
        nn.ReLU(),
        nn.Linear(4, 1, dtype=dtype),
    )

    kan = mlp_to_kan(mlp)
    reconstructed_mlp = kan_to_mlp(kan)
    inputs = torch.randn(128, 3, dtype=dtype)

    mlp_to_kan_report = compare_models(mlp, kan, inputs)
    round_trip_report = compare_models(
        mlp, reconstructed_mlp, inputs
    )

    print("MLP:", mlp)
    print("KAN widths:", kan.widths)
    print("Reconstructed MLP:", reconstructed_mlp)
    print("MLP -> KAN:", mlp_to_kan_report)
    print("MLP -> KAN -> MLP:", round_trip_report)


if __name__ == "__main__":
    main()

