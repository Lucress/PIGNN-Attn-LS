"""DC3 non-GNN MLP baseline for OPF on OPFData format.

Donti et al., ICLR 2021 — "DC3: A Learning Method for Optimization
with Hard Constraints". This implementation uses DC3's learned MLP component
without the differentiable completion step (a known simplification used in
GNN-OPF comparison papers). It serves as the geometry-agnostic lower bound:
a model that sees all features but has no access to the graph structure.

Input features (same extraction as GridFM via to_gridfm_inputs):
  - x_bus  : (B*N, 15) bus features (Pd, Qd, bus_type 1-hot, Vm/Va, vmin/vmax, ...)
  - x_gen  : (B*n_gen, 7) gen features scattered to bus-level → (B*N, 7)
  Reshaped to (B, N×22) per batch, one row per OPFData scenario.

Output: (1, B*N, 2) of [Vm, Va] — identical block-diagonal shape to GridFM output.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class DC3Net(nn.Module):
    """Non-GNN MLP baseline.  Equivalent capacity to GridFM mirror (~6-7M params).

    Architecture: (n_bus * in_dim) → 6-layer MLP → (n_bus * 2) for Vm, Va.
    Processes each OPFData scenario independently (batch dimension = number of
    scenarios B, NOT the total number of buses B*n_bus).
    """

    def __init__(
        self,
        n_bus: int,
        in_dim: int = 22,       # 15 bus + 7 gen features per bus
        hidden_dim: int = 512,
        n_layers: int = 6,
        vmin: float = 0.9,
        vmax: float = 1.1,
    ):
        super().__init__()
        self.n_bus = n_bus
        self.vmin = vmin
        self.vmax = vmax
        in_flat = n_bus * in_dim          # 118 * 22 = 2596 for case118
        layers: list = [nn.Linear(in_flat, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim)]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim)]
        self.mlp = nn.Sequential(*layers)
        self.head_vm = nn.Linear(hidden_dim, n_bus)
        self.head_va = nn.Linear(hidden_dim, n_bus)

    def forward(self, x_flat: torch.Tensor) -> torch.Tensor:
        """x_flat : (B, N*22) → (1, B*N, 2) [Vm, Va].

        B = number of OPFData scenarios in the batch.
        N = n_bus per scenario (fixed topology, e.g. 118 for case118).
        Output shape (1, B*N, 2) matches the block-diagonal pipeline format used
        by GridFM and the shared OPF metrics.
        """
        if x_flat.dim() == 1:
            x_flat = x_flat.unsqueeze(0)   # single scenario → (1, N*22)
        h = self.mlp(x_flat)               # (B, hidden_dim)
        vm = torch.sigmoid(self.head_vm(h)) * (self.vmax - self.vmin) + self.vmin  # (B, N)
        va = self.head_va(h)               # (B, N)
        out = torch.stack([vm, va], dim=-1)  # (B, N, 2)
        return out.view(1, -1, 2)           # (1, B*N, 2)


def to_dc3_inputs(
    x_dict: dict,
    edge_index_dict: dict,
    n_bus_per_scenario: int,
) -> torch.Tensor:
    """Scatter gen features to bus level and reshape into per-scenario rows.

    Args:
        x_dict: output of to_gridfm_inputs — x_dict["bus"] has shape (B*N, 15).
        edge_index_dict: edge indices from to_gridfm_inputs.
        n_bus_per_scenario: buses per OPFData scenario (e.g. 118 for case118).
            Use int(batch["sizes"][0]) to get this from the collated batch.

    Returns:
        (B, n_bus_per_scenario * in_dim) — one row per scenario.
    """
    device = x_dict["bus"].device
    dtype = x_dict["bus"].dtype
    x_bus = x_dict["bus"]                             # (B*N, 15)
    n_total = x_bus.shape[0]                          # B * N
    x_gen_scattered = torch.zeros((n_total, 7), dtype=dtype, device=device)

    gen_to_bus = edge_index_dict.get(("gen", "connected_to", "bus"))
    if gen_to_bus is not None and gen_to_bus.numel() > 0:
        gen_idx = gen_to_bus[0]
        bus_idx = gen_to_bus[1]
        if bus_idx.numel() > 0 and int(bus_idx.max()) < n_total:
            x_gen_scattered[bus_idx] = x_dict["gen"][gen_idx]

    combined = torch.cat([x_bus, x_gen_scattered], dim=-1)  # (B*N, 22)
    in_dim = combined.shape[-1]
    B = n_total // n_bus_per_scenario
    return combined.view(B, n_bus_per_scenario * in_dim)     # (B, N*22)


def build_dc3(
    n_bus: int,
    in_dim: int = 22,
    hidden_dim: int = 512,
    n_layers: int = 6,
    vmin: float = 0.9,
    vmax: float = 1.1,
) -> DC3Net:
    """Construct DC3Net.  n_bus is the buses PER SCENARIO (e.g. 118), not the
    total across a batch.  Use int(sample_batch["sizes"][0]) to get this."""
    return DC3Net(
        n_bus=n_bus,
        in_dim=in_dim,
        hidden_dim=hidden_dim,
        n_layers=n_layers,
        vmin=vmin,
        vmax=vmax,
    )
