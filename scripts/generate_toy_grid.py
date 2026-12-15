"""
Single-path 2D spatial channel and ISAC dataset generator for Movable Antenna (MA)
simulation workloads.

Generates compressed `.npz` datasets containing:
- grid_xy: Uniform 2D candidate grid coordinates inside [0, aperture_size]^2
- comm_angles: Communication user angles (radians)
- sense_angles: Sensing target angles (radians)
- layouts_xy: Sampled N-antenna 2D configurations
- comm_gain: Normalized communication beamforming gain per layout
- sense_gain: Normalized sensing beampattern gain per layout
- isac_score: Weighted ISAC objective score per layout
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch


def build_spatial_grid(
    grid_resolution: int,
    aperture_size: float,
    device: torch.device,
) -> torch.Tensor:
    """Create a uniform 2D coordinate grid of shape (G*G, 2) over [0, aperture_size]^2."""
    axis = torch.linspace(0.0, aperture_size, steps=grid_resolution, device=device)
    gx, gy = torch.meshgrid(axis, axis, indexing="xy")
    return torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)


def compute_steering_vectors(
    positions_xy: torch.Tensor,
    angles_rad: torch.Tensor,
    wavelength: float = 1.0,
) -> torch.Tensor:
    """Compute far-field 2D planar array steering vectors of shape (..., K, N)."""
    k_wave = 2.0 * math.pi / wavelength
    dir_vec = torch.stack([torch.cos(angles_rad), torch.sin(angles_rad)], dim=-1)  # (K, 2)
    phase = k_wave * torch.einsum("...nd,kd->...kn", positions_xy, dir_vec)
    num_antennas = positions_xy.shape[-2]
    return torch.exp(1j * phase) / math.sqrt(num_antennas)


def compute_spacing_penalty(
    positions_xy: torch.Tensor,
    min_spacing: float,
) -> torch.Tensor:
    """Quadratic penalty when pairwise inter-antenna distance is below min_spacing."""
    num_antennas = positions_xy.shape[-2]
    if num_antennas < 2 or min_spacing <= 0.0:
        return torch.zeros(positions_xy.shape[:-2], device=positions_xy.device)

    diff = positions_xy.unsqueeze(-2) - positions_xy.unsqueeze(-3)
    dist = torch.sqrt((diff**2).sum(dim=-1) + 1e-12)
    triu_idx = torch.triu_indices(
        num_antennas, num_antennas, offset=1, device=positions_xy.device
    )
    pair_dists = dist[..., triu_idx[0], triu_idx[1]]
    violations = torch.relu(min_spacing - pair_dists) / max(min_spacing, 1e-8)
    return (violations**2).mean(dim=-1)


@torch.no_grad()
def generate_toy_dataset(
    num_scenarios: int = 256,
    layouts_per_scenario: int = 512,
    num_antennas: int = 8,
    num_comm_users: int = 2,
    num_sense_targets: int = 2,
    aperture_size: float = 4.0,
    grid_resolution: int = 32,
    wavelength: float = 1.0,
    alpha: float = 0.5,
    min_spacing: float = 0.5,
    spacing_penalty_weight: float = 1.0,
    device: str = "auto",
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Generate single-path 2D spatial grid and layout evaluation dataset."""
    if device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)

    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    # 1. Shared 2D candidate grid: (G*G, 2)
    grid_xy = build_spatial_grid(
        grid_resolution=grid_resolution,
        aperture_size=aperture_size,
        device=dev,
    )

    # 2. Sample communication & sensing angles per scenario in [-pi/3, pi/3]
    angle_span = math.pi / 3.0
    comm_angles = (
        torch.rand((num_scenarios, num_comm_users), device=dev, generator=gen) * 2.0 - 1.0
    ) * angle_span
    sense_angles = (
        torch.rand((num_scenarios, num_sense_targets), device=dev, generator=gen) * 2.0 - 1.0
    ) * angle_span

    # 3. Sample candidate N-antenna layouts per scenario: (S, L, N, 2)
    layouts_xy = (
        torch.rand(
            (num_scenarios, layouts_per_scenario, num_antennas, 2),
            device=dev,
            generator=gen,
        )
        * aperture_size
    )

    # 4. Evaluate normalized comm gain, sensing gain, and ISAC score across scenarios
    comm_gain_all = torch.empty((num_scenarios, layouts_per_scenario), device=dev)
    sense_gain_all = torch.empty((num_scenarios, layouts_per_scenario), device=dev)
    isac_score_all = torch.empty((num_scenarios, layouts_per_scenario), device=dev)

    for s in range(num_scenarios):
        pos_s = layouts_xy[s]  # (L, N, 2)

        a_comm = compute_steering_vectors(pos_s, comm_angles[s], wavelength=wavelength)
        c_gain = (torch.abs(a_comm.sum(dim=-1)) ** 2 / float(num_antennas)).mean(dim=-1)

        a_sense = compute_steering_vectors(pos_s, sense_angles[s], wavelength=wavelength)
        s_gain = (torch.abs(a_sense.sum(dim=-1)) ** 2 / float(num_antennas)).mean(dim=-1)

        penalty = compute_spacing_penalty(pos_s, min_spacing=min_spacing)
        score = alpha * c_gain + (1.0 - alpha) * s_gain - spacing_penalty_weight * penalty

        comm_gain_all[s] = c_gain
        sense_gain_all[s] = s_gain
        isac_score_all[s] = score

    if dev.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    print(
        f"[generate_toy_grid] device={dev.type} | scenarios={num_scenarios} | "
        f"layouts/scenario={layouts_per_scenario} | grid={grid_resolution}x{grid_resolution} | "
        f"runtime={elapsed_ms:.2f} ms"
    )

    return {
        "grid_xy": grid_xy.cpu().numpy().astype(np.float32),
        "comm_angles": comm_angles.cpu().numpy().astype(np.float32),
        "sense_angles": sense_angles.cpu().numpy().astype(np.float32),
        "layouts_xy": layouts_xy.cpu().numpy().astype(np.float32),
        "comm_gain": comm_gain_all.cpu().numpy().astype(np.float32),
        "sense_gain": sense_gain_all.cpu().numpy().astype(np.float32),
        "isac_score": isac_score_all.cpu().numpy().astype(np.float32),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate single-path 2D spatial grid dataset for MA-ISAC."
    )
    parser.add_argument("--num-scenarios", type=int, default=256)
    parser.add_argument("--layouts-per-scenario", type=int, default=512)
    parser.add_argument("--num-antennas", type=int, default=8)
    parser.add_argument("--num-comm-users", type=int, default=2)
    parser.add_argument("--num-sense-targets", type=int, default=2)
    parser.add_argument("--aperture-size", type=float, default=4.0)
    parser.add_argument("--grid-resolution", type=int, default=32)
    parser.add_argument("--wavelength", type=float, default=1.0)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--min-spacing", type=float, default=0.5)
    parser.add_argument("--spacing-penalty-weight", type=float, default=1.0)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out",
        type=str,
        default="outputs/toy_isac_grid.npz",
        help="Output .npz path (ignored by Git via .gitignore).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = generate_toy_dataset(
        num_scenarios=args.num_scenarios,
        layouts_per_scenario=args.layouts_per_scenario,
        num_antennas=args.num_antennas,
        num_comm_users=args.num_comm_users,
        num_sense_targets=args.num_sense_targets,
        aperture_size=args.aperture_size,
        grid_resolution=args.grid_resolution,
        wavelength=args.wavelength,
        alpha=args.alpha,
        min_spacing=args.min_spacing,
        spacing_penalty_weight=args.spacing_penalty_weight,
        device=args.device,
        seed=args.seed,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **dataset)
    print(f"Saved dataset to {out_path} (keys: {list(dataset.keys())})")


if __name__ == "__main__":
    main()
