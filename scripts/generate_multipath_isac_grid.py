"""
Multi-path 2D spatial channel and ISAC dataset generator for Movable Antenna (MA)
simulation workloads.

Extends single-path grid generation with:
- Line-of-Sight (LoS) + Non-Line-of-Sight (NLoS) Rician multipath propagation
- Range-dependent radar target reflection echoes (free-space path attenuation)
- Compressed `.npz` output containing:
    grid_xy, comm_angles, sense_angles, mp_angles, target_ranges_m,
    layouts_xy, comm_gain, sense_gain, isac_score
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
    dir_vec = torch.stack([torch.cos(angles_rad), torch.sin(angles_rad)], dim=-1)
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


def build_multipath_comm_channel(
    positions_xy: torch.Tensor,
    los_angles: torch.Tensor,
    mp_angles: torch.Tensor,
    nlos_gains: torch.Tensor,
    rician_k_db: float = 6.0,
    wavelength: float = 1.0,
) -> torch.Tensor:
    """Synthesize composite LoS + NLoS Rician communication channel vectors.

    Args:
        positions_xy: Antenna positions of shape (L, N, 2).
        los_angles: Direct LoS user angles of shape (K_c,).
        mp_angles: Scattered NLoS path angles of shape (K_c, P).
        nlos_gains: Complex NLoS path coefficients of shape (K_c, P).
        rician_k_db: Rician K-factor in dB controlling LoS vs. NLoS power ratio.
        wavelength: Carrier wavelength lambda.

    Returns:
        Composite channel vectors of shape (L, K_c, N).
    """
    k_linear = 10.0 ** (rician_k_db / 10.0)
    los_weight = math.sqrt(k_linear / (k_linear + 1.0))
    nlos_weight = math.sqrt(1.0 / (k_linear + 1.0))

    # LoS component: (L, K_c, N)
    a_los = compute_steering_vectors(positions_xy, los_angles, wavelength=wavelength)

    # NLoS scattered components: flatten (K_c, P) -> (K_c * P)
    num_users, num_paths = mp_angles.shape
    a_mp_flat = compute_steering_vectors(
        positions_xy, mp_angles.reshape(-1), wavelength=wavelength
    )  # (L, K_c * P, N)
    a_mp = a_mp_flat.view(positions_xy.shape[0], num_users, num_paths, -1)

    # Normalize complex NLoS path gains across paths per user
    norm_gains = nlos_gains / (
        torch.linalg.norm(nlos_gains, dim=-1, keepdim=True) + 1e-8
    )
    h_nlos = torch.einsum("kp,lkpn->lkn", norm_gains, a_mp)

    return los_weight * a_los + nlos_weight * h_nlos


@torch.no_grad()
def generate_multipath_dataset(
    num_scenarios: int = 256,
    layouts_per_scenario: int = 512,
    num_antennas: int = 8,
    num_comm_users: int = 2,
    num_nlos_paths: int = 4,
    num_sense_targets: int = 2,
    aperture_size: float = 4.0,
    grid_resolution: int = 32,
    wavelength: float = 1.0,
    rician_k_db: float = 6.0,
    min_range_m: float = 15.0,
    max_range_m: float = 80.0,
    reference_range_m: float = 25.0,
    alpha: float = 0.5,
    min_spacing: float = 0.5,
    spacing_penalty_weight: float = 1.0,
    device: str = "auto",
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Generate multipath LoS/NLoS + range-attenuated sensing ISAC dataset."""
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

    # 2. Sample LoS comm angles, NLoS multipath angles, sensing angles, and target ranges
    angle_span = math.pi / 3.0
    comm_angles = (
        torch.rand((num_scenarios, num_comm_users), device=dev, generator=gen) * 2.0 - 1.0
    ) * angle_span
    mp_angles = (
        torch.rand(
            (num_scenarios, num_comm_users, num_nlos_paths), device=dev, generator=gen
        )
        * 2.0
        - 1.0
    ) * angle_span
    sense_angles = (
        torch.rand((num_scenarios, num_sense_targets), device=dev, generator=gen) * 2.0 - 1.0
    ) * angle_span

    # Target ranges in meters: (S, K_s)
    target_ranges_m = min_range_m + (max_range_m - min_range_m) * torch.rand(
        (num_scenarios, num_sense_targets), device=dev, generator=gen
    )

    # Complex Rayleigh fading coefficients for NLoS paths: (S, K_c, P)
    real_part = torch.randn(
        (num_scenarios, num_comm_users, num_nlos_paths), device=dev, generator=gen
    )
    imag_part = torch.randn(
        (num_scenarios, num_comm_users, num_nlos_paths), device=dev, generator=gen
    )
    nlos_gains = torch.complex(real_part, imag_part) / math.sqrt(2.0)

    # 3. Sample candidate N-antenna layouts per scenario: (S, L, N, 2)
    layouts_xy = (
        torch.rand(
            (num_scenarios, layouts_per_scenario, num_antennas, 2),
            device=dev,
            generator=gen,
        )
        * aperture_size
    )

    # 4. Evaluate multipath comm gain, range-weighted sensing gain, and ISAC score
    comm_gain_all = torch.empty((num_scenarios, layouts_per_scenario), device=dev)
    sense_gain_all = torch.empty((num_scenarios, layouts_per_scenario), device=dev)
    isac_score_all = torch.empty((num_scenarios, layouts_per_scenario), device=dev)

    for s in range(num_scenarios):
        pos_s = layouts_xy[s]  # (L, N, 2)

        # Multipath communication channel gain
        h_comm = build_multipath_comm_channel(
            positions_xy=pos_s,
            los_angles=comm_angles[s],
            mp_angles=mp_angles[s],
            nlos_gains=nlos_gains[s],
            rician_k_db=rician_k_db,
            wavelength=wavelength,
        )
        c_gain = (torch.abs(h_comm.sum(dim=-1)) ** 2 / float(num_antennas)).mean(dim=-1)

        # Range-dependent target reflection echo gain:
        # Normalized two-way attenuation factor clipped to (0, 1] relative to reference_range_m
        a_sense = compute_steering_vectors(pos_s, sense_angles[s], wavelength=wavelength)
        raw_sense = torch.abs(a_sense.sum(dim=-1)) ** 2 / float(num_antennas)  # (L, K_s)
        range_atten = torch.clamp(
            (reference_range_m / target_ranges_m[s]) ** 2, min=0.05, max=1.0
        )  # (K_s,)
        s_gain = (raw_sense * range_atten.unsqueeze(0)).mean(dim=-1)

        penalty = compute_spacing_penalty(pos_s, min_spacing=min_spacing)
        score = alpha * c_gain + (1.0 - alpha) * s_gain - spacing_penalty_weight * penalty

        comm_gain_all[s] = c_gain
        sense_gain_all[s] = s_gain
        isac_score_all[s] = score

    if dev.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    print(
        f"[generate_multipath_isac_grid] device={dev.type} | scenarios={num_scenarios} | "
        f"layouts/scenario={layouts_per_scenario} | nlos_paths={num_nlos_paths} | "
        f"rician_k={rician_k_db:.1f} dB | runtime={elapsed_ms:.2f} ms"
    )

    return {
        "grid_xy": grid_xy.cpu().numpy().astype(np.float32),
        "comm_angles": comm_angles.cpu().numpy().astype(np.float32),
        "sense_angles": sense_angles.cpu().numpy().astype(np.float32),
        "mp_angles": mp_angles.cpu().numpy().astype(np.float32),
        "target_ranges_m": target_ranges_m.cpu().numpy().astype(np.float32),
        "layouts_xy": layouts_xy.cpu().numpy().astype(np.float32),
        "comm_gain": comm_gain_all.cpu().numpy().astype(np.float32),
        "sense_gain": sense_gain_all.cpu().numpy().astype(np.float32),
        "isac_score": isac_score_all.cpu().numpy().astype(np.float32),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate multi-path LoS/NLoS + range-echo 2D spatial dataset for MA-ISAC."
    )
    parser.add_argument("--num-scenarios", type=int, default=256)
    parser.add_argument("--layouts-per-scenario", type=int, default=512)
    parser.add_argument("--num-antennas", type=int, default=8)
    parser.add_argument("--num-comm-users", type=int, default=2)
    parser.add_argument("--num-nlos-paths", type=int, default=4)
    parser.add_argument("--num-sense-targets", type=int, default=2)
    parser.add_argument("--aperture-size", type=float, default=4.0)
    parser.add_argument("--grid-resolution", type=int, default=32)
    parser.add_argument("--wavelength", type=float, default=1.0)
    parser.add_argument("--rician-k-db", type=float, default=6.0)
    parser.add_argument("--min-range-m", type=float, default=15.0)
    parser.add_argument("--max-range-m", type=float, default=80.0)
    parser.add_argument("--reference-range-m", type=float, default=25.0)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--min-spacing", type=float, default=0.5)
    parser.add_argument("--spacing-penalty-weight", type=float, default=1.0)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out",
        type=str,
        default="outputs/multipath_isac_grid.npz",
        help="Output .npz path (ignored by Git via .gitignore).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = generate_multipath_dataset(
        num_scenarios=args.num_scenarios,
        layouts_per_scenario=args.layouts_per_scenario,
        num_antennas=args.num_antennas,
        num_comm_users=args.num_comm_users,
        num_nlos_paths=args.num_nlos_paths,
        num_sense_targets=args.num_sense_targets,
        aperture_size=args.aperture_size,
        grid_resolution=args.grid_resolution,
        wavelength=args.wavelength,
        rician_k_db=args.rician_k_db,
        min_range_m=args.min_range_m,
        max_range_m=args.max_range_m,
        reference_range_m=args.reference_range_m,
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
