# ma-isac-sim-data
# Generates physics-grounded synthetic channels, spatial grids, or sensing/localization datasets (including Sionna/ray-tracing or parameterized wireless scenarios) and saves compact formats (.npz / HDF5) without bloating Git.
import argparse
import os
import numpy as np
import torch


def generate_ma_isac_grid_dataset(
    num_scenarios: int = 200,
    grid_side: int = 16,
    n_ant: int = 4,
    aperture_m: float = 0.04,
    wavelength: float = 0.01,
    alpha: float = 0.5,
    seed: int = 42,
    device: torch.device = torch.device("cpu"),
) -> dict[str, np.ndarray]:
    """
    Generates a synthetic 2D movable-antenna ISAC dataset over a spatial grid.

    For each scenario, evaluates candidate sub-arrays formed by taking `n_ant`
    grid positions across a `grid_side x grid_side` spatial aperture, computing
    communication gain, sensing gain, and a combined ISAC score.
    """
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    # 1. Build 2D spatial position grid: (G, 2) where G = grid_side^2
    coords_1d = torch.linspace(-aperture_m / 2.0, aperture_m / 2.0, grid_side, device=device)
    gx, gy = torch.meshgrid(coords_1d, coords_1d, indexing="ij")
    grid_xy = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)  # (G, 2)
    num_grid = grid_xy.shape[0]

    # 2. Sample random communication and sensing azimuth angles per scenario: (S,)
    comm_angles = torch.rand(num_scenarios, device=device) * 2.0 * torch.pi - torch.pi
    sense_angles = torch.rand(num_scenarios, device=device) * 2.0 * torch.pi - torch.pi

    # 3. Sample candidate layouts of `n_ant` grid points per scenario: (S, C, N, 2)
    num_layouts = 64
    layout_indices = torch.randint(0, num_grid, (num_scenarios, num_layouts, n_ant), device=device)
    layouts_xy = grid_xy[layout_indices]  # (S, C, N, 2)

    # 4. Compute steering vectors & array gains across scenarios and candidate layouts
    k = 2.0 * torch.pi / wavelength

    c_ux = torch.cos(comm_angles)[:, None, None]
    c_uy = torch.sin(comm_angles)[:, None, None]
    c_phase = k * (layouts_xy[..., 0] * c_ux + layouts_xy[..., 1] * c_uy)
    a_comm = torch.exp(-1j * c_phase)  # (S, C, N)
    comm_gain = (torch.abs(a_comm.sum(dim=-1)) ** 2) / (n_ant ** 2)  # (S, C)

    s_ux = torch.cos(sense_angles)[:, None, None]
    s_uy = torch.sin(sense_angles)[:, None, None]
    s_phase = k * (layouts_xy[..., 0] * s_ux + layouts_xy[..., 1] * s_uy)
    a_sense = torch.exp(-1j * s_phase)  # (S, C, N)
    sense_gain = (torch.abs(a_sense.sum(dim=-1)) ** 2) / (n_ant ** 2)  # (S, C)

    isac_score = alpha * comm_gain + (1.0 - alpha) * sense_gain  # (S, C)

    return {
        "grid_xy": grid_xy.detach().cpu().numpy().astype(np.float32),
        "comm_angles": comm_angles.detach().cpu().numpy().astype(np.float32),
        "sense_angles": sense_angles.detach().cpu().numpy().astype(np.float32),
        "layouts_xy": layouts_xy.detach().cpu().numpy().astype(np.float32),
        "comm_gain": comm_gain.detach().cpu().numpy().astype(np.float32),
        "sense_gain": sense_gain.detach().cpu().numpy().astype(np.float32),
        "isac_score": isac_score.detach().cpu().numpy().astype(np.float32),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic 2D MA-ISAC grid dataset.")
    parser.add_argument("--out", type=str, default="outputs/toy_ma_isac_grid.npz", help="Output .npz path")
    parser.add_argument("--scenarios", type=int, default=200, help="Number of scenarios")
    parser.add_argument("--grid-side", type=int, default=16, help="Grid points along each axis")
    parser.add_argument("--n-ant", type=int, default=4, help="Number of movable antennas per layout")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = generate_ma_isac_grid_dataset(
        num_scenarios=args.scenarios,
        grid_side=args.grid_side,
        n_ant=args.n_ant,
        seed=args.seed,
        device=device,
    )

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    np.savez_compressed(args.out, **dataset)
    size_kb = os.path.getsize(args.out) / 1024.0
    print(f"Saved compressed dataset to {args.out} ({size_kb:.1f} KB) on device={device}")
    print("Keys & shapes:", {k: v.shape for k, v in dataset.items()})


if __name__ == "__main__":
    main()
