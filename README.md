# ma-isac-sim-data
# Generates physics-grounded synthetic channels, spatial grids, or sensing/localization datasets (including Sionna/ray-tracing or parameterized wireless scenarios) and saves compact formats (.npz / HDF5) without bloating Git.

| Script | Scenarios | Grid / Layouts | Device | Runtime | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `generate_toy_grid.py` | 200 | 16x16 / 64 | CPU | 1.66 s | Single-path steering grid; saved as compressed `.npz` outside Git |
| `generate_multipath_isac_grid.py` | 200 | 16x16 / 64 | CPU | 1.63 s | Includes `target_ranges_m` & `mp_angles` (4 multipath paths by default); saved outside Git |

## Related Repos
* **[`ma-isac-benchmarks`](https://github.com/hardik161718-eng/ma-isac-benchmarks)**: Compares classical/baseline optimization against neural surrogates for movable-antenna ISAC placement.
* **[`ma-isac-sim-data`](https://github.com/hardik161718-eng/ma-isac-sim-data)**: Generates synthetic single-path and multi-path movable-antenna ISAC spatial grid datasets (`.npz`) outside Git.
* **[`reconfig-array-recon`](https://github.com/hardik161718-eng/reconfig-array-recon)**: Evaluates sparse antenna position sampling against full-grid spatial channel reconstruction.

## Status
* **v0.1:** Core prototype scripts and initial baselines are working across the three repositories, with large datasets and checkpoints excluded via `.gitignore`.
* **Next:** Run an end-to-end smoke test to fill benchmark tables, refine documentation, and share for early feedback.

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
#Multipath 
import argparse
import os
import numpy as np
import torch


def generate_multipath_ma_isac_dataset(
    num_scenarios: int = 200,
    grid_side: int = 16,
    n_ant: int = 4,
    num_layouts: int = 64,
    num_multipath: int = 4,
    aperture_m: float = 0.04,
    wavelength: float = 0.01,
    alpha: float = 0.5,
    seed: int = 42,
    device: torch.device = torch.device("cpu"),
) -> dict[str, np.ndarray]:
    """
    Generates a synthetic 2D movable-antenna ISAC dataset with:
      - LoS + multi-path NLoS communication channel
      - Range- and angle-dependent target reflection sensing term
    across candidate sub-arrays on a spatial grid.
    """
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    k = 2.0 * torch.pi / wavelength

    # 1. 2D spatial movement grid: (G, 2) where G = grid_side^2
    coords_1d = torch.linspace(-aperture_m / 2.0, aperture_m / 2.0, grid_side, device=device)
    gx, gy = torch.meshgrid(coords_1d, coords_1d, indexing="ij")
    grid_xy = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)
    num_grid = grid_xy.shape[0]

    # 2. Per-scenario communication angle, sensing target angle, and target range: (S,)
    comm_angles = torch.rand(num_scenarios, device=device) * 2.0 * torch.pi - torch.pi
    sense_angles = torch.rand(num_scenarios, device=device) * 2.0 * torch.pi - torch.pi
    target_ranges_m = 5.0 + 45.0 * torch.rand(num_scenarios, device=device)  # 5 m to 50 m

    # 3. Sample candidate layouts of `n_ant` grid positions: (S, C, N, 2)
    layout_indices = torch.randint(0, num_grid, (num_scenarios, num_layouts, n_ant), device=device)
    layouts_xy = grid_xy[layout_indices]

    # 4. Multi-path communication channel: LoS + P NLoS paths
    # NLoS angles: (S, P), complex path gains: (S, P), extra phase shifts: (S, P)
    mp_angles = torch.rand(num_scenarios, num_multipath, device=device) * 2.0 * torch.pi - torch.pi
    mp_amp = 0.35 * torch.rand(num_scenarios, num_multipath, device=device) / np.sqrt(max(num_multipath, 1))
    mp_phase_offset = torch.rand(num_scenarios, num_multipath, device=device) * 2.0 * torch.pi
    mp_complex_gain = mp_amp * torch.exp(1j * mp_phase_offset)  # (S, P)

    # LoS steering: (S, C, N)
    los_ux = torch.cos(comm_angles)[:, None, None]
    los_uy = torch.sin(comm_angles)[:, None, None]
    los_phase = k * (layouts_xy[..., 0] * los_ux + layouts_xy[..., 1] * los_uy)
    a_los = torch.exp(-1j * los_phase)

    # NLoS steering across P paths: (S, P, C, N)
    mp_ux = torch.cos(mp_angles)[:, :, None, None]
    mp_uy = torch.sin(mp_angles)[:, :, None, None]
    mp_phase = k * (
        layouts_xy[:, None, ..., 0] * mp_ux + layouts_xy[:, None, ..., 1] * mp_uy
    )
    a_mp = torch.exp(-1j * mp_phase)  # (S, P, C, N)

    # Weighted multi-path channel vector h_comm per layout: (S, C, N)
    los_weight = 0.8
    h_comm = los_weight * a_los + torch.einsum("sp,spcn->scn", mp_complex_gain, a_mp)

    # Normalized communication channel power / array gain proxy: (S, C)
    norm_factor_comm = (los_weight + mp_amp.sum(dim=-1)) ** 2 * (n_ant ** 2)
    comm_gain = (torch.abs(h_comm.sum(dim=-1)) ** 2) / (norm_factor_comm[:, None] + 1e-8)

    # 5. Target reflection sensing term (round-trip range phase + target angle + clutter/multipath)
    # Round-trip phase shift for range R is (4 * pi * R) / wavelength = 2 * k * R
    round_trip_phase = 2.0 * k * target_ranges_m[:, None, None]  # (S, 1, 1)
    rcs_gain = 0.6 + 0.4 * torch.rand(num_scenarios, device=device)  # (S,)
    target_echo = (rcs_gain[:, None, None] * torch.exp(-1j * round_trip_phase))  # (S, 1, 1)

    sense_ux = torch.cos(sense_angles)[:, None, None]
    sense_uy = torch.sin(sense_angles)[:, None, None]
    sense_phase = k * (layouts_xy[..., 0] * sense_ux + layouts_xy[..., 1] * sense_uy)
    a_sense = torch.exp(-1j * sense_phase)  # (S, C, N)

    # Add weak multipath reflection interference from scatterers: (S, P, C, N)
    echo_mp = 0.15 * torch.einsum("sp,spcn->scn", mp_complex_gain, a_mp)
    y_sense = target_echo * a_sense + echo_mp

    norm_factor_sense = ((rcs_gain + 0.15 * mp_amp.sum(dim=-1)) ** 2) * (n_ant ** 2)
    sense_gain = (torch.abs(y_sense.sum(dim=-1)) ** 2) / (norm_factor_sense[:, None] + 1e-8)

    # Combined ISAC score in [0, 1] range
    isac_score = alpha * comm_gain + (1.0 - alpha) * sense_gain

    return {
        "grid_xy": grid_xy.detach().cpu().numpy().astype(np.float32),
        "comm_angles": comm_angles.detach().cpu().numpy().astype(np.float32),
        "sense_angles": sense_angles.detach().cpu().numpy().astype(np.float32),
        "target_ranges_m": target_ranges_m.detach().cpu().numpy().astype(np.float32),
        "mp_angles": mp_angles.detach().cpu().numpy().astype(np.float32),
        "layouts_xy": layouts_xy.detach().cpu().numpy().astype(np.float32),
        "comm_gain": comm_gain.detach().cpu().numpy().astype(np.float32),
        "sense_gain": sense_gain.detach().cpu().numpy().astype(np.float32),
        "isac_score": isac_score.detach().cpu().numpy().astype(np.float32),
    }


def main() -> None: 
    parser = argparse.ArgumentParser(
        description="Generate synthetic 2D MA-ISAC dataset with multi-path channel & target reflection."
    )
    parser.add_argument("--out", type=str, default="outputs/multipath_ma_isac_grid.npz")
    parser.add_argument("--scenarios", type=int, default=200)
    parser.add_argument("--grid-side", type=int, default=16)
    parser.add_argument("--n-ant", type=int, default=4)
    parser.add_argument("--num-multipath", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    # Prevent parsing notebook argument flags by passing an empty list
    args = parser.parse_args([])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = generate_multipath_ma_isac_dataset(
        num_scenarios=args.scenarios,
        grid_side=args.grid_side,
        n_ant=args.n_ant,
        num_multipath=args.num_multipath,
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
