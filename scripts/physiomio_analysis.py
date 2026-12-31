# pyright: reportIndexIssue=false, reportArgumentType=false, reportCallIssue=false
import argparse
import pathlib
from dataclasses import dataclass

import h5py
import numpy as np
from numpy.typing import NDArray
from rich.console import Console
from rich.table import Table
from scipy.stats import pearsonr, spearmanr
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run analysis of preprocessed physiomio data"
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data/patient_data",
        help="Directory containing the raw patient data files.",
    )

    return parser.parse_args()


@dataclass
class Trials:
    emgs: NDArray[np.float32]  # (N, 64, T)
    rms: NDArray[np.float32]  # (N, 64)
    gestures: NDArray[np.int64]  # (N,)
    fmas: NDArray[np.float32]
    arm_type: NDArray[np.int8]
    arm_side: NDArray[np.int8]


def load_trials(data_dir: pathlib.Path) -> Trials:
    all_emgs = []
    all_rms = []
    all_gestures = []
    all_fmas = []
    all_arm_types = []
    all_arm_sides = []

    for i in tqdm(range(1, 49), desc="Loading Patient"):
        with h5py.File(data_dir / f"patient_{i}.h5", "r") as f:
            emgs = f["emgs"][:]
            all_emgs.append(emgs)
            all_rms.append(np.sqrt(np.mean(emgs**2, axis=-1)))  # pyright: ignore[reportOperatorIssue]
            all_gestures.append(f["gestures"][:])
            all_fmas.append(f["fmas"][:])
            all_arm_types.append(f["arm_type"][:])
            all_arm_sides.append(f["arm_side"][:])

    return Trials(
        emgs=np.concatenate(all_emgs, axis=0),
        rms=np.concatenate(all_rms, axis=0),
        gestures=np.concatenate(all_gestures, axis=0),
        fmas=np.concatenate(all_fmas, axis=0),
        arm_type=np.concatenate(all_arm_types, axis=0),
        arm_side=np.concatenate(all_arm_sides, axis=0),
    )


def main():
    args = parse_args()
    trials = load_trials(pathlib.Path(args.data_dir))

    healthy_active_mask = (trials.arm_type == 0) & (trials.gestures != 0)
    right_mask = healthy_active_mask & (trials.arm_side == 1)
    left_mask = healthy_active_mask & (trials.arm_side != 1)

    right_arm_rms = trials.rms[right_mask]
    right_arm_gestures = trials.gestures[right_mask]
    left_arm_rms = trials.rms[left_mask]
    left_arm_gestures = trials.gestures[left_mask]

    common_gestures = np.intersect1d(
        np.unique(left_arm_gestures), np.unique(right_arm_gestures)
    )

    perm = np.arange(64).reshape(4, 16)[:, ::-1].ravel()

    table = Table(title="Left vs right healthy-arm log RMS across 64 channels")
    table.add_column("Gesture", justify="right")
    for group in ("Stored", "Flipped"):
        for stat in ("r", "p", "rho"):
            table.add_column(f"{group}\n{stat}", justify="right")
    table.add_column("Higher r")

    rows = []
    for g in common_gestures:
        left = np.log(left_arm_rms[left_arm_gestures == g].mean(axis=0))
        right = np.log(right_arm_rms[right_arm_gestures == g].mean(axis=0))

        values = []
        for l_map in (left, left[perm]):
            r, p = pearsonr(l_map, right)
            rho, _ = spearmanr(l_map, right)
            values += [r, p, rho]
        rows.append(values)

        r_o, p_o, rho_o, r_f, p_f, rho_f = values
        table.add_row(
            str(g),
            f"{r_o:.3f}",
            f"{p_o:.1e}",
            f"{rho_o:.3f}",
            f"{r_f:.3f}",
            f"{p_f:.1e}",
            f"{rho_f:.3f}",
            "flipped" if r_f > r_o else "stored",
        )

    r_o, _, rho_o, r_f, _, rho_f = np.mean(rows, axis=0)
    table.add_section()
    table.add_row(
        "Mean",
        f"{r_o:.3f}",
        "-",
        f"{rho_o:.3f}",
        f"{r_f:.3f}",
        "-",
        f"{rho_f:.3f}",
        "flipped" if r_f > r_o else "stored",
    )
    Console().print(table)


if __name__ == "__main__":
    main()
