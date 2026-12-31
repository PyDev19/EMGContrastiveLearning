# pyright: reportIndexIssue=false, reportArgumentType=false, reportCallIssue=false
import argparse
import pathlib
from dataclasses import dataclass

import h5py
import numpy as np
from numpy.typing import NDArray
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
    session_id: NDArray[np.int64]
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
            all_arm_types.append(f["arm_type"])
            all_arm_sides.append(f["arm_side"])

    return Trials(
        emgs=np.concatenate(all_emgs, axis=0),
        rms=np.concatenate(all_rms, axis=0),
        gestures=np.concatenate(all_gestures, axis=0),
        fmas=np.concatenate(all_fmas, axis=0),
        arm_types=np.concatenate(all_arm_types, axis=0),
        arm_sides=np.concatenate(all_arm_sides, axis=0),
    )


def main():
    args = parse_args()
    trials = load_trials(pathlib.Path(args.data_dir))

    healthy_mask = trials.arm_type == 0
    active_gesture_mask = trials.gestures != 0
    right_arm_mask = trials.arm_side == 0

    right_arm_rms = trials.rms[healthy_mask][active_gesture_mask][right_arm_mask]
    right_arm_gestures = trials.gestures[healthy_mask][active_gesture_mask][
        right_arm_mask
    ]
    left_arm_rms = trials.rms[healthy_mask][active_gesture_mask][~right_arm_mask]
    left_arm_gestures = trials.gestures[healthy_mask][active_gesture_mask][
        ~right_arm_mask
    ]

    common_gestures = np.intersect1d(
        np.unique(left_arm_gestures), np.unique(right_arm_gestures)
    )

    perm = np.arange(64).reshape(4, 16)[:, ::-1].ravel()
    flipped_left_arm_rms = left_arm_rms[perm]

    print("=== Channel-Wise RMS vs Gesture Correlation ===")
    for g in common_gestures:
        l_pat = np.log(left_arm_rms[left_arm_gestures == g].mean(axis=0))
        f_l_pat = np.log(flipped_left_arm_rms[left_arm_gestures == g].mean(axis=0))
        r_pat = np.log(right_arm_rms[right_arm_gestures == g].mean(axis=0))

        r_p, p_p = pearsonr(l_pat, r_pat)
        r_s, p_s = spearmanr(l_pat, r_pat)

        print(
            f"Gesture {g} (Original channel order): Pearson r={r_p:.3f} (p={p_p:.3g}), Spearman rho={r_s:.3f} (p={p_s:.3g})"
        )

        r_p, p_p = pearsonr(f_l_pat, r_pat)
        r_s, p_s = spearmanr(f_l_pat, r_pat)

        print(
            f"Gesture {g} (left-arm re-ordered to match right-arm): Pearson r={r_p:.3f} (p={p_p:.3g}), Spearman rho={r_s:.3f} (p={p_s:.3g})"
        )


if __name__ == "__main__":
    main()
