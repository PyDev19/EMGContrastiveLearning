import argparse
import os
import pathlib
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, fields
from enum import IntEnum

import h5py
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.signal import butter, iirnotch, sosfiltfilt, tf2sos
from tqdm import tqdm

GROUPED_GESTURES_MAP = {
    "Rest": 0,
    "MassFlexion": 1,
    "HookGrasp": 1,
    "DiameterGrasp": 1,
    "SphereGrasp": 1,
    "PinchGrasp": 2,
    "PinchGraspMiddle": 2,
    "PinchGraspRing": 2,
    "PinchGraspPinkie": 2,
    "ThumbAdduction": 3,
    "MassExtension": 4,
    "MassAdduction": 5,
    "WristVolarFlexion": 6,
    "WristDorsiFlexion": 7,
    "ForearmPronation": 8,
    "ForearmSupination": 9,
}

UNGROUPED_GESTURES_MAP = {
    "Rest": 0,
    "MassFlexion": 1,
    "HookGrasp": 2,
    "DiameterGrasp": 3,
    "SphereGrasp": 4,
    "PinchGrasp": 5,
    "PinchGraspMiddle": 6,
    "PinchGraspRing": 7,
    "PinchGraspPinkie": 8,
    "ThumbAdduction": 9,
    "MassExtension": 10,
    "MassAdduction": 11,
    "WristVolarFlexion": 12,
    "WristDorsiFlexion": 13,
    "ForearmPronation": 14,
    "ForearmSupination": 15,
}

FS = 2048  # hz
LOW_CUTOFF = 20  # hz
HIGH_CUTOFF = 500  # hz
NOTCH_FREQ = 50  # hz
WORKERS = (os.cpu_count() or 2) - 1  # cpu cores
TIME_PER_TRIAL = 4  # seconds
TARGET_LENGTH = FS * TIME_PER_TRIAL  # 8192 samples
CHANNEL_COLS = [f"channel_{i:02d}" for i in range(1, 65)]  # channel_01 to channel_64


class ArmType(IntEnum):
    HEALTHY = 0
    IMPAIRED = 1


class ArmSide(IntEnum):
    LEFT = 0
    RIGHT = 1


ARM_TYPES = {"healthy_arm": ArmType.HEALTHY, "impaired_arm": ArmType.IMPAIRED}
ARM_SIDES = {"l": ArmSide.LEFT, "r": ArmSide.RIGHT}


@dataclass
class Trials:
    emgs: NDArray[np.float32]  # (N, 64, T)
    gestures: NDArray[np.int64]  # (N,)
    fmas: NDArray[np.float32]
    session_id: NDArray[np.int64]
    arm_type: NDArray[np.int8]
    arm_side: NDArray[np.int8]

    @classmethod
    def concat(cls, parts: list["Trials"]) -> "Trials":
        return cls(
            **{
                f.name: np.concatenate([getattr(p, f.name) for p in parts])
                for f in fields(cls)
            }
        )


def bandpass_filter(emg, order=4, low_cutoff=20, high_cutoff=500, fs=2048) -> NDArray:
    sos = butter(order, [low_cutoff, high_cutoff], btype="band", fs=fs, output="sos")
    return sosfiltfilt(sos, emg, axis=1)


def notch_filter(emg, quality_factor=30, notch_freq=50, fs=2048) -> NDArray:
    b, a = iirnotch(notch_freq, quality_factor, fs=fs)
    sos = tf2sos(b, a)
    return sosfiltfilt(sos, emg, axis=1)


def load_session(
    file_path: pathlib.Path,
    arm_type: ArmType,
    arm_side: ArmSide,
    gesture_map: dict[str, int],
    include_fma_zero: bool,
) -> Trials:
    data = pd.read_parquet(file_path).fillna({"fma": -1})
    if not include_fma_zero:
        data = data[data["fma"] != 0]

    emgs, gestures, fmas = [], [], []
    for movement, trial in data.groupby("movement_type", sort=False):
        emg = trial[CHANNEL_COLS].to_numpy(dtype="float32").T
        if emg.shape[1] < TARGET_LENGTH:
            continue
        emg = bandpass_filter(emg[:, :TARGET_LENGTH])
        emgs.append(notch_filter(emg))
        gestures.append(gesture_map[str(movement)])
        fmas.append(trial["fma"].iloc[0])

    n = len(emgs)
    return Trials(
        emgs=np.array(emgs, np.float32).reshape(n, len(CHANNEL_COLS), TARGET_LENGTH),
        gestures=np.array(gestures, np.int64),
        fmas=np.array(fmas, np.float32),
        session_id=np.full(n, int(file_path.stem), np.int64),
        arm_type=np.full(n, arm_type, np.int8),
        arm_side=np.full(n, arm_side, np.int8),
    )


def load_patient(
    metadata: pd.DataFrame,
    data_dir: pathlib.Path,
    patient_id: int,
    gesture_map: dict[str, int],
    include_fma_zero: bool,
) -> Trials:
    sessions = []
    for row in metadata[metadata["patient"] == f"patient{patient_id}"].itertuples():
        arm_type = ARM_TYPES[row.arm_type]
        impaired = ARM_SIDES[row.impaired_arm]
        side = impaired if arm_type == ArmType.IMPAIRED else ArmSide(1 - impaired)
        sessions.append(
            load_session(
                data_dir / row.file_path, arm_type, side, gesture_map, include_fma_zero
            )
        )
    return Trials.concat(sessions)


def save_patients(
    metadata: pd.DataFrame,
    data_dir: pathlib.Path,
    output_dir: pathlib.Path,
    grouped_labels: bool,
    include_fma_zero: bool = False,
) -> None:
    gesture_map = GROUPED_GESTURES_MAP if grouped_labels else UNGROUPED_GESTURES_MAP
    with ProcessPoolExecutor(max_workers=WORKERS) as executor:
        futures = {
            executor.submit(
                load_patient, metadata, data_dir, i, gesture_map, include_fma_zero
            ): i
            for i in range(1, 49)
        }
        for future in tqdm(as_completed(futures), total=48, desc="Loading patients"):
            trials = future.result()
            with h5py.File(output_dir / f"patient_{futures[future]}.h5", "w") as f:
                for field in fields(trials):
                    f.create_dataset(
                        field.name, data=getattr(trials, field.name), compression="gzip"
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Preprocess and save patient EMG data."
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data/patient_data",
        help="Directory containing the raw patient data files.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/preprocessed",
        help="Directory to save the preprocessed patient data.",
    )
    parser.add_argument(
        "--grouped_labels",
        action="store_true",
        help="Whether to use grouped gesture labels (10 classes) instead of ungrouped (16 classes).",
    )
    parser.add_argument(
        "--include_fma_zero",
        action="store_true",
        help="Whether to include trials with FMA score of 0.",
    )

    args = parser.parse_args()

    data_dir = pathlib.Path(args.data_dir)
    output_dir = pathlib.Path(args.output_dir) / "preprocessed_physiomio"

    if output_dir.exists():
        shutil.rmtree(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = pd.read_csv(data_dir / "metadata.csv")

    save_patients(
        metadata,
        data_dir,
        output_dir,
        args.grouped_labels,
        args.include_fma_zero,
    )
