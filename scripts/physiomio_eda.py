import argparse
import pathlib

import h5py
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="Test PhysioMio dataset and sampler")
    parser.add_argument(
        "--data", type=str, required=True, help="Directory with patient_*.h5 files."
    )
    parser.add_argument("--patient_ids", type=int, nargs="+", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    data_dir = pathlib.Path(args.data)
    print("=== Per-Patient Trial Distribution ===")
    for patient in args.patient_ids:
        with h5py.File(data_dir / f"patient_{patient}.h5", "r") as f:
            emgs = f["emgs"][:]  # pyright: ignore[reportIndexIssue]
            gestures = f["gestures"][:]  # pyright: ignore[reportIndexIssue]
            assert len(emgs) == len(gestures), (  # pyright: ignore[reportArgumentType]
                f"gestures and emgs are misalligned for patient {patient}"
            )

            print(f"Patient {patient}: ")
            unique, counts = np.unique(gestures, return_counts=True)  # pyright: ignore[reportCallIssue, reportArgumentType]
            gesture_freq = dict(zip(unique, counts))
            for key, value in gesture_freq.items():
                print(f"\t{key}: {value} trials")
            print(f"\tTotal: {counts.sum()} trials")


if __name__ == "__main__":
    main()
