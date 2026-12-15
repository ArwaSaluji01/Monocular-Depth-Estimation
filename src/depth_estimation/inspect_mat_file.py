import argparse
from pathlib import Path

import h5py


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mat-path",
        default="data/raw/nyu_depth_v2_labeled.mat",
    )
    args = parser.parse_args()

    path = Path(args.mat_path)

    if not path.is_file():
        raise FileNotFoundError(path)

    print(f"File: {path}")
    print(f"Size: {path.stat().st_size / (1024 ** 3):.2f} GB")

    with h5py.File(path, "r") as file:
        print("\nAvailable variables:")

        for key in file.keys():
            item = file[key]

            if isinstance(item, h5py.Dataset):
                print(
                    f"{key:20s} shape={item.shape}, "
                    f"dtype={item.dtype}"
                )
            else:
                print(f"{key:20s} group")


if __name__ == "__main__":
    main()