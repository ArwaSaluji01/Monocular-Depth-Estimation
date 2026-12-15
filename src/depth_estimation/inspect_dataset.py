import argparse

from src.depth_estimation.nyu_dataset import NYUDepthDataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=5)
    args = parser.parse_args()

    with NYUDepthDataset() as dataset:
        print("Total samples:", len(dataset))
        print("Inspecting:", min(args.samples, len(dataset)))

        for index in range(min(args.samples, len(dataset))):
            sample = dataset[index]

            image = sample["image"]
            depth = sample["depth"]
            valid = sample["valid_mask"]

            print(f"\nSample {index}")
            print("RGB shape:", tuple(image.shape))
            print("Depth shape:", tuple(depth.shape))
            print(f"Valid pixels: {valid.float().mean().item():.2%}")

            if valid.any():
                values = depth[valid]
                print(f"Depth range: {values.min():.3f}–{values.max():.3f} m")


if __name__ == "__main__":
    main()