"""Join folders made by make_dataset.py into one, renumbering examples and flights."""
import argparse
import os

import pandas as pd

CHUNK = 5_000_000  # tensor rows read at a time, to keep memory low


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parts", nargs="+", help="folders to join, in order")
    parser.add_argument("--out", required=True, help="new folder")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    labels_out = os.path.join(args.out, "labels.csv")
    tensors_out = os.path.join(args.out, "tensors.csv")
    if os.path.exists(labels_out) or os.path.exists(tensors_out):
        parser.error(f"{args.out} already has a dataset; pick a new folder")

    example_offset, flight_offset = 0, 0
    for i, part in enumerate(args.parts):
        labels = pd.read_csv(os.path.join(part, "labels.csv"))
        labels["example"] += example_offset
        labels["flight"] += flight_offset
        labels.to_csv(labels_out, mode="a", header=i == 0, index=False, float_format="%.3f")

        for chunk in pd.read_csv(os.path.join(part, "tensors.csv"), chunksize=CHUNK):
            chunk["example"] += example_offset
            write_header = i == 0 and not os.path.exists(tensors_out)
            chunk.to_csv(tensors_out, mode="a", header=write_header, index=False)

        print(f"{part}: {len(labels)} examples, {labels['flight'].nunique()} flights")
        example_offset += len(labels)
        flight_offset = int(labels["flight"].max()) + 1

    print(f"{example_offset} examples, {flight_offset} flights saved in {args.out}/")


if __name__ == "__main__":
    main()
