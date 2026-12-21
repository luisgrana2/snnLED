import argparse
import os
import time

import numpy as np
import pandas as pd
import snntorch as snn
import torch
import torch.nn as nn
from snntorch import surrogate, utils


def load_dataset(folder):
    """Read both CSV files. Keep the events sparse, sorted by example."""
    labels = pd.read_csv(os.path.join(folder, "labels.csv"))
    events = pd.read_csv(os.path.join(folder, "tensors.csv"), dtype=np.int32)
    events = events.sort_values("example", kind="stable")
    cells = events[["bin", "polarity", "y", "x"]].to_numpy()
    # Rows of example i are cells[first[i]:first[i + 1]]
    first = np.searchsorted(events["example"].to_numpy(), np.arange(len(labels) + 1))
    return labels, cells, first


def dense_batch(examples, labels, cells, first, device):
    """Turn a list of examples into a tensor [bins, batch, 2, crop, crop] of 0s and 1s."""
    bins = int(labels["bins"].iloc[0])
    crop = int(labels["crop_size"].iloc[0])
    batch = torch.zeros(len(examples), bins, 2, crop, crop)
    for i, example in enumerate(examples):
        b, p, y, x = torch.from_numpy(cells[first[example]:first[example + 1]].astype(np.int64)).T
        batch[i, b, p, y, x] = 1.0
    return batch.permute(1, 0, 2, 3, 4).to(device)  # time first: the network steps through it


def build_snn(crop, n_classes, beta):
    """Two conv layers, each followed by leaky spiking neurons, then one output neuron per class."""
    grad = surrogate.fast_sigmoid()  # smooth slope used in place of the spike's step, backwards only
    size = crop // 4                 # after two 2x poolings
    return nn.Sequential(
        nn.Conv2d(2, 8, 5, padding=2), nn.MaxPool2d(2),
        snn.Leaky(beta=beta, spike_grad=grad, init_hidden=True),
        nn.Conv2d(8, 16, 5, padding=2), nn.MaxPool2d(2),
        snn.Leaky(beta=beta, spike_grad=grad, init_hidden=True),
        nn.Flatten(), nn.Linear(16 * size * size, n_classes),
        # Output: no reset, so its voltage is a leaky sum of the input. Reading
        # spike counts here instead gives ties at 0 spikes and stalls training.
        snn.Leaky(beta=beta, spike_grad=grad, init_hidden=True, output=True,
                  reset_mechanism="none"),
    )


def run(network, batch):
    """Feed one bin at a time. Return the output voltage averaged over bins, [batch, classes]."""
    utils.reset(network)  # every example starts with all voltages at zero
    voltages = [network(batch[t])[1] for t in range(batch.shape[0])]
    return torch.stack(voltages).mean(0)


def pick_test_flights(labels):
    """One flight per frequency for testing, from frequencies seen in two flights or more."""
    flights = labels.groupby("flight")["label"].first()
    test = [group.index[-1] for _, group in flights.groupby(flights) if len(group) >= 2]
    lonely = [int(c) for c, group in flights.groupby(flights) if len(group) < 2]
    if lonely:
        print(f"warning: classes {lonely} have one flight only, so they are not tested")
    return test


def evaluate(network, examples, labels, cells, first, args, n_classes):
    """Share of examples right, and the confusion matrix (rows: true class, columns: guess)."""
    network.eval()
    confusion = np.zeros((n_classes, n_classes), dtype=np.int64)
    with torch.no_grad():
        for start in range(0, len(examples), args.batch):
            chunk = examples[start:start + args.batch]
            scores = run(network, dense_batch(chunk, labels, cells, first, args.device))
            guess = scores.argmax(1).cpu().numpy()
            truth = labels["label"].to_numpy()[chunk]
            np.add.at(confusion, (truth, guess), 1)
    network.train()
    return np.trace(confusion) / confusion.sum(), confusion


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--data", default="dataset_v3", help="folder made by make_dataset.py")
    parser.add_argument("--test-flights", type=int, nargs="+",
                        help="flights kept apart for testing (default: one per frequency)")
    parser.add_argument("--memorize", type=int, default=0,
                        help="train and test on this many training examples only, to find bugs")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--beta", type=float, default=0.9, help="share of voltage kept each bin")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="runs", help="folder for the trained network")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    labels, cells, first = load_dataset(args.data)
    n_classes = int(labels["label"].max()) + 1
    freqs = labels.groupby("label")["freq_hz"].first()
    print(f"{len(labels)} examples, {labels['flight'].nunique()} flights, "
          f"classes seen: { {int(k): int(v) for k, v in freqs.items()} } Hz")

    # Keep whole flights apart: examples from one flight look alike
    test_flights = args.test_flights if args.test_flights is not None else pick_test_flights(labels)
    is_test = labels["flight"].isin(test_flights).to_numpy()
    train_set = np.flatnonzero(~is_test)
    test_set = np.flatnonzero(is_test)
    if args.memorize:
        train_set = rng.choice(train_set, args.memorize, replace=False)
        test_set = train_set  # the same examples: it must learn them by heart
    print(f"train: {len(train_set)} examples; test: {len(test_set)} examples "
          f"from flights {sorted(int(f) for f in test_flights) if not args.memorize else 'none'}")
    if len(test_set) == 0:
        print("warning: nothing to test on; make more flights with make_dataset.py")

    network = build_snn(int(labels["crop_size"].iloc[0]), n_classes, args.beta).to(args.device)
    loss_fn = nn.CrossEntropyLoss()  # the right class should have the highest voltage
    optimizer = torch.optim.Adam(network.parameters(), lr=args.lr)
    targets = torch.tensor(labels["label"].to_numpy())

    # Saved after every epoch, so stopping early still leaves a network
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"freq_snn_{time.strftime('%Y%m%d_%H%M%S')}.pt")
    info = {"args": vars(args), "test_flights": list(map(int, test_flights)),
            "freqs": [float(freqs.get(c, 0)) for c in range(n_classes)],
            "crop": int(labels["crop_size"].iloc[0]), "bins": int(labels["bins"].iloc[0]),
            "bin_us": int(labels["bin_us"].iloc[0])}

    for epoch in range(args.epochs):
        start_time = time.time()
        order = rng.permutation(train_set)
        total_loss, right = 0.0, 0
        for start in range(0, len(order), args.batch):
            chunk = order[start:start + args.batch]
            batch = dense_batch(chunk, labels, cells, first, args.device)
            truth = targets[chunk].to(args.device)

            scores = run(network, batch)
            loss = loss_fn(scores, truth)
            optimizer.zero_grad()
            loss.backward()  # back through every bin
            optimizer.step()

            total_loss += loss.item() * len(chunk)
            right += (scores.argmax(1) == truth).sum().item()

        line = (f"epoch {epoch + 1:3d}  loss {total_loss / len(order):.3f}  "
                f"train {100 * right / len(order):5.1f} %")
        if len(test_set):
            accuracy, _ = evaluate(network, test_set, labels, cells, first, args, n_classes)
            line += f"  test {100 * accuracy:5.1f} %"
        print(f"{line}  ({time.time() - start_time:.0f} s)")
        torch.save({**info, "state_dict": network.state_dict(), "epochs": epoch + 1}, path)

    if len(test_set):
        accuracy, confusion = evaluate(network, test_set, labels, cells, first, args, n_classes)
        print(f"\ntest accuracy {100 * accuracy:.1f} %")
        print("confusion (rows: true class, columns: guess):")
        print(confusion)

    print(f"saved {path}")


if __name__ == "__main__":
    main()
