# Two LEDs on a drone, seen by an event camera

A drone carries two blinking LEDs. An event camera (EVK4 HD, 1280 x 720) watches it fly. Your task is to train a spiking neural network (SNN) that finds the LEDs in the events and tells how fast they blink.

## Files

| File | What it is |
|---|---|
| `two_leds_sim.py` | The simulator. Run it to watch a flight, and to save the events as a `.raw` file. |
| `trajectory.csv` | An example drone path. |
| `snn_starter.py` | The first template, with empty steps. `train_freq_snn.py` now does its steps for the frequency task. |
| `make_dataset.py` | Simulates flights and cuts a crop of events around each LED: `labels.csv` and `tensors.csv`. |
| `view_led.py` | Plays the examples of a dataset as an animation. |
| `make_paths.py` | Writes random drone paths in the same ranges as `trajectory.csv`. |
| `merge_datasets.py` | Joins dataset folders into one, for datasets made by several processes at once. |
| `train_freq_snn.py` | Trains the SNN that tells the blink frequency from a crop. |
| `make_result_video.py` | Simulates a new flight and makes a video of the trained SNN's guesses. |
| `paths/`, `paths_test/` | Ten 60 s paths for training, two 10 s paths kept for the videos. |
| `dataset_v3/` | 200 flights at camera noise x8 (not in git). |
| `runs/` | The trained network. |
| `videos/` | Videos of the trained network on new flights. |

## Install

You need Python 3.10 or newer. These steps were tested with Python 3.12 on Ubuntu.

The simulator window needs Tk:

```
sudo apt install python3-tk
```

Make a virtual environment and install the packages:

```
python3 -m venv .venv
source .venv/bin/activate
pip install numpy pandas matplotlib torch snntorch
```

Check that it works:

```
python3 two_leds_sim.py trajectory.csv
```

A window should open with the drone flying. Red dots are brighter events, blue dots are darker events.

## Get to know the simulator

Play with the settings first. `--help` lists them all:

```
python3 two_leds_sim.py --help
python3 two_leds_sim.py trajectory.csv --freq1 500 --freq2 3000 --camera-noise 3
python3 two_leds_sim.py trajectory.csv --speed 0.001     # slow motion: see each blink
python3 two_leds_sim.py trajectory.csv --out events.raw  # save the events when the window closes
```

Things to notice:

- An event camera does not take pictures. A pixel fires an event only when its brightness changes. A still, steady LED fires nothing; a blinking LED fires each time it turns on or off.
- When the drone moves away, the LEDs shrink and come closer together.
- A moving LED leaves a trail of darker events behind it, as in real flights.
- The noise is random events across the image, a few hot pixels, and lost events.

### The drone path

`trajectory.csv` has columns `t` [s], `x`, `y`, `z` [m] and `yaw` [deg]. The camera looks along `z`, so `z` is the distance to the drone; `x` points right and `y` points down in the image. Yaw turns the drone around the vertical axis. At 0 deg it faces the camera. Near 90 deg the two LEDs overlap and the simulator gets them wrong, so keep yaw well below that.

Write your own CSV files to make new flights. You will need several, so you can test on paths the network never saw.

## Done so far: frequency from a crop

Your first task, finding the blink frequency, is done. The network gets a 48 x 48 crop around one LED, placed with the true LED position from the simulator, and picks one of 5 frequencies: 500, 1000, 2000, 3000 or 5000 Hz.

### How to run it

```
python3 make_paths.py --paths 10 --duration 60 --out paths
python3 make_paths.py --paths 2 --duration 10 --seed 100 --out paths_test

# 4 processes of 50 flights each, then join them
for i in 0 1 2 3; do
  python3 make_dataset.py paths/path_*.csv --flights 50 --stride 0.5 --camera-noise 8 \
      --drone-noise 2 --seed $((10 + i)) --out dataset_v3_parts/part$i &
done; wait
python3 merge_datasets.py dataset_v3_parts/part0 dataset_v3_parts/part1 \
    dataset_v3_parts/part2 dataset_v3_parts/part3 --out dataset_v3

python3 train_freq_snn.py --memorize 10            # must reach 100 %, or there is a bug
python3 train_freq_snn.py --data dataset_v3 --epochs 20

python3 make_result_video.py runs/freq_snn_20261218_131455.pt paths_test/path_000.csv \
    --freq1 1000 --freq2 5000 --camera-noise 8 --out videos/result_v4.mp4
```

Install torch with CUDA for training: on a laptop RTX 4060 one epoch takes about 20 minutes, pauses for heat included. The scripts never overwrite a video or a dataset folder; pick a new name.

### The network

Each example is 10 ms of events in 200 bins of 50 us, shape `[200, 2, 48, 48]`. The network sees one bin per time step:

```
Conv2d(2, 8, 5) -> MaxPool(2) -> Leaky
Conv2d(8, 16, 5) -> MaxPool(2) -> Leaky
Linear(16 * 12 * 12, 5) -> Leaky with no reset
```

The hidden layers spike. The output neurons do not: each adds up its input, and the class with the highest mean voltage wins. Counting output spikes instead failed the memorization test (stuck at 50-60 %): at the start no output neuron fires, all classes tie at 0 spikes, and training stalls.

Training uses cross-entropy on the mean voltage, Adam (learning rate 0.001), batches of 16, `beta` 0.9 and a fast sigmoid surrogate gradient. The script keeps one flight per frequency apart for testing and saves the network after every epoch.

### Results

`dataset_v3`: 200 flights of 60 s at camera noise x8 (80 % of events lost) and drone noise x2. 38 238 examples for training, 996 for testing from 5 flights it never saw.

After 20 epochs: 99.6 % right on the test flights. The 4 mistakes all pick a neighbouring frequency (5000 as 3000 twice, 1000 as 500 once, 1000 as 2000 once). The network is `runs/freq_snn_20261218_131455.pt`; load it with:

```python
saved = torch.load("runs/freq_snn_20261218_131455.pt")
network = build_snn(saved["crop"], len(saved["freqs"]), saved["args"]["beta"])
network.load_state_dict(saved["state_dict"])
```

The videos use a new path and 997 windows of 10 ms each. Boxes sit on the true LED positions, since there is no detector yet.

| Video | Camera noise | LED 1 | LED 2 |
|---|---|---|---|
| `result_v3.mp4` | x3 | 500 Hz: 100 % | 3000 Hz: 69.5 % |
| `result_v4.mp4` | x8, as in training | 1000 Hz: 100 % | 5000 Hz: 97.9 % |
| `result_v5.mp4` | x15 | 2000 Hz: 94.1 % | 5000 Hz: 96.0 % |

## Your task: noise the network has never seen

The network has one weakness. It trained only at camera noise x8, where the camera loses 80 % of events, and it fails with less noise: in `result_v3.mp4` (noise x3) it gets the 3000 Hz LED right only 69.5 % of the time. At x3 the camera loses 30 % of events, so an LED fires far more events than in training. This suggests the network counts events instead of reading the blink rhythm. Your task is to give it flights with many noise levels and to test whether that fixes it.

Show your supervisor each step before moving on.

### 1. Make flights with mixed noise

- In `make_dataset.py`, add a `camera_noise` column to `labels.csv`, so each example records its noise level. You need it for step 2.
- Make flights at several camera noise levels, for example 0.5, 1, 2, 4, 8 and 12, about 40 flights each. Run one `make_dataset.py` per level, each with its own `--seed` and `--out`, then join them with `merge_datasets.py` into `dataset_v4`. Use the same paths, frequencies and settings as in "How to run it" above.
- Make a separate test set the same way, `dataset_v4_test`, from `paths_test/` or new paths, with a few flights per noise level. The network must never see these flights.
- Check a few examples with `view_led.py` before you hand them over.

**Tell your supervisor when `dataset_v4` is ready.** Your supervisor trains the new network on it.

### 2. Test the network

Once the new network is trained, write a script that tests both networks, the old one in `runs/` and the new one, on `dataset_v4_test`:

- The share of examples right at each noise level, for each network.
- A confusion matrix at each noise level: which frequencies it mixes up.
- The same scores for a simple method with no network: an FFT of the event counts in the crop, taking the peak as the frequency. Does the network beat it anywhere?

Reuse `load_dataset()`, `dense_batch()`, `build_snn()` and `run()` from `train_freq_snn.py`.

### 3. Make good figures

Make figures for the project, saved as PDF and PNG in `figures/`. Ideas:

- Accuracy against noise level: old network, new network and FFT on one plot.
- The confusion matrices side by side.
- One crop over time: events in a few bins, next to the output voltage of the 5 classes over the 200 bins, so you see the right class pull ahead.
- Training curves: train and test accuracy for each epoch.
- A still frame from each video.

You may use an LLM (ChatGPT, Claude and so on) to help with the figure code only: layout, colours and labels. Write the dataset, test and FFT code yourself, and make sure you understand every number a figure shows.

## Later stages

1. Position: find the LEDs in the whole image, shrunk to a smaller size, so the crop no longer needs the true position.
2. Harder flights: wider yaw, greater distance, and higher frequencies last.

## Tips

- A time bin must be shorter than half a blink period. 2500 Hz needs bins under 200 us; 100 kHz needs bins under 5 us, which makes the data much larger.
- Before training on everything, check the network can learn a handful of examples by heart. If it cannot, there is a bug.
- Keep whole flights apart when you split train and test data. Otherwise the test score will look better than it really is.
- Compare the network with a simple method that uses no network, such as an FFT of the event counts around each LED. On clean data the simple method may well win; the network becomes interesting when it holds up under heavy noise.
- The snntorch tutorials cover most of what you need: https://snntorch.readthedocs.io

If you get stuck, ask. Don't spend days stuck on your own.
