# Two LEDs on a drone, seen by an event camera

A drone carries two blinking LEDs. An event camera (EVK4 HD, 1280 x 720) watches it fly. A spiking neural network (SNN) in `runs/` tells how fast each LED blinks, from a crop of events around it.

## Files

| File | What it is |
|---|---|
| `two_leds_sim.py` | The simulator. Run it to watch a flight, and to save the events as a `.raw` file. |
| `trajectory.csv` | An example drone path. |
| `snn_starter.py` | The first template, with empty steps. |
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

## Your task

The network trained only at camera noise x8 and fails with less noise: see `videos/result_v3.mp4`. Make flights with many noise levels so it can be trained again, and test it.

1. **Make the flights.** Add a `camera_noise` column to `labels.csv` in `make_dataset.py`. Then run `make_dataset.py` once per noise level (for example 0.5, 1, 2, 4, 8 and 12, about 40 flights each, each run with its own `--seed` and `--out`) and join the runs with `merge_datasets.py` into `dataset_v4`. Make a smaller `dataset_v4_test` the same way from `paths_test/`. Tell your supervisor when they are ready, and your supervisor will train the new network.
2. **Test the network.** Compare the old and the new network at each noise level, and also a method with no network: an FFT of the event counts in the crop. Reuse the functions in `train_freq_snn.py`.
3. **Make figures** for the project: accuracy against noise level, confusion matrices, and the output voltages of one crop over time. You may use an LLM for the figure code only.

If you get stuck, ask.
