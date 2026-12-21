import argparse
import os
import subprocess
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Rectangle

from make_dataset import SETTLE_TIME, led_box, tensor_rows
from train_freq_snn import build_snn, run
from two_leds_sim import HEIGHT, WIDTH, EventCamera, drone_noise, load_path

BACKGROUND = (0x1a, 0x1a, 0x19)
BRIGHTER = (0xe3, 0x49, 0x48)
DARKER = (0x39, 0x87, 0xe5)
RIGHT = "#4cc25a"
WRONG = "#ff4d4d"


def event_image(x, y, p):
    """Dark image with brighter events in red and darker events in blue."""
    image = np.empty((HEIGHT, WIDTH, 3), dtype=np.uint8)
    image[:] = BACKGROUND
    x, y = x.astype(np.int64), y.astype(np.int64)
    image[y[p == 0], x[p == 0]] = DARKER
    image[y[p == 1], x[p == 1]] = BRIGHTER
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("model", help=".pt file saved by train_freq_snn.py")
    parser.add_argument("path", help="drone path CSV, best one the network never saw")
    parser.add_argument("--freq1", type=float, default=1000, help="first LED [Hz]")
    parser.add_argument("--freq2", type=float, default=5000, help="second LED [Hz]")
    parser.add_argument("--duration", type=float, default=10.0, help="seconds of flight")
    parser.add_argument("--camera-noise", type=float, default=1.0)
    parser.add_argument("--drone-noise", type=float, default=1.0)
    parser.add_argument("--led-distance", type=float, default=0.25)
    parser.add_argument("--led-radius", type=float, default=0.02)
    parser.add_argument("--led-trail", type=float, default=0.015)
    parser.add_argument("--fps", type=int, default=30, help="video frames per second")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--out", required=True, help="output .mp4")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if os.path.exists(args.out):
        parser.error(f"{args.out} exists; pick a new name")

    saved = torch.load(args.model, map_location=args.device)
    freqs, crop, bin_us, n_bins = saved["freqs"], saved["crop"], saved["bin_us"], saved["bins"]
    network = build_snn(crop, len(freqs), saved["args"]["beta"]).to(args.device)
    network.load_state_dict(saved["state_dict"])
    network.eval()

    rng = np.random.default_rng(args.seed)
    times, path = load_path(args.path, args.duration)
    states = path + drone_noise(times, args.drone_noise, rng)
    settings = SimpleNamespace(freq1=args.freq1, freq2=args.freq2, led_distance=args.led_distance,
                               led_radius=args.led_radius, camera_noise=args.camera_noise,
                               led_trail=args.led_trail)
    camera = EventCamera(times, states, settings, rng)
    true_freqs = (args.freq1, args.freq2)

    window_us = bin_us * n_bins
    first_us = round((times[0] + SETTLE_TIME) * 1e6)
    starts_us = np.arange(first_us, round(times[-1] * 1e6) - window_us, window_us)
    camera.events(times[0], first_us / 1e6)  # let the pixels settle, as in training

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig = plt.figure(figsize=(WIDTH / 100, HEIGHT / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    zoom = fig.add_axes([0.66, 0.04, 0.32, 0.32])  # enlarged view around both LEDs
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
         "-s", f"{WIDTH}x{HEIGHT}", "-r", str(args.fps), "-i", "-",
         "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "20", args.out],
        stdin=subprocess.PIPE)

    right, total = [0, 0], [0, 0]
    for start_us in starts_us:
        start, end = start_us / 1e6, (start_us + window_us) / 1e6
        t, x, y, p, _ = camera.events(start, end)
        events_us = ((t * 1e6).astype(np.int64), x, y, p)

        middle = (start + end) / 2
        state = np.array([np.interp(middle, times, states[:, i]) for i in range(4)])
        boxes, crops = [], []
        for led in (0, 1):
            center, _ = led_box(state, led, args.led_distance, args.led_radius)
            if not (0 <= center[0] < WIDTH and 0 <= center[1] < HEIGHT):
                continue
            corner = np.floor(center).astype(np.int64) - crop // 2
            tensor = torch.zeros(n_bins, 2, crop, crop)
            b, pol, r, c = torch.from_numpy(
                tensor_rows(events_us, start_us, n_bins, bin_us, corner, crop).astype(np.int64)).T
            tensor[b, pol, r, c] = 1.0
            boxes.append((led, corner))
            crops.append(tensor)

        guesses = []
        if crops:
            with torch.no_grad():
                batch = torch.stack(crops, 1).to(args.device)  # [bins, leds, 2, crop, crop]
                guesses = run(network, batch).argmax(1).cpu().numpy()

        image = event_image(x, y, p)
        for panel in (ax, zoom):
            panel.clear()
            panel.set_axis_off()
            panel.imshow(image, interpolation="nearest")
        for (led, corner), guess in zip(boxes, guesses):
            guess_hz, true_hz = freqs[guess], true_freqs[led]
            ok = guess_hz == true_hz
            right[led] += ok
            total[led] += 1
            color = RIGHT if ok else WRONG
            for panel in (ax, zoom):
                panel.add_patch(Rectangle((corner[0] - 0.5, corner[1] - 0.5), crop, crop,
                                          fill=False, edgecolor=color, linewidth=2))
            # LED 1's label above its box, LED 2's below, so they never overlap
            label_y = corner[1] - 6 if led == 0 else corner[1] + crop + 6
            ax.text(corner[0], label_y, f"LED {led + 1}: SNN {guess_hz:g} Hz (true {true_hz:g})",
                    color=color, fontsize=11, ha="left", va="bottom" if led == 0 else "top",
                    weight="bold")
        if boxes:
            corners = np.array([corner for _, corner in boxes])
            middle_x, middle_y = (corners.min(0) + corners.max(0) + crop) / 2
            half = max(np.ptp(corners[:, 0]), np.ptp(corners[:, 1])) / 2 + crop
            zoom.set_xlim(middle_x - half, middle_x + half)
            zoom.set_ylim(middle_y + half, middle_y - half)
            for side in zoom.spines.values():
                side.set_visible(True)
                side.set_edgecolor("#e8e7e3")
            zoom.set_axis_on()
            zoom.set_xticks([])
            zoom.set_yticks([])
        score = "   ".join(f"LED {i + 1}: {100 * right[i] / max(total[i], 1):.0f} % right"
                           for i in (0, 1))
        ax.text(12, 24, f"t = {start - times[0]:.2f} s   window {window_us / 1000:g} ms   "
                f"camera noise x{args.camera_noise:g}", color="#e8e7e3", fontsize=12)
        ax.text(12, 48, score, color="#e8e7e3", fontsize=12)
        ax.text(12, HEIGHT - 14, "boxes: true LED position (no detector yet)",
                color="#9a9994", fontsize=10)
        fig.canvas.draw()
        ffmpeg.stdin.write(fig.canvas.buffer_rgba().tobytes())

    ffmpeg.stdin.close()
    ffmpeg.wait()
    print(f"{len(starts_us)} frames saved in {args.out}; " + "; ".join(
        f"LED {i + 1} ({true_freqs[i]:g} Hz): {right[i]}/{total[i]} right" for i in (0, 1)))


if __name__ == "__main__":
    main()
