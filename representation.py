import eventcv as ecv
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np

reader = ecv.open("events.raw", dt_ms=30)

fig, ax = plt.subplots()

def make_rgb(window): 
    ts = window.tsurf(tau_ms=20).numpy()

    rgb = np.zeros((ts.shape[1], ts.shape[2], 3), dtype=np.float32)
    rgb[..., 0] = ts[0]
    rgb[..., 2] = ts[1]
    return rgb

image = make_rgb(reader.slice(0))
im = ax.imshow(image)
ax.set_title("Positive Red / Negative Blue")

def update(i):
    image = make_rgb(reader.slice(i))
    im.set_data(image)
    ax.set_title(f"Time: {i * 30} ms")
    return (im,)

animation = FuncAnimation(fig, update, frames=reader.n_slices, interval=30, blit=False, repeat=False)

plt.show()
