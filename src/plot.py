"""Plots benchmark.csv, splat.csv and the kernels: python3 plot.py DIRECTORY"""
import csv
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

directory = sys.argv[1]
plt.rcParams.update({"font.size": 9, "text.color": "#191919", "axes.labelcolor": "#666666",
                     "xtick.color": "#666666", "ytick.color": "#666666"})


def style(ax, title):
    ax.set_title(title, fontsize=9, loc="left")
    ax.grid(axis="y", color="#e7e7e7", linewidth=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#e7e7e7")
    ax.tick_params(length=0)


# Time against sigma. The scale is logarithmic.
rows = list(csv.DictReader(open(f"{directory}/benchmark.csv")))
devices = list(dict.fromkeys(r["device"] for r in rows))
types = {d: list(dict.fromkeys((r["image"], r["sums"]) for r in rows if r["device"] == d)) for d in devices}
lines = {"3 passes": "#f47230", "quadratic spline": "#9b51e0", "2 passes": "#257de0",
         "4 passes": "#00b894", "3 x cv::blur": "#191919", "cv::GaussianBlur": "#999999"}
npp = {"3 x cv::blur": "3 x NPP box", "cv::GaussianBlur": "NPP Gauss"}  # the same on the GPU
# The best balance of quality and speed. The other lines are for reference: thin and dashed.
main = {"linewidth": 2.6, "marker": "o", "markersize": 5, "zorder": 3}
reference = {"linewidth": 1, "linestyle": (0, (4, 2)), "marker": "o", "markersize": 2}
fig, axes = plt.subplots(len(devices), max(map(len, types.values())), sharex=True, sharey="row",
                         squeeze=False, figsize=(13, 0.8 + 2.6 * len(devices)), layout="constrained")
for device, line in zip(devices, axes):
    for ax in line[len(types[device]):]:
        ax.axis("off")
    for (image, sums), ax in zip(types[device], line):
        data = [r for r in rows if (r["device"], r["image"], r["sums"]) == (device, image, sums)]
        for name, color in lines.items():
            points = [(float(r["sigma"]), float(t)) for r in data if (t := r[name] or r[npp.get(name, name)])]
            if points:
                look = main if name in ("3 passes", "quadratic spline") else reference
                ax.plot(*zip(*points), color=color, **look,
                        label=f"{name} / {npp[name]}" if name in npp else name)
        style(ax, f"{device}: {image}, sums {sums}")
    line[0].set_yscale("log")
    ticks = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20]
    line[0].set_ylim(top={"CPU": 25, "CUDA": 8}[device])  # the Gaussian filters leave the plot
    low, high = line[0].get_ylim()
    line[0].set_yticks([t for t in ticks if low <= t <= high], [t for t in ticks if low <= t <= high])
    line[0].minorticks_off()
    line[0].set_ylabel("Time (ms)")
for ax in axes[-1]:
    ax.set_xlabel("Sigma (pixels)")
fig.legend(*axes[0][0].get_legend_handles_labels(), loc="outside upper right", ncols=6, frameon=False)
fig.savefig(f"{directory}/benchmark.png", dpi=150)

# Boxes of the same total variance against the Gaussian.
sigma = 100
x = np.arange(-400, 401)
gauss = np.exp(-x**2 / (2 * sigma**2))
gauss /= gauss.sum()
fig, axes = plt.subplots(1, 4, sharex=True, sharey=True, figsize=(10, 2.4), layout="constrained")
for passes, ax in enumerate(axes, 1):
    width = round(np.sqrt(12 * sigma**2 / passes + 1)) // 2 * 2 + 1
    kernel = np.ones(1)
    for _ in range(passes):
        kernel = np.convolve(kernel, np.ones(width) / width)
    kernel = np.pad(kernel, 400)[len(kernel) // 2:][:801]
    ax.fill_between(x / sigma, kernel / gauss.max(), color="#257de0", alpha=0.25, linewidth=0)
    ax.plot(x / sigma, kernel / gauss.max(), color="#257de0", linewidth=2, label="Box blurs")
    ax.plot(x / sigma, gauss / gauss.max(), color="#191919", linewidth=1, linestyle="--",
            label="Gaussian")
    style(ax, f"{passes} box blur{'s' * (passes > 1)}")
    ax.set_xlabel("Distance / sigma")
    print(f"{passes} passes: largest difference {abs(kernel - gauss).max() / gauss.max():.1%} of the peak")
axes[0].set_yticks([0, 0.5, 1])
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper right", ncols=2, frameon=False)
fig.savefig(f"{directory}/kernel.png", dpi=150)

# A part of the sample D with the focus on the ball in front: gathered and splatted.
part = np.s_[960:1800, 740:1580]
image = plt.imread(f"{directory}/../sample/D_input.png")[part][..., :3]
depth = plt.imread(f"{directory}/../sample/D_depth.png")[part]
depth = depth if depth.ndim == 2 else depth[..., 0]
image = image.reshape(210, 4, 210, 4, 3).mean((1, 3))  # smaller, because these loops are slow
depth = depth[2::4, 2::4]
sigma = 0.3 + 17 * np.abs(depth - 0.64)
gathered, splatted = np.zeros_like(image), np.zeros_like(image)
weight = np.zeros(depth.shape + (1,))
v, u = np.mgrid[-34:35, -34:35]
for y, x in np.ndindex(depth.shape):
    top, left = max(34 - y, 0), max(34 - x, 0)
    near = np.s_[max(y - 34, 0):y + 35, max(x - 34, 0):x + 35]
    kernel = np.exp(-(v**2 + u**2) / (2 * sigma[y, x] ** 2))[top:, left:]
    kernel = kernel[:depth[near].shape[0], :depth[near].shape[1], None]
    gathered[y, x] = (kernel * image[near]).sum((0, 1)) / kernel.sum()
    kernel = kernel / (2 * np.pi * sigma[y, x] ** 2)
    splatted[near] += kernel * image[y, x]
    weight[near] += kernel
fig, axes = plt.subplots(1, 4, figsize=(12, 3.3), layout="constrained")
pictures = {"Input": image, "Depth (focus: the large ball)": depth,
            "Gather: the ball leaks out": gathered,
            "Splat: no leak around the ball": splatted / weight}
for ax, (title, picture) in zip(axes, pictures.items()):
    ax.imshow(np.clip(picture[36:152, 44:160], 0, 1), cmap="gray", vmin=0, vmax=1)
    ax.set_title(title, fontsize=10, loc="left")
    ax.axis("off")
fig.savefig(f"{directory}/splat.png", dpi=150)
