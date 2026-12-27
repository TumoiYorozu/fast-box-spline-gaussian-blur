# Fast Gaussian blur with differences and running sums

[![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus)](src/gaussian_blur.h)
[![CUDA](https://img.shields.io/badge/CUDA-optional-76B900?logo=nvidia)](src/gaussian_blur_cuda.cu)
[![License](https://img.shields.io/badge/code%20license-MIT-blue)](#license)

[日本語](README.ja.md)

A fast Gaussian blur in C++ and CUDA that approximates the Gaussian by repeated box blurs (plain averages) or a quadratic spline, computed with differences and running sums. Unlike a direct weighted average, it takes hardly any longer for a larger blur.

This repository is a survey of existing methods and does not propose a new one. Fast Gaussian blurs by repeated box blurs have been known since the 1980s [1], [3], [4], and many papers have followed. Many of them come without code, though, and the code that does exist is not always written for current CPUs and GPUs. So the main methods are re-implemented here from their descriptions, and compared for speed and accuracy under the same conditions. For computing running sums in CUDA, the chapter in GPU Gems 3 [21] is a good introduction.

The function that came out of this comparison is `gaussian_blur`, which you can use from the command line or from C++.

- **`gaussian_blur`** blurs the whole image with one sigma (the size of the blur). You can choose the number of box blurs, or a quadratic spline [10], which is more accurate.
- **`splat_blur`** blurs every pixel with its own sigma [23], for example for a depth of field effect.
- **Other methods** from the literature, for comparison ([results](#comparison-with-other-methods)).

`gaussian_blur` and `splat_blur` both have a CPU version (one thread) and a GPU version. For a 1920 x 1080 color image and a sigma of 20, `gaussian_blur` takes about 3 ms on the CPU and 0.24 ms on the GPU ([Speed](#speed)). For a small sigma, an ordinary convolution can be faster or more accurate.

| Input | Sigma 5 | Sigma 20 | Sigma 60 |
|---|---|---|---|
| ![](sample/input.jpg) | ![](sample/sigma_5.jpg) | ![](sample/sigma_20.jpg) | ![](sample/sigma_60.jpg) |

## Usage

You need a C++17 compiler and OpenCV 4 (`sudo apt install libopencv-dev pkg-config`). If `nvcc` is in your path, `make` builds the CUDA version too.

```sh
make
make test
make bench     # needs Python with matplotlib
make compare   # compares the known methods

./blur input.png output.png --sigma=20
./blur input.png output.png --sigma=20 --passes=4
./blur input.png output.png --sigma=20 --spline
./blur input.png output.png --sigma=20 --cuda
./blur input.png output.png --sigma=20 --depth=depth.png --focus=0.5 --spline
```

`--passes` sets the number of box blurs, called passes below. `--spline` selects the [quadratic spline](#quadratic-spline). With a depth map in `--depth`, [every pixel gets its own sigma](#a-different-sigma-for-every-pixel-splatting), `sigma * |depth - focus|`, where black is a depth of 0 and white is 1.

To use it from C++, include the headers. The first template argument is the type of the running sums, and the second is the number of box blurs, 3 by default.

```cpp
#include "gaussian_blur.h"

cv::Mat3b src, dst;
gaussian_blur<int>(src, dst, 20.0);
gaussian_blur<int, 4>(src, dst, 20.0);
gaussian_blur<int>(src, dst, 20.0, Shape::spline);
gaussian_blur_cuda<int>(src, dst, 20.0);   // gaussian_blur_cuda.h, three channels only

#include "splat_blur.h"

cv::Mat1f sigma;                           // for every pixel, 0 to 100
splat_blur(src, sigma, dst);
splat_blur_cuda(src, sigma, dst);          // splat_blur_cuda.h, three channels only
```

Choose the type of the sums (the values added up along the way) to suit the image and sigma. For ordinary 8-bit images, `int` is enough for three boxes up to a sigma of about 100. For integer images in general, take one whose limit in the table is above your sigma. For float images, `double` is accurate. Where double is slow on the GPU, there is `SplitFloat`, which uses two floats. Plain `float` collects rounding errors; see [Float sums](#float-sums) for when it is good enough.

| Image | Sums | Largest sigma with 2 / 3 / 4 passes | Quadratic spline |
|---|---|---|---|
| uint8 | `int` | 1184 / 101 / 31 | 28 |
| uint8 | `long long` | 5629 / 287 / 67 | 61 |
| uint16 | `long long` | 1406 / 113 / 33 | 31 |
| float | `double` | no limit | no limit |
| float | `SplitFloat` (CUDA only) | no limit, but see [Accuracy](#accuracy) | the same |
| float | `float` | no limit, but see [Accuracy](#accuracy) | the same |

Integer sums are exact (only the CUDA version for uint16 [rounds once in between](#on-the-gpu)). The limit is where the final value no longer fits the type, and a larger sigma throws an error.

## How it works

### Repeated box blurs approach a Gaussian

A Gaussian blur replaces every pixel by a weighted average of the pixels around it. The weights are largest in the middle and fall off like a Gaussian function. This set of weights is called the kernel, and sigma sets its width. The blur can be split into a vertical and a horizontal one, but with a sigma of 20 each of them still averages about 120 pixels, and a larger sigma takes even longer.

So instead, take a plain average, where all weights are the same. This is a box blur. By the central limit theorem, repeated box blurs approach a Gaussian blur [3].

The theorem says that when you add up several independent random values, the distribution of the total approaches a normal distribution, that is, a Gaussian. All faces of one die are equally likely, but the total of three dice has a bell-shaped distribution, with the middle values most likely. In a box blur of width 3, the value of a pixel goes into three averages, its own and those of its two neighbors, with a weight of 1/3 each. In other words, the value is handed out in thirds to the left, the middle and the right. Do this three times, and each share has moved by the total of three steps of -1, 0 or +1. For the same reason as with the dice, the shares spread out in the shape of a bell.

The figure shows the kernels of one to four box blurs (blue) and a Gaussian (dashed). About three are enough in practice.

![Kernels of one to four box blurs](docs/kernel.png)

The width of the boxes sets the sigma. For three boxes it is about twice the sigma: a sigma of 20 takes a mix of boxes of widths 39 and 41.

### A box blur from a difference and a running sum

A box blur takes the same work however wide the range it averages (the window). Take a row of pixels and a window of width 3, and add up each pixel and the two to its left:

```
input          5   2   7   4   1   3
window sum     5   7  14  13  12   8
```

For example, 14 is 5 + 2 + 7, and the next one, 13, is 2 + 7 + 4. When the window moves one pixel to the right, the only change is that 4 enters and 5 leaves. So there is no need to add up three values every time. It is enough to add "entering minus leaving" to the previous sum:

```
difference     5   2   7  -1  -1  -4     entering minus leaving (3 to the left, 0 if there is none)
running sum    5   7  14  13  12   8     the differences added up from the left
```

The running sum equals the window sum, and dividing by 3 gives the average. This costs one subtraction and one addition per pixel. With a width of 41, the leaving value is 41 to the left, and the work is still the same. The window in this example sits to the left of its pixel; the program shifts the positions it reads so that the window is centered.

### Merging three box blurs

Three box blurs take three differences and three running sums. You can do all three differences first and all three running sums afterwards without changing the result [1], [4]. Both only shift, add and subtract values, so like multiplications they can be done in any order.

Here is an image where one pixel is 1 and all others are 0. Every pixel spreads in the same way and the blurred image is the total of all of them, so it is enough to follow a single one. The width is 3 again.

```
input            1   0   0   0   0   0   0   0   0   0
difference 1     1   0   0  -1   0   0   0   0   0   0
difference 2     1   0   0  -2   0   0   1   0   0   0
difference 3     1   0   0  -3   0   0   3   0   0  -1
running sum 1    1   1   1  -2  -2  -2   1   1   1   0
running sum 2    1   2   3   1  -1  -3  -2  -1   0   0
running sum 3    1   3   6   7   6   3   1   0   0   0
```

Divided by 27 (3 x 3 x 3), the last row is the kernel of three box blurs. The values 1, 3, 6, 7, 6, 3, 1 count the ways in which three steps of -1, 0 or +1 add up to -3 ... +3, and they do form a bell.

Only four values are left in the row "difference 3": 1, -3, 3, -1. If x stands for a shift to the right by the width of the window, one difference is 1 - x, and these are the coefficients of (1 - x)³. So instead of taking three differences, you can read four values per pixel and add them up with these weights. Then all that remains is to take three running sums. These four points are called **taps**. A larger sigma moves the taps further apart but doesn't add any, so it doesn't take longer.

There are four taps when the three boxes have the same width. Mixing widths, like 39 and 41 for a sigma of 20, gives six, but the number doesn't keep growing with sigma.

### Working through the image line by line

For an image, this is done once vertically and once horizontally. Finishing the whole vertical blur first would need a large intermediate image and spend much of the time on reading and writing memory. So `gaussian_blur` does both directions for each output line:

```
4 input lines  ->  vertical running sums (3 lines)  ->  1 vertically blurred line  ->  horizontal differences and sums  ->  1 output line
```

The vertical part is the example above with whole lines of the image in place of single pixels. The four lines at the taps (about 40 lines apart for a sigma of 20) are added up with the weights 1, -3, 3, -1, and the result updates the vertical running sums. This gives one vertically blurred line. The horizontal part only needs that line.

All that is carried over to the next line are the three lines of vertical running sums. They fit in the CPU cache, a small but fast memory.

At the border, part of the kernel lies outside the image. Pixels outside are left out, and the result is divided by the weight of the part inside.

### Quadratic spline

The quadratic spline can replace the three boxes and is closer to a Gaussian.

In the table above, the first running sum is a staircase, the second is made of straight lines, and the third of parabolas, which are quadratic. A curve pieced together from polynomials like this is called a spline. Three boxes give one quadratic spline, and other positions and weights of the taps give others. K. Imajo [10] found a combination that comes closer to a Gaussian. Here are the positions with the middle of the kernel at 0, for boxes of width 6:

| | Positions of the taps | Weights |
|---|---|---|
| 3 boxes | -9, -3, 3, 9 | 1, -3, 3, -1 |
| Quadratic spline | -11, -3, 3, 11 | 3, -11, 11, -3 |

The program scales this to the sigma. There are still four taps and three running sums, so the work stays the same. Use `Shape::spline`, or `--spline` on the command line.

At sigma 20 and above, the spline's largest error is less than half that of three boxes ([Accuracy](#accuracy)), and it takes about the same time ([Speed](#speed)). The downside is that the weights are larger and so are the sums, which means integers run out of range at a smaller sigma. Below a sigma of 5, boxes are often more accurate.

These are all the kernels in this program:

| Kernel | Degree | Taps | Running sums |
|---|---|---|---|
| 2 boxes | 1 (linear) | 3 | 2 |
| 3 boxes | 2 (quadratic) | 4 | 3 |
| 4 boxes | 3 (cubic) | 5 | 4 |
| Quadratic spline | 2 (quadratic) | 4 | 3 |

The degree is that of the polynomials. The tap counts for boxes assume equal widths.

### On the GPU

This section is for readers of the CUDA code.

The GPU version computes the same thing, but in an order that many threads can share. One launch (a call of a CUDA function) blurs all rows and writes the result with rows and columns swapped. Launching the same function again blurs the other direction and turns the image back.

A running sum goes from left to right, so at first sight a row only has work for one thread. An image 1080 pixels high would give 1080 threads, too few to keep the GPU busy. Instead, each row gets a warp, a group of 32 threads that run together, which computes the running sum of 32 neighboring pixels at once [21], [22]. Every thread first adds the value of the thread 1 to its left, then 2 to its left, then 4, doubling the distance each time. With 8 threads:

```
input               5   2   7   4   1   3   6   2
add 1 to the left   5   7   9  11   5   4   9   8
add 2 to the left   5   7  14  18  14  15  14  12
add 4 to the left   5   7  14  18  19  22  28  30
```

Three steps give the running sum of 8 pixels, and 32 threads need five. The values of the other threads arrive through shuffle instructions (`__shfl_up_sync`), without a trip to memory. After 32 pixels, all threads take over the sum of the last one and move on to the next 32. For three boxes, this is done three times in a row for each group of 32 pixels.

With integer sums, a warp does a whole row in one go. Float sums would collect rounding errors on the way, so there the rows are cut into segments of 128 pixels, and a warp for each segment starts again from 0. To start in the middle of a row, it needs the running sums up to that point, so it begins a little before its segment (warm-up). In the table in [Merging three box blurs](#merging-three-box-blurs), all three running sums are 0 from the last tap (-1) on, so pixels further away than the width of the kernel leave no trace. A warp that starts one kernel width early therefore has the right sums when it reaches its segment. For three boxes this is about 6 x sigma pixels, so with floats a large sigma takes longer.

The image between the two launches has 32 bits per color. Reading and writing memory often takes longer than the arithmetic on a GPU, and 64 bits would slow it down. For uint16 images the sums may not fit into 32 bits, so they are divided by a power of two and rounded. This changes very few pixels of the final result, and only by 1.

Double sums are the accurate choice for float images, but double is slow on most GPUs. `SplitFloat` is an alternative that uses two floats, as in GPU Gems 3 [20]: each pixel is split into a multiple of 1/256 and a remainder, which are summed separately.

Sharing the work within a warp takes more additions, which does not pay off when they are as slow as those of double. Double sums therefore use one thread for each segment of 128 pixels, with a warm-up for a small sigma and **carries** for a large one: the running sums of each segment are computed on their own first, then corrected by passing the sums on from one segment to the next [16]. This reads the image twice, but takes the same time for any sigma.

You can also choose the method yourself with the `Scan` argument of `gaussian_blur_cuda`.

## A different sigma for every pixel (splatting)

`splat_blur` blurs every pixel by a different amount. Each pixel scatters its value over its surroundings, which is called splatting. The function takes a second image that holds the sigma of every pixel. If you compute it from a depth map, you get a simple depth of field effect:

| Input | Depth | Splatted |
|---|---|---|
| ![](sample/C_input.png) | ![](sample/C_depth.png) | ![](sample/C_dof.jpg) |
| ![](sample/D_input.png) | ![](sample/D_depth.png) | ![](sample/D_dof.jpg) |

These two were made with:

```sh
./blur sample/C_input.png C.jpg --sigma=50 --depth=sample/C_depth.png --focus=0.55 --spline
./blur sample/D_input.png D.jpg --sigma=100 --depth=sample/D_depth.png --focus=0.64 --spline
```

### Splatting and gathering

In splatting, each input pixel spreads its value with its own sigma, much as light spreads in an out-of-focus lens. The common alternative, gathering, averages around each output pixel with the sigma of that output pixel. Around objects that are in focus, this smears their color outwards:

![Input, depth, gathered and splatted](docs/splat.png)

The large ball is in focus here. With gathering, background pixels right next to the ball pick up its color, which shows as a purple rim. With splatting the ball doesn't spread, so there is no rim. The program does not handle occlusion, that is, objects in front hiding what is behind them, so some background light leaks over the edge of the ball. A proper depth of field effect has to deal with that separately.

### How it is computed

The method, by T. J. Kosloff, J. Hensley and B. A. Barsky [23], works just like the table in [Merging three box blurs](#merging-three-box-blurs), where one pixel turned into four taps and the running sums spread it out. Every pixel adds its 4 x 4 taps to a buffer, and at the very end three running sums along the rows and three along the columns turn them all into blurred points. The weights go through the same steps, and the image is divided by them. The kernel is Imajo's spline [10] or three boxes; boxes of mixed widths need 6 x 6 taps.

The sums are 64-bit integers for every image type. Integer addition has no rounding error, which is why [23] recommends it, and an overflow along the way does no harm: unsigned integers just wrap around to 0 and go on counting, so the result is right as long as the final value fits the type [1], [20]. Converting a pixel to an integer costs at most 1/1000 of the largest value.

Sigma can be anything from 0 to 100 and is rounded to the nearest 1/4. Above about 29 the spline only comes in coarser steps (up to about 1), and the closest one is used.

On the CPU the buffer only holds the lines still being written to. The GPU adds the taps of all pixels at once with atomics.

## Speed

These are times for blurring a 1920 x 1080 image with three channels, the best of several runs.

On the CPU a larger sigma takes hardly any longer. On the GPU, integer sums take only about 1.4 times as long at sigma 100 as at sigma 1. Double sums level off at a sigma of about 20, while float and two floats keep getting slower with sigma.

![Time against sigma](docs/benchmark.png)

The time axis is logarithmic. Three passes or the quadratic spline (thick lines) are good defaults, and the dashed lines are for reference. `cv::GaussianBlur` and the Gaussian filter of NPP are so slow for a large sigma that they leave the plot.

Measured on:

| | |
|---|---|
| CPU | AMD Ryzen 9 9950X3D2 |
| Memory | DDR5-5600, 4 x 48 GB |
| GPU | NVIDIA RTX A6000 (48 GB), driver 621.40 |
| CPU version | Ubuntu 24.04 on WSL2 (Windows 11), g++ 13.3 `-O3 -march=native`, OpenCV 4.6.0 |
| CUDA version | Windows 11, CUDA 11.6, Visual Studio 2022 (MSVC 19.44), OpenCV 4.5.1 |

### `gaussian_blur`

On the CPU at sigma 20, with one thread for everything including OpenCV:

| Image | Sums | 2 passes | 3 passes | 4 passes | Quadratic spline | 3 x `cv::blur` | `cv::GaussianBlur` |
|---|---|---|---|---|---|---|---|
| uint8 | int32 | 2.9 ms | 3.2 ms | 5.0 ms | 2.9 ms | 6.2 ms | 66.0 ms |
| uint16 | int64 | 3.9 ms | 4.7 ms | 6.4 ms | 4.3 ms | 6.4 ms | 189.3 ms |
| float | float | 3.5 ms | 4.4 ms | 5.8 ms | 4.2 ms | 12.7 ms | 121.5 ms |
| float | double | 4.7 ms | 5.9 ms | 7.7 ms | 5.3 ms | 13.4 ms | 122.4 ms |

`3 x cv::blur` is OpenCV's box blur, run over the whole image three times. For a very small sigma, `cv::GaussianBlur` is faster.

`cv::blur` has hand-written SIMD code; this program leaves vectorization to the compiler, so its speed depends a lot on which one you use. Built with MSVC, `gaussian_blur` takes about 20 ms for uint8 at sigma 20.

With CUDA at sigma 20, not counting allocation and transfers:

| Image | Sums | 2 passes | 3 passes | 4 passes | Quadratic spline | 3 x NPP box | NPP Gauss |
|---|---|---|---|---|---|---|---|
| uint8 | int32 | 0.21 ms | 0.24 ms | 0.30 ms | 0.24 ms | 0.98 ms | 59.5 ms |
| uint16 | int64 | 0.26 ms | 0.35 ms | 0.39 ms | 0.31 ms | 1.02 ms | 114.3 ms |
| float | float | 0.40 ms | 0.39 ms | 0.40 ms | 0.38 ms | 1.02 ms | 103.3 ms |
| float | 2 floats | 0.34 ms | 0.47 ms | 0.68 ms | 0.47 ms | 1.02 ms | 103.9 ms |
| float | double | 1.29 ms | 1.98 ms | 2.92 ms | 1.96 ms | 1.02 ms | 103.0 ms |

The last two columns are filters from NPP, the image library in the CUDA Toolkit. They are there to compare the time. NPP repeats the border pixels outside the image, so its results differ near the edges.

- `3 x NPP box` is `nppiFilterBoxBorder`, called separately for rows and columns, because the time for a square box grows with its area. For integer images and a sigma up to about 2 it is slightly faster than `gaussian_blur_cuda`, but its time grows almost in proportion to sigma. Compared with double sums, NPP is still faster at a sigma of 20, and the two are about equal at 35.
- `NPP Gauss` is `nppiFilterGaussAdvancedBorder` with the weights of `cv::GaussianBlur`. It is the fastest for a very small sigma and slows down sharply for larger ones.

For small kernels, an ordinary separable convolution without differences or running sums is fast, too. `convolution_cuda`, written for comparison, was about as fast as `gaussian_blur_cuda` at sigma 5.

### `splat_blur`

Times in ms. These are for uint8, but float is about the same. For "varying", sigma changes smoothly between 0 and the value in the table.

| | Kernel | Sigma | 5 | 20 | 50 | 100 |
|---|---|---|---|---|---|---|
| CPU | Quadratic spline | constant | 30 | 31 | 33 | 58 |
| CPU | Quadratic spline | varying | 30 | 33 | 46 | 78 |
| CPU | Three boxes | constant | 44 | 44 | 49 | 68 |
| CPU | Three boxes | varying | 40 | 47 | 65 | 117 |
| CUDA | Quadratic spline | constant | 3.1 | 3.2 | 3.3 | 3.3 |
| CUDA | Quadratic spline | varying | 3.1 | 3.2 | 3.9 | 5.0 |
| CUDA | Three boxes | constant | 6.0 | 6.0 | 5.8 | 5.8 |
| CUDA | Three boxes | varying | 5.2 | 5.4 | 6.4 | 8.4 |

Each pixel writes to 16 or more places that are far apart in memory, so this is slower than a blur with a single sigma.

## Accuracy

There are two kinds of errors: the difference between the approximation and a true Gaussian, and the rounding errors of float sums.

### Difference from a Gaussian

Repeated box blurs and the spline are both approximations. The table shows the mean / largest difference from a true Gaussian blur of the sample image, on a scale of 0 to 255. The sums are double, and the results are compared before rounding to uint8.

| Sigma | 2 passes | 3 passes | 4 passes | Quadratic spline |
|---|---|---|---|---|
| 5 | 0.18 / 7.1 | 0.24 / 7.3 | 0.07 / 2.4 | 0.19 / 5.3 |
| 20 | 0.33 / 5.0 | 0.24 / 3.8 | 0.13 / 2.1 | 0.09 / 1.3 |
| 60 | 0.45 / 4.1 | 0.29 / 2.6 | 0.20 / 1.9 | 0.16 / 1.0 |

Box widths are odd numbers, so the actual sigma is slightly off. With three passes the error is at most 1.7 % for a sigma of 10 or more and 3.3 % for 5 or more, but it can reach 16 % near sigma 1. For blurs that small you are better off with an ordinary convolution.

### Float sums

Rounding errors build up when you take running sums of running sums in float. This is the largest error on a 1920 x 1080 image of noise between 0 and 1, where one level of an 8-bit image would be 0.004:

| | Sigma | 2 passes | 3 passes | 4 passes |
|---|---|---|---|---|
| CPU | 5 | 0.00005 | 0.007 | **1.2** |
| CPU | 20 | 0.00002 | 0.0007 | 0.02 |
| CUDA | 5 | 0.000001 | 0.00002 | 0.0002 |
| CUDA | 20 | 0.0000005 | 0.000002 | 0.000009 |
| CUDA, two floats | 5 | 0.0000001 | 0.0000001 | 0.0000001 |
| CUDA, two floats | 20 | 0.0000001 | 0.0000001 | 0.0000002 |

On the CPU, float sums are only good enough for two passes, or for three passes from a sigma of about 10. The GPU starts over in every segment of 128 pixels, so its errors are much smaller. With up to three passes, two floats are as good as double (0.0000001) up to a sigma of about 20.

Expect larger errors for larger images and for very bright pixels. The rounding errors of the spline are about the same as for three passes.

## Comparison with other methods

The literature has several ways to compute repeated box blurs. They all give the same image and differ in the order of the work and in how they use memory. To choose the one for `gaussian_blur`, the main ones were implemented and compared, along with an ordinary convolution for reference.

All of them were written from the descriptions in the sources, so neither the code nor the times are the original authors'. The box blurs share the same widths and border handling, and with integer sums they agree to the last bit.

| Method | Source | Idea | Code |
|---|---|---|---|
| Separate passes | [2], [3] | Blur the whole image with one box after the other. | `separate_passes` |
| Repeated integration | [4], [5] | Integrate the image N times in both directions, then read a few points per pixel. | `repeated_integration` |
| Ring buffers | [11], [12] | All passes line by line. Every box keeps its last inputs in a ring buffer. | `ring_buffers` |
| **Differences and sums** | [1], [4], [14] | The differences of all boxes merge into a few taps, then one running sum per box. No ring buffers. | `gaussian_blur` |
| Separate launches (GPU) | [2], [3] | One launch per box and direction, one thread per line. | `separate_launches_cuda` |
| Differences and sums, warm-up (GPU) | [1], [4] | One thread per segment, which starts early enough to get the exact sums. | `gaussian_blur_cuda`, `Scan::warm_up` |
| Differences and sums, carries (GPU) | [16] | One thread per segment. Segments are added up first and pass their sums on. | `gaussian_blur_cuda`, `Scan::carry` |
| **Differences and sums, warps** (GPU) | [1], [4], [21], [22] | One warp per row. Its 32 threads compute the running sums of 32 pixels at once. | `gaussian_blur_cuda`, `Scan::warp` |
| Ordinary convolution (GPU) | | For comparison, with the same kernel. | `convolution_cuda` |

We found no source for starting the segments with a warm-up; [1] and [4] only cover the differences and sums. Imajo's original method [10] has the form of repeated integration and reads 4 x 4 = 16 points per pixel. `gaussian_blur` only uses its taps and works line by line, as with the boxes.

Times in ms for three box blurs of a 1920 x 1080 uint8 image with three channels. Run `make compare` to measure them yourself.

| | Method | Sigma 5 | Sigma 20 | Sigma 50 | Sigma 100 | Difference |
|---|---|---|---|---|---|---|
| CPU | Separate passes | 23.7 | 25.7 | 31.1 | 38.1 | 0 |
| CPU | Repeated integration | 61.0 | 62.9 | 70.0 | 77.7 | 0 |
| CPU | Ring buffers | 11.0 | 10.9 | 12.5 | 12.9 | 0 |
| CPU | **Differences and sums (`gaussian_blur`)** | 3.4 | 3.4 | 3.4 | 3.9 | 0 |
| CUDA | Ordinary convolution | 0.25 | 0.88 | 2.12 | 3.95 | 1 |
| CUDA | Separate launches | 5.90 | 5.86 | 7.23 | 8.40 | 0 |
| CUDA | Differences and sums, warm-up | 0.36 | 0.50 | 0.69 | 1.02 | 0 |
| CUDA | Differences and sums, carries | 0.64 | 0.73 | 0.77 | 0.77 | 0 |
| CUDA | **Differences and sums, warps (`gaussian_blur_cuda`)** | 0.23 | 0.23 | 0.32 | 0.34 | 0 |

The last column is the largest difference from `gaussian_blur`, on a scale of 0 to 255. The ordinary convolution uses float weights, so some pixels are off by 1. `gaussian_blur_cuda` normally uses the warps. Only for double sums does it use the warm-up or carries, depending on sigma.

The CPU times are for g++. With MSVC the order changes: for uint8 at sigma 20, the ring buffers (17 ms) beat differences and sums (20 ms).

### Checking the claims in the sources

Do the statements in the literature hold for this implementation, too?

| Statement | Source | Result here |
|---|---|---|
| Repeated box blurs come close to a Gaussian. | [3], [7] | They do, see [Accuracy](#accuracy). |
| Differences and integration can be separated and give the same blur. | [1], [4] | Identical to the last bit for integers. |
| Four taps with other weights than those of three boxes come closer to a Gaussian (error about 2 %). | [10] | 1.8 %, against 2.9 % for three equal boxes. |
| The time does not depend on sigma. | [2], [4] | Nearly constant on the CPU. On the GPU, going from sigma 5 to 100 takes about 1.5 times as long with warps, 1.2 times with carries and 2.8 times with the warm-up. |
| Passes over the whole image are slow. All passes line by line are faster. | [11], [12] | About 2.4 times faster at sigma 20. |
| Passing sums from block to block makes running sums fast on the GPU. | [16] | It does, but it only beats the warm-up above a sigma of 50, and for integers the warps were the fastest. |
| On the GPU, running sums pay off only for large kernels. | [18] | On this GPU, above a sigma of about 5. |
| Splatting takes the same time for any size of the kernel, and equals gathering for a constant sigma. | [23] | The results are equal. The time is nearly constant on the GPU, but on the CPU a large, varying sigma spills out of the cache. |

The 1.8 % and 2.9 % are the sum of the absolute differences between the normalized 1D kernel and the Gaussian that fits it best. The methods for a more exact sigma [8] are not part of this comparison.

## References

The sources cited above, and related work.

### Origins

- **[1]** E. B. Hogenauer, [*An economical class of digital filters for decimation and interpolation*](https://doi.org/10.1109/TASSP.1981.1163535), IEEE Trans. ASSP 29(2), 1981.
  N integrators and N differences in a row, known as CIC filters. The structure used here, for 1D signals.
- **[2]** M. J. McDonnell, [*Box-filtering techniques*](https://doi.org/10.1016/S0146-664X(81)80009-3), Computer Graphics and Image Processing 17(1), 1981.
  Fast box blurs with running sums, and combinations of them for other blur shapes.
- **[3]** W. M. Wells III, [*Efficient synthesis of Gaussian filters by cascaded uniform filters*](https://doi.org/10.1109/TPAMI.1986.4767776), IEEE Trans. PAMI 8(2), 1986.
  The classic reference: Gaussian blur by repeated box blurs, from the central limit theorem.
- **[4]** P. S. Heckbert, [*Filtering by repeated integration*](https://doi.org/10.1145/15886.15921), SIGGRAPH 1986.
  Integrate the image N times and read it at a few points. The idea was also found by K. Perlin (SIGGRAPH course notes, 1985) and in the next paper.
- **[5]** L. A. Ferrari, P. V. Sankar, J. Sklansky, S. Leeman, [*Efficient two-dimensional filters using B-spline functions*](https://doi.org/10.1016/0734-189X(86)90024-1), Computer Vision, Graphics, and Image Processing 35, 1986.
  Treats repeated boxes as B-splines.

### Accuracy

- **[6]** R. Rau, J. H. McClellan, [*Efficient approximation of Gaussian filters*](https://doi.org/10.1109/78.554310), IEEE Trans. Signal Processing 45(2), 1997.
- **[7]** P. Kovesi, [*Fast almost-Gaussian filtering*](https://doi.org/10.1109/DICTA.2010.30), DICTA 2010.
  Boxes of two odd widths to come close to a given sigma, as in this program.
- **[8]** P. Gwosdek, S. Grewenig, A. Bruhn, J. Weickert, [*Theoretical foundations of Gaussian convolution by extended box filtering*](https://doi.org/10.1007/978-3-642-24785-9_38), SSVM 2011.
  Boxes with fractional ends for an exact sigma.
- **[9]** P. Getreuer, [*A survey of Gaussian convolution algorithms*](https://doi.org/10.5201/ipol.2013.87), Image Processing On Line 3, 2013.
  Compares many methods, with code.
- **[10]** K. Imajo, *Fast Gaussian filtering algorithm using splines*, ICPR 2012 ([slides](https://storage.googleapis.com/imoz-jp/slides/121112_icpr.pdf), [the imos method, in Japanese](https://imoz.jp/algorithms/imos_method.html)).
  Differences and running sums for any spline, not only for repeated boxes. Better weights for the same number of taps.

### All passes at once, caches and GPUs

- **[11]** F. Giesen, *Fast blurs* [1](https://fgiesen.wordpress.com/2012/07/30/fast-blurs-1/) and [2](https://fgiesen.wordpress.com/2012/08/01/fast-blurs-2/), blog, 2012.
  Explains why vertical passes miss the cache, and runs all passes line by line. The comments derive the merged filter with few taps.
- **[12]** Skia, [`SkBlurEngine.cpp`](https://skia.googlesource.com/skia/+/HEAD/src/core/SkBlurEngine.cpp).
  Merges three box blurs into one pass with three ring buffers of the size of the box.
- **[13]** J. A. Robinson, [*Efficient Gaussian filtering using cascaded prefix sums*](https://doi.org/10.1109/ICIP.2012.6466809), ICIP 2012.
  A one-pass cascade of box filters.
- **[14]** M.-C. Tsai, P. K. Baheti, M. R. Chari, R. Krishnamoorthi, [*Fast repeated integral images*](https://patents.google.com/patent/US9036937B2/en), US patent 9036937 (Qualcomm), filed 2011.
  Running sums and differences together, one pass per direction, to save memory traffic.
- **[15]** N. Fukushima et al., [*Efficient computational scheduling of box and Gaussian FIR filtering for CPU microarchitecture*](https://doi.org/10.23919/APSIPA.2018.8659674), APSIPA ASC 2018.
  How to order the computation of a single box blur to make good use of the cache.
- **[16]** D. Nehab, A. Maximo, R. S. Lima, H. Hoppe, [*GPU-efficient recursive filtering and summed-area tables*](https://doi.org/10.1145/2070781.2024210), SIGGRAPH Asia 2011.
  Running sums in blocks on the GPU, with fewer trips to memory. Blocks pass on their sums and need no warm-up.
- **[17]** G. Chaurasia et al., [*Compiling high performance recursive filters*](https://doi.org/10.1145/2790060.2790063), HPG 2015.
  A compiler that merges recursive filters and tiles them for the GPU.
- **[18]** Intel, [*An investigation of fast real-time GPU-based image blur algorithms*](https://www.intel.com/content/www/us/en/developer/articles/technical/an-investigation-of-fast-real-time-gpu-based-image-blur-algorithms.html), 2014.
  Compares repeated box blurs in compute shaders with other blurs.
- **[19]** B. Fraboni, [*FastGaussianBlur*](https://github.com/bfraboni/FastGaussianBlur).
  A C++ implementation that transposes the image in blocks for the cache.
- **[20]** A. Lauritzen, [*Summed-area variance shadow maps*](https://developer.nvidia.com/gpugems/gpugems3/part-ii-light-and-shadows/chapter-8-summed-area-variance-shadow-maps), GPU Gems 3, chapter 8, 2007.
  Running sums for shadows, not for a blur. Keeps them accurate by splitting the values into two floats, or with integers that may overflow.
- **[21]** M. Harris, S. Sengupta, J. D. Owens, [*Parallel prefix sum (scan) with CUDA*](https://developer.nvidia.com/gpugems/gpugems3/part-vi-gpu-computing/chapter-39-parallel-prefix-sum-scan-cuda), GPU Gems 3, chapter 39, 2007.
  Explains how to compute running sums in parallel on the GPU, from adding at doubling distances to ways that need fewer additions.
- **[22]** S. Sengupta, M. Harris, M. Garland, [*Efficient parallel scan algorithms for GPUs*](https://research.nvidia.com/publication/2008-12_efficient-parallel-scan-algorithms-gpus), NVIDIA technical report NVR-2008-003, 2008.
  Uses running sums over the 32 threads of a warp as a building block for longer ones.

### Splatting

- **[23]** T. J. Kosloff, J. Hensley, B. A. Barsky, [*Fast filter spreading and its applications*](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2009/EECS-2009-54.html), technical report UCB/EECS-2009-54, 2009.
  Heckbert's repeated integration [4] in reverse, with a kernel of a different size for every pixel.
- **[24]** T. J. Kosloff, M. W. Tao, B. A. Barsky, [*Depth of field postprocessing for layered scenes using constant-time rectangle spreading*](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-187.html), technical report UCB/EECS-2008-187, 2008.
  Splats rectangles, with layers for objects that hide others.
- **[25]** T. Leimkühler, H.-P. Seidel, T. Ritschel, [*Laplacian kernel splatting for efficient depth-of-field and motion blur synthesis or reconstruction*](https://doi.org/10.1145/3197517.3201379), SIGGRAPH 2018.
  Splats a sparse Laplacian of any kernel and integrates at the end.
- **[26]** N. Chimitt, X. Zhang, Y. Chi, S. H. Chan, [*Scattering and gathering for spatially varying blurs*](https://arxiv.org/abs/2303.05687), 2023.
  When to splat and when to gather.

## License

The code is under the [MIT license](LICENSE), and commercial use is fine.

**The sample images may not be reused.** The images in [`sample/`](sample/LICENSE.md), and `docs/splat.png` which is made from them, are not covered by the MIT license. All rights reserved. They are only here to show and try out this program.
