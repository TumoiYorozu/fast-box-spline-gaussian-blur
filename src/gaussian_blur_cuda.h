// Gaussian blur on the GPU by repeated box blurs or a quadratic spline. Needs no CUDA headers.
#pragma once

#include <opencv2/core.hpp>

#include "box_kernel.h"

// How the threads share the running sums:
//   warp      the 32 threads of a warp add up 32 neighbouring pixels in five steps, and go along
//             the row. Integer rows are done in one piece, others in segments of 128 pixels.
//   warm_up   one thread for every 128 pixels of a column. It starts 2 * radius pixels earlier to
//             get its running sums. Slow for a large sigma.
//   carry     the same segments, but adds up all of them first and passes the sums on (after
//             Nehab et al. 2011). Only for integer and double sums: the others lose accuracy.
//   fastest   warp, and for double sums one of the other two.
// Integer sums give the same result with all of them, for uint16 except for a rounding by 1.
enum class Scan { fastest, warp, warm_up, carry };

// Sums in two floats, because double is slow on most GPUs: a value is split once into multiples of
// 1/256 and the rest, and both parts are summed on their own (GPU Gems 3, listing 8-5).
struct SplitFloat { float high, low; };  // the value is high + low / 256

// The same blur as gaussian_blur in gaussian_blur.h.
//
//   milliseconds  if given, receives the time without allocation and transfers
//   Sum, T        types of the sums and of the image. These pairs are compiled:
//                 (int, uchar): the result is exact
//                 (long long, ushort): the sums are exact, the image between the two blurs is
//                 rounded to int, which changes a few pixels by 1
//                 (float, float): the fastest, with the largest rounding errors
//                 (SplitFloat, float): somewhat slower, more accurate
//                 (double, float): the most accurate, slow
//   Passes        number of box blurs, 2 to 4
template <class Sum, int Passes = 3, class T>
void gaussian_blur_cuda(const cv::Mat_<cv::Vec<T, 3>>& src, cv::Mat_<cv::Vec<T, 3>>& dst,
                        double sigma, Shape shape = Shape::boxes, double* milliseconds = nullptr,
                        Scan scan = Scan::fastest);
