// Gaussian blur by splatting: every pixel spreads its light with its own sigma, like the points
// of a scene that is out of focus. The time hardly depends on sigma.
#pragma once

#include <limits>
#include <type_traits>

#include "splat_kernel.h"

// Every pixel adds the taps of its kernel, 4 x 4 points for the spline, to a buffer. Three
// running sums along the rows and three along the columns then turn all points into kernels at
// once (Kosloff, Hensley and Barsky 2009). The weights are splatted, too, and the image is
// divided by them. Where sigma is constant, this is the same as gaussian_blur, for the spline up
// to a sigma of about 29.
//
//   sigma   the sigma of every pixel of src, from 0 (sharp) to 100, in steps of 1/4
template <class T, int C>
void splat_blur(const cv::Mat_<cv::Vec<T, C>>& src, const cv::Mat1f& sigma,
                cv::Mat_<cv::Vec<T, C>>& dst, Shape shape = Shape::spline) {
    CV_Assert(!src.empty() && src.size() == sigma.size());
    // Integers have no rounding errors (recommended by Kosloff et al., too). Unsigned: the sums
    // overflow on the way, but they wrap around, and the results are right.
    using Sum = unsigned long long;
    constexpr int N = C + 1;  // the channels and the weight
    const std::vector<SplatKernel> kernels = make_splat_kernels(sigma, shape);
    const int reach = largest_radius(kernels), width = src.cols, height = src.rows;
    const double max_value = largest_value<T>(src);

    // The buffer holds only the lines that are not finished: lines[i] is line y - reach + i.
    const int num_lines = 2 * reach + 4;
    const size_t line_size = size_t(width + 2 * reach + 4) * N;
    std::vector<Sum> buffer(num_lines * line_size);
    std::vector<Sum*> lines(num_lines);
    for (int i = 0; i < num_lines; ++i) lines[i] = &buffer[i * line_size];
    std::vector<Sum> sums(size_t(width) * N * 3);  // the running sums of the columns

    cv::Mat_<cv::Vec<T, C>> result(src.size());
    for (int y = 0; y < height + reach; ++y) {
        // Splat line y of the image. It reaches the lines from y - reach on.
        for (int x = 0; y < height && x < width; ++x) {
            const SplatKernel& kernel = kernels[splat_index(sigma(y, x))];
            Sum value[N];
            for (int c = 0; c < C; ++c)
                value[c] = Sum((long long)(src(y, x)[c] * (kernel.weight / max_value) + 0.5));
            value[C] = Sum((long long)(kernel.weight + 0.5));
            for (int i = 0; i < kernel.num_taps; ++i) {
                Sum* line = lines[kernel.taps[i].offset + reach] + size_t(x + reach) * N;
                Sum scaled[N];
                for (int c = 0; c < N; ++c) scaled[c] = value[c] * Sum(kernel.taps[i].value);
                for (int j = 0; j < kernel.num_taps; ++j) {
                    Sum* point = line + kernel.taps[j].offset * N;
                    for (int c = 0; c < N; ++c) point[c] += scaled[c] * Sum(kernel.taps[j].value);
                }
            }
        }

        // Line y - reach is finished: three running sums along the line, then three along the
        // columns.
        const int done = y - reach;
        Sum* line = lines[0];
        Sum row_sums[3][N] = {};
        for (int x = -reach; x < width; ++x) {
            Sum* s = line + size_t(x + reach) * N;
            for (auto& sum : row_sums)
                for (int c = 0; c < N; ++c) s[c] = sum[c] += s[c];
        }
        const Sum* in = line + size_t(reach) * N;
        Sum *a = &sums[0], *b = a + width * N, *d = b + width * N;
        for (int i = 0; i < width * N; ++i) d[i] += b[i] += a[i] += in[i];
        std::fill_n(line, line_size, Sum(0));
        std::rotate(lines.begin(), lines.begin() + 1, lines.end());
        if (done < 0) continue;

        T* out = result[done]->val;
        for (int x = 0; x < width; ++x) {
            const double scale = max_value / double((long long)(d[x * N + C]));
            for (int c = 0; c < C; ++c)
                out[x * C + c] = T(double((long long)(d[x * N + c])) * scale +
                                   (std::is_integral_v<T> ? 0.5 : 0));
        }
    }
    dst = result;
}
