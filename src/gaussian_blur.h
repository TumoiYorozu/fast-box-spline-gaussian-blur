// Gaussian blur by repeated box blurs or a quadratic spline. The time does not depend on sigma.
#pragma once

#include <limits>
#include <opencv2/core.hpp>
#include <type_traits>

#include "box_kernel.h"

// 1 / (weight of the kernel inside the image) for every value of a line of C channels. The
// weight is the blur of a line of ones.
template <int Passes, int C>
std::vector<double> border_scale(const Kernel<Passes>& kernel, int size) {
    std::vector<double> scale(size * C);
    long long sums[Passes] = {};
    for (int i = -kernel.radius; i < size; ++i) {
        long long s = 0;
        for (const Tap& tap : kernel.taps)
            if (i - tap.offset >= 0 && i - tap.offset < size) s += tap.value;
        for (long long& sum : sums) s = sum += s;
        if (i >= 0) std::fill_n(&scale[i * C], C, 1.0 / double(s));
    }
    return scale;
}

// The horizontal blur adds up the results of the vertical blur: integers need a wider type.
template <class Sum>
using RowSum = std::conditional_t<std::is_integral_v<Sum>, long long, Sum>;

// Whether the sums of an integer image cannot overflow.
template <class Sum, int Passes, class T>
bool sums_fit(double sigma, Shape shape = Shape::boxes) {
    if constexpr (std::is_integral_v<T>) {
        const double area = kernel_area(make_kernel<Passes>(sigma, shape));
        const double max = std::numeric_limits<T>::max();
        return max * area < double(std::numeric_limits<Sum>::max()) &&
               max * area * area < double(std::numeric_limits<RowSum<Sum>>::max());
    }
    return true;
}

//   Sum      type of the vertical sums: int or long long for integer images (the
//            result is exact), double or float for float images. float is faster, but the
//            rounding errors grow with the size of the image and with Passes, and are
//            largest for a small sigma: see the README
//   Passes   number of box blurs, 2 to 4
//   T, C     type and number of channels of the image, e.g. cv::Mat_<cv::Vec<uchar, 3>>
//   shape    boxes, or a spline that is closer to a Gaussian (three passes only). Its sums are
//            larger: integers reach their limit at a smaller sigma
//
// Pixels outside the image do not count.
template <class Sum, int Passes = 3, class T, int C>
void gaussian_blur(const cv::Mat_<cv::Vec<T, C>>& src, cv::Mat_<cv::Vec<T, C>>& dst,
                   double sigma, Shape shape = Shape::boxes) {
    static_assert(std::is_integral_v<T> == std::is_integral_v<Sum>);
    CV_Assert(sigma >= 0 && (sums_fit<Sum, Passes, T>(sigma, shape)));
    CV_Assert(shape == Shape::boxes || Passes == 3);

    const auto widths = box_widths<Passes>(sigma);
    const Kernel<Passes> kernel = make_kernel<Passes>(sigma, shape);
    const Tap* taps = kernel.taps;
    const int radius = kernel.radius;

    dst.create(src.size());
    CV_Assert(dst.data != src.data);
    const int height = src.rows;
    const int n = src.cols * C;  // from here on x counts values, not pixels
    const int reach = radius * C, margin = 2 * reach + Passes * C;
    const std::vector<double> scale_x = border_scale<Passes, C>(kernel, src.cols);
    const std::vector<double> scale_y = border_scale<Passes, 1>(kernel, height);
    const double rounding = std::is_integral_v<T> ? 0.5 : 0;

    // The only buffers: one line per pass, one for the horizontal blur, and a line of zeros in
    // place of lines outside the image. The first ones have a margin of zeros on both sides.
    std::vector<Sum> sums[Passes];
    Sum* sum_lines[Passes];
    for (int i = 0; i < Passes; ++i) {
        sums[i].resize(n + 2 * margin);
        sum_lines[i] = &sums[i][margin];
    }
    const std::vector<T> zeros(n);
    std::vector<RowSum<Sum>> row_buffer(n + 2 * margin);
    RowSum<Sum>* row = &row_buffer[margin];

    for (int y = -radius; y < height; ++y) {
        // Vertical blur: add the taps of the image, then one running sum per pass.
        constexpr int kTaps = Kernel<Passes>::kTaps;
        const T* in[kTaps];
        for (int i = 0; i < kTaps; ++i) {
            const int from = y - taps[i].offset;
            in[i] = from < 0 || from >= height ? zeros.data() : src[from]->val;
        }
#pragma GCC ivdep  // The lines do not overlap. Twice as fast, because the loop is vectorized.
        for (int x = 0; x < n; ++x) {
            Sum s = 0;
            for (int i = 0; i < kTaps; ++i) s += Sum(taps[i].value) * in[i][x];
            for (Sum* line : sum_lines) s = line[x] += s;
        }
        if (y < 0) continue;

        // Horizontal blur of the finished line: one difference per box (or the taps of the
        // spline), then one running sum per pass. The result for the value x is at x + reach.
        const Sum* line = sum_lines[Passes - 1];
        if (shape == Shape::boxes) {
            for (int x = 0; x < n + reach; ++x)
                row[x] = RowSum<Sum>(line[x]) - RowSum<Sum>(line[x - widths[0] * C]);
            for (int i = 1; i < Passes; ++i) {
                const int width = widths[i] * C;
                for (int x = n + reach - 1; x >= 0; --x) row[x] -= row[x - width];
            }
        } else {
            const RowSum<Sum> outer = RowSum<Sum>(taps[0].value);
            const RowSum<Sum> inner = RowSum<Sum>(taps[1].value);
            const Sum* in[4];
            for (int i = 0; i < 4; ++i) in[i] = line - (taps[i].offset + radius) * C;
            for (int x = 0; x < n + reach; ++x)
                row[x] = outer * (RowSum<Sum>(in[0][x]) - RowSum<Sum>(in[3][x])) +
                         inner * (RowSum<Sum>(in[1][x]) - RowSum<Sum>(in[2][x]));
        }
        RowSum<Sum> row_sums[Passes][C] = {};
        for (int x = 0; x < n + reach; x += C) {
            RowSum<Sum>* s = &row[x];
            for (auto& sum : row_sums)
                for (int c = 0; c < C; ++c) s[c] = sum[c] += s[c];
        }

        T* out = dst[y]->val;
        for (int x = 0; x < n; ++x)
            out[x] = T(double(row[x + reach]) * (scale_x[x] * scale_y[y]) + rounding);
    }
}
