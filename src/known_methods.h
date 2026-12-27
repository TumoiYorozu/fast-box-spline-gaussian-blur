// Other ways to blur with repeated boxes, for comparison. All of them use the box widths and
// the borders of gaussian_blur, so integer images give exactly the same result.
#pragma once

#include "gaussian_blur.h"

template <class T, int C>
struct Scales {
    std::vector<double> x, y;
    template <size_t N>
    Scales(const std::array<int, N>& widths, cv::Size size)
        : x(border_scale<int(N), C>(make_kernel<int(N)>(make_taps<int(N)>(widths)), size.width)),
          y(border_scale<int(N), 1>(make_kernel<int(N)>(make_taps<int(N)>(widths)), size.height)) {}
    T pixel(double sum, int column, int row) const {
        return T(sum * (x[column] * y[row]) + (std::is_integral_v<T> ? 0.5 : 0));
    }
};

// The large buffers of the first two methods are kept between calls. Otherwise most of the time
// would go into fresh memory from the operating system.

// Blurs the whole image with one box after the other, using running sums (McDonnell 1981,
// Wells 1986). The images in between keep all bits and a margin for the light that leaves
// the image and comes back.
template <class Sum, int Passes = 3, class T, int C>
void separate_passes(const cv::Mat_<cv::Vec<T, C>>& src, cv::Mat_<cv::Vec<T, C>>& dst,
                     double sigma) {
    using Wide = RowSum<Sum>;
    const auto widths = box_widths<Passes>(sigma);
    const int r = kernel_radius<Passes>(widths), n = src.cols * C;

    // Columns, but line by line.
    const int height = src.rows + 2 * r;
    static std::vector<Sum> image, next;
    image.assign(size_t(height) * n, Sum(0));
    next.resize(image.size());
    for (int y = 0; y < src.rows; ++y) std::copy_n(src[y]->val, n, &image[size_t(y + r) * n]);
    const std::vector<Sum> zeros(n);
    for (int w : widths) {
        std::vector<Sum> sums(n);
        for (int y = -(w / 2); y < height; ++y) {
            const int enter = y + w / 2, leave = y - w / 2 - 1;
            const Sum* in = enter < height ? &image[size_t(enter) * n] : zeros.data();
            const Sum* old = leave >= 0 ? &image[size_t(leave) * n] : zeros.data();
            Sum* sum = sums.data();
            for (int x = 0; x < n; ++x) sum[x] += in[x] - old[x];
            if (y >= 0) std::copy_n(sum, n, &next[size_t(y) * n]);
        }
        std::swap(image, next);
    }

    // Rows.
    const int length = n + 2 * r * C;
    static std::vector<Wide> rows, next_rows;
    rows.assign(size_t(src.rows) * length, Wide(0));
    next_rows.resize(rows.size());
    for (int y = 0; y < src.rows; ++y)
        std::copy_n(&image[size_t(y + r) * n], n, &rows[size_t(y) * length + r * C]);
    for (int w : widths) {
        const int h = w / 2 * C;
        for (int y = 0; y < src.rows; ++y) {
            const Wide* in = &rows[size_t(y) * length];
            Wide* out = &next_rows[size_t(y) * length];
            Wide sums[C] = {};
            for (int x = -h; x < length; x += C)
                for (int c = 0; c < C; ++c) {
                    if (x + h < length) sums[c] += in[x + h + c];
                    if (x - h - C >= 0) sums[c] -= in[x - h - C + c];
                    if (x >= 0) out[x + c] = sums[c];
                }
        }
        std::swap(rows, next_rows);
    }

    dst.create(src.size());
    const Scales<T, C> scales(widths, src.size());
    for (int y = 0; y < src.rows; ++y) {
        const Wide* in = &rows[size_t(y) * length + r * C];
        T* out = dst[y]->val;
        for (int x = 0; x < n; ++x) out[x] = scales.pixel(double(in[x]), x, y);
    }
}

// Integrates the image as often as there are boxes, in both directions, and reads the result
// at a few points (Heckbert 1986). The integrals overflow, but unsigned integers wrap around
// and the differences are right again. This does not work for float images.
template <int Passes = 3, class T, int C>
void repeated_integration(const cv::Mat_<cv::Vec<T, C>>& src, cv::Mat_<cv::Vec<T, C>>& dst,
                          double sigma) {
    static_assert(std::is_integral_v<T>);
    using Wide = unsigned long long;
    const auto widths = box_widths<Passes>(sigma);
    const auto taps = make_taps<Passes>(widths);
    const int r = kernel_radius<Passes>(widths);
    const int height = src.rows + r, n = (src.cols + r) * C;

    static std::vector<Wide> integral;
    integral.resize(size_t(height) * n);
    std::vector<Wide> sums[Passes];
    for (auto& line : sums) line.resize(n);
    for (int y = 0; y < height; ++y) {
        Wide* row = &integral[size_t(y) * n];
        std::fill_n(row, n, Wide(0));
        if (y < src.rows) std::copy_n(src[y]->val, src.cols * C, row);
        for (int pass = 0; pass < Passes; ++pass)
            for (int x = C; x < n; ++x) row[x] += row[x - C];
        for (auto& line : sums) {
            Wide* sum = line.data();
            for (int x = 0; x < n; ++x) row[x] = sum[x] += row[x];
        }
    }

    dst.create(src.size());
    const Scales<T, C> scales(widths, src.size());
    std::vector<Wide> line(src.cols * C);
    for (int y = 0; y < src.rows; ++y) {
        std::fill(line.begin(), line.end(), Wide(0));
        for (const Tap& ty : taps)
            for (const Tap& tx : taps) {
                if (y < ty.offset) continue;
                const Wide* in = &integral[size_t(y - ty.offset) * n];
                const Wide value = Wide((long long)(ty.value) * tx.value);
                for (int x = std::max(tx.offset * C, 0); x < src.cols * C; ++x)
                    line[x] += value * in[x - tx.offset * C];
            }
        T* out = dst[y]->val;
        for (int x = 0; x < src.cols * C; ++x) out[x] = scales.pixel(double(line[x]), x, y);
    }
}

// All passes at once with moving sums (as in Skia). Every box needs a ring buffer with the
// last w inputs, to subtract the one that leaves.
template <class Sum, int Passes = 3, class T, int C>
void ring_buffers(const cv::Mat_<cv::Vec<T, C>>& src, cv::Mat_<cv::Vec<T, C>>& dst,
                  double sigma) {
    using Wide = RowSum<Sum>;
    const auto widths = box_widths<Passes>(sigma);
    const int r = kernel_radius<Passes>(widths), n = src.cols * C;
    const Scales<T, C> scales(widths, src.size());
    std::vector<Sum> sums[Passes], rings[Passes], line(n);
    std::vector<Wide> row_rings[Passes];
    for (int i = 0; i < Passes; ++i) {
        sums[i].resize(n);
        rings[i].resize(size_t(widths[i]) * n);
        row_rings[i].resize(widths[i] * C);
    }

    dst.create(src.size());
    for (int y = 0; y < src.rows + r; ++y) {
        if (y < src.rows)
            std::copy_n(src[y]->val, n, line.data());
        else
            std::fill(line.begin(), line.end(), Sum(0));
        for (int i = 0; i < Passes; ++i) {
            Sum* sum = sums[i].data();
            Sum* oldest = &rings[i][size_t(y % widths[i]) * n];
            for (int x = 0; x < n; ++x) {
                const Sum in = line[x];
                line[x] = sum[x] += in - oldest[x];
                oldest[x] = in;
            }
        }
        if (y < r) continue;

        Wide row_sums[Passes][C] = {};
        int position[Passes] = {};
        for (auto& ring : row_rings) std::fill(ring.begin(), ring.end(), Wide(0));
        for (int x = 0; x < src.cols + r; ++x) {
            Wide s[C] = {};
            if (x < src.cols) std::copy_n(&line[x * C], C, s);
            for (int i = 0; i < Passes; ++i) {
                Wide* oldest = &row_rings[i][position[i] * C];
                if (++position[i] == widths[i]) position[i] = 0;
                for (int c = 0; c < C; ++c) {
                    const Wide in = s[c];
                    s[c] = row_sums[i][c] += in - oldest[c];
                    oldest[c] = in;
                }
            }
            if (x < r) continue;
            for (int c = 0; c < C; ++c) {
                const int column = (x - r) * C + c;
                dst[y - r]->val[column] = scales.pixel(double(s[c]), column, y - r);
            }
        }
    }
}

// ---- On the GPU, in known_methods_cuda.cu -------------------------------------------------

// The first two are for three passes and uint8.

// One launch per box and direction, one thread per line.
void separate_launches_cuda(const cv::Mat3b& src, cv::Mat3b& dst, double sigma,
                            double* milliseconds);

// An ordinary separable convolution with the same kernel, with float weights. It can differ by
// one from the others.
void convolution_cuda(const cv::Mat3b& src, cv::Mat3b& dst, double sigma, double* milliseconds);

// NPP, the image library of the CUDA Toolkit, for uint8, uint16 and float: three box filters, and
// a Gaussian filter with the kernel size of cv::GaussianBlur. Only for the timing: pixels outside
// the image repeat the border, and integers are rounded after every filter.
template <class T>
void npp_boxes_cuda(const cv::Mat_<cv::Vec<T, 3>>& src, cv::Mat_<cv::Vec<T, 3>>& dst, double sigma,
                    double* milliseconds);
template <class T>
void npp_gauss_cuda(const cv::Mat_<cv::Vec<T, 3>>& src, cv::Mat_<cv::Vec<T, 3>>& dst, double sigma,
                    double* milliseconds);
