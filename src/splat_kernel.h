// The kernels for splatting: a table with one entry for every 1/4 pixel of sigma.
#pragma once

#include <opencv2/core.hpp>

#include "box_kernel.h"

constexpr double kMaxSplatSigma = 100;
constexpr int kStepsPerPixel = 4;

// Every pixel is scaled so that the largest value and the weight 1 become 2^58, divided by the
// area of the kernel in 2D, and rounded. This leaves 5 bits for places where many splats overlap.
constexpr double kSplatOne = double(1LL << 58);

struct SplatKernel : Kernel<3> {
    int num_taps;   // the taps that are needed
    double weight;  // kSplatOne / (area of the kernel in 2D)
};

inline double spline_area(double P, double Q) {
    return P * Q * (P * P - Q * Q) / 24 / std::gcd(int(P), int(Q));
}

// The taps of the spline, see make_spline_taps. The area must not get too large: the rounding of
// a pixel may cost 1/1000 of the largest value at most. A common divisor makes it smaller.
inline std::vector<Tap> splat_spline_taps(double sigma) {
    const auto odd = [](double x) { return 2 * std::max(int(std::lround((x - 1) / 2)), 0) + 1; };
    const double max_area = std::sqrt(kSplatOne / 500);
    int best_P = std::max(odd(5.91 * sigma), 3), best_Q = odd(best_P * 3 / 11.0);
    if (spline_area(best_P, best_Q) <= max_area) return spline_taps(best_P, best_Q);

    // Too large: of all P and Q with a ratio from 3 to 4, take those closest to this sigma.
    double smallest_error = 1e9;
    for (int Q = odd(1.4 * sigma); Q < 2.1 * sigma; Q += 2)
        for (int P = 3 * Q; P <= 4 * Q; P += 2) {
            // (P + 0.618 Q) / 6.926 is the sigma of the Gaussian that fits best (least squares).
            const double error = std::abs((P + 0.618 * Q) / 6.926 - sigma);
            if (error < smallest_error && spline_area(P, Q) <= max_area) {
                smallest_error = error;
                best_P = P;
                best_Q = Q;
            }
        }
    return spline_taps(best_P, best_Q);
}

inline SplatKernel make_splat_kernel(double sigma, Shape shape) {
    const std::vector<Tap> taps = shape == Shape::boxes ? make_taps<3>(box_widths<3>(sigma))
                                                        : splat_spline_taps(sigma);
    const Kernel<3> kernel = make_kernel<3>(taps);
    const double area = kernel_area(kernel);
    return {kernel, int(taps.size()), kSplatOne / (area * area)};
}

inline int splat_index(float sigma) { return int(sigma * kStepsPerPixel + 0.5f); }

// All kernels for a map of sigmas.
inline std::vector<SplatKernel> make_splat_kernels(const cv::Mat1f& sigma, Shape shape) {
    double low, high;
    cv::minMaxLoc(sigma, &low, &high);
    CV_Assert(low >= 0 && high <= kMaxSplatSigma);
    std::vector<SplatKernel> kernels(splat_index(float(high)) + 1);
    for (size_t i = 0; i < kernels.size(); ++i)
        kernels[i] = make_splat_kernel(double(i) / kStepsPerPixel, shape);
    return kernels;
}

inline int largest_radius(const std::vector<SplatKernel>& kernels) {
    int radius = 0;
    for (const SplatKernel& kernel : kernels) radius = std::max(radius, kernel.radius);
    return radius;
}

// The value that becomes kSplatOne.
template <class T>
double largest_value(const cv::Mat& image) {
    if (std::is_integral_v<T>) return std::numeric_limits<T>::max();
    return std::max(cv::norm(image, cv::NORM_INF), 1e-20);
}
