// A Gaussian as a few box blurs or a quadratic spline.
//
// The difference of a box of width w has only two points: +1 at its start and -1
// behind its end. So the convolution of N boxes, differenced N times, has very few
// points, too: 1, -3, 3, -1 for three equal boxes. We call them taps. Adding the taps
// of the input and taking N running sums gives all N box blurs at once.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <numeric>
#include <vector>

struct Tap { int offset, value; };

// Odd widths w or w + 2, so that the variance of all boxes together is close to sigma^2.
// (The variance of a box is (w^2 - 1) / 12, and variances add up.)
template <int Passes>
std::array<int, Passes> box_widths(double sigma) {
    const double variance = 12 * sigma * sigma;
    int w = int(std::sqrt(variance / Passes + 1));
    if (w % 2 == 0) --w;
    // Every box that grows from w to w + 2 adds 4 w + 4.
    const int wider = int(std::lround((variance - Passes * (w * w - 1.0)) / (4 * w + 4)));

    std::array<int, Passes> widths;
    for (int i = 0; i < Passes; ++i) widths[i] = i < wider ? w + 2 : w;
    return widths;
}

// The reach of all boxes together: the kernel covers -radius ... radius.
template <int Passes>
int kernel_radius(const std::array<int, Passes>& widths) {
    int radius = 0;
    for (int w : widths) radius += w / 2;
    return radius;
}

template <int Passes>
std::vector<Tap> make_taps(const std::array<int, Passes>& widths) {
    std::map<int, int> points = {{-kernel_radius<Passes>(widths), 1}};
    for (int w : widths) {
        const std::map<int, int> old = points;
        for (const auto& [offset, value] : old) points[offset + w] -= value;
    }
    std::vector<Tap> taps;
    for (const auto& [offset, value] : points)
        if (value != 0) taps.push_back({offset, value});
    return taps;
}

// The four taps of a quadratic spline by K. Imajo (ICPR 2012), in place of three boxes.
// The kernel is made of parabolas, like that of three boxes, but it is closer to a Gaussian.
// The outer taps are P pixels apart, the inner ones Q. With the weights Q, -P, P, -Q the kernel
// ends behind the last tap for any odd P and Q; P = 3 Q gives three equal boxes. The best ratio is
// 11 : 3.
inline std::vector<Tap> spline_taps(int P, int Q) {
    const int divisor = std::gcd(P, Q), first = -(P - 3) / 2, inner = first + (P - Q) / 2;
    return {{first, Q / divisor},
            {inner, -P / divisor},
            {inner + Q, P / divisor},
            {first + P, -Q / divisor}};
}

inline std::vector<Tap> make_spline_taps(double sigma) {
    const auto odd = [](double x) { return 2 * int(std::lround((x - 1) / 2)) + 1; };
    const int P = std::max(odd(5.91 * sigma), 3);
    return spline_taps(P, odd(P * 3 / 11.0));
}

enum class Shape {
    boxes,   // repeated box blurs
    spline,  // Imajo's quadratic spline, only for three passes. For a sigma of 5 or more.
};

// The taps as the blur needs them. Their number is fixed, so that the compiler can unroll the
// loops and the GPU can load all taps at the same time. The ones that are not needed have the
// value 0 and the offset of the first one: they read the same pixel again.
template <int Passes>
struct Kernel {
    static constexpr int kTaps = (Passes / 2 + 1) * ((Passes + 1) / 2 + 1);
    int radius;  // the kernel covers -radius ... radius
    Tap taps[kTaps];
};

template <int Passes>
Kernel<Passes> make_kernel(const std::vector<Tap>& taps) {
    Kernel<Passes> kernel = {-taps[0].offset};
    std::fill(std::begin(kernel.taps), std::end(kernel.taps), Tap{taps[0].offset, 0});
    std::copy(taps.begin(), taps.end(), kernel.taps);
    return kernel;
}

template <int Passes>
Kernel<Passes> make_kernel(double sigma, Shape shape) {
    return make_kernel<Passes>(shape == Shape::boxes ? make_taps<Passes>(box_widths<Passes>(sigma))
                                                     : make_spline_taps(sigma));
}

// The sum of the kernel. Behind the last tap the sums are zero, so it follows from the powers of
// the offsets.
template <int Passes>
double kernel_area(const Kernel<Passes>& kernel) {
    double area = 0;
    for (const Tap& tap : kernel.taps) area += tap.value * std::pow(-tap.offset, Passes);
    for (int i = 2; i <= Passes; ++i) area /= i;
    return area;
}
