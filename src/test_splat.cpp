// Compares splat_blur with a direct splat of every pixel, and with gaussian_blur.
#include <cstdio>

#include "gaussian_blur.h"
#include "splat_blur.h"
#ifdef WITH_CUDA
#include "splat_blur_cuda.h"
#endif

bool passed = true;

void check_error(const char* name, cv::Size size, double sigma, double error, double tolerance) {
    if (error < tolerance) return;
    std::printf("FAILED: %s, %d x %d, sigma %g: error %g\n", name, size.width, size.height, sigma,
                error);
    passed = false;
}

// The kernel in 1D, with the sum 1.
std::vector<double> kernel_values(const SplatKernel& kernel) {
    const int r = kernel.radius;
    std::vector<double> k(2 * r + 1);  // every tap starts a parabola
    double area = 0;
    for (int i = -r; i <= r; ++i) {
        for (int j = 0; j < kernel.num_taps; ++j) {
            const double n = i - kernel.taps[j].offset;
            if (n >= 0) k[i + r] += kernel.taps[j].value * (n + 1) * (n + 2) / 2;
        }
        area += k[i + r];
    }
    for (double& value : k) value /= area;
    return k;
}

// The spline must be close to the Gaussian of the same sigma.
void test_spline() {
    for (double sigma = 10; sigma <= kMaxSplatSigma; sigma += 1.0 / kStepsPerPixel) {
        const SplatKernel kernel = make_splat_kernel(sigma, Shape::spline);
        const std::vector<double> k = kernel_values(kernel);
        double error = 0;
        for (int i = -kernel.radius; i <= kernel.radius; ++i)
            error += std::abs(k[i + kernel.radius] - std::exp(-i * i / (2 * sigma * sigma)) /
                                                         (sigma * std::sqrt(2 * CV_PI)));
        check_error("spline", {}, sigma, error, 0.035);
    }
}

// Slow, but simple: adds the whole kernel of every pixel, in double.
template <class T, int C>
cv::Mat_<cv::Vec<double, C>> direct_splat(const cv::Mat_<cv::Vec<T, C>>& src,
                                          const cv::Mat1f& sigma, Shape shape) {
    cv::Mat_<cv::Vec<double, C>> sum(src.size(), cv::Vec<double, C>::all(0));
    cv::Mat1d weight(src.size(), 0.0);
    for (int y = 0; y < src.rows; ++y)
        for (int x = 0; x < src.cols; ++x) {
            const double rounded = splat_index(sigma(y, x)) / double(kStepsPerPixel);
            const SplatKernel kernel = make_splat_kernel(rounded, shape);
            const int r = kernel.radius;
            const std::vector<double> k = kernel_values(kernel);
            for (int v = std::max(y - r, 0); v <= std::min(y + r, src.rows - 1); ++v)
                for (int u = std::max(x - r, 0); u <= std::min(x + r, src.cols - 1); ++u) {
                    const double w = k[v - y + r] * k[u - x + r];
                    for (int c = 0; c < C; ++c) sum(v, u)[c] += w * src(y, x)[c];
                    weight(v, u) += w;
                }
        }
    for (int y = 0; y < src.rows; ++y)
        for (int x = 0; x < src.cols; ++x) sum(y, x) *= 1 / weight(y, x);
    return sum;
}

template <class T, int C, class Blur>
void test(const char* name, double max_value, double tolerance, Blur blur) {
    for (const cv::Size size : {cv::Size(1, 1), {50, 1}, {1, 50}, {83, 61}, {20, 300}, {200, 20}})
        for (double sigma : {0.0, 1.0, 6.0, 25.0, 60.0, 99.9})
            for (Shape shape : {Shape::spline, Shape::boxes}) {
                cv::Mat_<cv::Vec<T, C>> image(size), result;
                cv::Mat1f sigmas(size);
                const double min_value = std::is_integral_v<T> ? 0 : -max_value;
                cv::randu(image, cv::Scalar::all(min_value), cv::Scalar::all(max_value));
                cv::randu(sigmas, 0, sigma + 1e-3);  // every pixel has its own sigma
                blur(image, sigmas, result, shape);
                cv::Mat a;
                result.convertTo(a, CV_64F);
                check_error(name, size, sigma,
                            cv::norm(a, direct_splat(image, sigmas, shape), cv::NORM_INF),
                            tolerance);
            }
}

template <int C>
void test_constant_sigma() {
    for (double sigma : {0.0, 0.5, 2.0, 7.25, 20.0}) {
        cv::Mat_<cv::Vec<float, C>> image(150, 190), a, b;
        cv::randu(image, cv::Scalar::all(0), cv::Scalar::all(1));
        for (Shape shape : {Shape::spline, Shape::boxes}) {
            splat_blur(image, cv::Mat1f(image.size(), float(sigma)), a, shape);
            gaussian_blur<double>(image, b, sigma, shape);
            check_error("constant sigma", image.size(), sigma, cv::norm(a, b, cv::NORM_INF), 1e-5);
        }
    }
}

// The value and the weight of a single pixel are rounded by up to 1/1000 each. In larger images
// the errors average out.
int main() {
    test_spline();
    test<uchar, 1>("uint8, 1 channel", 256, 0.76, splat_blur<uchar, 1>);
    test<uchar, 3>("uint8", 256, 0.76, splat_blur<uchar, 3>);
    test<ushort, 3>("uint16", 65536, 66, splat_blur<ushort, 3>);
    test<float, 4>("float, 4 channels", 1, 2e-3, splat_blur<float, 4>);
    test_constant_sigma<3>();
#ifdef WITH_CUDA
    const auto cuda = [](const auto& image, const auto& sigma, auto& result, Shape shape) {
        splat_blur_cuda(image, sigma, result, shape);
    };
    test<uchar, 3>("CUDA, uint8", 256, 0.76, cuda);
    test<ushort, 3>("CUDA, uint16", 65536, 66, cuda);
    test<float, 3>("CUDA, float", 1, 2e-3, cuda);
#endif
    if (passed) std::puts("all tests passed");
    return passed ? 0 : 1;
}
