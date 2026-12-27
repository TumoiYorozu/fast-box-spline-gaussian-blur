// Compares the results with cv::boxFilter, applied several times, and the spline with an ordinary
// convolution.
#include <cstdio>
#include <opencv2/imgproc.hpp>

#include "gaussian_blur.h"
#ifdef WITH_CUDA
#include "gaussian_blur_cuda.h"
#endif

// The margin keeps the light that leaves the image in one pass and returns in the next.
template <int Passes>
cv::Mat repeated_box(const cv::Mat& image, double sigma) {
    const auto widths = box_widths<Passes>(sigma);
    const int r = kernel_radius<Passes>(widths);
    cv::Mat sum, weight;
    image.convertTo(sum, CV_64F);
    weight = cv::Mat(image.size(), sum.type(), cv::Scalar::all(1));
    for (cv::Mat* m : {&sum, &weight}) {
        cv::copyMakeBorder(*m, *m, r, r, r, r, cv::BORDER_CONSTANT, cv::Scalar::all(0));
        for (int w : widths)
            cv::boxFilter(*m, *m, CV_64F, {w, w}, {-1, -1}, true, cv::BORDER_CONSTANT);
    }
    return cv::Mat(sum / weight)(cv::Rect(r, r, image.cols, image.rows));
}

// The spline as an ordinary kernel: every tap starts a parabola.
cv::Mat convolved(const cv::Mat& image, double sigma) {
    const std::vector<Tap> taps = make_spline_taps(sigma);
    const int r = -taps[0].offset;
    cv::Mat1d kernel(1, 2 * r + 1, 0.0);
    for (int x = -r; x <= r; ++x)
        for (const Tap& tap : taps) {
            const double n = x - tap.offset;
            if (n >= 0) kernel(x + r) += tap.value * (n + 1) * (n + 2) / 2;
        }
    cv::Mat sum, weight;
    image.convertTo(sum, CV_64F);
    weight = cv::Mat(image.size(), sum.type(), cv::Scalar::all(1));
    for (cv::Mat* m : {&sum, &weight})
        cv::sepFilter2D(*m, *m, CV_64F, kernel, kernel, {-1, -1}, 0, cv::BORDER_CONSTANT);
    return sum / weight;
}

bool passed = true;

template <int Passes, class T, int C, class Blur>
void test(const char* name, double max_value, double tolerance, double min_sigma,
          Blur blur, Shape shape = Shape::boxes) {
    for (const cv::Size size : {cv::Size(1, 1), {50, 1}, {1, 50}, {83, 61}, {40, 700}})
        for (double sigma : {0.5, 1.0, 1.7, 3.0, 5.0, 10.0, 31.0}) {
            if (sigma < min_sigma) continue;
            if (shape == Shape::spline && sigma > 28 && sizeof(T) == 1) continue;  // too large
            cv::Mat_<cv::Vec<T, C>> image(size), result;
            cv::randu(image, cv::Scalar::all(0), cv::Scalar::all(max_value));
            blur(image, result, sigma, shape);
            cv::Mat a;
            result.convertTo(a, CV_64F);
            const cv::Mat expected = shape == Shape::boxes ? repeated_box<Passes>(image, sigma)
                                                           : convolved(image, sigma);
            const double error = cv::norm(a, expected, cv::NORM_INF);
            if (error < tolerance) continue;
            std::printf("FAILED: %s, %d channels, %d passes, %d x %d, sigma %g: error %g\n",
                        name, C, Passes, size.width, size.height, sigma, error);
            passed = false;
        }
}

template <int Passes, int C>
void test_types() {
    test<Passes, uchar, C>("uint8", 256, 0.5 + 1e-6, 0, gaussian_blur<int, Passes, uchar, C>);
    test<Passes, ushort, C>("uint16", 65536, 0.5 + 1e-6, 0,
                            gaussian_blur<long long, Passes, ushort, C>);
    test<Passes, float, C>("float", 1, 1e-6, 0, gaussian_blur<double, Passes, float, C>);
    if (Passes < 4)  // float sums are not exact, least of all for a small sigma
        test<Passes, float, C>("float, sums float", 1, 0.02, 1.5,
                               gaussian_blur<float, Passes, float, C>);
}

template <int C>
void test_spline() {
    const Shape shape = Shape::spline;
    test<3, uchar, C>("spline, uint8", 256, 0.5 + 1e-6, 0, gaussian_blur<int, 3, uchar, C>, shape);
    test<3, ushort, C>("spline, uint16", 65536, 0.5 + 1e-6, 0,
                       gaussian_blur<long long, 3, ushort, C>, shape);
    test<3, float, C>("spline, float", 1, 1e-6, 0, gaussian_blur<double, 3, float, C>, shape);
    test<3, float, C>("spline, float, sums float", 1, 0.02, 5, gaussian_blur<float, 3, float, C>,
                      shape);
}

#ifdef WITH_CUDA
template <int Passes>
void test_cuda(Shape shape) {
    for (Scan scan : {Scan::warp, Scan::warm_up, Scan::carry}) {
        const auto run = [=](auto sum) {
            return [=](const auto& image, auto& result, double sigma, Shape shape) {
                gaussian_blur_cuda<decltype(sum), Passes>(image, result, sigma, shape, nullptr,
                                                          scan);
            };
        };
        test<Passes, uchar, 3>("CUDA, uint8", 256, 0.5 + 1e-6, 0, run(int()), shape);
        test<Passes, ushort, 3>("CUDA, uint16", 65536, 0.5 + 1e-3, 0, run((long long)(0)), shape);
        test<Passes, float, 3>("CUDA, float, sums double", 1, 1e-6, 0, run(0.0), shape);
        if (scan == Scan::carry) continue;
        for (double max : {1.0, 1000.0})
            test<Passes, float, 3>("CUDA, float, sums in two floats", max, max * 1e-5, 0,
                                   run(SplitFloat()), shape);
        if (Passes < 4)
            test<Passes, float, 3>("CUDA, float, sums float", 1, 0.01, 1.5, run(0.0f), shape);
    }
}
#endif

int main() {
    test_types<2, 3>();
    test_types<3, 1>();
    test_types<3, 3>();
    test_types<3, 4>();
    test_spline<1>();
    test_spline<3>();
#ifdef WITH_CUDA
    test_cuda<2>(Shape::boxes);
    test_cuda<3>(Shape::boxes);
    test_cuda<4>(Shape::boxes);
    test_cuda<3>(Shape::spline);
#endif
    if (passed) std::puts("all tests passed");
    return passed ? 0 : 1;
}
