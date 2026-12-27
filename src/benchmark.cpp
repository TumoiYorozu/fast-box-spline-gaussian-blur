// Times the blurs on a 1920 x 1080 image with three channels, on the CPU also three times
// cv::blur and cv::GaussianBlur, all with one thread, and on the GPU the same filters of NPP.
// Prints CSV, in milliseconds.
#include <cstdio>
#include <opencv2/imgproc.hpp>

#include "gaussian_blur.h"
#ifdef WITH_CUDA
#include "gaussian_blur_cuda.h"
#include "known_methods.h"
#endif

const double kSigmas[] = {1, 2, 5, 10, 20, 35, 50, 75, 100};

// The best of several runs.
template <class F>
double measure(F blur) {
    double best = 1e9;
    for (int i = 0; i < 7; ++i) {
        const int64 start = cv::getTickCount();
        blur();
        best = std::min(best, (cv::getTickCount() - start) * 1000 / cv::getTickFrequency());
    }
    return best;
}

// Prints nothing for a sigma whose sums could overflow.
template <class Sum, int Passes, class T>
void run_passes(const cv::Mat_<cv::Vec<T, 3>>& image, double sigma, Shape shape = Shape::boxes) {
    cv::Mat_<cv::Vec<T, 3>> result;
    std::printf(",");
    if (sums_fit<Sum, Passes, T>(sigma, shape))
        std::printf("%.2f", measure([&] {
            gaussian_blur<Sum, Passes>(image, result, sigma, shape);
        }));
}

template <class Sum, class T>
void run(const char* types, double max_value) {
    cv::Mat_<cv::Vec<T, 3>> image(1080, 1920), result;
    cv::randu(image, cv::Scalar::all(0), cv::Scalar::all(max_value));
    for (double sigma : kSigmas) {
        std::printf("CPU,%s,%g", types, sigma);
        run_passes<Sum, 2>(image, sigma);
        run_passes<Sum, 3>(image, sigma);
        run_passes<Sum, 4>(image, sigma);
        run_passes<Sum, 3>(image, sigma, Shape::spline);
        const auto w = box_widths<3>(sigma);
        cv::Mat a, b;
        std::printf(",%.2f,", measure([&] {
            cv::blur(image, a, {w[0], w[0]});
            cv::blur(a, b, {w[1], w[1]});
            cv::blur(b, a, {w[2], w[2]});
        }));
        if (sigma <= 20)  // OpenCV takes long for a large sigma
            std::printf("%.2f", measure([&] { cv::GaussianBlur(image, result, {0, 0}, sigma); }));
        std::printf(",,\n");
    }
}

#ifdef WITH_CUDA
template <class Blur>
double measure_cuda(Blur blur) {
    double best = 1e9, ms;
    for (int i = 0; i < 7; ++i) {
        blur(&ms);
        best = std::min(best, ms);
    }
    return best;
}

template <class Sum, int Passes, class T>
void run_cuda_passes(const cv::Mat_<cv::Vec<T, 3>>& image, double sigma,
                     Shape shape = Shape::boxes) {
    cv::Mat_<cv::Vec<T, 3>> result;
    std::printf(",");
    if (sums_fit<Sum, Passes, T>(sigma, shape))
        std::printf("%.3f", measure_cuda([&](double* ms) {
            gaussian_blur_cuda<Sum, Passes>(image, result, sigma, shape, ms);
        }));
}

template <class Sum, class T>
void run_cuda(const char* types, double max_value) {
    cv::Mat_<cv::Vec<T, 3>> image(1080, 1920), result;
    cv::randu(image, cv::Scalar::all(0), cv::Scalar::all(max_value));
    for (double sigma : kSigmas) {
        std::printf("CUDA,%s,%g", types, sigma);
        run_cuda_passes<Sum, 2>(image, sigma);
        run_cuda_passes<Sum, 3>(image, sigma);
        run_cuda_passes<Sum, 4>(image, sigma);
        run_cuda_passes<Sum, 3>(image, sigma, Shape::spline);
        std::printf(",,,%.3f,", measure_cuda([&](double* ms) {
            npp_boxes_cuda(image, result, sigma, ms);
        }));
        if (sigma <= 20)
            std::printf("%.3f", measure_cuda([&](double* ms) {
                npp_gauss_cuda(image, result, sigma, ms);
            }));
        std::printf("\n");
    }
}
#endif

int main() {
    cv::setNumThreads(1);
    std::puts("device,image,sums,sigma,2 passes,3 passes,4 passes,quadratic spline,3 x cv::blur,"
              "cv::GaussianBlur,3 x NPP box,NPP Gauss");
    run<int, uchar>("uint8,int32", 256);
    run<long long, ushort>("uint16,int64", 65536);
    run<float, float>("float,float", 1);
    run<double, float>("float,double", 1);
#ifdef WITH_CUDA
    run_cuda<int, uchar>("uint8,int32", 256);
    run_cuda<long long, ushort>("uint16,int64", 65536);
    run_cuda<float, float>("float,float", 1);
    run_cuda<SplitFloat, float>("float,2 floats", 1);
    run_cuda<double, float>("float,double", 1);
#endif
}
