// Runs all methods on the same 1920 x 1080 uint8 image, with three passes. Prints CSV: the time
// in milliseconds and the largest difference from gaussian_blur, in levels of 0..255.
#include <cstdio>
#include <functional>

#include "known_methods.h"
#ifdef WITH_CUDA
#include "gaussian_blur_cuda.h"
#endif

using Blur = std::function<double(const cv::Mat3b&, cv::Mat3b&, double)>;

template <class F>
Blur cpu(F blur) {
    return [=](const cv::Mat3b& src, cv::Mat3b& dst, double sigma) {
        const int64 start = cv::getTickCount();
        blur(src, dst, sigma);
        return (cv::getTickCount() - start) * 1000 / cv::getTickFrequency();
    };
}

template <class F>
Blur cuda(F blur) {
    return [=](const cv::Mat3b& src, cv::Mat3b& dst, double sigma) {
        double ms;
        blur(src, dst, sigma, &ms);
        return ms;
    };
}

void this_program(const cv::Mat3b& src, cv::Mat3b& dst, double sigma) {
    gaussian_blur<int>(src, dst, sigma);
}

#ifdef WITH_CUDA
template <Scan scan>
void differences(const cv::Mat3b& src, cv::Mat3b& dst, double sigma, double* milliseconds) {
    gaussian_blur_cuda<int>(src, dst, sigma, Shape::boxes, milliseconds, scan);
}
#endif

int main() {
    const std::pair<const char*, Blur> methods[] = {
        {"CPU,separate passes", cpu(separate_passes<int, 3, uchar, 3>)},
        {"CPU,repeated integration", cpu(repeated_integration<3, uchar, 3>)},
        {"CPU,ring buffers", cpu(ring_buffers<int, 3, uchar, 3>)},
        {"CPU,differences and sums (this program)", cpu(this_program)},
#ifdef WITH_CUDA
        {"CUDA,ordinary convolution", cuda(convolution_cuda)},
        {"CUDA,separate launches", cuda(separate_launches_cuda)},
        {"CUDA,differences and sums (warm-up)", cuda(differences<Scan::warm_up>)},
        {"CUDA,differences and sums (carries)", cuda(differences<Scan::carry>)},
        {"CUDA,differences and sums (warps)", cuda(differences<Scan::warp>)},
#endif
    };
    const double sigmas[] = {5, 20, 50, 100};

    cv::Mat3b image(1080, 1920), expected, result;
    cv::randu(image, cv::Scalar::all(0), cv::Scalar::all(256));
    std::printf("device,method");
    for (double sigma : sigmas) std::printf(",sigma %g", sigma);
    std::puts(",difference");
    for (const auto& [name, blur] : methods) {
        std::printf("%s", name);
        double difference = 0;
        for (double sigma : sigmas) {
            double best = 1e9;
            for (int i = 0; i < 5; ++i) best = std::min(best, blur(image, result, sigma));
            std::printf(",%.2f", best);
            gaussian_blur<int>(image, expected, sigma);
            difference = std::max(difference, cv::norm(result, expected, cv::NORM_INF));
        }
        std::printf(",%g\n", difference);
        std::fflush(stdout);
    }
}
