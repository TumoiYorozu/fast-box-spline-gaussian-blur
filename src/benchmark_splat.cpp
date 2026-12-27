// Times splat_blur on a 1920 x 1080 image with three channels, on the CPU with one thread. In the
// image, sigma is the same everywhere, or it changes smoothly between 0 and the given sigma.
// Prints CSV, in milliseconds.
#include <cstdio>

#include "splat_blur.h"
#ifdef WITH_CUDA
#include "splat_blur_cuda.h"
#endif

template <class T, class Blur>
void run(const char* name, double max_value, Blur blur) {
    cv::Mat_<cv::Vec<T, 3>> image(1080, 1920), result;
    cv::randu(image, cv::Scalar::all(0), cv::Scalar::all(max_value));
    for (float sigma : {1, 5, 10, 20, 35, 50, 75, 100}) {
        std::printf("%s,%g", name, sigma);
        for (Shape shape : {Shape::spline, Shape::boxes})
            for (bool constant : {true, false}) {
                cv::Mat1f sigmas(image.size(), sigma);
                for (int y = 0; !constant && y < sigmas.rows; ++y)
                    for (int x = 0; x < sigmas.cols; ++x)
                        sigmas(y, x) *= float(0.5 + 0.5 * std::sin(x / 150.0) * std::cos(y / 90.0));
                double best = 1e9;
                for (int i = 0; i < 4; ++i)
                    best = std::min(best, blur(image, sigmas, result, shape));
                std::printf(",%.2f", best);
            }
        std::printf("\n");
        std::fflush(stdout);
    }
}

int main() {
    const auto cpu = [](const auto& image, const auto& sigma, auto& result, Shape shape) {
        const int64 start = cv::getTickCount();
        splat_blur(image, sigma, result, shape);
        return (cv::getTickCount() - start) * 1000 / cv::getTickFrequency();
    };
    std::puts("device,image,sigma,quadratic spline constant,quadratic spline varying,"
              "boxes constant,boxes varying");
    run<uchar>("CPU,uint8", 256, cpu);
    run<float>("CPU,float", 1, cpu);
#ifdef WITH_CUDA
    const auto cuda = [](const auto& image, const auto& sigma, auto& result, Shape shape) {
        double ms;
        splat_blur_cuda(image, sigma, result, shape, &ms);
        return ms;
    };
    run<uchar>("CUDA,uint8", 256, cuda);
    run<float>("CUDA,float", 1, cuda);
#endif
}
