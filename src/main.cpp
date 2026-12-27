// Blurs an image file.
#include <cstdio>
#include <opencv2/imgcodecs.hpp>

#include "gaussian_blur.h"
#include "gaussian_blur_cuda.h"
#include "splat_blur.h"
#include "splat_blur_cuda.h"

template <class Sum, class CudaSum, int Passes, class T>
cv::Mat blur(const cv::Mat_<cv::Vec<T, 3>>& image, double sigma, Shape shape, bool cuda) {
    double ms = 0;
    cv::Mat_<cv::Vec<T, 3>> result;
    if (cuda) {
#ifdef WITH_CUDA
        gaussian_blur_cuda<CudaSum, Passes>(image, result, sigma, shape, &ms);
#else
        CV_Error(cv::Error::StsNotImplemented, "built without CUDA");
#endif
    } else {
        const int64 start = cv::getTickCount();
        gaussian_blur<Sum, Passes>(image, result, sigma, shape);
        ms = (cv::getTickCount() - start) * 1000 / cv::getTickFrequency();
    }
    std::printf("%d x %d: %.2f ms\n", image.cols, image.rows, ms);
    return result;
}

template <int Passes>
cv::Mat blur_any(const cv::Mat& image, double sigma, Shape shape, bool cuda) {
    if (image.depth() == CV_8U) return blur<int, int, Passes, uchar>(image, sigma, shape, cuda);
    if (image.depth() == CV_16U)
        return blur<long long, long long, Passes, ushort>(image, sigma, shape, cuda);
    CV_Assert(image.depth() == CV_32F);
    return blur<double, SplitFloat, Passes, float>(image, sigma, shape, cuda);
}

template <class T>
cv::Mat splat(const cv::Mat_<cv::Vec<T, 3>>& image, const cv::Mat1f& sigma, Shape shape,
              bool cuda) {
    double ms = 0;
    cv::Mat_<cv::Vec<T, 3>> result;
    if (cuda) {
#ifdef WITH_CUDA
        splat_blur_cuda(image, sigma, result, shape, &ms);
#else
        CV_Error(cv::Error::StsNotImplemented, "built without CUDA");
#endif
    } else {
        const int64 start = cv::getTickCount();
        splat_blur(image, sigma, result, shape);
        ms = (cv::getTickCount() - start) * 1000 / cv::getTickFrequency();
    }
    std::printf("%d x %d, splat: %.2f ms\n", image.cols, image.rows, ms);
    return result;
}

// The sigma of a pixel is sigma * |depth - focus|.
cv::Mat splat_any(const cv::Mat& image, const std::string& depth_file, double focus, double sigma,
                  bool cuda, Shape shape) {
    const cv::Mat depth = cv::imread(depth_file, cv::IMREAD_GRAYSCALE | cv::IMREAD_ANYDEPTH);
    CV_Assert(depth.size() == image.size());
    const double white = depth.depth() == CV_8U ? 255 : depth.depth() == CV_16U ? 65535 : 1;
    cv::Mat1f sigmas;
    depth.convertTo(sigmas, CV_32F, 1 / white);
    sigmas = cv::abs(sigmas - focus) * sigma;
    if (image.depth() == CV_8U) return splat<uchar>(image, sigmas, shape, cuda);
    if (image.depth() == CV_16U) return splat<ushort>(image, sigmas, shape, cuda);
    return splat<float>(image, sigmas, shape, cuda);
}

int main(int argc, char** argv) {
    const cv::CommandLineParser args(argc, argv,
        "{@input  |    | input image}"
        "{@output |    | output image}"
        "{sigma   | 10 | standard deviation in pixels}"
        "{passes  | 3  | number of box blurs, 2 to 4}"
        "{spline  |    | a quadratic spline in place of three box blurs: more accurate}"
        "{depth   |    | gray image: splats, sigma is multiplied by |depth - focus|}"
        "{focus   | 0  | the depth that stays sharp, from 0 (black) to 1 (white)}"
        "{cuda    |    | use the GPU}");
    const cv::Mat image = cv::imread(args.get<std::string>("@input"),
                                     cv::IMREAD_COLOR | cv::IMREAD_ANYDEPTH);
    const double sigma = args.get<double>("sigma");
    const int passes = args.get<int>("passes");
    const Shape shape = args.has("spline") ? Shape::spline : Shape::boxes;
    const bool cuda = args.has("cuda");
    if (image.empty() || sigma < 0 || passes < 2 || passes > 4 ||
        (shape == Shape::spline && passes != 3)) {
        args.printMessage();
        return 1;
    }

    if (args.has("depth")) {
        const cv::Mat result = splat_any(image, args.get<std::string>("depth"),
                                         args.get<double>("focus"), sigma, cuda, shape);
        return cv::imwrite(args.get<std::string>("@output"), result) ? 0 : 1;
    }

    const cv::Mat result = passes == 2   ? blur_any<2>(image, sigma, shape, cuda)
                           : passes == 3 ? blur_any<3>(image, sigma, shape, cuda)
                                         : blur_any<4>(image, sigma, shape, cuda);
    return cv::imwrite(args.get<std::string>("@output"), result) ? 0 : 1;
}
