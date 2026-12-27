#include <npp.h>

#include <opencv2/imgproc.hpp>

#include "cuda_common.h"
#include "known_methods.h"

constexpr int kPasses = 3;

// What all methods need: the image on the GPU, the kernel and the scales for the borders.
struct Setup {
    int width, height;
    std::array<int, kPasses> widths;
    Kernel<kPasses> kernel;
    cv::Mat padded;
    DeviceArray<Pixel<uchar>> image, result;
    DeviceArray<double> scale_x, scale_y;
    int64 start;

    static cv::Mat pad(const cv::Mat3b& src) {
        cv::Mat padded;
        cv::cvtColor(src, padded, cv::COLOR_BGR2BGRA);
        return padded;
    }
    Setup(const cv::Mat3b& src, double sigma)
        : width(src.cols), height(src.rows), widths(box_widths<kPasses>(sigma)),
          kernel(make_kernel<kPasses>(make_taps<kPasses>(widths))), padded(pad(src)),
          image(padded.data, src.total()), result(src.total()),
          scale_x(border_scale<kPasses, 1>(kernel, width).data(), width),
          scale_y(border_scale<kPasses, 1>(kernel, height).data(), height) {
        CV_Assert((sums_fit<int, kPasses, uchar>(sigma)));
    }
    void begin() {
        check(cudaDeviceSynchronize());
        start = cv::getTickCount();
    }
    void end(cv::Mat3b& dst, double* milliseconds) {
        check(cudaDeviceSynchronize());
        *milliseconds = (cv::getTickCount() - start) * 1000 / cv::getTickFrequency();
        check(cudaMemcpy(padded.data, result.data, result.bytes, cudaMemcpyDeviceToHost));
        cv::cvtColor(padded, dst, cv::COLOR_BGRA2BGR);
    }
};

// ---- One launch per box and direction -----------------------------------------------------

// A line starts at src[line * line_step] and goes on in steps of step.
template <class Sum>
__global__ void box_lines(const Pixel<Sum>* __restrict__ src, Pixel<Sum>* __restrict__ dst,
                          int lines, size_t line_step, int length, size_t step, int radius) {
    const int line = blockIdx.x * blockDim.x + threadIdx.x;
    if (line >= lines) return;
    src += line * line_step;
    dst += line * line_step;

    Pixel<Sum> sum = {};
    for (int i = -radius; i < length; ++i) {
        if (i + radius < length) {
            const Pixel<Sum> p = src[(i + radius) * step];
            sum = {sum.b + p.b, sum.g + p.g, sum.r + p.r, 0};
        }
        if (i - radius - 1 >= 0) {
            const Pixel<Sum> p = src[(i - radius - 1) * step];
            sum = {sum.b - p.b, sum.g - p.g, sum.r - p.r, 0};
        }
        if (i >= 0) dst[i * step] = sum;
    }
}

// Copies the image. In one of the images the lines are longer: src and dst point to the first
// pixel inside.
template <class In, class Out>
__global__ void copy_image(const Pixel<In>* src, size_t src_step, Pixel<Out>* dst, size_t dst_step,
                           int width, int height, const double* scale_x, const double* scale_y) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    dst[y * dst_step + x] = finish<In, Out>(src[y * src_step + x], scale_x, scale_y, x, y);
}

void separate_launches_cuda(const cv::Mat3b& src, cv::Mat3b& dst, double sigma,
                            double* milliseconds) {
    Setup s(src, sigma);
    const int margin = s.kernel.radius;  // for the light that leaves the image and comes back
    const int width = s.width + 2 * margin, height = s.height + 2 * margin;
    const DeviceArray<Pixel<int>> a(size_t(s.width) * height), b(size_t(s.width) * height);
    const DeviceArray<Pixel<long long>> c(size_t(width) * s.height), d(size_t(width) * s.height);
    Pixel<int>*columns = a.data, *next_columns = b.data;
    Pixel<long long>*rows = c.data, *next_rows = d.data;
    const size_t w = s.width;
    const dim3 grid(blocks(s.width, 16), blocks(s.height, 8)), block(16, 8);

    s.begin();
    check(cudaMemsetAsync(columns, 0, a.bytes));
    check(cudaMemsetAsync(rows, 0, c.bytes));
    copy_image<<<grid, block>>>(s.image.data, w, columns + margin * w, w, s.width, s.height,
                                nullptr, nullptr);
    for (int box : s.widths) {
        box_lines<<<blocks(s.width, 128), 128>>>(columns, next_columns, s.width, 1, height, w,
                                                 box / 2);
        std::swap(columns, next_columns);
    }
    copy_image<<<grid, block>>>(columns + margin * w, w, rows + margin, width, s.width, s.height,
                                nullptr, nullptr);
    for (int box : s.widths) {
        box_lines<<<blocks(s.height, 128), 128>>>(rows, next_rows, s.height, width, width, 1,
                                                  box / 2);
        std::swap(rows, next_rows);
    }
    copy_image<<<grid, block>>>(rows + margin, width, s.result.data, w, s.width, s.height,
                                s.scale_x.data, s.scale_y.data);
    s.end(dst, milliseconds);
}

// ---- Ordinary convolution -----------------------------------------------------------------

template <class In, class Out>
__global__ void convolve(const Pixel<In>* __restrict__ src, Pixel<Out>* __restrict__ dst,
                         int width, int height, int step_x, int step_y,
                         const float* __restrict__ weights, int radius, const double* scale_x,
                         const double* scale_y) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    Pixel<float> sum = {};
    const int position = step_x ? x : y, size = step_x ? width : height;
    for (int i = max(-radius, -position); i <= min(radius, size - 1 - position); ++i) {
        const Pixel<In> p = src[size_t(y + i * step_y) * width + x + i * step_x];
        const float w = weights[i + radius];
        sum = {sum.b + w * p.b, sum.g + w * p.g, sum.r + w * p.r, 0};
    }
    dst[size_t(y) * width + x] = finish<float, Out>(sum, scale_x, scale_y, x, y);
}

void convolution_cuda(const cv::Mat3b& src, cv::Mat3b& dst, double sigma, double* milliseconds) {
    Setup s(src, sigma);
    const int r = s.kernel.radius;
    std::vector<double> kernel = {1};
    for (int w : s.widths) {
        std::vector<double> next(kernel.size() + w - 1);
        for (size_t i = 0; i < kernel.size(); ++i)
            for (int j = 0; j < w; ++j) next[i + j] += kernel[i];
        kernel = next;
    }
    const std::vector<float> float_kernel(kernel.begin(), kernel.end());
    const DeviceArray<float> weights(float_kernel.data(), float_kernel.size());
    const DeviceArray<Pixel<float>> between(src.total());
    const dim3 grid(blocks(s.width, 32), blocks(s.height, 8)), block(32, 8);

    s.begin();
    convolve<<<grid, block>>>(s.image.data, between.data, s.width, s.height, 0, 1, weights.data, r,
                              nullptr, nullptr);
    convolve<<<grid, block>>>(between.data, s.result.data, s.width, s.height, 1, 0, weights.data,
                              r, s.scale_x.data, s.scale_y.data);
    s.end(dst, milliseconds);
}

// ---- NPP ----------------------------------------------------------------------------------

NppStreamContext npp_context() {
    NppStreamContext context = {};
    cudaDeviceProp device;
    check(cudaGetDevice(&context.nCudaDeviceId));
    check(cudaGetDeviceProperties(&device, context.nCudaDeviceId));
    context.nMultiProcessorCount = device.multiProcessorCount;
    context.nMaxThreadsPerMultiProcessor = device.maxThreadsPerMultiProcessor;
    context.nMaxThreadsPerBlock = device.maxThreadsPerBlock;
    context.nSharedMemPerBlock = device.sharedMemPerBlock;
    context.nCudaDevAttrComputeCapabilityMajor = device.major;
    context.nCudaDevAttrComputeCapabilityMinor = device.minor;
    return context;
}

// The function for the pixel type T.
template <class T, class F8, class F16, class F32>
auto select(F8 for_uint8, F16 for_uint16, F32 for_float) {
    if constexpr (std::is_same_v<T, uchar>) return for_uint8;
    else if constexpr (std::is_same_v<T, ushort>) return for_uint16;
    else return for_float;
}

// Calls filter(from, step, size, offset, to, step, size) count times and times it.
template <class T, class Filter>
void run_npp(const cv::Mat_<cv::Vec<T, 3>>& src, cv::Mat_<cv::Vec<T, 3>>& dst, int count,
             double* milliseconds, Filter filter) {
    CV_Assert(src.isContinuous());
    const DeviceArray<T> a(src.data, src.total() * 3), b(src.total() * 3);
    const NppiSize size = {src.cols, src.rows};
    const int step = int(src.cols * sizeof(cv::Vec<T, 3>));
    T *from = a.data, *to = b.data;

    check(cudaDeviceSynchronize());
    const int64 start = cv::getTickCount();
    for (int i = 0; i < count; ++i) {
        CV_Assert(filter(i, from, step, size, NppiPoint{0, 0}, to, step, size) >= NPP_SUCCESS);
        std::swap(from, to);
    }
    check(cudaDeviceSynchronize());
    *milliseconds = (cv::getTickCount() - start) * 1000 / cv::getTickFrequency();
    dst.create(src.size());
    check(cudaMemcpy(dst.data, from, a.bytes, cudaMemcpyDeviceToHost));
}

template <class T>
void npp_boxes_cuda(const cv::Mat_<cv::Vec<T, 3>>& src, cv::Mat_<cv::Vec<T, 3>>& dst, double sigma,
                    double* milliseconds) {
    const auto box = select<T>(nppiFilterBoxBorder_8u_C3R_Ctx, nppiFilterBoxBorder_16u_C3R_Ctx,
                               nppiFilterBoxBorder_32f_C3R_Ctx);
    const auto widths = box_widths<kPasses>(sigma);
    const NppStreamContext context = npp_context();
    // Rows and columns on their own: for a square the time grows with the area.
    run_npp(src, dst, 2 * kPasses, milliseconds, [&](int i, auto... images) {
        const int w = widths[i / 2];
        const NppiSize mask = i % 2 ? NppiSize{1, w} : NppiSize{w, 1};
        return box(images..., mask, NppiPoint{mask.width / 2, mask.height / 2},
                   NPP_BORDER_REPLICATE, context);
    });
}

template <class T>
void npp_gauss_cuda(const cv::Mat_<cv::Vec<T, 3>>& src, cv::Mat_<cv::Vec<T, 3>>& dst, double sigma,
                    double* milliseconds) {
    const auto gauss = select<T>(nppiFilterGaussAdvancedBorder_8u_C3R_Ctx,
                                 nppiFilterGaussAdvancedBorder_16u_C3R_Ctx,
                                 nppiFilterGaussAdvancedBorder_32f_C3R_Ctx);
    const int taps = cvRound(sigma * (std::is_same_v<T, uchar> ? 6 : 8) + 1) | 1;
    const DeviceArray<float> kernel(cv::getGaussianKernel(taps, sigma, CV_32F).data, taps);
    const NppStreamContext context = npp_context();
    run_npp(src, dst, 1, milliseconds, [&](int, auto... images) {
        return gauss(images..., taps, kernel.data, NPP_BORDER_REPLICATE, context);
    });
}

#define INSTANTIATE_NPP(T)                                                                        \
    template void npp_boxes_cuda(const cv::Mat_<cv::Vec<T, 3>>&, cv::Mat_<cv::Vec<T, 3>>&, double, \
                                 double*);                                                        \
    template void npp_gauss_cuda(const cv::Mat_<cv::Vec<T, 3>>&, cv::Mat_<cv::Vec<T, 3>>&, double, \
                                 double*);
INSTANTIATE_NPP(uchar)
INSTANTIATE_NPP(ushort)
INSTANTIATE_NPP(float)
