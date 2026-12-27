#include "gaussian_blur_cuda.h"

#include <opencv2/imgproc.hpp>

#include "cuda_common.h"

// All methods blur the lines in one direction and write the transposed image. Two calls blur rows
// and columns and turn the image back.

// ---- One warp per row ---------------------------------------------------------------------

template <class T>
__device__ T from_lane_before(T value, int distance) {
    return __shfl_up_sync(~0u, value, distance);
}
__device__ SplitFloat from_lane_before(SplitFloat value, int distance) {
    return {from_lane_before(value.high, distance), from_lane_before(value.low, distance)};
}

template <class T>
__device__ T from_last_lane(T value) {
    return __shfl_sync(~0u, value, 31);
}
__device__ SplitFloat from_last_lane(SplitFloat value) {
    return {from_last_lane(value.high), from_last_lane(value.low)};
}

// The running sum over the 32 threads of a warp. previous is the sum of everything before them.
template <class T>
__device__ T running_sum(T value, T& previous) {
    const int lane = threadIdx.x % 32;
#pragma unroll
    for (int distance = 1; distance < 32; distance *= 2) {
        const T before = from_lane_before(value, distance);
        if (lane >= distance) value += before;
    }
    value += previous;
    previous = from_last_lane(value);
    return value;
}

// Every warp goes along a row, 32 pixels at a time. A row can be cut into segments: then the warp
// starts early enough to have the right sums at the start of its segment.
template <int Passes, class Sum, class In, class Out>
__global__ void blur_rows(const Pixel<In>* __restrict__ src, Pixel<Out>* __restrict__ dst,
                          int width, int height, int segment, Kernel<Passes> kernel,
                          PowerOfTwo divisor, const double* scale_x, const double* scale_y) {
    const int y = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (y >= height) return;
    const int begin = blockIdx.y * segment, end = min(begin + segment, width);
    const int left = max(begin - kernel.radius, 0);  // the first pixel that matters
    const int warm_up = (begin - left + kernel.radius + 31) / 32 * 32;

    Pixel<Sum> sums[Passes] = {};
    for (int x = begin - warm_up + threadIdx.x % 32; x < end + 31; x += 32) {
        Pixel<Sum> s = add_taps<Sum>(src + size_t(y) * width, 1, width, x, left, kernel);
#pragma unroll  // Otherwise the compiler may keep the sums in memory: up to six times slower.
        for (int i = 0; i < Passes; ++i) {
            s.b = running_sum(s.b, sums[i].b);
            s.g = running_sum(s.g, sums[i].g);
            s.r = running_sum(s.r, sums[i].r);
        }
        if (x >= begin && x < end)
            dst[size_t(x) * height + y] = finish<Sum, Out>(s, scale_x, scale_y, x, y, divisor);
    }
}

// ---- One thread per segment of a column, with a warm-up -----------------------------------

template <int Passes, class Sum, class In, class Out>
__global__ void blur_columns(const Pixel<In>* __restrict__ src, Pixel<Out>* __restrict__ dst,
                             int width, int height, Kernel<Passes> kernel, PowerOfTwo divisor,
                             const double* scale_x, const double* scale_y) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width) return;
    const int begin = blockIdx.y * kSegment, end = min(begin + kSegment, height);
    const int top = max(begin - kernel.radius, 0);  // the first pixel that matters

    Pixel<Sum> sums[Passes] = {};
    for (int y = top - kernel.radius; y < end; ++y) {
        const Pixel<Sum> s =
            add_to_sums(add_taps<Sum>(src + x, width, height, y, top, kernel), sums);
        if (y >= begin)
            dst[size_t(x) * height + y] = finish<Sum, Out>(s, scale_x, scale_y, x, y, divisor);
    }
}

// ---- The same with sums that are passed on ------------------------------------------------

// Here the segments cover the rows from -radius on.

// 1. The sums at the end of every segment, if they were zero at its start.
template <int Passes, class Sum, class In>
__global__ void sum_segments(const Pixel<In>* __restrict__ src, Pixel<Sum>* __restrict__ block_sums,
                             int width, int height, Kernel<Passes> kernel) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width) return;
    const int begin = blockIdx.y * kSegment - kernel.radius;
    Pixel<Sum> sums[Passes] = {};
    for (int y = begin; y < begin + kSegment; ++y)
        add_to_sums(add_taps<Sum>(src + x, width, height, y, 0, kernel), sums);
    for (int i = 0; i < Passes; ++i)
        block_sums[(size_t(blockIdx.y) * Passes + i) * width + x] = sums[i];
}

// 2. pass_on_sums in cuda_common.h replaces them by the true sums at the start of every segment.

// 3. The blur itself.
template <int Passes, class Sum, class In, class Out>
__global__ void blur_segments(const Pixel<In>* __restrict__ src, Pixel<Out>* __restrict__ dst,
                              const Pixel<Sum>* __restrict__ block_sums, int width, int height,
                              Kernel<Passes> kernel, PowerOfTwo divisor, const double* scale_x,
                              const double* scale_y) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width) return;
    const int begin = blockIdx.y * kSegment - kernel.radius, end = min(begin + kSegment, height);
    Pixel<Sum> sums[Passes];
    for (int i = 0; i < Passes; ++i)
        sums[i] = block_sums[(size_t(blockIdx.y) * Passes + i) * width + x];
    for (int y = begin; y < end; ++y) {
        const Pixel<Sum> s =
            add_to_sums(add_taps<Sum>(src + x, width, height, y, 0, kernel), sums);
        if (y >= 0)
            dst[size_t(x) * height + y] = finish<Sum, Out>(s, scale_x, scale_y, x, y, divisor);
    }
}

// -------------------------------------------------------------------------------------------

// Whether the sums stay accurate when they are passed on from segment to segment.
template <class Sum>
constexpr bool kCanCarry = std::is_integral_v<Sum> || std::is_same_v<Sum, double>;

// Blurs in one direction, with memory for the sums that are passed on.
template <class Sum>
struct LineBlur {
    Scan scan;
    int num_segments;
    DeviceArray<Pixel<Sum>> block_sums;

    LineBlur(Scan scan, int width, int height, int radius, int passes)
        : scan(scan),
          num_segments(blocks(scan == Scan::carry ? height + radius : height, kSegment)),
          block_sums(scan == Scan::carry ? size_t(num_segments) * passes * width : 1) {}

    template <int Passes, class In, class Out>
    void run(const Pixel<In>* src, Pixel<Out>* dst, int width, int height,
             const Kernel<Passes>& kernel, PowerOfTwo divisor, const double* scale_x,
             const double* scale_y) const {
        const dim3 grid(blocks(width, 128), num_segments);
        if (scan == Scan::warp) {
            // Integers need no segments. With floats they keep the rounding errors small.
            const int segment = std::is_integral_v<Sum> ? width : kSegment;
            blur_rows<Passes, Sum><<<dim3(blocks(height, 4), blocks(width, segment)), 128>>>(
                src, dst, width, height, segment, kernel, divisor, scale_x, scale_y);
        } else if (scan == Scan::warm_up) {
            blur_columns<Passes, Sum><<<grid, 128>>>(src, dst, width, height, kernel, divisor,
                                                     scale_x, scale_y);
        } else if constexpr (kCanCarry<Sum>) {
            sum_segments<<<grid, 128>>>(src, block_sums.data, width, height, kernel);
            pass_on_sums<Passes><<<grid.x, 128>>>(block_sums.data, width, num_segments);
            blur_segments<<<grid, 128>>>(src, dst, block_sums.data, width, height, kernel, divisor,
                                         scale_x, scale_y);
        }
    }
};

template <class Sum, int Passes, class T>
void gaussian_blur_cuda(const cv::Mat_<cv::Vec<T, 3>>& src, cv::Mat_<cv::Vec<T, 3>>& dst,
                        double sigma, Shape shape, double* milliseconds, Scan scan) {
    using Between = std::conditional_t<std::is_integral_v<T>, int, float>;  // between the calls
    CV_Assert(sigma >= 0 && !src.empty() && (sums_fit<Sum, Passes, T>(sigma, shape)));
    CV_Assert(shape == Shape::boxes || Passes == 3);
    CV_Assert(scan != Scan::carry || kCanCarry<Sum>);

    const int width = src.cols, height = src.rows;
    const Kernel<Passes> kernel = make_kernel<Passes>(sigma, shape);
    std::vector<double> scale_x = border_scale<Passes, 1>(kernel, width);
    const std::vector<double> scale_y = border_scale<Passes, 1>(kernel, height);

    // The image between the calls is divided by a power of two. Float images: the sums get back to
    // the size of the pixels. Integers: the smallest one for which they fit an int.
    const double area = kernel_area(kernel);
    const int shift = std::is_integral_v<T>
                          ? std::max(std::ilogb(std::numeric_limits<T>::max() * area) - 30, 0)
                          : int(std::round(std::log2(area)));
    const PowerOfTwo divisor = {shift, float(std::ldexp(1, -shift))};
    for (double& scale : scale_x) scale = std::ldexp(scale, shift);

    cv::Mat padded;
    cv::cvtColor(src, padded, cv::COLOR_BGR2BGRA);
    const size_t size = src.total();
    const DeviceArray<Pixel<T>> image(padded.data, size), result(size);
    const DeviceArray<Pixel<Between>> between(size);
    const DeviceArray<double> scales_x(scale_x.data(), width), scales_y(scale_y.data(), height);

    // Measured on an RTX A6000: double is so slow that the additional work of the warps does not
    // pay off.
    if (scan == Scan::fastest)
        scan = !std::is_same_v<Sum, double> ? Scan::warp
               : 2 * kernel.radius > 120    ? Scan::carry
                                            : Scan::warm_up;
    const LineBlur<Sum> first(scan, width, height, kernel.radius, Passes);
    const LineBlur<RowSum<Sum>> second(scan, height, width, kernel.radius, Passes);

    check(cudaDeviceSynchronize());
    const int64 begin = cv::getTickCount();

    first.run(image.data, between.data, width, height, kernel, divisor, nullptr, nullptr);
    second.run(between.data, result.data, height, width, kernel, divisor, scales_y.data,
               scales_x.data);

    check(cudaDeviceSynchronize());
    if (milliseconds) *milliseconds = (cv::getTickCount() - begin) * 1000 / cv::getTickFrequency();

    check(cudaMemcpy(padded.data, result.data, result.bytes, cudaMemcpyDeviceToHost));
    cv::cvtColor(padded, dst, cv::COLOR_BGRA2BGR);
}

#define INSTANTIATE(Sum, Passes, T)                                                      \
    template void gaussian_blur_cuda<Sum, Passes>(const cv::Mat_<cv::Vec<T, 3>>&,        \
                                                  cv::Mat_<cv::Vec<T, 3>>&, double, Shape,   \
                                                  double*, Scan);
#define INSTANTIATE_ALL(Passes)            \
    INSTANTIATE(int, Passes, uchar)        \
    INSTANTIATE(long long, Passes, ushort) \
    INSTANTIATE(float, Passes, float)      \
    INSTANTIATE(SplitFloat, Passes, float) \
    INSTANTIATE(double, Passes, float)
INSTANTIATE_ALL(2)
INSTANTIATE_ALL(3)
INSTANTIATE_ALL(4)
