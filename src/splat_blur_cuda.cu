#include "splat_blur_cuda.h"

#include <opencv2/imgproc.hpp>

#include "cuda_common.h"
#include "splat_kernel.h"

using Sum = unsigned long long;  // wraps around on the way, see splat_blur.h
using Sums = Pixel<Sum>;         // w is the weight here

__device__ void add(Sums& a, const Sums& b) {
    a = {a.b + b.b, a.g + b.g, a.r + b.r, a.w + b.w};
}

__device__ Sums times(const Sums& a, Sum f) { return {a.b * f, a.g * f, a.r * f, a.w * f}; }

// Adds the taps of every pixel to the buffer, which has a margin of reach pixels above and on the
// left.
template <class T>
__global__ void splat(const Pixel<T>* __restrict__ src, const float* __restrict__ sigma,
                      const SplatKernel* __restrict__ kernels, Sums* __restrict__ buffer, int width,
                      int height, int reach, double max_value) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const size_t position = size_t(y) * width + x;
    const Pixel<T> p = src[position];
    const SplatKernel& kernel = kernels[int(sigma[position] * kStepsPerPixel + 0.5f)];
    const int num_taps = kernel.num_taps;
    const double weight = kernel.weight, scale = weight / max_value;
    const auto to_sum = [](double v) { return Sum((long long)(v + 0.5)); };  // v may be negative
    const Sums value = {to_sum(p.b * scale), to_sum(p.g * scale), to_sum(p.r * scale),
                        to_sum(weight)};
    for (int i = 0; i < num_taps; ++i) {
        const Tap ty = kernel.taps[i];
        if (y + ty.offset >= height) break;
        Sums* line = buffer + size_t(y + ty.offset + reach) * (width + reach) + x + reach;
        const Sums scaled = times(value, Sum((long long)(ty.value)));
        for (int j = 0; j < num_taps; ++j) {
            const Tap tx = kernel.taps[j];
            if (x + tx.offset >= width) break;
            const Sums s = times(scaled, Sum((long long)(tx.value)));
            Sums* point = line + tx.offset;
            atomicAdd(&point->b, s.b);
            atomicAdd(&point->g, s.g);
            atomicAdd(&point->r, s.r);
            atomicAdd(&point->w, s.w);
        }
    }
}

// ---- Three running sums down the columns, as in gaussian_blur_cuda.cu ---------------------

__device__ Sums add_to_three(Sums s, Sums (&sums)[3]) {
    for (Sums& sum : sums) {
        add(sum, s);
        s = sum;
    }
    return s;
}

// 1. The sums at the end of every segment, if they were zero at its start.
__global__ void sum_segments(const Sums* __restrict__ src, Sums* __restrict__ segment_sums,
                             int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width) return;
    const int begin = blockIdx.y * kSegment, end = min(begin + kSegment, height);
    Sums sums[3] = {};
    for (int y = begin; y < end; ++y) add_to_three(src[size_t(y) * width + x], sums);
    for (int i = 0; i < 3; ++i) segment_sums[(size_t(blockIdx.y) * 3 + i) * width + x] = sums[i];
}

// 2. pass_on_sums in cuda_common.h replaces them by the true sums at the start of every segment.

__device__ void write(Sums& out, const Sums& s, double) { out = s; }

template <class T>
__device__ void write(Pixel<T>& out, const Sums& s, double max_value) {
    const double scale = max_value / double((long long)(s.w));
    const auto value = [=](Sum sum) {
        return T(double((long long)(sum)) * scale + (std::is_integral_v<T> ? 0.5 : 0));
    };
    out = {value(s.b), value(s.g), value(s.r), 0};
}

// 3. The sums themselves. Writes the transposed image without the margin above.
template <class Out>
__global__ void integrate(const Sums* __restrict__ src, const Sums* __restrict__ segment_sums,
                          Out* __restrict__ dst, int width, int height, int margin,
                          double max_value) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width) return;
    const int begin = blockIdx.y * kSegment, end = min(begin + kSegment, height);
    Sums sums[3];
    for (int i = 0; i < 3; ++i) sums[i] = segment_sums[(size_t(blockIdx.y) * 3 + i) * width + x];
    for (int y = begin; y < end; ++y) {
        const Sums s = add_to_three(src[size_t(y) * width + x], sums);
        if (y >= margin) write(dst[size_t(x) * (height - margin) + y - margin], s, max_value);
    }
}

template <class Out>
static void integrate_columns(const Sums* src, Sums* segment_sums, Out* dst, int width, int height,
                              int margin, double max_value) {
    const dim3 grid(blocks(width, 128), blocks(height, kSegment));
    sum_segments<<<grid, 128>>>(src, segment_sums, width, height);
    pass_on_sums<3><<<grid.x, 128>>>(segment_sums, width, grid.y);
    integrate<<<grid, 128>>>(src, segment_sums, dst, width, height, margin, max_value);
}

// -------------------------------------------------------------------------------------------

template <class T>
void splat_blur_cuda(const cv::Mat_<cv::Vec<T, 3>>& src, const cv::Mat1f& sigma,
                     cv::Mat_<cv::Vec<T, 3>>& dst, Shape shape, double* milliseconds) {
    CV_Assert(!src.empty() && src.size() == sigma.size());
    const std::vector<SplatKernel> kernel_table = make_splat_kernels(sigma, shape);
    const int reach = largest_radius(kernel_table);
    const int width = src.cols, height = src.rows, wide = width + reach, tall = height + reach;
    const double max_value = largest_value<T>(src);

    cv::Mat padded;
    cv::cvtColor(src, padded, cv::COLOR_BGR2BGRA);
    const cv::Mat1f sigmas = sigma.isContinuous() ? sigma : cv::Mat1f(sigma.clone());
    const DeviceArray<Pixel<T>> image(padded.data, src.total()), result(src.total());
    const DeviceArray<float> sigma_map(sigmas.data, sigmas.total());
    const DeviceArray<SplatKernel> kernels(kernel_table.data(), kernel_table.size());
    const DeviceArray<Sums> buffer(size_t(wide) * tall), between(size_t(wide) * height);
    const DeviceArray<Sums> segment_sums(3 * std::max(size_t(blocks(tall, kSegment)) * wide,
                                                      size_t(blocks(wide, kSegment)) * height));
    check(cudaDeviceSynchronize());
    const int64 begin = cv::getTickCount();

    check(cudaMemsetAsync(buffer.data, 0, buffer.bytes));
    splat<<<dim3(blocks(width, 16), blocks(height, 8)), dim3(16, 8)>>>(
        image.data, sigma_map.data, kernels.data, buffer.data, width, height, reach, max_value);
    integrate_columns(buffer.data, segment_sums.data, between.data, wide, tall, reach, max_value);
    integrate_columns(between.data, segment_sums.data, result.data, height, wide, reach, max_value);

    check(cudaDeviceSynchronize());
    if (milliseconds) *milliseconds = (cv::getTickCount() - begin) * 1000 / cv::getTickFrequency();

    check(cudaMemcpy(padded.data, result.data, result.bytes, cudaMemcpyDeviceToHost));
    cv::cvtColor(padded, dst, cv::COLOR_BGRA2BGR);
}

#define INSTANTIATE(T)                                                                          \
    template void splat_blur_cuda(const cv::Mat_<cv::Vec<T, 3>>&, const cv::Mat1f&,             \
                                  cv::Mat_<cv::Vec<T, 3>>&, Shape, double*);
INSTANTIATE(uchar)
INSTANTIATE(ushort)
INSTANTIATE(float)
