// Building blocks of the CUDA versions.
#pragma once

#include <cuda_runtime.h>

#include "gaussian_blur.h"
#include "gaussian_blur_cuda.h"

// Four values, aligned: the GPU reads and writes them at once. w is not used.
template <class T>
struct alignas(4 * sizeof(T)) Pixel { T b, g, r, w; };

// Long rows and columns are cut into segments of so many pixels. Shorter segments give the GPU more
// threads, but more work to find the running sums at the start of each segment.
constexpr int kSegment = 128;

__device__ inline SplitFloat& operator+=(SplitFloat& a, SplitFloat b) {
    a.high += b.high;
    a.low += b.low;
    return a;
}
__device__ inline SplitFloat operator*(SplitFloat a, int f) { return {a.high * f, a.low * f}; }
__device__ inline double operator*(SplitFloat a, double f) { return (a.high + a.low / 256.0) * f; }
__device__ inline float operator*(SplitFloat a, float f) { return a.high * f + a.low * (f / 256); }

template <class Sum, class T>
__device__ Sum to_sum(T value) {
    if constexpr (std::is_same_v<Sum, SplitFloat>) {
        const float steps = floorf(value * 256);
        return {steps / 256, value * 256 - steps};
    } else {
        return Sum(value);
    }
}

template <class T>
__device__ T to_pixel(double value) {
    return T(std::is_integral_v<T> ? value + 0.5 : value);
}

// Adds up the taps for pixel i of a row or a column. Its pixels are stride apart in memory. Those
// before first and after the end count as zero.
template <class Sum, class In, int Passes>
__device__ Pixel<Sum> add_taps(const Pixel<In>* line, int stride, int length, int i, int first,
                               const Kernel<Passes>& kernel) {
    Pixel<Sum> s = {};
    for (const Tap& tap : kernel.taps) {
        const int from = i - tap.offset;
        const int value = from >= first && from < length ? tap.value : 0;
        const Pixel<In> p = line[size_t(min(max(from, first), length - 1)) * stride];
        s.b += to_sum<Sum>(p.b) * value;
        s.g += to_sum<Sum>(p.g) * value;
        s.r += to_sum<Sum>(p.r) * value;
    }
    return s;
}

// One step of the running sums, one per pass.
template <class Sum, int Passes>
__device__ Pixel<Sum> add_to_sums(Pixel<Sum> s, Pixel<Sum> (&sums)[Passes]) {
    for (Pixel<Sum>& sum : sums) {
        s.b = sum.b += s.b;
        s.g = sum.g += s.g;
        s.r = sum.r += s.r;
    }
    return s;
}

// Divides a sum by a power of two. Integers are rounded.
struct PowerOfTwo { int exponent = 0; float inverse = 1; };

template <class Out, class Sum>
__device__ Out divided(Sum sum, PowerOfTwo divisor) {
    if constexpr (std::is_integral_v<Sum>)
        return Out((sum + ((1ll << divisor.exponent) >> 1)) >> divisor.exponent);
    else
        return Out(sum * divisor.inverse);
}

// The first launch of a blur keeps the sums, divided by a power of two. The second one gets
// the scales and divides by the area of the kernel.
template <class Sum, class Out>
__device__ Pixel<Out> finish(Pixel<Sum> s, const double* scale_x, const double* scale_y, int x,
                             int y, PowerOfTwo divisor = {}) {
    if (!scale_x)
        return {divided<Out>(s.b, divisor), divided<Out>(s.g, divisor), divided<Out>(s.r, divisor),
                0};
    const double scale = scale_x[x] * scale_y[y];
    return {to_pixel<Out>(s.b * scale), to_pixel<Out>(s.g * scale), to_pixel<Out>(s.r * scale), 0};
}

// For segments that pass on their sums: block_sums[(segment * Passes + i) * width + x] is running
// sum number i at the end of a segment, if all sums were zero at its start. Replaces them by the
// true sums at the start of every segment. Over n steps without input, sum number i grows by
// C(n + j - 1, j) times sum number i - j, for every j from 1 to i. Integers may overflow on the
// way. They wrap around, and the final sums are right.
template <int Passes, class Sum>
__global__ void pass_on_sums(Pixel<Sum>* block_sums, int width, int num_segments) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width) return;
    long long growth[Passes] = {1};
    for (int j = 1; j < Passes; ++j) growth[j] = growth[j - 1] * (kSegment + j - 1) / j;

    Pixel<Sum> sums[Passes] = {};
    for (int segment = 0; segment < num_segments; ++segment) {
        for (int i = Passes - 1; i >= 0; --i) {
            Pixel<Sum>& stored = block_sums[(size_t(segment) * Passes + i) * width + x];
            Pixel<Sum> next = stored;
            stored = sums[i];
            for (int j = 0; j <= i; ++j) {
                next.b += Sum(growth[j]) * sums[i - j].b;
                next.g += Sum(growth[j]) * sums[i - j].g;
                next.r += Sum(growth[j]) * sums[i - j].r;
                next.w += Sum(growth[j]) * sums[i - j].w;
            }
            sums[i] = next;
        }
    }
}

inline int blocks(int threads, int size) { return (threads + size - 1) / size; }

inline void check(cudaError_t error) {
    if (error != cudaSuccess) CV_Error(cv::Error::GpuApiCallError, cudaGetErrorString(error));
}

template <class T>
struct DeviceArray {
    T* data = nullptr;
    size_t bytes;
    explicit DeviceArray(size_t size) : bytes(size * sizeof(T)) {
        check(cudaMalloc(reinterpret_cast<void**>(&data), bytes));
        check(cudaMemset(data, 0, bytes));  // The first access is slow: not in the timing.
    }
    DeviceArray(const void* host, size_t size) : DeviceArray(size) {
        check(cudaMemcpy(data, host, bytes, cudaMemcpyHostToDevice));
    }
    DeviceArray(const DeviceArray&) = delete;
    ~DeviceArray() { cudaFree(data); }
};
