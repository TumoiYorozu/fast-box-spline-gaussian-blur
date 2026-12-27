// Gaussian blur by splatting on the GPU. Needs no CUDA headers.
#pragma once

#include <opencv2/core.hpp>

#include "box_kernel.h"

// The same blur as splat_blur in splat_blur.h, for T = uchar, ushort and float.
//
//   milliseconds  if given, receives the time without allocation and transfers
template <class T>
void splat_blur_cuda(const cv::Mat_<cv::Vec<T, 3>>& src, const cv::Mat1f& sigma,
                     cv::Mat_<cv::Vec<T, 3>>& dst, Shape shape = Shape::spline,
                     double* milliseconds = nullptr);
