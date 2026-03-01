#pragma once
#include <opencv2/opencv.hpp>
#include <opencv2/cudafilters.hpp>
#include <opencv2/cudaarithm.hpp>
#include <opencv2/cudaimgproc.hpp>
#include <opencv2/cudawarping.hpp>
#include "json.hpp"

using json = nlohmann::json;

class DefectDetector {
public:
    DefectDetector(double h_install);
    json predict(const cv::Mat& depth_img);
    std::vector<json> predictBatch(const std::vector<cv::Mat>& depth_imgs);

private:
    double h_install;
    int trend_kernel_size;   // 趋势面滤波核大小
    double height_threshold; // 高度差异阈值 (mm)
    
    // CUDA 滤波器 & 常用对象 (避免重复分配)
    cv::Ptr<cv::cuda::Filter> gaussian_filter;
    cv::Ptr<cv::cuda::Filter> morph_filter;
};
