#include "defect_detector.hpp"
#include <opencv2/cudawarping.hpp>
#include <vector>
#include <cmath>
#include <iostream>
#include <iomanip>
#include <filesystem> 

using namespace cv;
using namespace std;
namespace fs = std::filesystem;

DefectDetector::DefectDetector(double h_install) : h_install(h_install) {
    // [CUDA限制适配] CUDA SeparableLinearFilter 最大支持 kernel size <= 32
    // 原本计划用 121，现在改为 31，配合 4x 下采样 (31*4 = 124) 来达到近似效果
    this->trend_kernel_size = 31; 
    // [调整] 稍微降低阈值，让缺陷的"底座"也能被算进去，增加Width数值
    this->height_threshold = 30.0; 
    
    // 初始化 CUDA 滤波器
    this->gaussian_filter = cv::cuda::createGaussianFilter(CV_32F, CV_32F, Size(trend_kernel_size, trend_kernel_size), 0);
    // 初始化 CUDA 形态学滤波器 (闭运算)
    // 对应 CPU: getStructuringElement(MORPH_ELLIPSE, Size(35, 35))
    // CUDA 暂时用矩形或自定义核，这里用矩形近似，Size(35,35)
    this->morph_filter = cv::cuda::createMorphologyFilter(MORPH_CLOSE, CV_8U, getStructuringElement(MORPH_RECT, Size(35, 35)));

    if (!fs::exists("visualization_output")) {
        fs::create_directory("visualization_output");
    }
}

json DefectDetector::predict(const Mat& depth_img_in) {
    json event_list = json::array();
    if (depth_img_in.empty()) return event_list;

    static int frame_counter = 0;
    frame_counter++;

    // 1. 上传到 GPU 并预处理
    // 假设输入是单通道或三通道
    // [修复] cuda::transpose 只支持 element size = 1/4/8 字节
    // 输入如果是 CV_16U (深度图常见格式, 2字节), transpose 会报错
    // 所以策略是: 先统一转成 float (4字节) 再处理
    
    cv::cuda::GpuMat d_in;
    d_in.upload(depth_img_in);
    
    cv::cuda::GpuMat d_float_in;
    if (depth_img_in.type() == CV_16U) {
        d_in.convertTo(d_float_in, CV_32F);
    } else if (depth_img_in.type() == CV_8U) {
        d_in.convertTo(d_float_in, CV_32F);
    } else if (depth_img_in.type() == CV_32F) {
        d_float_in = d_in;
    } else if (depth_img_in.channels() == 3) {
        cv::cuda::GpuMat d_gray;
        cv::cuda::cvtColor(d_in, d_gray, COLOR_BGR2GRAY);
        d_gray.convertTo(d_float_in, CV_32F);
    } else {
        // Fallback: 强制转 float
        d_in.convertTo(d_float_in, CV_32F);
    }

    // 2. 旋转 (Rotate 90 Clockwise)
    // 此时 d_float_in 是 CV_32F (4字节), transpose 支持
    cv::cuda::GpuMat d_r_dep;
    
    // Clockwise 90: Transpose -> Flip(1)
    cv::cuda::GpuMat d_t;
    cv::cuda::transpose(d_float_in, d_t);
    cv::cuda::flip(d_t, d_r_dep, 1);

    // 转浮点 (已经是浮点，直接引用)
    cv::cuda::GpuMat d_depth_f = d_r_dep;

    // 无效值填充 (GPU)
    // create mask: (r_dep == 0)
    cv::cuda::GpuMat d_invalid_mask;
    cv::cuda::compare(d_r_dep, Scalar(0), d_invalid_mask, CMP_EQ);
    d_depth_f.setTo(Scalar(h_install * 1000), d_invalid_mask);

    // 3. 差分计算 (GPU)
    cv::cuda::GpuMat d_height_map;
    // subtract(Scalar, d_depth_f) -> d_height_map
    // cuda::subtract 支持 (GpuMat, Scalar) 但不支持 (Scalar, GpuMat)?
    // 可以用 subtract(Scalar_Mat, GpuMat)
    cv::cuda::GpuMat d_install_mat(d_depth_f.size(), CV_32F, Scalar(h_install * 1000));
    cv::cuda::subtract(d_install_mat, d_depth_f, d_height_map);

    // [优化] 使用 CUDA 加速趋势面计算
    cv::cuda::GpuMat d_trend;
    
    // [GPU方案C-Modified] 下采样 + 小核高斯模糊 + 上采样 = 近似大核模糊
    // CUDA createGaussianFilter 最大只能支持 size=32，所以用 4x 下采样 (31*4 = 124 ~ 121)
    cv::cuda::GpuMat d_small, d_small_trend;
    
    // 1. 下采样 (Scale 0.25)
    cv::cuda::resize(d_height_map, d_small, Size(), 0.25, 0.25, INTER_AREA);
    
    // 2. 执行高斯模糊 (GPU, ksize=31)
    gaussian_filter->apply(d_small, d_small_trend);
    
    // 3. 上采样 (Scale 4.0, 恢复原尺寸)
    cv::cuda::resize(d_small_trend, d_trend, d_height_map.size(), 0, 0, INTER_LINEAR);
    
    // 4. 计算 Diff (GPU)
    cv::cuda::GpuMat d_diff_map;
    cv::cuda::subtract(d_height_map, d_trend, d_diff_map);
    
    // 5. 阈值分割 (GPU)
    cv::cuda::GpuMat d_pit_mask, d_bulge_mask, d_defect_mask;
    // Pit: diff < -thresh => thresh(diff, -thresh, BINARY_INV) ?? 
    // pit: diff < -30.  threshold(src, dst, -30, 255, THRESH_BINARY_INV) -> if src > -30 then 0 else 255. (Correct)
    cv::cuda::threshold(d_diff_map, d_pit_mask, -height_threshold, 255, THRESH_BINARY_INV);
    
    // Bulge: diff > 30.
    cv::cuda::threshold(d_diff_map, d_bulge_mask, height_threshold, 255, THRESH_BINARY);
    
    // Bitwise OR
    cv::cuda::bitwise_or(d_pit_mask, d_bulge_mask, d_defect_mask);
    
    // Convert to 8U for morphology
    d_defect_mask.convertTo(d_defect_mask, CV_8U);

    // 边缘剔除 (GPU绘制黑色矩形)
    int margin = d_defect_mask.cols * 0.18;
    // GPU画图比较麻烦，不如直接把 mask 的 ROI 设为 0
    // colRange(0, margin).setTo(0)
    d_defect_mask.colRange(0, margin).setTo(Scalar(0));
    d_defect_mask.colRange(d_defect_mask.cols - margin, d_defect_mask.cols).setTo(Scalar(0));

    // 形态学操作 (GPU)
    morph_filter->apply(d_defect_mask, d_defect_mask);

    // === 下载结果回 CPU ===
    // 我们需要: 
    // 1. defect_mask (用于 findContours)
    // 2. diff_map (用于 minMaxLoc)
    // 3. r_dep (仅在检测到缺陷时用于可视化，延迟下载)
    
    Mat defect_mask;
    d_defect_mask.download(defect_mask);
    
    // Mat diff_map;
    // d_diff_map.download(diff_map);
    
    // [优化] 延迟下载 r_dep 和生成可视化图
    // Mat r_dep;
    // d_r_dep.download(r_dep);

    // 5. 轮廓提取 (CPU)
    vector<vector<Point>> contours;
    findContours(defect_mask, contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);

    bool found_defect = false;
    
    // 临时存储缺陷信息，避免在循环中做可视化绘制
    struct DefectInfo {
        string type;
        Rect bound;
        double peak_deviation;
        double width_ratio;
        double area;
    };
    vector<DefectInfo> valid_defects;

    for (size_t i = 0; i < contours.size(); i++) {
        double area = contourArea(contours[i]);
        Rect bound = boundingRect(contours[i]);
        
        // 计算宽度占比
        double width_ratio = (double)bound.height / defect_mask.rows; 
        
        bool basic_pass = (area > 80) && (width_ratio > 0.015) && (width_ratio < 0.95);

        if (basic_pass) {
            // [优化] 使用 ROI 进行 minMaxLoc，避免全图 Mask 和全图扫描
            // [优化] 仅下载 ROI 区域 (大幅减少 PCIe 传输: 32位全图 -> 32位小块)
            Mat diff_roi;
            d_diff_map(bound).download(diff_roi);
            
            // 创建 ROI 对应的 mask
            Mat mask_roi = Mat::zeros(bound.size(), CV_8U);
            // 需要将轮廓点平移到 ROI 坐标系
            vector<Point> offset_contour;
            for(const auto& p : contours[i]) {
                offset_contour.push_back(p - bound.tl());
            }
            vector<vector<Point>> offset_contours = {offset_contour};
            drawContours(mask_roi, offset_contours, 0, Scalar(255), -1);
            
            double r_min, r_max;
            minMaxLoc(diff_roi, &r_min, &r_max, NULL, NULL, mask_roi);
            
            string type = (std::abs(r_min) > r_max) ? "pit" : "bulge";
            double peak_deviation = (type == "pit") ? std::abs(r_min) : r_max;

            // 深度熔断 (20cm)
            if (peak_deviation > 200.0) continue;

            // 录入数据
            json event;
            event["type"] = type;
            event["u"] = bound.x + bound.width / 2;
            event["v"] = bound.y + bound.height / 2;
            event["dev_mm"] = peak_deviation;
            event["area_px"] = area;
            event["w_ratio"] = width_ratio; 
            event_list.push_back(event);

            // 缓存缺陷信息用于后续可视化
            valid_defects.push_back({type, bound, peak_deviation, width_ratio, area});
            found_defect = true;
        }
    }
    
    // 保存图片 (仅当发现缺陷时才执行耗时的可视化操作)
    if (found_defect) {
        // [优化] 此时才下载 r_dep
        Mat r_dep;
        d_r_dep.download(r_dep);
        
        // 可视化底图 (竖直版)
        Mat vis_img_v;
        Mat norm_depth;
        normalize(r_dep, norm_depth, 0, 255, NORM_MINMAX, CV_8U);
        applyColorMap(norm_depth, vis_img_v, COLORMAP_JET); 
        
        // 绘制所有缺陷
        for (const auto& d : valid_defects) {
            Scalar color = (d.type == "pit") ? Scalar(0, 0, 255) : Scalar(0, 255, 0);
            rectangle(vis_img_v, d.bound, color, 3);
            
            string text = (d.type == "pit" ? "PIT " : "BULGE ") + to_string((int)d.peak_deviation) + "mm " + to_string((int)(d.width_ratio*100)) + "%";
            
            int baseline = 0;
            Size textSize = getTextSize(text, FONT_HERSHEY_SIMPLEX, 0.6, 2, &baseline);
            Point textOrg(d.bound.x, d.bound.y + textSize.height + 5);
            putText(vis_img_v, text, textOrg, FONT_HERSHEY_SIMPLEX, 0.6, Scalar(255, 255, 255), 2);
        }

        // [优化] 保存前将图片转回水平视角 (逆时针90度)
        Mat vis_img_h;
        rotate(vis_img_v, vis_img_h, ROTATE_90_COUNTERCLOCKWISE);

        string filename = "visualization_output/frame_" + to_string(frame_counter) + ".jpg";
        imwrite(filename, vis_img_h);
    }

    return event_list;
}

std::vector<json> DefectDetector::predictBatch(const std::vector<cv::Mat>& depth_imgs) {
    std::vector<json> results;
    results.reserve(depth_imgs.size());
    for (const auto& img : depth_imgs) {
        results.push_back(predict(img));
    }
    return results;
}
