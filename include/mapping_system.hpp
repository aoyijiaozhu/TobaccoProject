#pragma once
#include <opencv2/opencv.hpp>
#include <vector>
#include <string>
#include "json.hpp" // 引用你的 include/json.hpp

// 使用 nlohmann json 库的命名空间别名
using json = nlohmann::json;

struct SystemConfig {
    double install_height;
    double speed;
    double fps;
    double fx, fy, cx, cy;
    int step;
    double min_h, max_h;
    double rho;
};

class MappingSystem {
public:
    // 构造函数接收 config.json 的路径
    MappingSystem(const std::string& config_path);

    // 处理单帧深度图
    void process_frame(const cv::Mat& depth_img_16u);

    // 获取结果的接口
    double get_total_volume_m3() const;
    double get_total_mass_kg() const;
    double get_estimated_length_m() const;
    double get_max_width_m() const;

private:
    SystemConfig config;
    
    // 累计状态变量
    double total_volume_m3 = 0.0;
    double current_max_width_mm = 0.0;
    double total_length_m = 0.0;

    // 辅助函数：计算单帧截面面积和宽度
    double calculate_slice_area_and_width(const cv::Mat& depth_img, double& width_mm);
    
    // 核心算法："W"形截面过滤，去除容器壁
    cv::Mat filter_walls_and_get_material(const cv::Mat& height_map);
};