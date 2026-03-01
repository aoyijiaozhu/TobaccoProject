#include "mapping_system.hpp"
#include <fstream>
#include <iostream>

using namespace cv;
using namespace std;

MappingSystem::MappingSystem(const string& config_path) {
    // 1. 读取 JSON 配置文件
    ifstream f(config_path);
    if (!f.is_open()) {
        cerr << "Error: Could not open config file: " << config_path << endl;
        // 默认兜底参数
        config = {3000.0, 0.132, 5.0, 1000.0, 1000.0, 320.0, 240.0, 3, 10.0, 2000.0, 150.0};
        return;
    }

    try {
        json data = json::parse(f);
        
        // 解析 System 参数
        auto& sys = data["system"];
        config.install_height = sys.value("install_height_mm", 3000.0);
        config.speed = sys.value("belt_speed_m_s", 0.132);
        config.fps = sys.value("fps", 5.0);
        config.step = sys.value("process_step", 3);
        config.min_h = sys.value("min_valid_height_mm", 10.0);
        config.max_h = sys.value("max_valid_height_mm", 2000.0);
        config.rho = sys.value("material_rho", 150.0);

        // 解析 Camera 参数
        auto& cam = data["camera"];
        config.fx = cam.value("fx", 1000.0);
        config.fy = cam.value("fy", 1000.0);
        config.cx = cam.value("cx", 320.0);
        config.cy = cam.value("cy", 240.0);

        cout << "Config loaded successfully. Step=" << config.step << endl;
    } catch (const exception& e) {
        cerr << "JSON Parse Error: " << e.what() << endl;
    }
}

void MappingSystem::process_frame(const Mat& depth_img_16u) {
    if (depth_img_16u.empty()) return;

    // 计算这一帧代表的物理长度 (根据步长)
    // Distance = Speed * (Step / FPS)
    double delta_dist_m = config.speed * ((double)config.step / config.fps);
    total_length_m += delta_dist_m;

    double frame_width_mm = 0.0;
    
    // 计算这一帧的平均截面面积 (m^2)
    double slice_area_m2 = calculate_slice_area_and_width(depth_img_16u, frame_width_mm);

    // 累加体积: Area * Length
    double delta_vol = slice_area_m2 * delta_dist_m;
    total_volume_m3 += delta_vol;

    if (frame_width_mm > current_max_width_mm) {
        current_max_width_mm = frame_width_mm;
    }
}

double MappingSystem::calculate_slice_area_and_width(const Mat& depth_img, double& width_mm) {
    // =========================================================
    // [防线 1] 预处理去噪 (中值滤波)
    // =========================================================
    // 深度图常有随机噪点，中值滤波能很好地去除孤立噪点且不模糊边缘
    Mat depth_clean;
    medianBlur(depth_img, depth_clean, 3); // 核大小 3x3 或 5x5

    // =========================================================
    // [防线 2] 生成高度图 & 阈值过滤
    // =========================================================
    Mat height_map;
    depth_clean.convertTo(height_map, CV_32F);
    
    // 计算高度: Height = Install_Z - Depth
    height_map = Scalar(config.install_height) - height_map;

    // 过滤 1: 去除低于 min_h 的噪点 (比如传送带表面的震动)
    threshold(height_map, height_map, config.min_h, 0, THRESH_TOZERO);
    
    // 过滤 2: 去除高于 max_h 的异常值 (比如相机误报的超高数值)
    threshold(height_map, height_map, config.max_h, 0, THRESH_TRUNC);

    // =========================================================
    // [核心逻辑] 获取物料掩码 ("W"形截面提取)
    // =========================================================
    Mat material_mask = filter_walls_and_get_material(height_map);

    double total_area_mm2 = 0.0;
    double min_x_mm = 1e9, max_x_mm = -1e9;
    
    // 用于统计有效行数，防止空图导致除以0
    int valid_rows = 0;

    // =========================================================
    // [防线 3] 像素级深度校验 & 积分
    // =========================================================
    for (int y = 0; y < height_map.rows; y++) {
        const float* h_ptr = height_map.ptr<float>(y);
        const uchar* m_ptr = material_mask.ptr<uchar>(y);
        const ushort* d_ptr = depth_clean.ptr<ushort>(y); // 注意用 clean 后的深度

        double row_area = 0.0;
        bool row_has_data = false;

        for (int x = 0; x < height_map.cols; x++) {
            // 基础掩码检查
            if (m_ptr[x] == 0) continue;

            ushort raw_depth = d_ptr[x];

            // -----------------------------------------------------
            // [关键] 剔除错误的深度值
            // -----------------------------------------------------
            
            // 1. 剔除 0 值 (无效数据/盲区/无穷远)
            if (raw_depth == 0) continue;

            // 2. 剔除过近的值 (D455 盲区通常是 400mm，小于这个可能是噪声)
            // 你可以把 400 写进 config.json 里的 min_depth
            if (raw_depth < 400) continue; 

            // 3. 剔除过远的值 (比如比安装高度还大，说明穿模到地下去了)
            // 留 50mm 容差
            if (raw_depth > config.install_height + 50) continue;

            // 4. 剔除高度逻辑异常值 (虽然前面threshold做过，这里双重保险)
            if (h_ptr[x] <= config.min_h) continue;

            // -----------------------------------------------------
            // [积分] 使用优化的梯形公式
            // -----------------------------------------------------
            double Z = (double)raw_depth;
            
            // 梯形微元面积公式: (H_install^2 - Z^2) / (2 * fx)
            double H_inst = config.install_height;
            double area_element = (H_inst * H_inst - Z * Z) / (2.0 * config.fx);
            
            // 累加
            row_area += area_element;
            row_has_data = true;

            // 统计最大宽度 (仅用于显示)
            double X_real = (x - config.cx) * Z / config.fx;
            if (X_real < min_x_mm) min_x_mm = X_real;
            if (X_real > max_x_mm) max_x_mm = X_real;
        }

        if (row_has_data) {
            total_area_mm2 += row_area;
            valid_rows++;
        }
    }

    // 计算这一帧的宽度
    if (max_x_mm > min_x_mm) {
        width_mm = max_x_mm - min_x_mm;
    } else {
        width_mm = 0;
    }

    // 返回平均横截面面积 (m^2)
    // 防止除以0
    if (valid_rows == 0) return 0.0;
    
    // 这里除以 height_map.rows 还是 valid_rows?
    // 理论上应该除以 height_map.rows，因为我们是把这一帧的时间均摊到所有行。
    // 如果某一行全是无效数据（比如全黑），它的贡献就是0，这是对的。
    return (total_area_mm2 / height_map.rows) / 1e6; 
}

Mat MappingSystem::filter_walls_and_get_material(const Mat& height_map) {
    // 1. 二值化
    Mat binary;
    threshold(height_map, binary, config.min_h, 255, THRESH_BINARY);
    binary.convertTo(binary, CV_8U);

    // 2. 连通域分析
    Mat labels, stats, centroids;
    int n_labels = connectedComponentsWithStats(binary, labels, stats, centroids);

    int center_x = height_map.cols / 2;
    int best_label = -1;
    double min_dist_to_center = 1e9;

    // 3. 寻找最靠近中心的连通域 (排除左右两边的墙)
    for (int i = 1; i < n_labels; i++) {
        int area = stats.at<int>(i, CC_STAT_AREA);
        int left = stats.at<int>(i, CC_STAT_LEFT);
        int width = stats.at<int>(i, CC_STAT_WIDTH);
        int center_blob = left + width / 2;
        
        if (area < 100) continue; // 过滤噪点

        double dist = std::abs(center_blob - center_x);
        
        // 简单的启发式：取离图像中心最近的块作为物料
        if (dist < min_dist_to_center) {
            min_dist_to_center = dist;
            best_label = i;
        }
    }

    // 生成掩码
    Mat mask = Mat::zeros(binary.size(), CV_8U);
    if (best_label != -1) {
        compare(labels, Scalar(best_label), mask, CMP_EQ);
    }
    
    // 闭运算填充内部空洞
    morphologyEx(mask, mask, MORPH_CLOSE, getStructuringElement(MORPH_RECT, Size(5,5)));

    return mask;
}

double MappingSystem::get_total_volume_m3() const { return total_volume_m3; }
double MappingSystem::get_total_mass_kg() const { return total_volume_m3 * config.rho; }
double MappingSystem::get_estimated_length_m() const { return total_length_m; }
double MappingSystem::get_max_width_m() const { return current_max_width_mm / 1000.0; }