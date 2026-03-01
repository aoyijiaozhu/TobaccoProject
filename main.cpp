#include <iostream>
#include <string>
#include <vector>
#include <fstream>
#include <filesystem>
#include <opencv2/opencv.hpp>
#include <iomanip>
#include <chrono>
#include <thread>
#include "json.hpp"
#include "defect_detector.hpp" 
#include "locator.hpp"         
#include "defect_tracker.hpp"
#include "batch_loader.hpp"

using json = nlohmann::json;
using namespace cv;
using namespace std::chrono;
namespace fs = std::filesystem;

int main(int argc, char* argv[]) {
    bool no_wait = false;
    if (argc > 1 && std::string(argv[1]) == "--no-wait") {
        no_wait = true;
    }

    try {
        std::cout << ">>> start (Volume + Defects) <<<" << std::endl;
        
        // ==========================================
        // 1. 系统参数配置 (根据现场情况修改)
        // ==========================================
        double install_height_m = 2.7; // 安装高度(米)
        double belt_speed = 0.132;     // 皮带速度 (m/s)
        double fps = 5.0;              // 采集帧率
        double belt_width_m = 2.0;     // 皮带物理宽度 (米)
        
        // 图像参数 (假设图像尺寸 640x480)
        double img_width_px = 640.0;
        
        // 计算像素分辨率
        double px_to_mm_x = (belt_width_m * 1000) / img_width_px; // 每个像素代表多少mm
        double px_to_mm_y = px_to_mm_x; // 假设像素是正方形
        double pixel_area_mm2 = px_to_mm_x * px_to_mm_y;

        // ==========================================
        // 2. 初始化模块
        // ==========================================
        DefectDetector detector(install_height_m);
        CoordinateLocator locator(belt_speed, fps, install_height_m);
        DefectTracker tracker(&locator);

        // ==========================================
        // 3. 数据集加载 (Batch Mode)
        // ==========================================
        std::string dataset_path = "dataset/depth"; 
        
        // [路径兼容] 自动搜索数据集路径
        std::vector<std::string> possible_paths = {
            "dataset/depth",
            "../dataset/depth",
            "../../dataset/depth"
        };

        for (const auto& p : possible_paths) {
            if (fs::exists(p)) {
                dataset_path = p;
                break;
            }
        }

        if (!fs::exists(dataset_path)) {
            std::cerr << "[Error] Dataset not found: " << dataset_path << std::endl;
            if (!no_wait) {
                std::cout << "Press Enter to exit..." << std::endl;
                std::cin.get();
            }
            return -1;
        }

        int batch_size = 32; // 批次大小
        std::cout << "[System] Initializing BatchLoader with batch_size=" << batch_size << std::endl;
        std::cout << "[System] Monitoring directory: " << dataset_path << std::endl;
        
        BatchLoader loader(dataset_path, batch_size);
        loader.start();

        // ==========================================
        // 4. 主处理循环
        // ==========================================
        double total_volume_m3 = 0.0;
        
        std::ofstream log_file("timing_log.txt");
        if (log_file.is_open()) {
            log_file << "Frame,DefectDetection(ms),DefectTracking(ms),VolumeCalc(ms),TotalFrame(ms)" << std::endl;
        }
        
        // 计算切片高度
        double move_dist_m = belt_speed / fps; 
        int slice_rows = (int)((move_dist_m * 1000.0) / px_to_mm_y);
        if (slice_rows < 1) slice_rows = 1;

        std::cout << "[System] Slice Stitching: " << slice_rows << " pixels/frame (" 
                  << move_dist_m * 1000 << " mm)" << std::endl;

        int idx = 0;
        auto total_start_time = high_resolution_clock::now(); 
        
        int timeout_counter = 0;
        const int MAX_TIMEOUTS = 50; // 50 * 100ms = 5 seconds without data -> exit (simulation)

        while (true) {
            BatchData batch;
            // 尝试获取一个批次，超时 100ms
            if (loader.get_batch(batch, 100)) {
                timeout_counter = 0; // 重置超时计数
                
                // --- GPU 批次处理 ---
                // 这里调用 predictBatch，可以利用 GPU 并行性（如果实现支持）
                // 此时 Loader 线程正在后台读取下一批数据
                auto t_batch_start = high_resolution_clock::now();
                std::vector<json> batch_results = detector.predictBatch(batch.images);
                auto t_batch_end = high_resolution_clock::now();
                
                // 逐帧处理后续逻辑 (CPU)
                for (size_t i = 0; i < batch.images.size(); ++i) {
                    idx++;
                    auto frame_start_time = high_resolution_clock::now();
                    
                    Mat depth_raw = batch.images[i];
                    json defects = batch_results[i];
                    
                    // --- Tracking ---
                    auto t2 = high_resolution_clock::now();
                    tracker.update(idx, defects);
                    auto t3 = high_resolution_clock::now();

                    // --- Volume Calculation ---
                    Mat d_float;
                    depth_raw.convertTo(d_float, CV_32F);
                    
                    int start_row = (d_float.rows / 2) - (slice_rows / 2);
                    if (start_row < 0) start_row = 0;
                    if (start_row + slice_rows > d_float.rows) start_row = d_float.rows - slice_rows;
                    
                    Mat slice = d_float.rowRange(start_row, start_row + slice_rows);
                    double slice_vol_mm3 = 0.0;
                    
                    for (int r = 0; r < slice.rows; r++) {
                        for (int c = 0; c < slice.cols; c++) {
                            float z_val = slice.at<float>(r, c);
                            if (z_val > (install_height_m * 1000 - 100)) continue;
                            if (z_val == 0) continue;
                            double material_h = (install_height_m * 1000) - z_val;
                            if (material_h > 0) {
                                slice_vol_mm3 += (material_h * pixel_area_mm2);
                            }
                        }
                    }
                    total_volume_m3 += (slice_vol_mm3 / 1e9);
                    auto t4 = high_resolution_clock::now();

                    // Logging (Approximate detection time per frame = batch_time / size)
                    double detect_ms = duration_cast<microseconds>(t_batch_end - t_batch_start).count() / 1000.0 / batch.images.size();
                    double track_ms = duration_cast<microseconds>(t3 - t2).count() / 1000.0;
                    double vol_ms = duration_cast<microseconds>(t4 - t3).count() / 1000.0;
                    double frame_total_ms = duration_cast<microseconds>(t4 - frame_start_time).count() / 1000.0 + detect_ms; // Adjust total to include detection share

                    if (log_file.is_open()) {
                        log_file << idx << "," << detect_ms << "," << track_ms << "," << vol_ms << "," << frame_total_ms << std::endl;
                    }

                    if (idx % 10 == 0) {
                        std::cout << "\r[Processing] Frame " << idx 
                                  << " | Vol: " << std::fixed << std::setprecision(4) << total_volume_m3 << " m3" << std::flush;
                    }
                }
            } else {
                // No batch available
                // Check if we should exit (simulation logic)
                if (loader.is_queue_empty()) {
                    timeout_counter++;
                    if (timeout_counter > MAX_TIMEOUTS) {
                        std::cout << "\n[System] No new data for 5 seconds. Assuming stream ended." << std::endl;
                        break;
                    }
                }
            }
        }
        
        loader.stop();

        auto total_end_time = high_resolution_clock::now();
        double total_elapsed_s = duration_cast<milliseconds>(total_end_time - total_start_time).count() / 1000.0;

        if (log_file.is_open()) {
            log_file << "Total Time: " << total_elapsed_s << " s" << std::endl;
            log_file.close();
            std::cout << "\n[System] Timing log written to timing_log.txt" << std::endl;
        }

        std::cout << "\n\n========================================" << std::endl;
        std::cout << "Analysis Complete." << std::endl;
        std::cout << "Total Execution Time: " << total_elapsed_s << " s" << std::endl;
        
        tracker.flush();

        std::cout << "========================================" << std::endl;
        std::cout << "Total Volume: " << total_volume_m3 << " m^3" << std::endl;
        std::cout << "========================================" << std::endl;

        if (!no_wait) {
            std::cout << "Press Enter to exit..." << std::endl;
            std::cin.get();
        }

        return 0;
    } catch (const std::exception& e) {
        std::cerr << "\n[CRITICAL ERROR] Exception caught in main: " << e.what() << std::endl;
        if (!no_wait) std::cin.get();
        return -1;
    } catch (...) {
        std::cerr << "\n[CRITICAL ERROR] Unknown exception caught in main." << std::endl;
        if (!no_wait) std::cin.get();
        return -1;
    }
}
