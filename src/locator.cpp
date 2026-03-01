#include "locator.hpp"

CoordinateLocator::CoordinateLocator(double speed, double fps, double h_install) 
    : speed(speed), fps(fps), h_install(h_install) {
    this->dist_per_frame = speed / fps;
}

void CoordinateLocator::get_world_coordinates(int frame_id, int u, int v, double& out_x, double& out_y) {
    // 简化逻辑：X轴只跟帧号有关
    // X = (当前帧 - 1) * 每帧距离
    out_x = (frame_id - 1) * this->dist_per_frame;
    
    // Y轴逻辑：假设图像宽 640 对应 2米 (简化计算，实际应根据光学参数)
    // 这里的 u 是图像横坐标
    double physical_width = 2.0; // 假设皮带2米宽
    double px_per_m = 640.0 / physical_width;
    out_y = u / px_per_m; 
}
