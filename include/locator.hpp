#pragma once // 防止重复引用
#include <iostream>

class CoordinateLocator {
private:
    double speed;
    double fps;
    double h_install;
    double dist_per_frame;

public:
    // 构造函数
    CoordinateLocator(double speed = 0.132, double fps = 5.0, double h_install = 1.721);

    // 转换函数: 返回 X, Y (简单版)
    void get_world_coordinates(int frame_id, int u, int v, double& out_x, double& out_y);
};
