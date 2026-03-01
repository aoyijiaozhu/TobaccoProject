#ifndef DEFECT_TRACKER_HPP
#define DEFECT_TRACKER_HPP

#include <vector>
#include <string>
#include <iostream>
#include <cmath>
#include <algorithm>
#include <iomanip>
#include "json.hpp"
#include "locator.hpp"

using json = nlohmann::json;

struct TrackedDefect {
    int id;                 
    std::string type;       
    
    // 记录"最严重时刻"的信息
    double max_depth;       
    double max_w_ratio;
    int best_frame_idx;     
    int best_u, best_v;     

    // 追踪状态
    int last_seen_frame;    
    double last_y_pos;      
    bool finished; 

    // [新增] 累计被检测到的次数 (生命周期)
    int detection_count;         
};

class DefectTracker {
public:
    DefectTracker(CoordinateLocator* loc) : locator(loc), next_id(1) {}

    void update(int frame_idx, const json& current_defects) {
        
        for (const auto& d : current_defects) {
            std::string type = d["type"];
            int u = d["u"];
            int v = d["v"];
            double depth = d["dev_mm"];
            double w_ratio = d["w_ratio"];

            double world_x, world_y;
            locator->get_world_coordinates(frame_idx, v, u, world_x, world_y);

            int best_match_idx = -1;
            double min_dist = 1.0; 

            for (size_t i = 0; i < tracks.size(); i++) {
                if (tracks[i].finished) continue;
                if (tracks[i].type != type) continue;

                double dist = std::abs(world_y - tracks[i].last_y_pos);
                if (dist < min_dist) {
                    min_dist = dist;
                    best_match_idx = (int)i;
                }
            }

            if (best_match_idx != -1) {
                // >> 归并 <<
                TrackedDefect& t = tracks[best_match_idx];
                t.last_seen_frame = frame_idx;
                t.last_y_pos = world_y; 
                t.detection_count++; // [新增] 计数+1

                if (depth > t.max_depth) {
                    t.max_depth = depth;
                    t.max_w_ratio = w_ratio;
                    t.best_frame_idx = frame_idx;
                    t.best_u = u;
                    t.best_v = v;
                }
            } else {
                // >> 新建 <<
                TrackedDefect new_track;
                new_track.id = next_id++;
                new_track.type = type;
                new_track.max_depth = depth;
                new_track.max_w_ratio = w_ratio;
                new_track.best_frame_idx = frame_idx;
                new_track.best_u = u;
                new_track.best_v = v;
                new_track.last_seen_frame = frame_idx;
                new_track.last_y_pos = world_y;
                new_track.finished = false;
                new_track.detection_count = 1; // [新增] 初始计数为1
                tracks.push_back(new_track);
            }
        }

        int GAP_THRESHOLD = 20; 

        for (auto& t : tracks) {
            if (!t.finished && (frame_idx - t.last_seen_frame >= GAP_THRESHOLD)) {
                finish_track(t);
            }
        }
    }

    void flush() {
        for (auto& t : tracks) {
            if (!t.finished) finish_track(t);
        }
    }

private:
    void finish_track(TrackedDefect& t) {
        t.finished = true;
        
        // [新增] 过滤逻辑：如果该缺陷由于闪烁只出现了不到 5 帧，视为噪点，不输出
        // 真实缺陷通常会持续 10-50 帧
        if (t.detection_count < 5) {
            return;
        }

        double final_x, final_y;
        locator->get_world_coordinates(t.best_frame_idx, t.best_v, t.best_u, final_x, final_y);

        std::string type_str = (t.type == "pit") ? "PIT  " : "BULGE";
        std::cout << "[Result] Defect #" << t.id << " Found!" << std::endl;
        std::cout << "  Type: " << type_str 
                  << " | Max Depth: " << (int)t.max_depth << "mm"
                  << " | Width: " << int(t.max_w_ratio * 100) << "%" 
                  << " | Duration: " << t.detection_count << " frames" << std::endl; // 可选：打印持续帧数验证
        
        std::cout << "  Location: X=" << std::setprecision(3) << final_x << "m"
                  << ", Y=" << std::setprecision(3) << final_y << "m" 
                  << " (Snapshot at Frame " << t.best_frame_idx << ")" << std::endl;
        std::cout << "----------------------------------------" << std::endl;
    }

    CoordinateLocator* locator;
    std::vector<TrackedDefect> tracks;
    int next_id;
};

#endif