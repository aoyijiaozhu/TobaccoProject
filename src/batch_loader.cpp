#include "batch_loader.hpp"
#include <filesystem>
#include <algorithm>
#include <iostream>
#include <chrono>

namespace fs = std::filesystem;

// Helper for natural sort
static bool natural_sort(const std::string& a, const std::string& b) {
    if (a.length() != b.length()) return a.length() < b.length();
    return a < b;
}

BatchLoader::BatchLoader(std::string folder_path, int batch_size) 
    : folder_path(folder_path), batch_size(batch_size), running(false) {}

BatchLoader::~BatchLoader() {
    stop();
}

void BatchLoader::start() {
    if (running) return;
    running = true;
    worker_thread = std::thread(&BatchLoader::worker_loop, this);
}

void BatchLoader::stop() {
    running = false;
    if (worker_thread.joinable()) {
        worker_thread.join();
    }
}

bool BatchLoader::get_batch(BatchData& out_batch, int timeout_ms) {
    std::unique_lock<std::mutex> lock(queue_mutex);
    if (queue_cv.wait_for(lock, std::chrono::milliseconds(timeout_ms), 
        [this] { return !batch_queue.empty(); })) {
        out_batch = batch_queue.front();
        batch_queue.pop();
        return true;
    }
    return false;
}

bool BatchLoader::is_queue_empty() {
    std::unique_lock<std::mutex> lock(queue_mutex);
    return batch_queue.empty();
}

void BatchLoader::worker_loop() {
    BatchData buffer;
    
    while (running) {
        // 1. Scan directory for new files
        std::vector<std::string> new_files;
        if (fs::exists(folder_path)) {
            for (const auto& entry : fs::directory_iterator(folder_path)) {
                // Check if regular file
                if (!entry.is_regular_file()) continue;

                std::string path = entry.path().string();
                std::string ext = entry.path().extension().string();
                
                // Convert extension to lowercase for check
                std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
                
                if (ext == ".png" || ext == ".jpg") {
                    if (processed_files.find(path) == processed_files.end()) {
                        new_files.push_back(path);
                        processed_files.insert(path); // Mark as processed immediately to avoid re-adding
                    }
                }
            }
        }
        
        // 2. Sort new files to maintain order
        if (!new_files.empty()) {
            std::sort(new_files.begin(), new_files.end(), natural_sort);
            
            // 3. Add to buffer
            for (const auto& file : new_files) {
                // Double check if running flag is still true
                if (!running) break;

                // processed_files.insert(file); // Already done above
                
                cv::Mat img = cv::imread(file, cv::IMREAD_UNCHANGED);
                if (img.empty()) {
                    std::cerr << "[BatchLoader] Failed to read image: " << file << std::endl;
                    continue;
                }

                buffer.images.push_back(img);
                buffer.filenames.push_back(file);
                
                // Extract simple ID from filename
                std::string filename_stem = fs::path(file).stem().string();
                try {
                    // Extract numbers only
                    std::string num_str;
                    for (char c : filename_stem) {
                        if (isdigit(c)) num_str += c;
                    }
                    if (!num_str.empty()) {
                        buffer.frame_ids.push_back(std::stoi(num_str));
                    } else {
                        buffer.frame_ids.push_back(0);
                    }
                } catch (...) {
                    buffer.frame_ids.push_back(0);
                }

                // If buffer is full, push to queue
                if (buffer.images.size() >= batch_size) {
                    {
                        std::lock_guard<std::mutex> lock(queue_mutex);
                        batch_queue.push(buffer);
                        queue_cv.notify_one();
                    }
                    std::cout << "[BatchLoader] Pushed batch of " << buffer.images.size() << " images." << std::endl;
                    
                    // Clear buffer
                    buffer.images.clear();
                    buffer.filenames.clear();
                    buffer.frame_ids.clear();
                }
            }
        }
        
        // Sleep a bit to avoid busy loop
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
}
