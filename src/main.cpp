#include "yolo.h"
#include <iostream>
#include <chrono>
#include <cstdio> // 必须包含这个，用于 rename

int main() {
    YoloDetector detector;
    // 加载模型
    if (!detector.init("models/yolov8m.engine")) {
        std::cerr << "Engine 加载失败！请检查路径。" << std::endl;
        return -1;
    }

    // 打开视频
    cv::VideoCapture cap("images/traffic.mp4");
    if (!cap.isOpened()) {
        std::cerr << "无法打开视频 images/traffic.mp4" << std::endl;
        return -1;
    }

    cv::Mat frame;
    int frame_count = 0; // 帧计数器

    std::cout << "STARTING_STREAM" << std::endl;

    while (true) {
        auto start = std::chrono::high_resolution_clock::now();
        
        cap >> frame;
        if (frame.empty()) {
            cap.set(cv::CAP_PROP_POS_FRAMES, 0); // 循环播放
            continue;
        }

        frame_count++;

        // 推理 (每一帧都做推理，保证数据准确)
        std::vector<Detection> results = detector.detect(frame);

        // 计算 FPS
        auto end = std::chrono::high_resolution_clock::now();
        float fps = 1000.0 / std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();

        // --- 核心优化部分 ---

        // 策略1：显示降频 (Display Skipping)
        // 这里的 3 表示：每 3 帧才更新一次画面 (相当于把显示限制在 30FPS 左右，但推理还是全速)
        // 这样可以大幅减少闪烁，而且网页看起来更流畅
        if (frame_count % 3 == 0) {
            
            // 画框 (只在需要显示的帧上画)
            for (auto& d : results) {
                cv::rectangle(frame, d.box, cv::Scalar(0, 255, 0), 2);
                // 可选：画上类别名
                // cv::putText(frame, "Car", d.box.tl(), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0,255,0), 2);
            }

            // 策略2：原子写入 (Atomic Write)
            // 步骤 A: 先写到临时文件 (此时 Python 看不到这个文件)
            cv::imwrite("images/temp.jpg", frame);
            
            // 步骤 B: 瞬间重命名覆盖 (Linux下 rename 是原子操作，不会冲突)
            // 这样 Python 永远只会读到一张完整的图
            std::rename("images/temp.jpg", "images/current_frame.jpg");

            // 打印数据给 Python
            std::cout << "JSON_DATA: {\"fps\": " << (int)fps 
                      << ", \"count\": " << results.size() << "}" << std::endl;
        }
        // ------------------
    }
    return 0;
}