#include "yolo.h"
#include <fstream>
#include <iostream>
#include <cuda_runtime_api.h>

using namespace nvinfer1;

// 日志类
class Logger : public ILogger {
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) std::cout << "[TRT] " << msg << std::endl;
    }
} logger;

YoloDetector::~YoloDetector() {
    cudaFree(buffers[0]);
    cudaFree(buffers[1]);
    delete context;
    delete engine;
    delete runtime;
}

bool YoloDetector::init(const std::string& engine_path) {
    std::ifstream file(engine_path, std::ios::binary);
    if (!file.good()) return false;
    
    file.seekg(0, file.end);
    size_t size = file.tellg();
    file.seekg(0, file.beg);
    std::vector<char> engine_data(size);
    file.read(engine_data.data(), size);
    file.close();

    runtime = createInferRuntime(logger);
    engine = runtime->deserializeCudaEngine(engine_data.data(), size);
    context = engine->createExecutionContext();

    input_size = 1 * 3 * input_w * input_h;
    output_size = 1 * 84 * 8400; // YOLOv8n 输出

    cudaMalloc(&buffers[0], input_size * sizeof(float));
    cudaMalloc(&buffers[1], output_size * sizeof(float));

    return true;
}

void YoloDetector::preProcess(const cv::Mat& image, float* cpu_input, const int& w, const int& h) {
    cv::Mat pr_img;
    cv::resize(image, pr_img, cv::Size(w, h));
    
    // HWC -> CHW, BGR -> RGB, /255.0
    for (int i = 0; i < w * h; i++) {
        cv::Vec3b pixel = pr_img.at<cv::Vec3b>(i / w, i % w);
        cpu_input[i] = pixel[2] / 255.0f;
        cpu_input[i + w * h] = pixel[1] / 255.0f;
        cpu_input[i + 2 * w * h] = pixel[0] / 255.0f;
    }
}

std::vector<Detection> YoloDetector::detect(cv::Mat& image, float conf_threshold) {
    std::vector<float> cpu_input(input_size);
    preProcess(image, cpu_input.data(), input_w, input_h);

    cudaMemcpy(buffers[0], cpu_input.data(), input_size * sizeof(float), cudaMemcpyHostToDevice);
    context->executeV2(buffers);
    
    std::vector<float> cpu_output(output_size);
    cudaMemcpy(cpu_output.data(), buffers[1], output_size * sizeof(float), cudaMemcpyDeviceToHost);

    // 后处理 (解析 + 简单的 NMS)
    std::vector<Detection> detections;
    int num_anchors = 8400;
    
    for (int i = 0; i < num_anchors; ++i) {
        float max_conf = 0.0;
        int class_id = -1;
        for (int c = 0; c < 80; ++c) {
            float score = cpu_output[(4 + c) * num_anchors + i];
            if (score > max_conf) {
                max_conf = score;
                class_id = c;
            }
        }

        if (max_conf > conf_threshold) {
            float cx = cpu_output[0 * num_anchors + i];
            float cy = cpu_output[1 * num_anchors + i];
            float w = cpu_output[2 * num_anchors + i];
            float h = cpu_output[3 * num_anchors + i];

            // 还原坐标
            float scale_x = (float)image.cols / input_w;
            float scale_y = (float)image.rows / input_h;
            
            int x = (int)((cx - w / 2) * scale_x);
            int y = (int)((cy - h / 2) * scale_y);
            int width = (int)(w * scale_x);
            int height = (int)(h * scale_y);

            detections.push_back({class_id, max_conf, cv::Rect(x, y, width, height)});
        }
    }
    return detections;
}