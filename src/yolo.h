#pragma once
#include <opencv2/opencv.hpp>
#include <NvInfer.h>
#include <vector>
#include <string>

// 定义检测结果结构体
struct Detection {
    int class_id;
    float confidence;
    cv::Rect box;
};

// 封装 YOLO 检测器类
class YoloDetector {
public:
    YoloDetector() = default;
    ~YoloDetector();

    // 初始化：加载 engine 文件
    bool init(const std::string& engine_path);
    // 推理：输入图像，返回检测结果
    std::vector<Detection> detect(cv::Mat& image, float conf_threshold = 0.5f);

private:
    void preProcess(const cv::Mat& image, float* gpu_input, const int& input_w, const int& input_h);
    
    nvinfer1::IRuntime* runtime = nullptr;
    nvinfer1::ICudaEngine* engine = nullptr;
    nvinfer1::IExecutionContext* context = nullptr;
    
    void* buffers[2]; // GPU 内存指针
    int input_w = 640;
    int input_h = 640;
    int input_size;
    int output_size;
};