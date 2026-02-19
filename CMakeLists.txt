cmake_minimum_required(VERSION 3.10)
project(YoloTRT)

set(CMAKE_CXX_STANDARD 14)

# ================= 关键配置 =================
# 设置 TensorRT 路径为你当前项目下的 TensorRT-8.6.1.6 文件夹
set(TRT_DIR ${CMAKE_SOURCE_DIR}/TensorRT-8.6.1.6)

# 打印一下路径，确保它找对了
message(STATUS "Using TensorRT at: ${TRT_DIR}")
# ===========================================

# 寻找 OpenCV 和 CUDA
find_package(OpenCV REQUIRED)
find_package(CUDA REQUIRED)

# 包含头文件
include_directories(${OpenCV_INCLUDE_DIRS})
include_directories(/usr/local/cuda/include)
include_directories(${TRT_DIR}/include)

# 链接库路径
link_directories(/usr/local/cuda/lib64)
link_directories(${TRT_DIR}/lib) 
# 注意：有些版本 lib 在 targets/x86_64-linux-gnu/lib 下，如果报错找不到库，请尝试解开下面这行：
link_directories(${TRT_DIR}/targets/x86_64-linux-gnu/lib)

# 生成可执行文件
add_executable(demo src/main.cpp src/yolo.cpp)

# 链接依赖库
target_link_libraries(demo 
    ${OpenCV_LIBS} 
    nvinfer 
    cudart)