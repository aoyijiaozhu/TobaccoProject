# 烟草异物检测后端 (Cpp_Backend)

本项目是基于 C++ 和 OpenCV (CUDA 加速) 开发的烟草表面异物检测后端程序。采用“生产者-消费者”架构，支持 GPU 并行加速处理，适用于工业级实时检测场景。

## 1. 环境要求

- **操作系统**: 推荐 Linux (Ubuntu 22.04) 或 Windows 10/11
- **显卡**: NVIDIA 显卡 (支持 CUDA)
- **驱动**: 已安装 NVIDIA Driver 和 Docker (推荐)

## 2. 快速运行指南 (推荐：Docker 方式)

为了避免繁琐的环境配置，强烈建议使用 Docker 运行本项目。

### 第一步：准备 Docker 环境
确保你的机器上安装了 Docker 和 [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)。

拉取推荐的开发镜像：
```bash
docker pull nvidia/cuda:12.6.3-cudnn-devel-ubuntu22.04
```

启动容器（挂载当前项目目录）：
```bash
# 假设你在项目根目录下 (即能看到 main.cpp 的目录)
# 请将 `pwd` 替换为你的实际项目路径 (Windows用户请使用完整路径，如 D:\Project\...)
docker run --gpus all -it --name tobacco_backend \
    -v "$(pwd)":/workspace \
    -w /workspace \
    nvidia/cuda:12.6.3-cudnn-devel-ubuntu22.04 /bin/bash
```

### 第二步：编译安装带 CUDA 的 OpenCV
> **注意**：这一步比较耗时（约 30-60 分钟），但只需执行一次。

在容器内执行以下脚本：
```bash
chmod +x install_opencv_cuda.sh
./install_opencv_cuda.sh
```
*提示：如果你的显卡不是 GTX 1660 Ti，请在运行前修改 `install_opencv_cuda.sh` 中的 `CUDA_ARCH_BIN` 值为你的显卡架构（如 RTX 30系为 8.6）。*

### 第三步：编译项目
执行一键编译脚本：
```bash
chmod +x docker_build.sh
./docker_build.sh
```

### 第四步：运行程序
编译成功后，可执行文件位于 `build` 目录中：
```bash
cd build
./main
```

## 3. 数据准备

程序默认读取 `dataset/depth` 目录下的深度图文件。请确保目录结构如下：

```
Cpp_Backend/
├── build/
├── dataset/
│   └── depth/          <-- 放入待检测的深度图 (.png / .jpg)
│       ├── 001.png
│       ├── 002.png
│       └── ...
├── src/
├── include/
├── main.cpp
└── ...
```

## 4. 输出说明

程序运行后会生成以下内容：

1.  **控制台输出**：
    - 实时显示当前处理的帧号、缺陷检测耗时、体积计算耗时等。
2.  **日志文件** (`build/timing_log.txt`)：
    - 记录详细的性能分析数据 (CSV格式)，包含每一步的毫秒级耗时。
3.  **可视化结果** (如果有)：
    - 如果开启了可视化保存，结果会保存在 `build/visualization_output/` 目录下。

## 5. Windows 环境编译 (不推荐，仅作为备选方案)

如果你必须在 Windows 下直接运行（不使用 Docker）：

1.  安装 Visual Studio 2022 (带 C++ 开发组件)。
2.  安装 CUDA Toolkit (与你的显卡驱动匹配的版本)。
3.  编译 OpenCV (带 CUDA 模块)：
    - 这是一个复杂的过程，建议使用 `vcpkg` 或自行下载源码编译。
    - 确保 `opencv_contrib` 模块被包含在内。
4.  使用 CMake 配置项目：
    - 设置 `OpenCV_DIR` 指向你的 OpenCV 构建目录。
5.  打开生成的 `.sln` 文件编译运行。

## 6. 常见问题

- **Q: 运行提示找不到 OpenCV?**
  - A: 请检查 `install_opencv_cuda.sh` 是否执行成功，或者 `CMakeLists.txt` 是否能正确找到 `/usr/local/lib/cmake/opencv4`。

- **Q: 运行时报错 CUDA Error?**
  - A: 请确认 `docker run` 时加上了 `--gpus all` 参数，并且宿主机已安装 NVIDIA Container Toolkit。
