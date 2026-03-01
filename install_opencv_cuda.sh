#!/bin/bash
set -e

# OpenCV Version
OPENCV_VER="4.10.0"

echo ">>> Step 1: Installing build dependencies..."
apt-get update
apt-get install -y \
    build-essential \
    cmake \
    git \
    wget \
    unzip \
    pkg-config \
    libjpeg-dev \
    libpng-dev \
    libtiff-dev \
    libavcodec-dev \
    libavformat-dev \
    libswscale-dev \
    libv4l-dev \
    libxvidcore-dev \
    libx264-dev \
    libgtk-3-dev \
    libatlas-base-dev \
    gfortran \
    python3-dev \
    python3-numpy

# Create a temporary workspace for building
WORKDIR=/tmp/opencv_build
mkdir -p $WORKDIR
cd $WORKDIR

echo ">>> Step 2: Downloading OpenCV ${OPENCV_VER} sources..."
if [ ! -f "opencv.zip" ]; then
    wget -O opencv.zip https://github.com/opencv/opencv/archive/${OPENCV_VER}.zip
fi
if [ ! -f "opencv_contrib.zip" ]; then
    wget -O opencv_contrib.zip https://github.com/opencv/opencv_contrib/archive/${OPENCV_VER}.zip
fi

echo ">>> Unzipping..."
unzip -q -o opencv.zip
unzip -q -o opencv_contrib.zip

# Prepare build directory
cd opencv-${OPENCV_VER}
mkdir -p build
cd build

echo ">>> Step 3: Configuring CMake with CUDA support..."
# Note: CUDA_ARCH_BIN covers common GPU architectures:
# 7.5 (RTX 20xx), 8.6 (RTX 30xx), 8.9 (RTX 40xx).
# If you have a different GPU, you might want to adjust this.
cmake -D CMAKE_BUILD_TYPE=Release \
    -D CMAKE_INSTALL_PREFIX=/usr/local \
    -D OPENCV_EXTRA_MODULES_PATH=../../opencv_contrib-${OPENCV_VER}/modules \
    -D WITH_CUDA=ON \
    -D WITH_CUDNN=ON \
    -D OPENCV_DNN_CUDA=ON \
    -D ENABLE_FAST_MATH=ON \
    -D CUDA_FAST_MATH=ON \
    -D WITH_CUBLAS=ON \
    -D CUDA_ARCH_BIN="7.5" \
    -D BUILD_opencv_python3=OFF \
    -D BUILD_TESTS=OFF \
    -D BUILD_PERF_TESTS=OFF \
    -D BUILD_EXAMPLES=OFF \
    ..

echo ">>> Step 4: Building OpenCV (This will take 30-60 minutes)..."
make -j$(nproc)

echo ">>> Step 5: Installing..."
make install
ldconfig

echo ">>> Success! OpenCV ${OPENCV_VER} with CUDA support has been installed."
echo ">>> You can now go back to your project directory and run ./docker_build.sh"
