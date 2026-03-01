#!/bin/bash
set -e

# Setup script for Ubuntu 22.04 Docker container (with CUDA support)

echo ">>> Updating apt and installing dependencies..."
apt-get update
apt-get install -y \
    build-essential \
    cmake \
    git \
    pkg-config \
    ninja-build \
    curl \
    zip \
    unzip \
    tar \
    libgtk2.0-dev \
    libavcodec-dev \
    libavformat-dev \
    libswscale-dev \
    libjpeg-dev \
    libpng-dev \
    libtiff-dev

echo ">>> IMPORTANT NOTE: Standard Ubuntu repository OpenCV does NOT have CUDA support."
echo ">>> If you want GPU acceleration, you MUST build OpenCV from source with CUDA."
echo ">>> This script assumes you have either built it or are using a CPU-only version for testing."

echo ">>> Configuring project..."
# Clean up build artifacts from other environments (e.g. Windows host)
rm -rf build/CMakeCache.txt build/CMakeFiles
mkdir -p build
cd build
cmake .. -DCMAKE_BUILD_TYPE=Release

echo ">>> Building project..."
cmake --build . --config Release

echo ">>> Build complete. Executable is in build/main"
