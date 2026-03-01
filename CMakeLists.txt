cmake_minimum_required(VERSION 3.10)
project(Cpp_Backend)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(MSVC)
    add_compile_options("/utf-8")
else()
    add_compile_options(-Wall -Wextra -O3)
endif()

# Find OpenCV (System-wide or via CMAKE_PREFIX_PATH)
find_package(OpenCV REQUIRED)

message(STATUS "OpenCV found: ${OpenCV_VERSION}")
message(STATUS "OpenCV include dirs: ${OpenCV_INCLUDE_DIRS}")
message(STATUS "OpenCV libs: ${OpenCV_LIBS}")

include_directories(${CMAKE_SOURCE_DIR}/include)
include_directories(${OpenCV_INCLUDE_DIRS})

file(GLOB SOURCES "src/*.cpp" "main.cpp")

add_executable(main ${SOURCES})
target_link_libraries(main ${OpenCV_LIBS})