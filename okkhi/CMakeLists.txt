cmake_minimum_required(VERSION 3.8)
project(okkhi)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Wall> $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
    $<$<COMPILE_LANGUAGE:CXX>:-Wpedantic>)
endif()
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(stereo_msgs REQUIRED)
find_package(okkhi-sdk REQUIRED)

# ROS 2 driver: a thin wrapper over okkhi-sdk (capture, stamps, decode,
# rectification, GPU depth). No OpenCV.
add_executable(stereo_node src/stereo_node.cpp)
target_compile_features(stereo_node PUBLIC cxx_std_17)
ament_target_dependencies(stereo_node rclcpp sensor_msgs std_msgs ament_index_cpp stereo_msgs)
target_link_libraries(stereo_node okkhi-sdk::okkhi)

install(TARGETS stereo_node DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME})

ament_package()
