cmake_minimum_required(VERSION 3.8)
project(okkhi)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(camera_calibration_parsers REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(JPEG REQUIRED IMPORTED_TARGET libjpeg)

# In-house pinhole camera model (rectification, projection). No OpenCV.
add_library(okkhi_pinhole src/pinhole_model.cpp)
target_compile_features(okkhi_pinhole PUBLIC cxx_std_17)
target_include_directories(okkhi_pinhole PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
ament_target_dependencies(okkhi_pinhole sensor_msgs)

# Runtime driver: raw V4L2 + libjpeg-turbo, mailbox pipeline. No OpenCV.
add_executable(stereo_node src/stereo_node.cpp)
target_compile_features(stereo_node PUBLIC cxx_std_17)
ament_target_dependencies(stereo_node rclcpp sensor_msgs std_msgs camera_calibration_parsers
  ament_index_cpp)
target_link_libraries(stereo_node PkgConfig::JPEG okkhi_pinhole)

install(TARGETS okkhi_pinhole EXPORT export_okkhi
  ARCHIVE DESTINATION lib LIBRARY DESTINATION lib RUNTIME DESTINATION bin)
install(DIRECTORY include/ DESTINATION include)
install(TARGETS stereo_node DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME})
install(FILES README.md DESTINATION share/${PROJECT_NAME})

ament_export_targets(export_okkhi HAS_LIBRARY_TARGET)
ament_export_dependencies(sensor_msgs)
ament_package()
