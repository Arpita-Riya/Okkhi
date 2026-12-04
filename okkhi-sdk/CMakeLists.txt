cmake_minimum_required(VERSION 3.18)
project(okkhi-sdk VERSION 0.1.0 LANGUAGES CXX)

# okkhi-sdk: the okkhi stereo camera without ROS. V4L2 capture with UVC
# device-clock stamps, MJPEG decode (libjpeg-turbo), in-house rectification
# and optional CUDA depth (vendored libSGM). No OpenCV.

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Wall> $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
  $<$<COMPILE_LANGUAGE:CXX>:-Wpedantic>)

option(OKKHI_SDK_CUDA "GPU depth (CUDA + libSGM)" ON)
option(OKKHI_SDK_PYTHON "pyokkhi Python bindings (pybind11)" ON)
option(OKKHI_SDK_TESTS "unit tests" ON)
option(OKKHI_SDK_DETECT "libokkhi_detect: TensorRT object detection" ON)
option(OKKHI_SDK_EXPLORER "okkhi-explorer GUI (Dear ImGui, GLFW, OpenGL 3.3)" ON)

find_package(PkgConfig REQUIRED)
pkg_check_modules(JPEG REQUIRED IMPORTED_TARGET libjpeg)
find_package(yaml-cpp REQUIRED)
find_package(Threads REQUIRED)

set(OKKHI_SDK_HAVE_CUDA OFF)
if(OKKHI_SDK_CUDA)
  if(NOT CMAKE_CUDA_COMPILER AND EXISTS /usr/local/cuda-12.8/bin/nvcc)
    set(CMAKE_CUDA_COMPILER /usr/local/cuda-12.8/bin/nvcc)
  endif()
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
      set(CMAKE_CUDA_ARCHITECTURES 89)
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    set(OKKHI_SDK_HAVE_CUDA ON)
  endif()
endif()
message(STATUS "okkhi-sdk GPU depth: ${OKKHI_SDK_HAVE_CUDA}")

add_library(okkhi SHARED
  src/calibration.cpp src/camera.cpp src/depth_engine.cpp src/pinhole_model.cpp src/self_calib.cpp
  src/objects.cpp src/types.cpp)
target_include_directories(okkhi PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>)
target_link_libraries(okkhi PRIVATE PkgConfig::JPEG yaml-cpp Threads::Threads)
set_target_properties(okkhi PROPERTIES VERSION ${PROJECT_VERSION} SOVERSION 0
  OUTPUT_NAME okkhi INSTALL_RPATH "$ORIGIN")

if(OKKHI_SDK_HAVE_CUDA)
  file(GLOB SGM_SRC third_party/libSGM/src/*.cu third_party/libSGM/src/*.cpp)
  add_library(okkhi_sgm STATIC ${SGM_SRC} src/gpu_depth.cu)
  target_include_directories(okkhi_sgm
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/libSGM/include)
  target_link_libraries(okkhi_sgm PUBLIC CUDA::cudart_static)
  target_compile_definitions(okkhi PRIVATE OKKHI_SDK_WITH_CUDA)
  target_link_libraries(okkhi PRIVATE okkhi_sgm)
endif()

add_executable(okkhi-enumerate tools/okkhi_enumerate.cpp)
target_link_libraries(okkhi-enumerate okkhi)
add_executable(okkhi-example tools/okkhi_example.cpp)
target_link_libraries(okkhi-example okkhi)
add_executable(okkhi-calib-info tools/okkhi_calib_info.cpp)
target_link_libraries(okkhi-calib-info okkhi)
set_target_properties(okkhi-enumerate okkhi-example okkhi-calib-info PROPERTIES INSTALL_RPATH "$ORIGIN/../lib")

set(OKKHI_SDK_HAVE_DETECT OFF)
if(OKKHI_SDK_DETECT AND OKKHI_SDK_HAVE_CUDA)
  find_path(TRT_INCLUDE NvInfer.h HINTS /usr/local/cuda-12.8/include /usr/include/x86_64-linux-gnu)
  find_library(TRT_NVINFER nvinfer HINTS /usr/local/cuda-12.8/lib64)
  find_library(TRT_ONNX nvonnxparser HINTS /usr/local/cuda-12.8/lib64)
  if(TRT_INCLUDE AND TRT_NVINFER AND TRT_ONNX)
    get_filename_component(TRT_LIBDIR ${TRT_NVINFER} DIRECTORY)
    add_library(okkhi_detect SHARED src/detector.cu)
    target_include_directories(okkhi_detect PUBLIC
      $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>
      PRIVATE ${TRT_INCLUDE})
    target_link_libraries(okkhi_detect PUBLIC okkhi PRIVATE ${TRT_NVINFER} ${TRT_ONNX} CUDA::cudart)
    set_target_properties(okkhi_detect PROPERTIES VERSION ${PROJECT_VERSION} SOVERSION 0
      INSTALL_RPATH "$ORIGIN;${TRT_LIBDIR}" CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
    install(TARGETS okkhi_detect EXPORT okkhi-sdkTargets LIBRARY DESTINATION lib)
    set(OKKHI_SDK_HAVE_DETECT ON)
    message(STATUS "okkhi-sdk detection: on (TensorRT ${TRT_NVINFER})")
  else()
    message(STATUS "okkhi-sdk detection: off (TensorRT not found)")
  endif()
endif()

if(OKKHI_SDK_EXPLORER)
  find_package(OpenGL QUIET)
  find_package(GLEW QUIET)
  pkg_check_modules(GLFW QUIET IMPORTED_TARGET glfw3)
  if(OpenGL_FOUND AND GLEW_FOUND AND GLFW_FOUND)
    set(IMGUI_DIR ${CMAKE_CURRENT_SOURCE_DIR}/third_party/imgui)
    add_library(okkhi_imgui STATIC
      ${IMGUI_DIR}/imgui.cpp ${IMGUI_DIR}/imgui_draw.cpp ${IMGUI_DIR}/imgui_tables.cpp
      ${IMGUI_DIR}/imgui_widgets.cpp ${IMGUI_DIR}/imgui_demo.cpp
      ${IMGUI_DIR}/backends/imgui_impl_glfw.cpp ${IMGUI_DIR}/backends/imgui_impl_opengl3.cpp)
    target_include_directories(okkhi_imgui PUBLIC ${IMGUI_DIR})
    target_link_libraries(okkhi_imgui PUBLIC PkgConfig::GLFW OpenGL::GL)
    target_compile_options(okkhi_imgui PRIVATE -w)
    add_executable(okkhi-explorer tools/explorer/main.cpp)
    target_link_libraries(okkhi-explorer okkhi okkhi_imgui GLEW::GLEW yaml-cpp Threads::Threads)
    if(OKKHI_SDK_HAVE_DETECT)
      target_link_libraries(okkhi-explorer okkhi_detect)
      target_compile_definitions(okkhi-explorer PRIVATE OKKHI_EXPLORER_DETECT)
    endif()
    set_target_properties(okkhi-explorer PROPERTIES INSTALL_RPATH "$ORIGIN/../lib")
    install(TARGETS okkhi-explorer RUNTIME DESTINATION bin)
    foreach(sz 16 32 48 64 128 256 512)
      install(FILES tools/explorer/icon/png/okkhi_${sz}.png
        DESTINATION share/icons/hicolor/${sz}x${sz}/apps RENAME okkhi-explorer.png)
    endforeach()
    install(FILES tools/explorer/icon/okkhi.svg
      DESTINATION share/icons/hicolor/scalable/apps RENAME okkhi-explorer.svg)
    install(FILES tools/explorer/icon/okkhi-explorer.desktop DESTINATION share/applications)
    message(STATUS "okkhi-sdk Explorer: on")
  else()
    message(STATUS "okkhi-sdk Explorer: off (needs OpenGL, GLEW, glfw3)")
  endif()
endif()

if(OKKHI_SDK_PYTHON)
  find_package(Python3 COMPONENTS Interpreter Development QUIET)
  find_package(pybind11 CONFIG QUIET)
  if(pybind11_FOUND AND Python3_FOUND)
    pybind11_add_module(pyokkhi python/pyokkhi.cpp)
    target_link_libraries(pyokkhi PRIVATE okkhi)
    if(OKKHI_SDK_HAVE_DETECT)
      target_link_libraries(pyokkhi PRIVATE okkhi_detect)
      target_compile_definitions(pyokkhi PRIVATE OKKHI_PY_DETECT)
    endif()
    set(OKKHI_PY_DIR lib/python${Python3_VERSION_MAJOR}.${Python3_VERSION_MINOR}/site-packages)
    set_target_properties(pyokkhi PROPERTIES INSTALL_RPATH "$ORIGIN/../..")
    install(TARGETS pyokkhi LIBRARY DESTINATION ${OKKHI_PY_DIR})
    install(PROGRAMS tools/okkhi_viewer.py DESTINATION bin RENAME okkhi-viewer)
    message(STATUS "okkhi-sdk Python bindings: ${OKKHI_PY_DIR}")
  else()
    message(STATUS "okkhi-sdk Python bindings: off (pybind11 not found)")
  endif()
endif()

install(TARGETS okkhi EXPORT okkhi-sdkTargets LIBRARY DESTINATION lib)
install(TARGETS okkhi-enumerate okkhi-example okkhi-calib-info RUNTIME DESTINATION bin)
install(DIRECTORY include/okkhi_sdk DESTINATION include)
install(EXPORT okkhi-sdkTargets NAMESPACE okkhi-sdk:: DESTINATION lib/cmake/okkhi-sdk)
include(CMakePackageConfigHelpers)
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/okkhi-sdkConfig.cmake
  "include(\${CMAKE_CURRENT_LIST_DIR}/okkhi-sdkTargets.cmake)\n"
  "set(okkhi-sdk_CUDA ${OKKHI_SDK_HAVE_CUDA})\n")
write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/okkhi-sdkConfigVersion.cmake
  COMPATIBILITY SameMinorVersion)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/okkhi-sdkConfig.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/okkhi-sdkConfigVersion.cmake DESTINATION lib/cmake/okkhi-sdk)

if(OKKHI_SDK_TESTS AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/test)
  enable_testing()
  find_package(GTest REQUIRED)
  set(CALIB_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../okkhi/config/calib)
  foreach(t calibration pinhole_model mailbox depth_math self_calib objects)
    add_executable(test_${t} test/test_${t}.cpp)
    target_link_libraries(test_${t} okkhi GTest::gtest_main yaml-cpp)
    target_compile_definitions(test_${t} PRIVATE OKKHI_CALIB_DIR="${CALIB_DIR}")
    add_test(NAME test_${t} COMMAND test_${t})
  endforeach()
  if(OKKHI_SDK_HAVE_CUDA)
    add_executable(test_gpu_depth test/test_gpu_depth.cpp)
    target_link_libraries(test_gpu_depth okkhi_sgm GTest::gtest_main CUDA::cudart)
    add_test(NAME test_gpu_depth COMMAND test_gpu_depth)
  endif()
endif()
