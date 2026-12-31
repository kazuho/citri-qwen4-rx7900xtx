cmake_minimum_required(VERSION 3.18)
project(citri_qwen4_rx7900xtx LANGUAGES C CXX)

# Honor the running Ruby's configured include paths and cache explicit overrides.
find_path(RUBY_HEADER_DIR ruby.h HINTS "${RUBY_HEADER_HINT}" NO_DEFAULT_PATH REQUIRED)
find_path(RUBY_ARCH_HEADER_DIR ruby/config.h HINTS "${RUBY_ARCH_HEADER_HINT}" NO_DEFAULT_PATH REQUIRED)

get_filename_component(root "${CMAKE_CURRENT_SOURCE_DIR}/../../../../.." ABSOLUTE)
set(llama_src "${root}/deps/llama.cpp")
set(BUILD_SHARED_LIBS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(GGML_BACKEND_DL OFF)
# Image input: build llama.cpp's mtmd library on its own, without video.
set(LLAMA_BUILD_MTMD ON)
# ggml's Vulkan backend, for encoding images on the GPU.
set(GGML_VULKAN ON CACHE BOOL "" FORCE)
set(MTMD_VIDEO OFF CACHE BOOL "" FORCE)
add_subdirectory("${llama_src}" llama EXCLUDE_FROM_ALL)
find_package(Vulkan REQUIRED)
find_package(OpenMP REQUIRED COMPONENTS C)
find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
    pkg_check_modules(WEBP QUIET IMPORTED_TARGET libwebp)
endif()

add_library(citri_qwen4_rx7900xtx MODULE bindings.c compute.c weights.c vocab.c vision.c
    "${root}/src/compute.c" "${root}/src/compact.c" "${root}/src/weights.c")
set_target_properties(citri_qwen4_rx7900xtx PROPERTIES LINKER_LANGUAGE CXX)
target_include_directories(citri_qwen4_rx7900xtx PRIVATE "${root}/src" "${llama_src}/ggml/src" "${llama_src}/tools/mtmd"
    "${RUBY_HEADER_DIR}" "${RUBY_ARCH_HEADER_DIR}")
target_link_libraries(citri_qwen4_rx7900xtx PRIVATE mtmd llama ggml Vulkan::Vulkan OpenMP::OpenMP_C)
if(WEBP_FOUND)
    target_compile_definitions(citri_qwen4_rx7900xtx PRIVATE CITRI_HAS_WEBP=1)
    target_link_libraries(citri_qwen4_rx7900xtx PRIVATE PkgConfig::WEBP)
endif()
set_target_properties(citri_qwen4_rx7900xtx PROPERTIES PREFIX "" SUFFIX ".${RUBY_DLEXT}"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_options(citri_qwen4_rx7900xtx PRIVATE "LINKER:--exclude-libs,ALL")
endif()
