# JNI bridge for the fallback SMS model. Built in Colab by tools/build_native.sh (MNN_DIR = MNN checkout,
# MNN_LIBS = dir holding libllm/libMNN_Express/libMNN.so); output is committed to app/src/main/jniLibs/arm64-v8a.
cmake_minimum_required(VERSION 3.22)
project(smsllm CXX)
set(CMAKE_CXX_STANDARD 17)
add_library(smsllm SHARED sms_llm_jni.cpp)
target_include_directories(smsllm PRIVATE ${MNN_DIR}/include ${MNN_DIR}/transformers/llm/engine/include)
target_link_libraries(smsllm ${MNN_LIBS}/libllm.so ${MNN_LIBS}/libMNN_Express.so ${MNN_LIBS}/libMNN.so log)
