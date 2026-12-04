// JNI bridge to MNN's LLM runtime for the on-device fallback SMS parser (see ingest/MnnLlm.kt).
// Prebuilt for arm64-v8a by tools/build_native.sh (Colab); the .so files live in app/src/main/jniLibs.
#include <jni.h>
#include <sstream>
#include <string>
#include "llm/llm.hpp"

using MNN::Transformer::Llm;

static std::string str(JNIEnv* env, jstring s) {
    if (s == nullptr) return "";
    const char* c = env->GetStringUTFChars(s, nullptr);
    if (c == nullptr) return "";
    std::string out(c);
    env->ReleaseStringUTFChars(s, c);
    return out;
}

extern "C" JNIEXPORT jlong JNICALL
Java_com_spendtrail_app_ingest_MnnLlm_nativeLoad(JNIEnv* env, jclass, jstring configPath, jstring overrides) {
    Llm* llm = Llm::createLLM(str(env, configPath));
    if (llm == nullptr) return 0;
    if (!llm->load()) {
        Llm::destroy(llm);
        return 0;
    }
    llm->set_config(str(env, overrides));  // after load, same order as the Python runtime used for the gate scores
    return reinterpret_cast<jlong>(llm);
}

// Returns UTF-8 bytes: NewStringUTF expects modified UTF-8 and mangles 4-byte characters.
extern "C" JNIEXPORT jbyteArray JNICALL
Java_com_spendtrail_app_ingest_MnnLlm_nativeResponse(JNIEnv* env, jclass, jlong handle, jstring prompt) {
    if (handle == 0) return env->NewByteArray(0);
    auto* llm = reinterpret_cast<Llm*>(handle);
    llm->reset();  // every SMS is an independent single-turn prompt
    std::ostringstream os;
    llm->response(str(env, prompt), &os);
    const std::string out = os.str();
    jbyteArray bytes = env->NewByteArray(static_cast<jsize>(out.size()));
    if (bytes == nullptr) return nullptr;
    env->SetByteArrayRegion(bytes, 0, static_cast<jsize>(out.size()), reinterpret_cast<const jbyte*>(out.data()));
    return bytes;
}

extern "C" JNIEXPORT void JNICALL
Java_com_spendtrail_app_ingest_MnnLlm_nativeRelease(JNIEnv*, jclass, jlong handle) {
    Llm::destroy(reinterpret_cast<Llm*>(handle));
}
