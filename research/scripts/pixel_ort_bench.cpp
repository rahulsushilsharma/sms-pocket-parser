// Standalone ARM64 ONNX Runtime benchmark & accuracy verifier for PocketExtractor on Android (Pixel 8).
// Uses the stable ONNX Runtime C API (no C++ ABI mismatch across NDK versions).
// Usage: ./ort_bench <model.onnx> <inputs.txt> [threads=4] [warmup=10] [preds_out.tsv]
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include "onnxruntime_c_api.h"

static void check_status(const OrtApi* api, OrtStatus* st) {
    if (st != nullptr) {
        const char* msg = api->GetErrorMessage(st);
        std::fprintf(stderr, "ORT error: %s\n", msg);
        api->ReleaseStatus(st);
        std::exit(1);
    }
}

static double read_peak_rss_mb() {
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmHWM:", 0) == 0) {
            std::istringstream iss(line.substr(6));
            double kb = 0.0;
            iss >> kb;
            return kb / 1024.0;
        }
    }
    return -1.0;
}

static int argmax_f32(const float* p, int n) {
    int best = 0;
    float bv = p[0];
    for (int i = 1; i < n; ++i) {
        if (p[i] > bv) {
            bv = p[i];
            best = i;
        }
    }
    return best;
}

static std::pair<int, int> best_span(const float* sp, int L, int si, int ei, int max_w) {
    float best_sc = sp[0 * 8 + si] + sp[0 * 8 + ei];
    int bs = 0, be = 0;
    int content_end = L > 1 ? L - 1 : 1;
    for (int s = 1; s < content_end; ++s) {
        int e_hi = std::min(content_end, s + max_w);
        float s_val = sp[s * 8 + si];
        for (int e = s; e < e_hi; ++e) {
            float sc = s_val + sp[e * 8 + ei];
            if (sc > best_sc) {
                best_sc = sc;
                bs = s;
                be = e;
            }
        }
    }
    return {bs, be};
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <model.onnx> <inputs.txt> [threads=4] [warmup=10] [preds_out.tsv]\n", argv[0]);
        return 1;
    }
    const char* model_path = argv[1];
    const char* inputs_path = argv[2];
    int threads = argc >= 4 ? std::atoi(argv[3]) : 4;
    int warmup = argc >= 5 ? std::atoi(argv[4]) : 10;
    const char* preds_path = argc >= 6 ? argv[5] : nullptr;

    // Load tokenized sequences (one space-separated int64 sequence per line)
    std::vector<std::vector<int64_t>> seqs;
    {
        std::ifstream fin(inputs_path);
        std::string line;
        while (std::getline(fin, line)) {
            std::istringstream iss(line);
            std::vector<int64_t> row;
            int64_t v;
            while (iss >> v) row.push_back(v);
            if (!row.empty()) seqs.push_back(std::move(row));
        }
    }
    if (seqs.empty()) {
        std::fprintf(stderr, "No sequences in %s\n", inputs_path);
        return 1;
    }

    const OrtApi* api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    OrtEnv* env = nullptr;
    check_status(api, api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "sms_pocket_bench", &env));

    OrtSessionOptions* opts = nullptr;
    check_status(api, api->CreateSessionOptions(&opts));
    check_status(api, api->SetIntraOpNumThreads(opts, threads));
    check_status(api, api->SetInterOpNumThreads(opts, 1));
    check_status(api, api->SetSessionGraphOptimizationLevel(opts, ORT_ENABLE_ALL));

    OrtSession* sess = nullptr;
    check_status(api, api->CreateSession(env, model_path, opts, &sess));

    OrtMemoryInfo* mem = nullptr;
    check_status(api, api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem));

    const char* in_names[] = {"input_ids"};
    const char* out_names[] = {"kind_logits", "dir_logits", "bank_logits", "span_logits"};

    auto run_one = [&](const std::vector<int64_t>& ids, std::ofstream* pf) -> double {
        int64_t shape[2] = {1, static_cast<int64_t>(ids.size())};
        OrtValue* in_val = nullptr;
        check_status(api, api->CreateTensorWithDataAsOrtValue(
            mem, const_cast<int64_t*>(ids.data()), ids.size() * sizeof(int64_t),
            shape, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &in_val));
        OrtValue* outs[4] = {nullptr, nullptr, nullptr, nullptr};

        auto t0 = std::chrono::steady_clock::now();
        check_status(api, api->Run(sess, nullptr, in_names, &in_val, 1, out_names, 4, outs));
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        if (pf != nullptr) {
            float *kl = nullptr, *dl = nullptr, *bl = nullptr, *sl = nullptr;
            check_status(api, api->GetTensorMutableData(outs[0], reinterpret_cast<void**>(&kl)));
            check_status(api, api->GetTensorMutableData(outs[1], reinterpret_cast<void**>(&dl)));
            check_status(api, api->GetTensorMutableData(outs[2], reinterpret_cast<void**>(&bl)));
            check_status(api, api->GetTensorMutableData(outs[3], reinterpret_cast<void**>(&sl)));

            OrtTensorTypeAndShapeInfo *ki = nullptr, *di = nullptr, *bi = nullptr;
            size_t kn = 0, dn = 0, bn = 0;
            check_status(api, api->GetTensorTypeAndShape(outs[0], &ki));
            check_status(api, api->GetTensorShapeElementCount(ki, &kn));
            check_status(api, api->GetTensorTypeAndShape(outs[1], &di));
            check_status(api, api->GetTensorShapeElementCount(di, &dn));
            check_status(api, api->GetTensorTypeAndShape(outs[2], &bi));
            check_status(api, api->GetTensorShapeElementCount(bi, &bn));
            api->ReleaseTensorTypeAndShapeInfo(ki);
            api->ReleaseTensorTypeAndShapeInfo(di);
            api->ReleaseTensorTypeAndShapeInfo(bi);

            int L = static_cast<int>(ids.size());
            int k_id = argmax_f32(kl, static_cast<int>(kn));
            int d_id = argmax_f32(dl, static_cast<int>(dn));
            int b_id = argmax_f32(bl, static_cast<int>(bn));
            auto am = best_span(sl, L, 0, 1, 24);
            auto l4 = best_span(sl, L, 2, 3, 10);
            auto me = best_span(sl, L, 4, 5, 64);
            auto bk = best_span(sl, L, 6, 7, 24);
            (*pf) << k_id << '\t' << d_id << '\t' << b_id << '\t'
                  << am.first << ',' << am.second << '\t'
                  << l4.first << ',' << l4.second << '\t'
                  << me.first << ',' << me.second << '\t'
                  << bk.first << ',' << bk.second << '\n';
        }

        for (int j = 0; j < 4; ++j) api->ReleaseValue(outs[j]);
        api->ReleaseValue(in_val);
        return ms;
    };

    for (int i = 0; i < warmup; ++i) {
        run_one(seqs[i % seqs.size()], nullptr);
    }

    std::ofstream pf;
    if (preds_path != nullptr) pf.open(preds_path);

    std::vector<double> times;
    times.reserve(seqs.size());
    for (const auto& s : seqs) {
        times.push_back(run_one(s, preds_path ? &pf : nullptr));
    }

    std::vector<double> sorted = times;
    std::sort(sorted.begin(), sorted.end());
    double mean = std::accumulate(sorted.begin(), sorted.end(), 0.0) / sorted.size();
    auto q = [&](double p) {
        size_t idx = std::min(sorted.size() - 1, static_cast<size_t>(p * sorted.size()));
        return sorted[idx];
    };
    double rss_mb = read_peak_rss_mb();

    std::printf(
        "{\"n\":%zu,\"threads\":%d,\"mean_ms\":%.3f,\"p50_ms\":%.3f,\"p90_ms\":%.3f,\"p99_ms\":%.3f,\"min_ms\":%.3f,\"max_ms\":%.3f,\"peak_rss_mb\":%.2f}\n",
        seqs.size(), threads, mean, q(0.50), q(0.90), q(0.99), sorted.front(), sorted.back(), rss_mb
    );

    api->ReleaseMemoryInfo(mem);
    api->ReleaseSession(sess);
    api->ReleaseSessionOptions(opts);
    api->ReleaseEnv(env);
    return 0;
}
