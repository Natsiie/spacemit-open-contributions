#include "spe_layernorm_nc_inner_kernel.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#ifdef USE_SPERT
#include <sched.h>
#include <spert_abi.h>
#else
#include <sched.h>
#endif

namespace sk_rvv = mlir::speir::spekernel::rvv;

// Exact original SpineKernel baseline dispatcher (_spe_layernorm_nc_f32_2row + _1row)
static inline void run_baseline_f32(const void* in, const void* gamma, const void* beta, void* out,
                                    float* mean_out, float* inv_out, int64_t n, int64_t c, double eps) {
    const auto* in_p = reinterpret_cast<const int8_t*>(in);
    auto* out_p      = reinterpret_cast<int8_t*>(out);
    const int64_t rb = c * static_cast<int64_t>(sizeof(float));
    int64_t ni       = 0;
    for (; ni + 1 < n; ni += 2) {
        sk_rvv::_spe_layernorm_nc_f32_2row(in_p, in_p + rb, gamma, beta, out_p, out_p + rb,
                                           mean_out ? mean_out + ni : nullptr, mean_out ? mean_out + ni + 1 : nullptr,
                                           inv_out ? inv_out + ni : nullptr, inv_out ? inv_out + ni + 1 : nullptr,
                                           c, eps);
        in_p += 2 * rb;
        out_p += 2 * rb;
    }
    if (ni < n) {
        sk_rvv::_spe_layernorm_nc_f32_1row(in_p, in_p, gamma, beta, out_p,
                                           mean_out ? mean_out + ni : nullptr,
                                           inv_out ? inv_out + ni : nullptr, c, eps);
    }
}

// 防止编译器优化掉无副作用的算子调用
static inline void do_not_optimize(const float* p) {
    __asm__ volatile("" : : "r"(p) : "memory");
}

static void layernorm_ref_fp64(const float* in,
                               const float* gamma,
                               const float* beta,
                               float* out,
                               int64_t n,
                               int64_t c,
                               double eps) {
    for (int64_t i = 0; i < n; ++i) {
        const float* in_row = in + i * c;
        float* out_row      = out + i * c;
        double sum          = 0.0;
        for (int64_t j = 0; j < c; ++j) sum += static_cast<double>(in_row[j]);
        double mean   = sum / static_cast<double>(c);
        double sq_sum = 0.0;
        for (int64_t j = 0; j < c; ++j) {
            double dx = static_cast<double>(in_row[j]) - mean;
            sq_sum += dx * dx;
        }
        double inv_std = 1.0 / std::sqrt(sq_sum / static_cast<double>(c) + eps);
        for (int64_t j = 0; j < c; ++j) {
            double y   = (static_cast<double>(in_row[j]) - mean) * inv_std * static_cast<double>(gamma[j]);
            y         += static_cast<double>(beta[j]);
            out_row[j] = static_cast<float>(y);
        }
    }
}

struct Stats {
    double mean_us = 0.0;
    double p50_us  = 0.0;
    double p95_us  = 0.0;
    double p99_us  = 0.0;
};

static Stats compute_stats(std::vector<double> vals) {
    std::sort(vals.begin(), vals.end());
    Stats s;
    s.mean_us = std::accumulate(vals.begin(), vals.end(), 0.0) / static_cast<double>(vals.size());
    auto pct  = [&](double p) {
        size_t idx = static_cast<size_t>(std::ceil(p * static_cast<double>(vals.size()))) - 1;
        if (idx >= vals.size()) idx = vals.size() - 1;
        return vals[idx];
    };
    s.p50_us = pct(0.50);
    s.p95_us = pct(0.95);
    s.p99_us = pct(0.99);
    return s;
}

static double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    }
    return m;
}

struct BenchArgs {
    const char* csv_path;
    int rounds;
};

static int run_benchmarks(const BenchArgs& args) {
    const size_t vlenb   = __riscv_vlenb();
    const size_t vlmax_1 = __riscv_vsetvlmax_e32m1();
    const size_t vlmax_2 = __riscv_vsetvlmax_e32m2();
    const int cpu        = sched_getcpu();

    std::printf("=== SpineKernel spe_layernorm_nc<float,false> AB/BA Real-Silicon Benchmark ===\n");
    std::printf("CPU=%d | VLEN=%zu bits (vlenb=%zu B) | VLMAX(m1)=%zu, VLMAX(m2)=%zu | rounds=%d (AB/BA)\n\n",
                cpu, vlenb * 8, vlenb, vlmax_1, vlmax_2, args.rounds);

    struct Shape {
        int64_t n;
        int64_t c;
        const char* tag;
    };
    const std::vector<Shape> shapes = {
        // 1) NeuPAN N=1100 扫全 C 边界（m1 / m2 / m4 切换点）
        {1100,  16, "C-sweep"},
        {1100,  31, "C-sweep-odd"},
        {1100,  32, "NeuPAN-DUNE"},
        {1100,  33, "C-sweep-m2"},
        {1100,  48, "C-sweep-m2"},
        {1100,  63, "C-sweep-m2"},
        {1100,  64, "C-sweep-m2"},
        {1100,  65, "C-sweep-m4"},
        {1100, 128, "C-sweep-m4"},
        {1100, 256, "C-sweep-m4"},
        {1100, 768, "C-sweep-m4"},
        // 2) C=32 扫 N（跨 L1 / L2 / DRAM 缓存层级）
        { 128,  32, "N-sweep-C32"},
        { 550,  32, "N-sweep-C32"},
        {2200,  32, "N-sweep-C32"},
        {4400,  32, "N-sweep-C32"},
        {8800,  32, "N-sweep-C32"},
        // 3) C=64 扫 N（验证 m2 在不同数据量下的表现）
        { 128,  64, "N-sweep-C64"},
        {4400,  64, "N-sweep-C64"},
    };

    std::ofstream csv;
    if (args.csv_path && args.csv_path[0] != '\0') {
        csv.open(args.csv_path);
        csv << "cpu,vlen_bits,tag,N,C,round,order,base_us,osum_us,usum_us,err_base,err_osum,err_usum\n";
    }

    std::printf("%-12s %5s %4s | %8s %8s %8s | %7s %7s | %9s %9s\n",
                "Tag", "N", "C", "BaseP50", "OsumP50", "UsumP50", "OsumSpd", "UsumSpd", "ErrOsum", "ErrUsum");
    std::printf("--------------------------------------------------------------------------------------------------\n");

    const double eps = 1e-5;
    for (const auto& sh : shapes) {
        const size_t total = static_cast<size_t>(sh.n * sh.c);
        std::mt19937 rng(20270101 + static_cast<unsigned>(sh.n * 17 + sh.c));
        std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
        std::uniform_real_distribution<float> wdist(0.5f, 1.5f);

        std::vector<float> in(total), gamma(static_cast<size_t>(sh.c)), beta(static_cast<size_t>(sh.c));
        std::vector<float> out_ref(total), out_base(total), out_osum(total), out_usum(total);
        for (auto& v : in) v = dist(rng);
        for (auto& v : gamma) v = wdist(rng);
        for (auto& v : beta) v = dist(rng);

        // 1. 严格正确性门槛（对比 FP64 黄金参考）
        layernorm_ref_fp64(in.data(), gamma.data(), beta.data(), out_ref.data(), sh.n, sh.c, eps);
        run_baseline_f32(in.data(), gamma.data(), beta.data(), out_base.data(), nullptr, nullptr, sh.n, sh.c, eps);
        sk_rvv::_spe_layernorm_nc_f32_impl<true>(in.data(), gamma.data(), beta.data(), out_osum.data(), nullptr, nullptr, sh.n, sh.c, eps);
        sk_rvv::_spe_layernorm_nc_f32_impl<false>(in.data(), gamma.data(), beta.data(), out_usum.data(), nullptr, nullptr, sh.n, sh.c, eps);

        double err_base = max_abs_diff(out_base, out_ref);
        double err_osum = max_abs_diff(out_osum, out_ref);
        double err_usum = max_abs_diff(out_usum, out_ref);
        if (err_osum > 2e-5 || err_usum > 2e-5) {
            std::printf("[ERROR] Accuracy check failed at N=%ld C=%ld: err_base=%.3e err_osum=%.3e err_usum=%.3e\n",
                        (long)sh.n, (long)sh.c, err_base, err_osum, err_usum);
            return 1;
        }

        // 2. 自动选择每次采样的内循环次数，保证单次采样 >= 1~2 ms，减少计时抖动
        int inner_iters = std::max(5, static_cast<int>(400000 / std::max<int64_t>(1, sh.n * sh.c)));
        inner_iters     = std::min(inner_iters, 200);

        auto bench_once = [&](int mode) -> double {
            auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < inner_iters; ++it) {
                if (mode == 0) {
                    run_baseline_f32(in.data(), gamma.data(), beta.data(), out_base.data(), nullptr, nullptr, sh.n, sh.c, eps);
                    do_not_optimize(out_base.data());
                } else if (mode == 1) {
                    sk_rvv::_spe_layernorm_nc_f32_impl<true>(in.data(), gamma.data(), beta.data(), out_osum.data(), nullptr, nullptr, sh.n, sh.c, eps);
                    do_not_optimize(out_osum.data());
                } else {
                    sk_rvv::_spe_layernorm_nc_f32_impl<false>(in.data(), gamma.data(), beta.data(), out_usum.data(), nullptr, nullptr, sh.n, sh.c, eps);
                    do_not_optimize(out_usum.data());
                }
            }
            auto t1 = std::chrono::steady_clock::now();
            double total_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
            return total_us / static_cast<double>(inner_iters);
        };

        // 3. 预热
        for (int w = 0; w < 3; ++w) {
            bench_once(0);
            bench_once(1);
            bench_once(2);
        }

        // 4. 严格 AB/BA 镜像交替计时
        std::vector<double> t_base(args.rounds), t_osum(args.rounds), t_usum(args.rounds);
        for (int r = 0; r < args.rounds; ++r) {
            const char* ord = (r % 2 == 0) ? "A-B-C" : "C-B-A";
            if (r % 2 == 0) {
                t_base[r] = bench_once(0);
                t_osum[r] = bench_once(1);
                t_usum[r] = bench_once(2);
            } else {
                t_usum[r] = bench_once(2);
                t_osum[r] = bench_once(1);
                t_base[r] = bench_once(0);
            }
            if (csv.is_open()) {
                csv << cpu << "," << (vlenb * 8) << "," << sh.tag << "," << sh.n << "," << sh.c << ","
                    << r << "," << ord << "," << t_base[r] << "," << t_osum[r] << "," << t_usum[r] << ","
                    << err_base << "," << err_osum << "," << err_usum << "\n";
            }
        }

        Stats sb = compute_stats(t_base);
        Stats so = compute_stats(t_osum);
        Stats su = compute_stats(t_usum);

        std::printf("%-12s %5ld %4ld | %7.2fus %7.2fus %7.2fus | %6.2fx %6.2fx | %.2e %.2e\n",
                    sh.tag, (long)sh.n, (long)sh.c,
                    sb.p50_us, so.p50_us, su.p50_us,
                    sb.p50_us / so.p50_us, sb.p50_us / su.p50_us,
                    err_osum, err_usum);
    }

    if (csv.is_open()) {
        std::printf("\nRaw AB/BA timings written to: %s\n", args.csv_path);
    }
    return 0;
}

#ifdef USE_SPERT
struct WorkerPayload {
    BenchArgs args;
    int rc;
};
static void spert_worker(int64_t, void* p) {
    auto* wp = static_cast<WorkerPayload*>(p);
    wp->rc   = run_benchmarks(wp->args);
}
#endif

int main(int argc, char** argv) {
    BenchArgs args;
    args.csv_path = (argc > 1) ? argv[1] : "";
    args.rounds   = (argc > 2) ? std::atoi(argv[2]) : 20;

#ifdef USE_SPERT
    WorkerPayload wp{args, 1};
    int64_t core   = 8;
    int64_t stream = spine_require_stream_with_config(1, &core);
    if (!stream) {
        std::printf("ERROR: spine_require_stream_with_config failed\n");
        return 1;
    }
    spine_parallel_dispatch_1d(stream, (void*)spert_worker, &wp, 1);
    spine_release_stream(stream);
    return wp.rc;
#else
    return run_benchmarks(args);
#endif
}
