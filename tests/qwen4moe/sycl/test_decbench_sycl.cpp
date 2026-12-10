// Project Maya - qwen4moe
//
// test_decbench_sycl.cpp - a decode GEMV bench, not a test: the dense one-token products of a Qwen4 step through the
// launchers the SYCL backend picks for them (dec_mm, the fast GEMV with its activation codes, the canonical GEMV), at
// the shapes and weight types of a real model, each launched back to back with its weights rotated through copies
// of 256 MB or more (no cache reuse), as a decode step streams them. Prints us per call and GB/s of the weight
// bytes, and the cost of an empty launch. Runs only with Q4_DECBENCH=1 (a plain test run skips it).
//
// Q4_DECBENCH_ONLY=<substring> keeps the cases whose name holds it.

#if !defined(SYCL_LANGUAGE_VERSION)
#    error "test_decbench_sycl.cpp: compile with icpx -fsycl"
#endif

#include "../../../src/qwen4moe/gpu/q4k_gemvf.h"
#include "../../../src/qwen4moe/sycl/q4s_dec_mm.cpp"
#include "../../../src/qwen4moe/sycl/q4s_gemv.cpp"
#include "../../../src/qwen4moe/sycl/q4s_gemvf.cpp"
#include "q4_gguf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

enum path { P_DEC, P_FAST1, P_FAST2, P_CANON };

struct bcase {
    path     p;
    uint32_t type;
    int32_t  n_out, n_in;
};

const char * path_name(path p) {
    switch (p) {
        case P_DEC: return "dec_mm";
        case P_FAST1: return "gemvf1";
        case P_FAST2: return "gemvf2";
        default: return "gemv";
    }
}

class k_empty;

}  // namespace

int main() {
    const char * on = std::getenv("Q4_DECBENCH");
    if (on == nullptr || std::strcmp(on, "1") != 0) {
        std::printf("test_decbench: skipped (set Q4_DECBENCH=1)\n");
        return 0;
    }
    const char * only = std::getenv("Q4_DECBENCH_ONLY");
    sycl::queue  q{ sycl::gpu_selector_v, sycl::property::queue::in_order{} };
    std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

    // the empty launch: one work-group of 128 items
    {
        auto one = [&] {
            q.parallel_for<k_empty>(sycl::nd_range<1>(128, 128), [=](sycl::nd_item<1>) {});
        };
        for (int i = 0; i < 20; ++i) {
            one();
        }
        q.wait();
        const auto t0 = std::chrono::steady_clock::now();
        const int  n  = 2000;
        for (int i = 0; i < n; ++i) {
            one();
        }
        q.wait();
        const double us = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e6 / n;
        std::printf("empty launch: %.1f us\n", us);
    }

    const bcase cases[] = {
        { P_DEC, q4::T_Q8_0, 260, 8192 },      { P_DEC, q4::T_Q8_0, 512, 2048 },
        { P_FAST2, q4::T_Q8_0, 2048, 512 },    { P_DEC, q4::T_Q8_0, 2048, 512 },
        { P_CANON, q4::T_IQ4_XS, 12288, 2048 }, { P_FAST1, q4::T_IQ4_XS, 12288, 2048 },
        { P_FAST2, q4::T_IQ4_XS, 12288, 2048 }, { P_DEC, q4::T_Q5_K, 12288, 2048 },
        { P_DEC, q4::T_Q4_K, 12288, 2048 },    { P_FAST2, q4::T_IQ4_XS, 8192, 2048 },
        { P_DEC, q4::T_Q5_K, 2048, 4096 },     { P_DEC, q4::T_Q4_K, 2048, 4096 },
        { P_CANON, q4::T_IQ4_XS, 2048, 4096 }, { P_FAST2, q4::T_IQ4_XS, 2048, 4096 },
        { P_DEC, q4::T_BF16, 512, 2048 },      { P_DEC, q4::T_BF16, 64, 2048 },
        { P_DEC, q4::T_F32, 256, 2048 },       { P_FAST2, q4::T_Q6_K, 2048, 4096 },
        { P_DEC, q4::T_Q5_K, 248320, 2048 },  { P_DEC, q4::T_IQ4_XS, 12288, 2048 },
        { P_DEC, q4::T_IQ4_XS, 8192, 2048 },   { P_DEC, q4::T_IQ4_XS, 2048, 4096 },
    };

    std::mt19937 rng(0x5eed);
    std::printf("%-8s %-7s %7s %6s %10s %9s %8s\n", "path", "type", "n_out", "n_in", "MB", "us/call", "GB/s");
    for (const bcase & c : cases) {
        char name[96];
        std::snprintf(name, sizeof name, "%s %s %dx%d", path_name(c.p), q4::type_name(c.type), c.n_out, c.n_in);
        if (only != nullptr && std::strstr(name, only) == nullptr) {
            continue;
        }
        const uint64_t rb    = q4::row_bytes(c.type, c.n_in);
        const uint64_t bytes = rb * (uint64_t) c.n_out;
        const uint64_t step  = (bytes + 255) & ~(uint64_t) 255;
        const int      K     = (int) std::max<uint64_t>(2, std::min<uint64_t>(256, (256ull << 20) / step + 1));
        std::vector<uint32_t> hw((size_t) (step / 4));
        for (auto & u : hw) {
            u = rng() & 0x3bff3bffu;  // finite FP16 / BF16 / F32 fields wherever they fall
        }
        uint8_t * w = sycl::malloc_device<uint8_t>((size_t) (step * (uint64_t) K), q);
        for (int k = 0; k < K; ++k) {
            q.memcpy(w + (uint64_t) k * step, hw.data(), (size_t) step);
        }
        std::vector<float> hx((size_t) c.n_in);
        std::normal_distribution<float> nd;
        for (auto & v : hx) {
            v = nd(rng);
        }
        float *       x   = sycl::malloc_device<float>((size_t) c.n_in, q);
        const int64_t ldq = q4_xq_row_floats(c.n_in, 2);
        float *       xq  = sycl::malloc_device<float>((size_t) ldq, q);
        float *       y   = sycl::malloc_device<float>((size_t) c.n_out, q);
        q.memcpy(x, hx.data(), hx.size() * sizeof(float)).wait();

        q4a_mm a{};
        a.w.type      = c.type;
        a.w.n_in      = c.n_in;
        a.w.n_out     = c.n_out;
        a.w.row_bytes = rb;
        a.x           = x;
        a.ldx         = c.n_in;
        a.y           = y;
        a.ldy         = c.n_out;
        a.T           = 1;
        int  k        = 0;
        auto run      = [&] {
            a.w.data = w + (uint64_t) (k++ % K) * step;
            if (c.p == P_DEC) {
                q4s_dec_mm(q, a);
            } else if (c.p == P_CANON) {
                q4s_gemv(q, a);
            } else {
                const int P = c.p == P_FAST2 ? 2 : 1;
                q4a_mm    b = a;
                if (q4f_quantised(c.type)) {
                    q4a_mm qa = a;
                    qa.y      = xq;
                    qa.ldy    = (int32_t) ldq;
                    q4s_quant_fast(q, qa, P);
                    b.x   = xq;
                    b.ldx = (int32_t) ldq;
                }
                q4s_gemv_fast(q, b, P);
            }
        };
        bool ok = true;
        try {
            for (int i = 0; i < 4; ++i) {
                run();
            }
            q.wait_and_throw();
        } catch (const std::exception & e) {
            std::printf("%-40s refused: %s\n", name, e.what());
            ok = false;
        }
        if (ok) {
            int        iters = 0;
            double     el    = 0.0;
            const auto t0    = std::chrono::steady_clock::now();
            do {
                for (int i = 0; i < 20; ++i) {
                    run();
                }
                iters += 20;
                q.wait();
                el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            } while (el < 0.3);
            const double us = el / iters * 1e6;
            std::printf("%-8s %-7s %7d %6d %10.2f %9.1f %8.1f\n", path_name(c.p), q4::type_name(c.type), c.n_out,
                        c.n_in, (double) bytes / 1e6, us, (double) bytes / (us * 1e3));
        }
        if (ok && c.p == P_DEC) {  // against the canonical GEMV on the same weights: the largest relative error
            float * yc = sycl::malloc_device<float>((size_t) c.n_out, q);
            a.w.data   = w;
            q4s_dec_mm(q, a);
            q4a_mm ac = a;
            ac.y      = yc;
            q4s_gemv(q, ac);
            q.wait();
            std::vector<float> h1((size_t) c.n_out), h2((size_t) c.n_out);
            q.memcpy(h1.data(), y, h1.size() * sizeof(float));
            q.memcpy(h2.data(), yc, h2.size() * sizeof(float)).wait();
            double worst = 0.0, scale = 0.0;
            for (size_t i = 0; i < h1.size(); ++i) {
                scale = std::max(scale, (double) std::fabs(h2[i]));
            }
            for (size_t i = 0; i < h1.size(); ++i) {
                worst = std::max(worst, (double) std::fabs(h1[i] - h2[i]) / (scale > 0 ? scale : 1.0));
            }
            std::printf("         vs canonical: max |diff| / max |y| = %.3g\n", worst);
            sycl::free(yc, q);
        }
        sycl::free(w, q);
        sycl::free(x, q);
        sycl::free(xq, q);
        sycl::free(y, q);
    }
    // A/B, alternated in one process (the iGPU's clocks drift with its heat): Q4_DECBENCH_AB=1 compares the Q8_0
    // kernels (one work-group per row, one sub-group per row, the fast GEMV at prec 2)
    if (const char * ab = std::getenv("Q4_DECBENCH_AB"); ab != nullptr && std::strcmp(ab, "1") == 0) {
        const int32_t shapes[][2] = { { 260, 8192 }, { 512, 2048 }, { 2048, 512 }, { 1024, 2048 } };
        for (const auto & sh : shapes) {
            const uint64_t rb    = q4::row_bytes(q4::T_Q8_0, sh[1]);
            const uint64_t bytes = rb * (uint64_t) sh[0];
            const uint64_t step  = (bytes + 255) & ~(uint64_t) 255;
            const int      K     = (int) std::max<uint64_t>(2, std::min<uint64_t>(256, (256ull << 20) / step + 1));
            std::vector<uint32_t> hw((size_t) (step / 4));
            for (auto & u : hw) {
                u = rng() & 0x3bff3bffu;
            }
            uint8_t * w = sycl::malloc_device<uint8_t>((size_t) (step * (uint64_t) K), q);
            for (int k = 0; k < K; ++k) {
                q.memcpy(w + (uint64_t) k * step, hw.data(), (size_t) step);
            }
            std::vector<float> hx((size_t) sh[1]);
            std::normal_distribution<float> nd;
            for (auto & v : hx) {
                v = nd(rng);
            }
            const int64_t ldq = q4_xq_row_floats(sh[1], 2);
            float *       x   = sycl::malloc_device<float>((size_t) sh[1], q);
            float *       xq  = sycl::malloc_device<float>((size_t) ldq, q);
            float *       y   = sycl::malloc_device<float>((size_t) sh[0], q);
            float *       y2  = sycl::malloc_device<float>((size_t) sh[0], q);
            q.memcpy(x, hx.data(), hx.size() * sizeof(float)).wait();
            q4a_mm a{};
            a.w.type      = q4::T_Q8_0;
            a.w.n_in      = sh[1];
            a.w.n_out     = sh[0];
            a.w.row_bytes = rb;
            a.x           = x;
            a.ldx         = sh[1];
            a.y           = y;
            a.ldy         = sh[0];
            a.T           = 1;
            int  k        = 0;
            auto launch   = [&](int v, q4a_mm & m) {
                if (v == 0) {
                    launch_dec_q8_0_sg16<1>(q, m, (size_t) sh[0], (size_t) 16 * sizeof(float));
                } else if (v == 1) {
                    launch_dec_q8_0_rows_sg16<1>(q, m, (size_t) ((sh[0] + 7) / 8));
                } else {
                    q4a_mm qa = m;
                    qa.y      = xq;
                    qa.ldy    = (int32_t) ldq;
                    q4s_quant_fast(q, qa, 2);
                    q4a_mm b = m;
                    b.x      = xq;
                    b.ldx    = (int32_t) ldq;
                    q4s_gemv_fast(q, b, 2);
                }
            };
            auto meas = [&](int v) {
                const auto t0 = std::chrono::steady_clock::now();
                int        it = 0;
                double     el = 0.0;
                do {
                    for (int i = 0; i < 20; ++i) {
                        a.w.data = w + (uint64_t) (k++ % K) * step;
                        launch(v, a);
                    }
                    it += 20;
                    q.wait();
                    el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                } while (el < 0.15);
                return el / it * 1e6;
            };
            // the two sub-group kernels against each other on the same weights
            a.w.data = w;
            launch(0, a);
            q4a_mm b = a;
            b.y      = y2;
            launch(1, b);
            q.wait();
            std::vector<float> h1((size_t) sh[0]), h2((size_t) sh[0]);
            q.memcpy(h1.data(), y, h1.size() * sizeof(float));
            q.memcpy(h2.data(), y2, h2.size() * sizeof(float)).wait();
            double worst = 0.0, scale = 0.0;
            for (size_t i = 0; i < h1.size(); ++i) {
                scale = std::max(scale, (double) std::fabs(h1[i]));
            }
            for (size_t i = 0; i < h1.size(); ++i) {
                worst = std::max(worst, (double) std::fabs(h1[i] - h2[i]) / (scale > 0 ? scale : 1.0));
            }
            for (int v = 0; v < 3; ++v) {
                meas(v);
            }
            std::printf("A/B q8_0 %dx%d us (rows vs group: %.3g):", sh[0], sh[1], worst);
            for (int round = 0; round < 3; ++round) {
                const double g = meas(0), rw = meas(1), f = meas(2);
                std::printf("  group %.1f rows %.1f gemvf2 %.1f", g, rw, f);
            }
            std::printf("\n");
            sycl::free(w, q);
            sycl::free(x, q);
            sycl::free(xq, q);
            sycl::free(y, q);
            sycl::free(y2, q);
        }
    }
    return 0;
}
