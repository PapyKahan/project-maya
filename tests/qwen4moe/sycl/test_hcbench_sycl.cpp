// Project Maya - qwen4moe
//
// test_hcbench_sycl.cpp - a decode hyper-connection bench, not a test: the stream mixer (hc_up_mix) at a Qwen4
// layer's shape (hc 4, n_embd 2048, rank 256) through the canonical kernel and the fast kernels the SYCL backend
// picks for its weight type, at one and two tokens, with the weights rotated through copies of 256 MB or more (no
// cache reuse) and the paths interleaved. Prints us per call, GB/s of the weight bytes, and max |fast - canonical| /
// max |canonical|. Runs only with Q4_HCBENCH=1 (a plain test run skips it).

#if !defined(SYCL_LANGUAGE_VERSION)
#    error "test_hcbench_sycl.cpp: compile with icpx -fsycl"
#endif

#include "../../../src/qwen4moe/gpu/q4k_gemvf.h"
#include "../../../src/qwen4moe/sycl/q4s_decode_fast.cpp"
#include "../../../src/qwen4moe/sycl/q4s_gemvf.cpp"
#include "../../../src/qwen4moe/sycl/q4s_hc.cpp"
#include "q4_gguf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int hc = 4, n_embd = 2048, rank = 256;

template <class F> double time_us(sycl::queue & q, F && f) {
    for (int i = 0; i < 4; ++i) {
        f();
    }
    q.wait_and_throw();
    int        it = 0;
    double     el = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    do {
        for (int i = 0; i < 20; ++i) {
            f();
        }
        it += 20;
        q.wait();
        el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    } while (el < 0.3);
    return el / it * 1e6;
}

}  // namespace

int main() {
    const char * on = std::getenv("Q4_HCBENCH");
    if (on == nullptr || std::strcmp(on, "1") != 0) {
        std::printf("test_hcbench: skipped (set Q4_HCBENCH=1)\n");
        return 0;
    }
    sycl::queue  q{ sycl::gpu_selector_v, sycl::property::queue::in_order{} };
    std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    std::mt19937                    rng(0x4c);
    std::normal_distribution<float> nd;

    const uint32_t types[] = { q4::T_Q8_0, q4::T_Q4_K };
    for (uint32_t ty : types) {
        const uint64_t rb    = q4::row_bytes(ty, rank);
        const uint64_t bytes = rb * (uint64_t) (hc * n_embd);
        const int      ncopy = (int) std::max<uint64_t>(1, (256ull << 20) / bytes);
        // finite weights: random bytes with every FP16 scale field masked into range
        std::vector<uint8_t> hw((size_t) bytes);
        for (auto & b : hw) {
            b = (uint8_t) rng();
        }
        for (uint64_t r = 0; r < (uint64_t) (hc * n_embd); ++r) {
            uint8_t * row = hw.data() + r * rb;
            if (ty == q4::T_Q8_0) {
                for (int b = 0; b < rank / 32; ++b) {
                    row[34 * b + 1] &= 0x1b;  // d below 2^-3
                }
            } else {
                for (int b = 0; b < rank / 256; ++b) {
                    row[144 * b + 1] &= 0x1b;
                    row[144 * b + 3] &= 0x1b;
                }
            }
        }
        uint8_t * w = sycl::malloc_device<uint8_t>((size_t) (bytes * ncopy), q);
        for (int c = 0; c < ncopy; ++c) {
            q.memcpy(w + bytes * c, hw.data(), (size_t) bytes);
        }
        q.wait();
        for (int T = 1; T <= 2; ++T) {
            std::vector<float> hxn((size_t) T * hc * n_embd), hlo((size_t) T * rank);
            for (auto & v : hxn) {
                v = nd(rng);
            }
            for (auto & v : hlo) {
                v = nd(rng) * 0.1f;
            }
            float * xn  = sycl::malloc_device<float>(hxn.size(), q);
            float * lo  = sycl::malloc_device<float>(hlo.size(), q);
            float * out = sycl::malloc_device<float>((size_t) T * n_embd, q);
            q.memcpy(xn, hxn.data(), hxn.size() * sizeof(float));
            q.memcpy(lo, hlo.data(), hlo.size() * sizeof(float)).wait();
            q4a_hc_mix a{};
            a.w_up.type      = ty;
            a.w_up.n_in      = rank;
            a.w_up.n_out     = hc * n_embd;
            a.w_up.row_bytes = rb;
            a.w_up.scale     = 1.0f;
            a.w_up.data      = w;
            a.xn             = xn;
            a.ldx            = hc * n_embd;
            a.lo             = lo;
            a.ldl            = rank;
            a.mixed          = out;
            a.ldm            = n_embd;
            a.T              = T;
            a.hc             = hc;
            a.n_embd         = n_embd;
            const bool q8    = ty == q4::T_Q8_0;
            auto       fast  = [&](const q4a_hc_mix & m) {
                if (q8) {
                    q4s_hc_up_mix_q8(q, m);
                } else {
                    q4s_hc_up_mix_q4k(q, m);
                }
            };
            std::vector<float> yc((size_t) T * n_embd), yf((size_t) T * n_embd);
            q4s_hc_up_mix(q, a);
            q.memcpy(yc.data(), out, yc.size() * sizeof(float)).wait();
            fast(a);
            q.memcpy(yf.data(), out, yf.size() * sizeof(float)).wait();
            double md = 0.0, my = 0.0;
            for (size_t k = 0; k < yc.size(); ++k) {
                md = std::max(md, (double) std::fabs(yf[k] - yc[k]));
                my = std::max(my, (double) std::fabs(yc[k]));
            }
            int c = 0;
            std::printf("%-5s T=%d  fast vs canonical %.3g\n", q4::type_name(ty), T, my > 0.0 ? md / my : md);
            for (int rnd = 0; rnd < 2; ++rnd) {
                const double tc = time_us(q, [&] {
                    a.w_up.data = w + bytes * (uint64_t) (c++ % ncopy);
                    q4s_hc_up_mix(q, a);
                });
                const double tf = time_us(q, [&] {
                    a.w_up.data = w + bytes * (uint64_t) (c++ % ncopy);
                    fast(a);
                });
                std::printf("      canonical %7.1f us %6.1f GB/s   fast %7.1f us %6.1f GB/s\n", tc,
                            (double) bytes / (tc * 1e3), tf, (double) bytes / (tf * 1e3));
            }
            sycl::free(xn, q);
            sycl::free(lo, q);
            sycl::free(out, q);
        }
        sycl::free(w, q);
    }
    return 0;
}
