// Project Maya - qwen4moe
//
// test_moebench_sycl.cpp - a decode MoE bench, not a test: one token's routed experts (8 of 256, n_embd 2048, n_ff
// 512) through the launchers the SYCL backend picks for them, per weight type: the gate/up pass then the down pass,
// a fresh draw of experts per call over 256-expert tensors (no cache reuse). Prints us per pass and GB/s of the
// expert bytes read. Runs only with Q4_MOEBENCH=1 (a plain test run skips it); Q4_MOEBENCH_ONLY=<substring> keeps
// the cases whose name holds it.

#if !defined(SYCL_LANGUAGE_VERSION)
#    error "test_moebench_sycl.cpp: compile with icpx -fsycl"
#endif

#include "../../../src/qwen4moe/gpu/q4k_gemvf.h"
#include "../../../src/qwen4moe/sycl/q4s_decode_fast.cpp"
#include "../../../src/qwen4moe/sycl/q4s_elem.cpp"
#include "../../../src/qwen4moe/sycl/q4s_gemvf.cpp"
#include "../../../src/qwen4moe/sycl/q4s_moe.cpp"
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

constexpr int n_embd = 2048, n_ff = 512, n_exp = 256, k_sel = 8, n_draw = 64, P = 2;

struct experts {
    q4_wdesc w;
    uint8_t * dev = nullptr;
};

experts make_experts(sycl::queue & q, std::mt19937 & rng, uint32_t type, int n_in, int n_out) {
    experts e;
    e.w.type          = type;
    e.w.n_in          = n_in;
    e.w.n_out         = n_out;
    e.w.row_bytes     = q4::row_bytes(type, n_in);
    e.w.expert_stride = (e.w.row_bytes * (uint64_t) n_out + 255) & ~(uint64_t) 255;
    const uint64_t n  = e.w.expert_stride * (uint64_t) n_exp;
    std::vector<uint32_t> h((size_t) (n / 4));
    for (auto & u : h) {
        u = rng() & 0x3bff3bffu;  // finite FP16 scale fields wherever they fall
    }
    e.dev = sycl::malloc_device<uint8_t>((size_t) n, q);
    q.memcpy(e.dev, h.data(), (size_t) n).wait();
    e.w.data = e.dev;
    return e;
}

const char * path_of_up(const q4a_moe & a) {
    if (q4s_moef_iq_up_supported(a)) {
        return "moef_iq";
    }
    if (q4s_moevf_supported(a.gate.type, a.gate.row_bytes)) {
        return q4s_moef_gu_supported(a.gate.type, a.gate.row_bytes) ? "moef_gu" : "moevf";
    }
    return q4s_moef_q4k_up_supported(a) ? "moef_q4k" : "canon";
}

const char * path_of_down(const q4a_moe & a) {
    if (q4s_moef_iq_down_supported(a)) {
        return "moef_iq";
    }
    if (q4s_moevf_supported(a.down.type, a.down.row_bytes)) {
        return "moevf";
    }
    return q4s_moef_q4k_down_supported(a) ? "moef_q4k" : "canon";
}

// the backend's decode dispatch (q4s_backend.cpp moe_up / moe_down) for one token
void run_up(sycl::queue & q, q4a_moe & a, float * qx) {
    if (q4s_moef_iq_up_supported(a)) {
        q4s_moef_iq_up(q, a);
        return;
    }
    if (!q4s_moevf_supported(a.gate.type, a.gate.row_bytes)) {
        if (q4s_moef_q4k_up_supported(a)) {
            q4s_moef_q4k_up(q, a);
        } else {
            q4s_moe_up(q, a);
        }
        return;
    }
    q4a_moevf g{};
    g.mm.w = a.gate;
    g.mm.T = a.T;
    g.sel  = a.sel;
    g.lsel = a.lsel;
    g.k0   = a.k0;
    g.k_il = a.k_il;
    g.x    = a.cur;
    g.ldx  = a.ldx;
    if (q4f_quantised(a.gate.type)) {
        const int64_t ldq = q4_xq_row_floats(n_embd, P);
        q4a_mm        mm{};
        mm.w   = a.gate;
        mm.x   = a.cur;
        mm.ldx = a.ldx;
        mm.y   = qx;
        mm.ldy = (int32_t) ldq;
        mm.T   = a.T;
        q4s_quant_fast(q, mm, P);
        g.x   = qx;
        g.ldx = (int32_t) ldq;
    }
    g.y   = a.act;
    g.ldy = a.lda;
    if (q4s_moef_gu_supported(a.gate.type, a.gate.row_bytes)) {
        q4s_moef_gu_swiglu(q, g, a.up, P);
        return;
    }
    q4s_moevf_rows(q, g, P);
    g.mm.w = a.up;
    g.y    = a.act + a.n_ff;
    q4s_moevf_rows(q, g, P);
    q4a_elem e{};
    e.op   = q4_elem_swiglu;
    e.a    = a.act;
    e.lda  = a.lda;
    e.b    = a.act + a.n_ff;
    e.ldb  = a.lda;
    e.y    = a.act;
    e.ldy  = a.lda;
    e.rows = a.T * a.k0;
    e.n    = a.n_ff;
    q4s_elem(q, e);
}

void run_down(sycl::queue & q, q4a_moe & a, float * qa) {
    if (q4s_moef_iq_down_supported(a)) {
        q4s_moef_iq_down(q, a);
        return;
    }
    if (!q4s_moevf_supported(a.down.type, a.down.row_bytes)) {
        if (q4s_moef_q4k_down_supported(a)) {
            q4s_moef_q4k_down(q, a);
        } else {
            q4s_moe_down(q, a);
        }
        return;
    }
    const int64_t ldq = q4_xq_row_floats(n_ff, P);
    q4a_moevf     g{};
    g.mm.w = a.down;
    g.mm.T = a.T;
    g.sel  = a.sel;
    g.lsel = a.lsel;
    g.k0   = a.k0;
    g.k_il = a.k_il;
    g.src  = a.act;
    g.ldq  = a.lda;
    if (q4f_quantised(a.down.type)) {
        q4a_mm mm{};
        mm.w   = a.down;
        mm.x   = a.act;
        mm.ldx = a.lda;
        mm.y   = qa;
        mm.ldy = (int32_t) ldq;
        mm.T   = a.T * a.k0;
        q4s_quant_fast(q, mm, P);
        g.src = qa;
        g.ldq = (int32_t) ldq;
    }
    g.wts  = a.wts;
    g.lwt  = a.lwt;
    g.y    = a.out;
    g.ldy  = a.ldo;
    q4s_moevf_down(q, g, P);
}

template <class K> void private_mem(sycl::queue & q, const char * name) {
    const auto id = sycl::get_kernel_id<K>();
    auto       kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(q.get_context(), { q.get_device() }, { id });
    const auto k  = kb.get_kernel(id);
    std::printf("%-22s private %zu B\n", name,
                (size_t) k.get_info<sycl::info::kernel_device_specific::private_mem_size>(q.get_device()));
}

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
    const char * on = std::getenv("Q4_MOEBENCH");
    if (on == nullptr || std::strcmp(on, "1") != 0) {
        std::printf("test_moebench: skipped (set Q4_MOEBENCH=1)\n");
        return 0;
    }
    const char * only = std::getenv("Q4_MOEBENCH_ONLY");
    sycl::queue  q{ sycl::gpu_selector_v, sycl::property::queue::in_order{} };
    std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    std::mt19937 rng(0x5eed);

    // n_draw draws of 8 distinct experts, rotated per call
    std::vector<int32_t> hsel((size_t) (n_draw * k_sel));
    for (int d = 0; d < n_draw; ++d) {
        std::vector<int32_t> ids(n_exp);
        for (int i = 0; i < n_exp; ++i) {
            ids[i] = i;
        }
        std::shuffle(ids.begin(), ids.end(), rng);
        std::copy(ids.begin(), ids.begin() + k_sel, hsel.begin() + d * k_sel);
    }
    int32_t * sel = sycl::malloc_device<int32_t>(hsel.size(), q);
    q.memcpy(sel, hsel.data(), hsel.size() * sizeof(int32_t)).wait();
    std::vector<float> hw((size_t) k_sel, 1.0f / k_sel), hx((size_t) n_embd);
    std::normal_distribution<float> nd;
    for (auto & v : hx) {
        v = nd(rng);
    }
    float * wts = sycl::malloc_device<float>((size_t) k_sel, q);
    float * cur = sycl::malloc_device<float>((size_t) n_embd, q);
    float * act = sycl::malloc_device<float>((size_t) (k_sel * 2 * n_ff), q);
    float * out = sycl::malloc_device<float>((size_t) n_embd, q);
    float * qx  = sycl::malloc_device<float>((size_t) q4_xq_row_floats(n_embd, P), q);
    float * qa  = sycl::malloc_device<float>((size_t) (k_sel * q4_xq_row_floats(n_ff, P)), q);
    q.memcpy(wts, hw.data(), hw.size() * sizeof(float));
    q.memcpy(cur, hx.data(), hx.size() * sizeof(float));
    q.memset(act, 0, (size_t) (k_sel * 2 * n_ff) * sizeof(float)).wait();
    float * zeros = sycl::malloc_device<float>((size_t) (k_sel * n_embd), q);  // the canonical kernels' lane and sh
    q.memset(zeros, 0, (size_t) (k_sel * n_embd) * sizeof(float)).wait();

    // the moef_iq kernels' private memory per work-item (spilled registers live there)
    private_mem<q4s_k_moef_iq_up<q4::T_IQ1_S>>(q, "moef_iq_up<IQ1_S>");
    private_mem<q4s_k_moef_iq_up<q4::T_IQ1_M>>(q, "moef_iq_up<IQ1_M>");
    private_mem<q4s_k_moef_iq_up<q4::T_IQ2_XS>>(q, "moef_iq_up<IQ2_XS>");
    private_mem<q4s_k_moef_iq_down<q4::T_IQ1_M>>(q, "moef_iq_down<IQ1_M>");
    private_mem<q4s_k_moef_q4k_up_sg16>(q, "moef_q4k_up_sg16");
    const uint32_t types[] = { q4::T_IQ2_XXS, q4::T_IQ2_XS, q4::T_IQ2_S, q4::T_IQ3_S, q4::T_IQ3_XXS,
                               q4::T_IQ1_S,   q4::T_IQ1_M,  q4::T_Q4_K };
    std::printf("%-8s %-5s %-11s %9s %8s\n", "type", "pass", "path", "us", "GB/s");
    for (uint32_t ty : types) {
        if (only != nullptr && std::strstr(q4::type_name(ty), only) == nullptr) {
            continue;
        }
        experts gate = make_experts(q, rng, ty, n_embd, n_ff);
        experts up   = make_experts(q, rng, ty, n_embd, n_ff);
        experts down = make_experts(q, rng, ty, n_ff, n_embd);
        q4a_moe a{};
        a.gate   = gate.w;
        a.up     = up.w;
        a.down   = down.w;
        a.cur    = cur;
        a.ldx    = n_embd;
        a.T      = 1;
        a.sel    = sel;
        a.lsel   = k_sel;
        a.k0     = k_sel;
        a.k_il   = k_sel;
        a.wts    = wts;
        a.lwt    = k_sel;
        a.act    = act;
        a.lda    = 2 * n_ff;
        a.out    = out;
        a.ldo    = n_embd;
        a.n_ff   = n_ff;
        a.n_embd = n_embd;
        a.n_expert = n_exp;
        int  d   = 0;
        auto up_ = [&] {
            a.sel = sel + (d++ % n_draw) * k_sel;
            run_up(q, a, qx);
        };
        auto dn_ = [&] {
            a.sel = sel + (d++ % n_draw) * k_sel;
            run_down(q, a, qa);
        };
        // the fast dispatch against the canonical kernels on one draw: max |diff| / max |y| of the layer output
        try {
            std::vector<float> yf((size_t) n_embd), yc((size_t) n_embd);
            run_up(q, a, qx);
            run_down(q, a, qa);
            q.memcpy(yf.data(), out, yf.size() * sizeof(float)).wait();
            q4a_moe c = a;
            c.lane    = zeros;
            c.ldlane  = n_embd;
            c.sh      = zeros;
            c.ldh     = n_embd;
            q4s_moe_up(q, c);
            q4s_moe_down(q, c);
            q.memcpy(yc.data(), out, yc.size() * sizeof(float)).wait();
            double md = 0.0, my = 0.0;
            for (int i = 0; i < n_embd; ++i) {
                md = std::max(md, (double) std::fabs(yf[i] - yc[i]));
                my = std::max(my, (double) std::fabs(yc[i]));
            }
            std::printf("%-8s check fast vs canonical: %.3g\n", q4::type_name(ty), my > 0.0 ? md / my : md);
        } catch (const std::exception & ex) {
            std::printf("%-8s check refused: %s\n", q4::type_name(ty), ex.what());
        }
        const double gu_bytes = 2.0 * (double) (gate.w.row_bytes * n_ff) * k_sel;
        const double dn_bytes = (double) (down.w.row_bytes * n_embd) * k_sel;
        // once per type; the Q4_K gate/up pass: the sub-group-16 kernel and the portable one, interleaved twice
        const bool k4_up = !q4s_moef_iq_up_supported(a) && !q4s_moevf_supported(a.gate.type, a.gate.row_bytes) &&
                           q4s_moef_q4k_up_supported(a);
        for (int rnd = 0; rnd < (k4_up ? 4 : 1); ++rnd) {
            q4s_moef_q4k_up_sg16_on = !k4_up || (rnd & 1) == 0;
            char path_up[32];
            std::snprintf(path_up, sizeof path_up, k4_up ? "%s/%s" : "%s", path_of_up(a),
                          q4s_moef_q4k_up_sg16_on ? "sg16" : "port");
            const char * path_dn = path_of_down(a);
            try {
                const double us_up = time_us(q, up_);
                std::printf("%-8s %-5s %-11s %9.1f %8.1f\n", q4::type_name(ty), "up", path_up, us_up,
                            gu_bytes / (us_up * 1e3));
            } catch (const std::exception & ex) {
                std::printf("%-8s up refused: %s\n", q4::type_name(ty), ex.what());
            }
            try {
                const double us_dn = time_us(q, dn_);
                std::printf("%-8s %-5s %-11s %9.1f %8.1f\n", q4::type_name(ty), "down", path_dn, us_dn,
                            dn_bytes / (us_dn * 1e3));
            } catch (const std::exception & ex) {
                std::printf("%-8s down refused: %s\n", q4::type_name(ty), ex.what());
            }
        }
        q4s_moef_q4k_up_sg16_on = true;
        sycl::free(gate.dev, q);
        sycl::free(up.dev, q);
        sycl::free(down.dev, q);
    }
    return 0;
}
