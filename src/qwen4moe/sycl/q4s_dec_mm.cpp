// Project Maya - qwen4moe
//
// sycl/q4s_dec_mm.cpp - SYCL launchers for coalesced T = 1..8 exact FP32 dense decode GEMVs and fused
// shared-expert gate+up+SwiGLU (gpu/q4k_dec_mm.h).

#include "q4s_dec_mm.h"

using q4g_stream_t = void *;

#include "../gpu/q4k_dec_mm.h"
#include "../gpu/q4k_gemvf.h"  // q4f_iq4nl4: the IQ4_NL table lookup of four nibbles

template <int G32, int TC> class q4s_k_dec_f32;
template <int G32, int TC> class q4s_k_dec_f32_multi;
template <int G32, int TC> class q4s_k_dec_bf16;
template <int G32, int TC> class q4s_k_dec_bf16_multi;
template <int G32, int TC> class q4s_k_dec_q4k;
template <int G32, int TC> class q4s_k_dec_q4k_multi;
template <int G32, int TC> class q4s_k_dec_q5k;
template <int G32, int TC> class q4s_k_dec_q5k_multi;
template <int G32, int TC> class q4s_k_dec_q8_0;
template <int G32, int TC> class q4s_k_shexp_gu_swiglu_q5k;
#if Q4_SYCL_SG == 16
template <int TC> class q4s_k_dec_q4k_sg16;
template <int TC> class q4s_k_dec_q4k_multi_sg16;
template <int TC> class q4s_k_dec_q5k_sg16;
template <int TC> class q4s_k_dec_q5k_multi_sg16;
template <int TC> class q4s_k_dec_q8_0_sg16;
template <int TC> class q4s_k_dec_iq4xs_lut_sg16;
template <int TC> class q4s_k_dec_q8_0_rows_sg16;
template <int S, int TC> class q4s_k_dec_q8_0_split_sg16;
template <int TC> class q4s_k_shexp_gu_swiglu_q5k_sg16;
#endif

namespace {

#if Q4_SYCL_SG == 16
constexpr int q4s_dec_sg16_nt = 128;

inline void q4s_ld_q8_2(const uint8_t * p, bool aligned8, uint32_t & a, uint32_t & b) {
    if (aligned8) {
        const sycl::uint2 qv = *reinterpret_cast<const sycl::uint2 *>(p);
        a                    = qv.x();
        b                    = qv.y();
    } else {
        a = q4d_le32(p);
        b = q4d_le32(p + 4);
    }
}

// A Q4_K / Q5_K block as one lane of a sub-group holds it (16 lanes over its 256 values; j64 = l16 / 4: the lane's
// 64-value run, sub-blocks 2 j64 and 2 j64 + 1): its 16 values one per byte (vl*: its 8 low-nibble values, vh*: its 8
// high-nibble values) and the scale / min pairs of its two sub-blocks
struct q4s_kblk_w16 {
    uint32_t vla, vlb, vha, vhb;
    float    dl0, ml0, dl1, ml1;
};

// hd: the block's 16 header bytes (d, dmin, the 12 scale bytes); the six-bit scales and mins of the lane's two
// sub-blocks taken out in bits 0-5 and 8-13 of one word each (get_scale_min_k4)
inline void q4s_kblk_scales(sycl::uint4 hd, int j64, q4s_kblk_w16 & w) {
    const int      ssh = 16 * (j64 & 1);
    const uint32_t dm = hd.x(), sw0 = hd.y(), sw1 = hd.z(), sw2 = hd.w();
    const float    d   = q4_f16_to_f32((uint16_t) (dm & 0xffffu));
    const float    dmn = q4_f16_to_f32((uint16_t) (dm >> 16));
    const uint32_t scp =
        j64 >= 2 ? (((sw2 >> ssh) & 0x0f0fu) | ((sw0 >> (ssh + 2)) & 0x3030u)) : ((sw0 >> ssh) & 0x3f3fu);
    const uint32_t mnp =
        j64 >= 2 ? (((sw2 >> (ssh + 4)) & 0x0f0fu) | ((sw1 >> (ssh + 2)) & 0x3030u)) : ((sw1 >> ssh) & 0x3f3fu);
    w.dl0 = d * (float) (scp & 0xffu);
    w.ml0 = -(dmn * (float) (mnp & 0xffu));
    w.dl1 = d * (float) (scp >> 8);
    w.ml1 = -(dmn * (float) (mnp >> 8));
}

inline float q4s_kblk_v(uint32_t v, int k) {
    return (float) ((v >> (8 * k)) & 0xffu);
}

// the lane's 16 activations of a block (8 at its low-nibble positions, 8 at its high-nibble ones) and their sums
inline void q4s_kblk_x16(const float * xlo, bool xa16, float (&l)[8], float & sl, float (&h)[8], float & sh) {
    q4d_ld4_x(xlo, xa16, l[0], l[1], l[2], l[3]);
    q4d_ld4_x(xlo + 4, xa16, l[4], l[5], l[6], l[7]);
    q4d_ld4_x(xlo + 32, xa16, h[0], h[1], h[2], h[3]);
    q4d_ld4_x(xlo + 36, xa16, h[4], h[5], h[6], h[7]);
    sl = ((l[0] + l[1]) + (l[2] + l[3])) + ((l[4] + l[5]) + (l[6] + l[7]));
    sh = ((h[0] + h[1]) + (h[2] + h[3])) + ((h[4] + h[5]) + (h[6] + h[7]));
}

// rows of one sub-group in the Q4_K and Q5_K dec_mm kernels: they share the activation loads
constexpr int q4s_k_rows = 2;

// the words of Q4_K block b one lane needs: the 16 header bytes (the same for every lane) and its 8 nibble bytes;
// a16: b is 16-byte aligned (vector loads), else byte loads
inline void q4s_q4k_ld16(const uint8_t * b, bool a16, int l16, sycl::uint4 & hd, sycl::uint2 & qs) {
    if (a16) {
        hd = *reinterpret_cast<const sycl::uint4 *>(b);
        qs = *reinterpret_cast<const sycl::uint2 *>(b + 16 + 8 * l16);
    } else {
        hd = sycl::uint4(q4d_le32(b), q4d_le32(b + 4), q4d_le32(b + 8), q4d_le32(b + 12));
        qs = sycl::uint2(q4d_le32(b + 16 + 8 * l16), q4d_le32(b + 20 + 8 * l16));
    }
}

inline q4s_kblk_w16 q4s_q4k_dec16(sycl::uint4 hd, sycl::uint2 qs, int j64) {
    q4s_kblk_w16 w;
    q4s_kblk_scales(hd, j64, w);
    w.vla = qs.x() & 0x0f0f0f0fu;
    w.vlb = qs.y() & 0x0f0f0f0fu;
    w.vha = (qs.x() >> 4) & 0x0f0f0f0fu;
    w.vhb = (qs.y() >> 4) & 0x0f0f0f0fu;
    return w;
}

template <int TC>
inline void q4s_dec_q4k_sg16_body(const q4_item & it, const q4a_mm & a, int bx0) {
    constexpr int   R    = q4s_k_rows;
    const int       tid  = it.tid();
    const int       sgi  = tid >> 4;
    const int       l16  = tid & 15;
    const int       r0   = ((it.bx() - bx0) * 8 + sgi) * R;
    const uint8_t * base = q4d_expert(a.w, 0);
    if (base == nullptr || r0 >= a.w.n_out) {
        return;
    }
    const sycl::sub_group sg   = it.ndi.get_sub_group();
    const bool            a16  = ((uintptr_t) base & 15u) == 0u && (a.w.row_bytes & 15u) == 0u;
    const bool            xa16 = ((uintptr_t) a.x & 15u) == 0u && ((a.ldx & 3) == 0);
    const int             nb   = a.w.n_in / 256;
    const int             j64  = l16 >> 2;
    const int             o    = (l16 & 3) * 8;
    const uint8_t *       rw[R];
    Q4_UNROLL
    for (int k = 0; k < R; ++k) {
        const int r = r0 + k < a.w.n_out ? r0 + k : a.w.n_out - 1;  // a short last pair repeats its row, unstored
        rw[k]       = base + (uint64_t) r * a.w.row_bytes;
    }
    float acc[R][TC];
    Q4_UNROLL
    for (int k = 0; k < R; ++k) {
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            acc[k][t] = 0.0f;
        }
    }
    for (int bi = 0; bi < nb; ++bi) {
        sycl::uint4 hd[R];
        sycl::uint2 qs[R];
        Q4_UNROLL
        for (int k = 0; k < R; ++k) {  // every row's loads before any is used
            q4s_q4k_ld16(rw[k] + (uint64_t) bi * 144u, a16, l16, hd[k], qs[k]);
        }
        q4s_kblk_w16 w[R];
        Q4_UNROLL
        for (int k = 0; k < R; ++k) {
            w[k] = q4s_q4k_dec16(hd[k], qs[k], j64);
        }
        const int xoff = bi * 256 + 64 * j64 + o;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            const int ct = t < a.T ? t : 0;
            float     l[8], h[8], sl, sh;
            q4s_kblk_x16(a.x + (int64_t) ct * a.ldx + xoff, xa16, l, sl, h, sh);
            Q4_UNROLL
            for (int k = 0; k < R; ++k) {
                float slo = q4s_kblk_v(w[k].vla, 0) * l[0];
                slo       = q4_fma(q4s_kblk_v(w[k].vla, 1), l[1], slo);
                slo       = q4_fma(q4s_kblk_v(w[k].vla, 2), l[2], slo);
                slo       = q4_fma(q4s_kblk_v(w[k].vla, 3), l[3], slo);
                slo       = q4_fma(q4s_kblk_v(w[k].vlb, 0), l[4], slo);
                slo       = q4_fma(q4s_kblk_v(w[k].vlb, 1), l[5], slo);
                slo       = q4_fma(q4s_kblk_v(w[k].vlb, 2), l[6], slo);
                slo       = q4_fma(q4s_kblk_v(w[k].vlb, 3), l[7], slo);
                float shi = q4s_kblk_v(w[k].vha, 0) * h[0];
                shi       = q4_fma(q4s_kblk_v(w[k].vha, 1), h[1], shi);
                shi       = q4_fma(q4s_kblk_v(w[k].vha, 2), h[2], shi);
                shi       = q4_fma(q4s_kblk_v(w[k].vha, 3), h[3], shi);
                shi       = q4_fma(q4s_kblk_v(w[k].vhb, 0), h[4], shi);
                shi       = q4_fma(q4s_kblk_v(w[k].vhb, 1), h[5], shi);
                shi       = q4_fma(q4s_kblk_v(w[k].vhb, 2), h[6], shi);
                shi       = q4_fma(q4s_kblk_v(w[k].vhb, 3), h[7], shi);
                acc[k][t] = q4_fma(w[k].dl0, slo, acc[k][t]);
                acc[k][t] = q4_fma(w[k].ml0, sl, acc[k][t]);
                acc[k][t] = q4_fma(w[k].dl1, shi, acc[k][t]);
                acc[k][t] = q4_fma(w[k].ml1, sh, acc[k][t]);
            }
        }
    }
    Q4_UNROLL
    for (int k = 0; k < R; ++k) {
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            const float s = sycl::reduce_over_group(sg, acc[k][t], sycl::plus<float>());
            if (l16 == 0 && t < a.T && r0 + k < a.w.n_out) {
                q4k_mm_store<q4::T_Q4_K>(a, r0 + k, t, s);
            }
        }
    }
}

// IQ4_XS, one sub-group of 16 lanes per row, 8 rows per work-group. Per 256-value block [d f16][u16 high scale bits]
// [4 bytes low scale bits][128 nibble bytes], lane l16 takes the 8 nibble bytes 8 * l16 .. 8 * l16 + 7 (its 32-value
// group ib = l16 / 2, half h = l16 & 1): the low nibbles are values 8h .. 8h + 7 of the group, the high ones
// 16 + 8h .. 16 + 8h + 7. The IQ4_NL values come from a byte table the work-group first writes to group-local memory
// (entry b: the values of b's low and high nibble; one read per weight byte, cheaper on Xe2 than unpacking the
// nibbles through byte permutes). One FP32 sum of the 16 products per column, then acc += (d * (ls - 32)) * sum; the
// lanes added by reduce_over_group. A fixed order: the same bits on every run.
constexpr int q4s_iq4xs_lut_bytes = 256 * 2 * (int) sizeof(float);

// rows of one sub-group in the IQ4_XS dec_mm kernel: they share the activation loads
constexpr int q4s_iq4xs_rows = 2;

template <int TC>
inline void q4s_dec_iq4xs_lut_sg16_body(const q4_item & it, unsigned char * lds, const q4a_mm & a) {
    constexpr int  R   = q4s_iq4xs_rows;
    const int      tid = it.tid();
    sycl::float2 * lut = reinterpret_cast<sycl::float2 *>(lds);
    for (int e = tid; e < 256; e += q4s_dec_sg16_nt) {
        const uint32_t v = q4f_iq4nl4((uint32_t) e, 0);   // byte 0: the low nibble's value
        const uint32_t u = q4f_iq4nl4((uint32_t) e, 4);   // byte 0: the high nibble's value
        lut[e]           = sycl::float2((float) (int8_t) (v & 0xffu), (float) (int8_t) (u & 0xffu));
    }
    q4_sync(it);
    const int       sgi  = tid >> 4;
    const int       l16  = tid & 15;
    const int       r0   = (it.bx() * 8 + sgi) * R;
    const uint8_t * base = q4d_expert(a.w, 0);
    if (base == nullptr || r0 >= a.w.n_out) {
        return;
    }
    const sycl::sub_group sg   = it.ndi.get_sub_group();
    const bool            a8   = ((uintptr_t) base & 7u) == 0u && (a.w.row_bytes & 7u) == 0u;
    const bool            xa16 = ((uintptr_t) a.x & 15u) == 0u && ((a.ldx & 3) == 0);
    const int             nb   = a.w.n_in / 256;
    const int             ib   = l16 >> 1;
    const int             h8   = (l16 & 1) * 8;
    const uint8_t *       rw[R];
    Q4_UNROLL
    for (int k = 0; k < R; ++k) {
        const int r = r0 + k < a.w.n_out ? r0 + k : a.w.n_out - 1;  // a short last pair repeats its row, unstored
        rw[k]       = base + (uint64_t) r * a.w.row_bytes;
    }

    float acc[R][TC];
    Q4_UNROLL
    for (int k = 0; k < R; ++k) {
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            acc[k][t] = 0.0f;
        }
    }
    for (int bi = 0; bi < nb; ++bi) {
        uint32_t dsh[R], slw[R], qa[R], qb[R];
        Q4_UNROLL
        for (int k = 0; k < R; ++k) {  // every row's loads before any is used; the header the same for every lane
            const uint8_t * b = rw[k] + (uint64_t) bi * 136u;
            if (a8) {
                const sycl::uint2 hv = *reinterpret_cast<const sycl::uint2 *>(b);
                dsh[k]               = hv.x();
                slw[k]               = hv.y();
            } else {
                dsh[k] = q4d_le32(b);
                slw[k] = q4d_le32(b + 4);
            }
            q4s_ld_q8_2(b + 8 + 8 * l16, a8, qa[k], qb[k]);
        }
        float        dl[R];
        sycl::float2 p[R][8];
        Q4_UNROLL
        for (int k = 0; k < R; ++k) {
            const float    d  = q4_f16_to_f32((uint16_t) (dsh[k] & 0xffffu));
            const uint32_t ls = ((slw[k] >> (4 * ib)) & 15u) | (((dsh[k] >> (16 + 2 * ib)) & 3u) << 4);
            dl[k]             = d * (float) ((int) ls - 32);
            Q4_UNROLL
            for (int j = 0; j < 4; ++j) {
                p[k][j]     = lut[(qa[k] >> (8 * j)) & 0xffu];
                p[k][j + 4] = lut[(qb[k] >> (8 * j)) & 0xffu];
            }
        }

        const int xoff = bi * 256 + 32 * ib + h8;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            const int     ct  = t < a.T ? t : 0;
            const float * xlo = a.x + (int64_t) ct * a.ldx + xoff;
            float         l[8], h[8];
            q4d_ld4_x(xlo, xa16, l[0], l[1], l[2], l[3]);
            q4d_ld4_x(xlo + 4, xa16, l[4], l[5], l[6], l[7]);
            q4d_ld4_x(xlo + 16, xa16, h[0], h[1], h[2], h[3]);
            q4d_ld4_x(xlo + 20, xa16, h[4], h[5], h[6], h[7]);
            Q4_UNROLL
            for (int k = 0; k < R; ++k) {
                float sm = p[k][0].x() * l[0];
                Q4_UNROLL
                for (int j = 1; j < 8; ++j) {
                    sm = q4_fma(p[k][j].x(), l[j], sm);
                }
                Q4_UNROLL
                for (int j = 0; j < 8; ++j) {
                    sm = q4_fma(p[k][j].y(), h[j], sm);
                }
                acc[k][t] = q4_fma(dl[k], sm, acc[k][t]);
            }
        }
    }
    Q4_UNROLL
    for (int k = 0; k < R; ++k) {
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            const float s = sycl::reduce_over_group(sg, acc[k][t], sycl::plus<float>());
            if (l16 == 0 && t < a.T && r0 + k < a.w.n_out) {
                q4k_mm_store<q4::T_IQ4_XS>(a, r0 + k, t, s);
            }
        }
    }
}

// Q8_0, one sub-group of 16 lanes per row, 8 rows per work-group (no group-local reduction): the row is read as pairs
// of 34-byte blocks (17 words), lane l16 taking word l16 of a pair plus its neighbour (4 values), 4 pairs in flight
// per step so that every lane has 4 loads outstanding; the lanes added by reduce_over_group. Rows must be 4-byte
// aligned with an even block count (q4s_dec_q8_0_sg16_body's fast_q8 rule). A fixed order.
template <int TC>
inline void q4s_dec_q8_0_rows_sg16_body(const q4_item & it, const q4a_mm & a) {
    const int       tid  = it.tid();
    const int       sgi  = tid >> 4;
    const int       l16  = tid & 15;
    const int       r    = it.bx() * 8 + sgi;
    const uint8_t * base = q4d_expert(a.w, 0);
    if (base == nullptr || r >= a.w.n_out) {
        return;
    }
    const sycl::sub_group sg    = it.ndi.get_sub_group();
    const uint32_t *      row32 = reinterpret_cast<const uint32_t *>(base + (uint64_t) r * a.w.row_bytes);
    const int             np    = a.w.n_in / 64;
    const bool            xa16  = ((uintptr_t) a.x & 15u) == 0u && ((a.ldx & 3) == 0);
    constexpr int         U     = 4;

    float acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }
    for (int p0 = 0; p0 < np; p0 += U) {
        uint32_t w0[U], w16[U];
        Q4_UNROLL
        for (int u = 0; u < U; ++u) {
            const int pi = p0 + u < np ? p0 + u : np - 1;
            w0[u]        = row32[(uint64_t) pi * 17u + (uint32_t) l16];
            w16[u]       = row32[(uint64_t) pi * 17u + 16u];
        }
        Q4_UNROLL
        for (int u = 0; u < U; ++u) {
            if (p0 + u >= np) {
                break;
            }
            uint32_t       w_next = sycl::shift_group_left(sg, w0[u], 1);
            if (l16 == 15) {
                w_next = w16[u];
            }
            const uint32_t h0 = sycl::select_from_group(sg, w0[u], 0);
            const uint32_t h1 = sycl::select_from_group(sg, w0[u], 8);
            const float    d  = l16 < 8 ? q4_f16_to_f32((uint16_t) (h0 & 0xffffu))
                                        : q4_f16_to_f32((uint16_t) (h1 >> 16));
            const uint32_t q4 = l16 < 8 ? ((w0[u] >> 16) | (w_next << 16)) : w_next;
            const float    v0 = (float) (int) (int8_t) (q4 & 0xffu);
            const float    v1 = (float) (int) (int8_t) ((q4 >> 8) & 0xffu);
            const float    v2 = (float) (int) (int8_t) ((q4 >> 16) & 0xffu);
            const float    v3 = (float) (int) (int8_t) ((q4 >> 24) & 0xffu);
            const int      xo = (p0 + u) * 64 + 4 * l16;
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                const int     ct = t < a.T ? t : 0;
                const float * xp = a.x + (int64_t) ct * a.ldx + xo;
                float         x0, x1, x2, x3;
                q4d_ld4_x(xp, xa16, x0, x1, x2, x3);
                float sm = v0 * x0;
                sm       = q4_fma(v1, x1, sm);
                sm       = q4_fma(v2, x2, sm);
                sm       = q4_fma(v3, x3, sm);
                acc[t]   = q4_fma(d, sm, acc[t]);
            }
        }
    }
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        const float s = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
        if (l16 == 0 && t < a.T) {
            q4k_mm_store<q4::T_Q8_0>(a, r, t, s);
        }
    }
}

// Q8_0 for a short, wide matrix (few rows, long rows): S sub-groups per row, each over a contiguous share of its block
// pairs with the rows kernel's lane layout, 8 / S rows per work-group, so that a few hundred rows still fill the
// device. Each sub-group's sum goes through group-local memory; the first adds the S shares in share order (a fixed
// order: the same bits on every run).
template <int S, int TC>
inline void q4s_dec_q8_0_split_sg16_body(const q4_item & it, unsigned char * lds, const q4a_mm & a) {
    constexpr int         U    = 4;
    const int             tid  = it.tid();
    const int             sgi  = tid >> 4;
    const int             l16  = tid & 15;
    const int             r    = it.bx() * (8 / S) + sgi / S;
    const int             sh   = sgi % S;
    const uint8_t *       base = q4d_expert(a.w, 0);
    const bool            live = base != nullptr && r < a.w.n_out;
    const sycl::sub_group sg   = it.ndi.get_sub_group();
    const int             np   = a.w.n_in / 64;
    const int             pa   = sh * np / S;
    const int             pb   = (sh + 1) * np / S;
    const bool            xa16 = ((uintptr_t) a.x & 15u) == 0u && ((a.ldx & 3) == 0);
    float *               part = reinterpret_cast<float *>(lds);

    float acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }
    if (live) {
        const uint32_t * row32 = reinterpret_cast<const uint32_t *>(base + (uint64_t) r * a.w.row_bytes);
        for (int p0 = pa; p0 < pb; p0 += U) {
            uint32_t w0[U], w16[U];
            Q4_UNROLL
            for (int u = 0; u < U; ++u) {
                const int pi = p0 + u < pb ? p0 + u : pb - 1;
                w0[u]        = row32[(uint64_t) pi * 17u + (uint32_t) l16];
                w16[u]       = row32[(uint64_t) pi * 17u + 16u];
            }
            Q4_UNROLL
            for (int u = 0; u < U; ++u) {
                if (p0 + u >= pb) {
                    break;
                }
                uint32_t w_next = sycl::shift_group_left(sg, w0[u], 1);
                if (l16 == 15) {
                    w_next = w16[u];
                }
                const uint32_t h0 = sycl::select_from_group(sg, w0[u], 0);
                const uint32_t h1 = sycl::select_from_group(sg, w0[u], 8);
                const float    d  = l16 < 8 ? q4_f16_to_f32((uint16_t) (h0 & 0xffffu))
                                            : q4_f16_to_f32((uint16_t) (h1 >> 16));
                const uint32_t q4 = l16 < 8 ? ((w0[u] >> 16) | (w_next << 16)) : w_next;
                const float    v0 = (float) (int) (int8_t) (q4 & 0xffu);
                const float    v1 = (float) (int) (int8_t) ((q4 >> 8) & 0xffu);
                const float    v2 = (float) (int) (int8_t) ((q4 >> 16) & 0xffu);
                const float    v3 = (float) (int) (int8_t) ((q4 >> 24) & 0xffu);
                const int      xo = (p0 + u) * 64 + 4 * l16;
                Q4_UNROLL
                for (int t = 0; t < TC; ++t) {
                    const int     ct = t < a.T ? t : 0;
                    const float * xp = a.x + (int64_t) ct * a.ldx + xo;
                    float         x0, x1, x2, x3;
                    q4d_ld4_x(xp, xa16, x0, x1, x2, x3);
                    float sm = v0 * x0;
                    sm       = q4_fma(v1, x1, sm);
                    sm       = q4_fma(v2, x2, sm);
                    sm       = q4_fma(v3, x3, sm);
                    acc[t]   = q4_fma(d, sm, acc[t]);
                }
            }
        }
    }
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        const float v = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
        if (l16 == 0) {
            part[sgi * TC + t] = v;
        }
    }
    q4_sync(it);
    if (live && sh == 0 && l16 == 0) {
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            float v = part[sgi * TC + t];
            Q4_UNROLL
            for (int j = 1; j < S; ++j) {
                v = v + part[(sgi + j) * TC + t];
            }
            if (t < a.T) {
                q4k_mm_store<q4::T_Q8_0>(a, r, t, v);
            }
        }
    }
}

// the words of block b one lane needs: the 16 header bytes (the same for every lane), its 8 high-bit bytes and its 8
// nibble bytes. o: the lane's byte offset in a 32-byte run; a16: b is 16-byte aligned (vector loads), else byte loads
inline void q4s_q5k_ld16(const uint8_t * b, bool a16, int o, int l16, sycl::uint4 & hd, sycl::uint2 & qh,
                         sycl::uint2 & qs) {
    if (a16) {
        hd = *reinterpret_cast<const sycl::uint4 *>(b);
        qh = *reinterpret_cast<const sycl::uint2 *>(b + 16 + o);
        qs = *reinterpret_cast<const sycl::uint2 *>(b + 48 + 8 * l16);
    } else {
        hd = sycl::uint4(q4d_le32(b), q4d_le32(b + 4), q4d_le32(b + 8), q4d_le32(b + 12));
        qh = sycl::uint2(q4d_le32(b + 16 + o), q4d_le32(b + 20 + o));
        qs = sycl::uint2(q4d_le32(b + 48 + 8 * l16), q4d_le32(b + 52 + 8 * l16));
    }
}

// Q5_K's: the fifth bits joined to the nibbles four values to a word
inline q4s_kblk_w16 q4s_q5k_dec16(sycl::uint4 hd, sycl::uint2 qh, sycl::uint2 qs, int j64) {
    q4s_kblk_w16 w;
    q4s_kblk_scales(hd, j64, w);
    const int      s0i = 2 * j64;
    const uint32_t q4a = qs.x(), q4b = qs.y(), ha = qh.x(), hb = qh.y();
    w.vla              = (q4a & 0x0f0f0f0fu) | (((ha >> s0i) & 0x01010101u) << 4);
    w.vlb              = (q4b & 0x0f0f0f0fu) | (((hb >> s0i) & 0x01010101u) << 4);
    w.vha              = ((q4a >> 4) & 0x0f0f0f0fu) | (((ha >> (s0i + 1)) & 0x01010101u) << 4);
    w.vhb              = ((q4b >> 4) & 0x0f0f0f0fu) | (((hb >> (s0i + 1)) & 0x01010101u) << 4);
    return w;
}

inline float q4s_q5k_dot16(const q4s_kblk_w16 & w, const float (&l)[8], float sl, const float (&h)[8], float sh) {
    float slo = q4s_kblk_v(w.vla, 0) * l[0];
    slo       = q4_fma(q4s_kblk_v(w.vla, 1), l[1], slo);
    slo       = q4_fma(q4s_kblk_v(w.vla, 2), l[2], slo);
    slo       = q4_fma(q4s_kblk_v(w.vla, 3), l[3], slo);
    slo       = q4_fma(q4s_kblk_v(w.vlb, 0), l[4], slo);
    slo       = q4_fma(q4s_kblk_v(w.vlb, 1), l[5], slo);
    slo       = q4_fma(q4s_kblk_v(w.vlb, 2), l[6], slo);
    slo       = q4_fma(q4s_kblk_v(w.vlb, 3), l[7], slo);
    float shi = q4s_kblk_v(w.vha, 0) * h[0];
    shi       = q4_fma(q4s_kblk_v(w.vha, 1), h[1], shi);
    shi       = q4_fma(q4s_kblk_v(w.vha, 2), h[2], shi);
    shi       = q4_fma(q4s_kblk_v(w.vha, 3), h[3], shi);
    shi       = q4_fma(q4s_kblk_v(w.vhb, 0), h[4], shi);
    shi       = q4_fma(q4s_kblk_v(w.vhb, 1), h[5], shi);
    shi       = q4_fma(q4s_kblk_v(w.vhb, 2), h[6], shi);
    shi       = q4_fma(q4s_kblk_v(w.vhb, 3), h[7], shi);
    float res = w.dl0 * slo;
    res       = q4_fma(w.ml0, sl, res);
    res       = q4_fma(w.dl1, shi, res);
    res       = q4_fma(w.ml1, sh, res);
    return res;
}

template <int TC> inline void q4s_dec_q5k_sg16_body(const q4_item & it, const q4a_mm & a, int bx0) {
    constexpr int   R    = q4s_k_rows;
    const int       tid  = it.tid();
    const int       sgi  = tid >> 4;
    const int       l16  = tid & 15;
    const int       r0   = ((it.bx() - bx0) * 8 + sgi) * R;
    const uint8_t * base = q4d_expert(a.w, 0);
    if (base == nullptr || r0 >= a.w.n_out) {
        return;
    }
    const sycl::sub_group sg   = it.ndi.get_sub_group();
    const bool            a16  = ((uintptr_t) base & 15u) == 0u && (a.w.row_bytes & 15u) == 0u;
    const bool            xa16 = ((uintptr_t) a.x & 15u) == 0u && ((a.ldx & 3) == 0);
    const int             nb   = a.w.n_in / 256;
    const int             j64  = l16 >> 2;
    const int             o    = (l16 & 3) * 8;
    const uint8_t *       rw[R];
    Q4_UNROLL
    for (int k = 0; k < R; ++k) {
        const int r = r0 + k < a.w.n_out ? r0 + k : a.w.n_out - 1;  // a short last pair repeats its row, unstored
        rw[k]       = base + (uint64_t) r * a.w.row_bytes;
    }
    float acc[R][TC];
    Q4_UNROLL
    for (int k = 0; k < R; ++k) {
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            acc[k][t] = 0.0f;
        }
    }
    for (int bi = 0; bi < nb; ++bi) {
        sycl::uint4 hd[R];
        sycl::uint2 qh[R], qs[R];
        Q4_UNROLL
        for (int k = 0; k < R; ++k) {  // every row's loads before any is used
            q4s_q5k_ld16(rw[k] + (uint64_t) bi * 176u, a16, o, l16, hd[k], qh[k], qs[k]);
        }
        q4s_kblk_w16 w[R];
        Q4_UNROLL
        for (int k = 0; k < R; ++k) {
            w[k] = q4s_q5k_dec16(hd[k], qh[k], qs[k], j64);
        }
        const int xoff = bi * 256 + 64 * j64 + o;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            const int ct = t < a.T ? t : 0;
            float     l[8], h[8], sl, sh;
            q4s_kblk_x16(a.x + (int64_t) ct * a.ldx + xoff, xa16, l, sl, h, sh);
            Q4_UNROLL
            for (int k = 0; k < R; ++k) {
                acc[k][t] = acc[k][t] + q4s_q5k_dot16(w[k], l, sl, h, sh);
            }
        }
    }
    Q4_UNROLL
    for (int k = 0; k < R; ++k) {
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            const float s = sycl::reduce_over_group(sg, acc[k][t], sycl::plus<float>());
            if (l16 == 0 && t < a.T && r0 + k < a.w.n_out) {
                q4k_mm_store<q4::T_Q5_K>(a, r0 + k, t, s);
            }
        }
    }
}

template <int TC>
inline void q4s_shexp_gu_swiglu_q5k_sg16_body(const q4_item & it, const q4a_mm & gate, const q4a_mm & up, float * y) {
    const int       tid = it.tid();
    const int       sgi = tid >> 4;
    const int       l16 = tid & 15;
    const int       r   = it.bx() * 8 + sgi;
    const uint8_t * bg  = q4d_expert(gate.w, 0);
    const uint8_t * bu  = q4d_expert(up.w, 0);
    if (bg == nullptr || bu == nullptr || r >= gate.w.n_out) {
        return;
    }
    const sycl::sub_group sg   = it.ndi.get_sub_group();
    const uint8_t *       rg   = bg + (uint64_t) r * gate.w.row_bytes;
    const uint8_t *       ru   = bu + (uint64_t) r * up.w.row_bytes;
    const bool            ag16 = ((uintptr_t) rg & 15u) == 0u;
    const bool            au16 = ((uintptr_t) ru & 15u) == 0u;
    const bool            xa16 = ((uintptr_t) gate.x & 15u) == 0u && ((gate.ldx & 3) == 0);
    const int             nb   = gate.w.n_in / 256;
    const int             j64  = l16 >> 2;
    const int             o    = (l16 & 3) * 8;

    float ag[TC];
    float au[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        ag[t] = 0.0f;
        au[t] = 0.0f;
    }
    for (int bi = 0; bi < nb; ++bi) {
        sycl::uint4 hg, hu;
        sycl::uint2 qhg, qsg, qhu, qsu;
        q4s_q5k_ld16(rg + (uint64_t) bi * 176u, ag16, o, l16, hg, qhg, qsg);
        q4s_q5k_ld16(ru + (uint64_t) bi * 176u, au16, o, l16, hu, qhu, qsu);
        const q4s_kblk_w16 wg   = q4s_q5k_dec16(hg, qhg, qsg, j64);
        const q4s_kblk_w16 wu   = q4s_q5k_dec16(hu, qhu, qsu, j64);
        const int         xoff = bi * 256 + 64 * j64 + o;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            const int ct = t < gate.T ? t : 0;
            float     l[8], h[8], sl, sh;
            q4s_kblk_x16(gate.x + (int64_t) ct * gate.ldx + xoff, xa16, l, sl, h, sh);
            ag[t] = ag[t] + q4s_q5k_dot16(wg, l, sl, h, sh);
            au[t] = au[t] + q4s_q5k_dot16(wu, l, sl, h, sh);
        }
    }
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        const float vg = sycl::reduce_over_group(sg, ag[t], sycl::plus<float>());
        const float vu = sycl::reduce_over_group(sg, au[t], sycl::plus<float>());
        if (l16 == 0 && t < gate.T) {
            y[(int64_t) t * gate.w.n_out + r] = q4x_silu(vg) * vu;
        }
    }
}

template <int TC>
inline void q4s_dec_q8_0_sg16_body(const q4_item & it, unsigned char * lds, const q4a_mm & a) {
    const int       r    = it.bx();
    const uint8_t * base = q4d_expert(a.w, 0);
    const bool      live = base != nullptr && r < a.w.n_out;
    const int       tid  = it.tid();
    const int       p_id = tid >> 4;
    const int       l16  = tid & 15;
    const int       np   = a.w.n_in / 64;
    const bool      xa16 = ((uintptr_t) a.x & 15u) == 0u && ((a.ldx & 3) == 0);

    const sycl::sub_group sg = it.ndi.get_sub_group();
    float                 acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }
    if (live) {
        const uint32_t * row32 = reinterpret_cast<const uint32_t *>(base + (uint64_t) r * a.w.row_bytes);
        for (int pi = p_id; pi < np; pi += 16) {
            const uint32_t * p      = row32 + (uint64_t) pi * 17u;
            const uint32_t   w0     = p[l16];
            uint32_t         w_next = sycl::shift_group_left(sg, w0, 1);
            const uint32_t   w16    = l16 == 15 ? p[16] : 0u;
            if (l16 == 15) {
                w_next = w16;
            }
            const uint32_t h0 = sycl::select_from_group(sg, w0, 0);
            const uint32_t h1 = sycl::select_from_group(sg, w0, 8);
            const float    d  = l16 < 8 ? q4_f16_to_f32((uint16_t) (h0 & 0xffffu))
                                        : q4_f16_to_f32((uint16_t) (h1 >> 16));
            const uint32_t q4 = l16 < 8 ? ((w0 >> 16) | (w_next << 16)) : w_next;
            const float    v0 = (float) (int) (int8_t) (q4 & 0xffu);
            const float    v1 = (float) (int) (int8_t) ((q4 >> 8) & 0xffu);
            const float    v2 = (float) (int) (int8_t) ((q4 >> 16) & 0xffu);
            const float    v3 = (float) (int) (int8_t) ((q4 >> 24) & 0xffu);
            const int      xo = pi * 64 + 4 * l16;
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                const int     ct = t < a.T ? t : 0;
                const float * xp = a.x + (int64_t) ct * a.ldx + xo;
                float         x0, x1, x2, x3;
                q4d_ld4_x(xp, xa16, x0, x1, x2, x3);
                float s = v0 * x0;
                s       = q4_fma(v1, x1, s);
                s       = q4_fma(v2, x2, s);
                s       = q4_fma(v3, x3, s);
                acc[t]  = q4_fma(d, s, acc[t]);
            }
        }
    }
    float * red = reinterpret_cast<float *>(lds);
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        const float s16 = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
        if (l16 == 0) {
            red[t * 16 + p_id] = s16;
        }
    }
    q4_sync(it);
    if (live && tid == 0) {
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            if (t < a.T) {
                float v = red[t * 16];
                Q4_UNROLL
                for (int k = 1; k < 16; ++k) {
                    v = v + red[t * 16 + k];
                }
                q4k_mm_store<q4::T_Q8_0>(a, r, t, v);
            }
        }
    }
}

template <int TC> void launch_dec_q4k_sg16(sycl::queue & q, const q4a_mm & a, size_t grid) {
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_dec_q4k_sg16<TC>>(
            q4s_range(grid, 1, 1, q4s_dec_sg16_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_dec_sg16_nt) {
                q4s_dec_q4k_sg16_body<TC>(q4_item(ndi), a, 0);
            });
    });
}

template <int TC>
void launch_dec_q4k_multi_sg16(sycl::queue & q, const q4a_mm & a, const q4a_mm & b, const q4a_mm & c, int s0, int s1,
                               size_t grid) {
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_dec_q4k_multi_sg16<TC>>(
            q4s_range(grid, 1, 1, q4s_dec_sg16_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_dec_sg16_nt) {
                const q4_item it(ndi);
                const int     bx = it.bx();
                if (bx < s0) {
                    q4s_dec_q4k_sg16_body<TC>(it, a, 0);
                } else if (bx < s0 + s1) {
                    q4s_dec_q4k_sg16_body<TC>(it, b, s0);
                } else {
                    q4s_dec_q4k_sg16_body<TC>(it, c, s0 + s1);
                }
            });
    });
}

template <int TC> void launch_dec_q5k_sg16(sycl::queue & q, const q4a_mm & a, size_t grid) {
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_dec_q5k_sg16<TC>>(
            q4s_range(grid, 1, 1, q4s_dec_sg16_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_dec_sg16_nt) {
                q4s_dec_q5k_sg16_body<TC>(q4_item(ndi), a, 0);
            });
    });
}

template <int TC>
void launch_dec_q5k_multi_sg16(sycl::queue & q, const q4a_mm & a, const q4a_mm & b, const q4a_mm & c, int s0, int s1,
                               size_t grid) {
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_dec_q5k_multi_sg16<TC>>(
            q4s_range(grid, 1, 1, q4s_dec_sg16_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_dec_sg16_nt) {
                const q4_item it(ndi);
                const int     bx = it.bx();
                if (bx < s0) {
                    q4s_dec_q5k_sg16_body<TC>(it, a, 0);
                } else if (bx < s0 + s1) {
                    q4s_dec_q5k_sg16_body<TC>(it, b, s0);
                } else {
                    q4s_dec_q5k_sg16_body<TC>(it, c, s0 + s1);
                }
            });
    });
}

template <int TC>
void launch_shexp_q5k_sg16(sycl::queue & q, const q4a_mm & gate, const q4a_mm & up, float * y, size_t grid) {
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_shexp_gu_swiglu_q5k_sg16<TC>>(
            q4s_range(grid, 1, 1, q4s_dec_sg16_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_dec_sg16_nt) {
                q4s_shexp_gu_swiglu_q5k_sg16_body<TC>(q4_item(ndi), gate, up, y);
            });
    });
}

template <int TC> void launch_dec_iq4xs_lut_sg16(sycl::queue & q, const q4a_mm & a, size_t grid) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(q4s_iq4xs_lut_bytes), h);
        h.parallel_for<q4s_k_dec_iq4xs_lut_sg16<TC>>(
            q4s_range(grid, 1, 1, q4s_dec_sg16_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_dec_sg16_nt) {
                q4s_dec_iq4xs_lut_sg16_body<TC>(q4_item(ndi), q4s_lds_ptr(lds), a);
            });
    });
}

template <int S, int TC> void launch_dec_q8_0_split_sg16(sycl::queue & q, const q4a_mm & a) {
    const size_t grid = (size_t) ((a.w.n_out + 8 / S - 1) / (8 / S));
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size((size_t) (8 * TC) * sizeof(float)), h);
        h.parallel_for<q4s_k_dec_q8_0_split_sg16<S, TC>>(
            q4s_range(grid, 1, 1, q4s_dec_sg16_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_dec_sg16_nt) {
                q4s_dec_q8_0_split_sg16_body<S, TC>(q4_item(ndi), q4s_lds_ptr(lds), a);
            });
    });
}

template <int TC> void launch_dec_q8_0_rows_sg16(sycl::queue & q, const q4a_mm & a, size_t grid) {
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_dec_q8_0_rows_sg16<TC>>(
            q4s_range(grid, 1, 1, q4s_dec_sg16_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_dec_sg16_nt) {
                q4s_dec_q8_0_rows_sg16_body<TC>(q4_item(ndi), a);
            });
    });
}

template <int TC> void launch_dec_q8_0_sg16(sycl::queue & q, const q4a_mm & a, size_t grid, size_t lds_bytes) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_dec_q8_0_sg16<TC>>(
            q4s_range(grid, 1, 1, q4k_dec_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_dec_nt) {
                q4s_dec_q8_0_sg16_body<TC>(q4_item(ndi), q4s_lds_ptr(lds), a);
            });
    });
}
#endif

template <int G32, int TC> void launch_dec_f32(sycl::queue & q, const q4a_mm & a, size_t grid, size_t lds_bytes) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_dec_f32<G32, TC>>(q4s_range(grid, 1, 1, q4k_dec_nt),
                                               [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_dec_nt) {
                                                   q4k_dec_f32<G32, TC>(q4_item(ndi), q4s_lds_ptr(lds), a, 0);
                                               });
    });
}

template <int G32, int TC>
void launch_dec_f32_multi(sycl::queue & q, const q4a_mm & a, const q4a_mm & b, const q4a_mm & c, int s0, int s1,
                          size_t grid, size_t lds_bytes) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_dec_f32_multi<G32, TC>>(
            q4s_range(grid, 1, 1, q4k_dec_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_dec_nt) {
                q4k_dec_f32_multi<G32, TC>(q4_item(ndi), q4s_lds_ptr(lds), a, b, c, s0, s1);
            });
    });
}

template <int G32, int TC> void launch_dec_bf16(sycl::queue & q, const q4a_mm & a, size_t grid, size_t lds_bytes) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_dec_bf16<G32, TC>>(q4s_range(grid, 1, 1, q4k_dec_nt),
                                                [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_dec_nt) {
                                                    q4k_dec_bf16<G32, TC>(q4_item(ndi), q4s_lds_ptr(lds), a, 0);
                                                });
    });
}

template <int G32, int TC>
void launch_dec_bf16_multi(sycl::queue & q, const q4a_mm & a, const q4a_mm & b, const q4a_mm & c, int s0, int s1,
                           size_t grid, size_t lds_bytes) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_dec_bf16_multi<G32, TC>>(
            q4s_range(grid, 1, 1, q4k_dec_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_dec_nt) {
                q4k_dec_bf16_multi<G32, TC>(q4_item(ndi), q4s_lds_ptr(lds), a, b, c, s0, s1);
            });
    });
}

#if Q4_SYCL_SG != 16
template <int G32, int TC> void launch_dec_q4k(sycl::queue & q, const q4a_mm & a, size_t grid, size_t lds_bytes) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_dec_q4k<G32, TC>>(q4s_range(grid, 1, 1, q4k_dec_nt),
                                               [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_dec_nt) {
                                                   q4k_dec_q4k<G32, TC>(q4_item(ndi), q4s_lds_ptr(lds), a, 0);
                                               });
    });
}

template <int G32, int TC>
void launch_dec_q4k_multi(sycl::queue & q, const q4a_mm & a, const q4a_mm & b, const q4a_mm & c, int s0, int s1,
                          size_t grid, size_t lds_bytes) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_dec_q4k_multi<G32, TC>>(
            q4s_range(grid, 1, 1, q4k_dec_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_dec_nt) {
                q4k_dec_q4k_multi<G32, TC>(q4_item(ndi), q4s_lds_ptr(lds), a, b, c, s0, s1);
            });
    });
}

template <int G32, int TC> void launch_dec_q5k(sycl::queue & q, const q4a_mm & a, size_t grid, size_t lds_bytes) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_dec_q5k<G32, TC>>(q4s_range(grid, 1, 1, q4k_dec_nt),
                                               [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_dec_nt) {
                                                   q4k_dec_q5k<G32, TC>(q4_item(ndi), q4s_lds_ptr(lds), a, 0);
                                               });
    });
}

template <int G32, int TC>
void launch_dec_q5k_multi(sycl::queue & q, const q4a_mm & a, const q4a_mm & b, const q4a_mm & c, int s0, int s1,
                          size_t grid, size_t lds_bytes) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_dec_q5k_multi<G32, TC>>(
            q4s_range(grid, 1, 1, q4k_dec_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_dec_nt) {
                q4k_dec_q5k_multi<G32, TC>(q4_item(ndi), q4s_lds_ptr(lds), a, b, c, s0, s1);
            });
    });
}
#endif

template <int G32, int TC> void launch_dec_q8_0(sycl::queue & q, const q4a_mm & a, size_t grid, size_t lds_bytes) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_dec_q8_0<G32, TC>>(q4s_range(grid, 1, 1, q4k_dec_nt),
                                                [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_dec_nt) {
                                                    q4k_dec_q8_0<G32, TC>(q4_item(ndi), q4s_lds_ptr(lds), a);
                                                });
    });
}

#if Q4_SYCL_SG != 16
template <int G32, int TC>
void launch_shexp_q5k(sycl::queue & q, const q4a_mm & gate, const q4a_mm & up, float * y, size_t grid,
                      size_t lds_bytes) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_shexp_gu_swiglu_q5k<G32, TC>>(
            q4s_range(grid, 1, 1, q4k_dec_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_dec_nt) {
                q4k_shexp_gu_swiglu_q5k<G32, TC>(q4_item(ndi), q4s_lds_ptr(lds), gate, up, y);
            });
    });
}
#endif

}  // namespace

#if Q4_SYCL_SG == 16
namespace {

// The Q8_0 rows kernel's layout rule: an even block count, 4-byte rows and data, one dense matrix.
bool q4s_q8_0_rows_ok(const q4a_mm & a) {
    return (a.w.n_in % 64) == 0 && (a.w.row_bytes & 3u) == 0u && a.w.experts == nullptr && a.w.data != nullptr &&
           ((uintptr_t) a.w.data & 3u) == 0u;
}

}  // namespace
#endif

bool q4s_dec_mm_supported(const q4a_mm & a) {
#if Q4_SYCL_SG == 16
    // Q8_0 at one or two columns: the rows kernel (q4s_dec_q8_0_rows_sg16_body) has no row-count or depth floor
    if (a.w.type == q4::T_Q8_0 && a.T >= 1 && a.T <= 2 && a.cols == nullptr && a.tiles == nullptr && a.x != nullptr &&
        a.y != nullptr && a.w.n_out > 0 && q4s_q8_0_rows_ok(a)) {
        return true;
    }
    // IQ4_XS: this backend's own kernel (q4s_dec_iq4xs_lut_sg16_body), under q4g_dec_mm_supported's K-quant shape
    // rules
    if (a.w.type == q4::T_IQ4_XS) {
        q4a_mm k = a;
        k.w.type = q4::T_Q4_K;
        return q4g_dec_mm_supported(k);
    }
#endif
    return q4g_dec_mm_supported(a);
}

void q4s_dec_mm(sycl::queue & q, const q4a_mm & a) {
    q4a_check_mm(a, "gemv");
    const int    tc  = q4_gemv_tc(a.T);
    const size_t lds = (size_t) (16 * tc) * sizeof(float);
    if (a.w.type == q4::T_F32) {
        const int    g32  = a.w.n_out >= 2048 ? 1 : 4;
        const int    rpb  = 8 / g32;
        const size_t grid = (size_t) ((a.w.n_out + rpb - 1) / rpb);
#define Q4S_DF32(TC)                                             if (g32 == 1) {                                                  launch_dec_f32<1, TC>(q, a, grid, lds);                  } else {                                                         launch_dec_f32<4, TC>(q, a, grid, lds);                  }
        switch (tc) {
            case 1: Q4S_DF32(1); break;
            case 2: Q4S_DF32(2); break;
            case 4: Q4S_DF32(4); break;
            default: Q4S_DF32(8); break;
        }
#undef Q4S_DF32
    } else if (a.w.type == q4::T_BF16) {
        const int    g32  = a.w.n_out >= 2048 ? 1 : 4;
        const int    rpb  = 8 / g32;
        const size_t grid = (size_t) ((a.w.n_out + rpb - 1) / rpb);
#define Q4S_DBF16(TC)                                            if (g32 == 1) {                                                  launch_dec_bf16<1, TC>(q, a, grid, lds);                 } else {                                                         launch_dec_bf16<4, TC>(q, a, grid, lds);                 }
        switch (tc) {
            case 1: Q4S_DBF16(1); break;
            case 2: Q4S_DBF16(2); break;
            case 4: Q4S_DBF16(4); break;
            default: Q4S_DBF16(8); break;
        }
#undef Q4S_DBF16
    } else if (a.w.type == q4::T_Q4_K) {
#if Q4_SYCL_SG == 16
        const size_t grid = (size_t) ((a.w.n_out + 8 * q4s_k_rows - 1) / (8 * q4s_k_rows));
        switch (tc) {
            case 1: launch_dec_q4k_sg16<1>(q, a, grid); break;
            case 2: launch_dec_q4k_sg16<2>(q, a, grid); break;
            case 4: launch_dec_q4k_sg16<4>(q, a, grid); break;
            default: launch_dec_q4k_sg16<8>(q, a, grid); break;
        }
#else
        const int    nb   = a.w.n_in / 256;
        const int    g32  = a.w.n_out >= 4096 ? 1 : (nb >= 4 ? 4 : (nb >= 2 ? 2 : 1));
        const int    rpb  = 8 / g32;
        const size_t grid = (size_t) ((a.w.n_out + rpb - 1) / rpb);
        const size_t qlds = (g32 == 1 ? (size_t) (256 * tc) : (size_t) (16 * tc)) * sizeof(float);
#    define Q4S_DQ4K(TC)                                             \
        if (g32 == 1) {                                              \
            launch_dec_q4k<1, TC>(q, a, grid, qlds);                 \
        } else if (g32 == 2) {                                       \
            launch_dec_q4k<2, TC>(q, a, grid, qlds);                 \
        } else {                                                     \
            launch_dec_q4k<4, TC>(q, a, grid, qlds);                 \
        }
        switch (tc) {
            case 1: Q4S_DQ4K(1); break;
            case 2: Q4S_DQ4K(2); break;
            case 4: Q4S_DQ4K(4); break;
            default: Q4S_DQ4K(8); break;
        }
#    undef Q4S_DQ4K
#endif
    } else if (a.w.type == q4::T_Q5_K) {
#if Q4_SYCL_SG == 16
        const size_t grid = (size_t) ((a.w.n_out + 8 * q4s_k_rows - 1) / (8 * q4s_k_rows));
        switch (tc) {
            case 1: launch_dec_q5k_sg16<1>(q, a, grid); break;
            case 2: launch_dec_q5k_sg16<2>(q, a, grid); break;
            case 4: launch_dec_q5k_sg16<4>(q, a, grid); break;
            default: launch_dec_q5k_sg16<8>(q, a, grid); break;
        }
#else
        const int    nb   = a.w.n_in / 256;
        const int    g32  = a.w.n_out >= 4096 ? 1 : (nb >= 4 ? 4 : (nb >= 2 ? 2 : 1));
        const int    rpb  = 8 / g32;
        const size_t grid = (size_t) ((a.w.n_out + rpb - 1) / rpb);
#    define Q4S_DQ5K(TC)                                             \
        if (g32 == 1) {                                              \
            launch_dec_q5k<1, TC>(q, a, grid, lds);                  \
        } else if (g32 == 2) {                                       \
            launch_dec_q5k<2, TC>(q, a, grid, lds);                  \
        } else {                                                     \
            launch_dec_q5k<4, TC>(q, a, grid, lds);                  \
        }
        switch (tc) {
            case 1: Q4S_DQ5K(1); break;
            case 2: Q4S_DQ5K(2); break;
            case 4: Q4S_DQ5K(4); break;
            default: Q4S_DQ5K(8); break;
        }
#    undef Q4S_DQ5K
#endif
#if Q4_SYCL_SG == 16
    } else if (a.w.type == q4::T_IQ4_XS) {
        const size_t grid = (size_t) ((a.w.n_out + 8 * q4s_iq4xs_rows - 1) / (8 * q4s_iq4xs_rows));
        switch (tc) {
            case 1: launch_dec_iq4xs_lut_sg16<1>(q, a, grid); break;
            case 2: launch_dec_iq4xs_lut_sg16<2>(q, a, grid); break;
            case 4: launch_dec_iq4xs_lut_sg16<4>(q, a, grid); break;
            default: launch_dec_iq4xs_lut_sg16<8>(q, a, grid); break;
        }
#endif
    } else if (a.w.type == q4::T_Q8_0) {
        const size_t grid = (size_t) a.w.n_out;
#if Q4_SYCL_SG == 16
        const bool fast_q8 = ((a.w.n_in / 32) & 1) == 0 && (a.w.row_bytes & 3u) == 0u && a.w.experts == nullptr &&
                             a.w.data != nullptr && ((uintptr_t) a.w.data & 3u) == 0u;
        if (fast_q8 && tc <= 2 && a.w.n_out <= 512 && a.w.n_in >= 8192) {  // too few rows to fill the device
            if (tc == 1) {
                launch_dec_q8_0_split_sg16<8, 1>(q, a);
            } else {
                launch_dec_q8_0_split_sg16<4, 2>(q, a);
            }
            return;
        }
        if (fast_q8 && tc <= 2) {
            const size_t rgrid = (size_t) ((a.w.n_out + 7) / 8);
            if (tc == 1) {
                launch_dec_q8_0_rows_sg16<1>(q, a, rgrid);
            } else {
                launch_dec_q8_0_rows_sg16<2>(q, a, rgrid);
            }
            return;
        }
        if (fast_q8) {
            switch (tc) {
                case 1: launch_dec_q8_0_sg16<1>(q, a, grid, lds); break;
                case 2: launch_dec_q8_0_sg16<2>(q, a, grid, lds); break;
                case 4: launch_dec_q8_0_sg16<4>(q, a, grid, lds); break;
                default: launch_dec_q8_0_sg16<8>(q, a, grid, lds); break;
            }
            return;
        }
#endif
        switch (tc) {
            case 1: launch_dec_q8_0<8, 1>(q, a, grid, lds); break;
            case 2: launch_dec_q8_0<8, 2>(q, a, grid, lds); break;
            case 4: launch_dec_q8_0<8, 4>(q, a, grid, lds); break;
            default: launch_dec_q8_0<8, 8>(q, a, grid, lds); break;
        }
    } else {
        throw q4::error("q4s_dec_mm: unsupported type");
    }
}

bool q4s_dec_mm_multi_supported(const q4a_mm * a, int n) {
    return q4g_dec_mm_multi_supported(a, n) && a[0].w.type != q4::T_Q8_0;
}

void q4s_dec_mm_multi(sycl::queue & q, const q4a_mm * a, int n) {
    q4a_mm b[3]    = {};
    int    tot_out = 0;
    for (int i = 0; i < n; ++i) {
        q4a_check_mm(a[i], "gemv");
        b[i]     = a[i];
        tot_out += a[i].w.n_out;
    }
    const uint32_t ty  = a[0].w.type;
    const int      tc  = q4_gemv_tc(a[0].T);
    const size_t   lds = (size_t) (16 * tc) * sizeof(float);
    if (ty == q4::T_F32) {
        const int    g32  = tot_out >= 2048 ? 1 : 4;
        const int    rpb  = 8 / g32;
        const int    s0   = (b[0].w.n_out + rpb - 1) / rpb;
        const int    s1   = (b[1].w.n_out + rpb - 1) / rpb;
        const int    s2   = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
        const size_t grid = (size_t) (s0 + s1 + s2);
#define Q4S_DM_F32(TC)                                                              if (g32 == 1) {                                                                     launch_dec_f32_multi<1, TC>(q, b[0], b[1], b[2], s0, s1, grid, lds);        } else {                                                                            launch_dec_f32_multi<4, TC>(q, b[0], b[1], b[2], s0, s1, grid, lds);        }
        switch (tc) {
            case 1: Q4S_DM_F32(1); break;
            case 2: Q4S_DM_F32(2); break;
            case 4: Q4S_DM_F32(4); break;
            default: Q4S_DM_F32(8); break;
        }
#undef Q4S_DM_F32
    } else if (ty == q4::T_BF16) {
        const int    g32  = tot_out >= 2048 ? 1 : 4;
        const int    rpb  = 8 / g32;
        const int    s0   = (b[0].w.n_out + rpb - 1) / rpb;
        const int    s1   = (b[1].w.n_out + rpb - 1) / rpb;
        const int    s2   = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
        const size_t grid = (size_t) (s0 + s1 + s2);
#define Q4S_DM_BF16(TC)                                                             if (g32 == 1) {                                                                     launch_dec_bf16_multi<1, TC>(q, b[0], b[1], b[2], s0, s1, grid, lds);       } else {                                                                            launch_dec_bf16_multi<4, TC>(q, b[0], b[1], b[2], s0, s1, grid, lds);       }
        switch (tc) {
            case 1: Q4S_DM_BF16(1); break;
            case 2: Q4S_DM_BF16(2); break;
            case 4: Q4S_DM_BF16(4); break;
            default: Q4S_DM_BF16(8); break;
        }
#undef Q4S_DM_BF16
    } else if (ty == q4::T_Q4_K) {
#if Q4_SYCL_SG == 16
        const int    rpw  = 8 * q4s_k_rows;
        const int    s0   = (b[0].w.n_out + rpw - 1) / rpw;
        const int    s1   = (b[1].w.n_out + rpw - 1) / rpw;
        const int    s2   = n == 3 ? (b[2].w.n_out + rpw - 1) / rpw : 0;
        const size_t grid = (size_t) (s0 + s1 + s2);
        switch (tc) {
            case 1: launch_dec_q4k_multi_sg16<1>(q, b[0], b[1], b[2], s0, s1, grid); break;
            case 2: launch_dec_q4k_multi_sg16<2>(q, b[0], b[1], b[2], s0, s1, grid); break;
            case 4: launch_dec_q4k_multi_sg16<4>(q, b[0], b[1], b[2], s0, s1, grid); break;
            default: launch_dec_q4k_multi_sg16<8>(q, b[0], b[1], b[2], s0, s1, grid); break;
        }
#else
        const int    nb   = a[0].w.n_in / 256;
        const int    g32  = tot_out >= 4096 ? 1 : (nb >= 4 ? 4 : (nb >= 2 ? 2 : 1));
        const int    rpb  = 8 / g32;
        const int    s0   = (b[0].w.n_out + rpb - 1) / rpb;
        const int    s1   = (b[1].w.n_out + rpb - 1) / rpb;
        const int    s2   = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
        const size_t grid = (size_t) (s0 + s1 + s2);
        const size_t qlds = (g32 == 1 ? (size_t) (256 * tc) : (size_t) (16 * tc)) * sizeof(float);
#    define Q4S_DM_Q4K(TC)                                                              \
        if (g32 == 1) {                                                                 \
            launch_dec_q4k_multi<1, TC>(q, b[0], b[1], b[2], s0, s1, grid, qlds);       \
        } else if (g32 == 2) {                                                          \
            launch_dec_q4k_multi<2, TC>(q, b[0], b[1], b[2], s0, s1, grid, qlds);       \
        } else {                                                                        \
            launch_dec_q4k_multi<4, TC>(q, b[0], b[1], b[2], s0, s1, grid, qlds);       \
        }
        switch (tc) {
            case 1: Q4S_DM_Q4K(1); break;
            case 2: Q4S_DM_Q4K(2); break;
            case 4: Q4S_DM_Q4K(4); break;
            default: Q4S_DM_Q4K(8); break;
        }
#    undef Q4S_DM_Q4K
#endif
    } else if (ty == q4::T_Q5_K) {
#if Q4_SYCL_SG == 16
        const int    rpw  = 8 * q4s_k_rows;
        const int    s0   = (b[0].w.n_out + rpw - 1) / rpw;
        const int    s1   = (b[1].w.n_out + rpw - 1) / rpw;
        const int    s2   = n == 3 ? (b[2].w.n_out + rpw - 1) / rpw : 0;
        const size_t grid = (size_t) (s0 + s1 + s2);
        switch (tc) {
            case 1: launch_dec_q5k_multi_sg16<1>(q, b[0], b[1], b[2], s0, s1, grid); break;
            case 2: launch_dec_q5k_multi_sg16<2>(q, b[0], b[1], b[2], s0, s1, grid); break;
            case 4: launch_dec_q5k_multi_sg16<4>(q, b[0], b[1], b[2], s0, s1, grid); break;
            default: launch_dec_q5k_multi_sg16<8>(q, b[0], b[1], b[2], s0, s1, grid); break;
        }
#else
        const int    nb   = a[0].w.n_in / 256;
        const int    g32  = tot_out >= 4096 ? 1 : (nb >= 4 ? 4 : (nb >= 2 ? 2 : 1));
        const int    rpb  = 8 / g32;
        const int    s0   = (b[0].w.n_out + rpb - 1) / rpb;
        const int    s1   = (b[1].w.n_out + rpb - 1) / rpb;
        const int    s2   = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
        const size_t grid = (size_t) (s0 + s1 + s2);
#    define Q4S_DM_Q5K(TC)                                                              \
        if (g32 == 1) {                                                                 \
            launch_dec_q5k_multi<1, TC>(q, b[0], b[1], b[2], s0, s1, grid, lds);        \
        } else if (g32 == 2) {                                                          \
            launch_dec_q5k_multi<2, TC>(q, b[0], b[1], b[2], s0, s1, grid, lds);        \
        } else {                                                                        \
            launch_dec_q5k_multi<4, TC>(q, b[0], b[1], b[2], s0, s1, grid, lds);        \
        }
        switch (tc) {
            case 1: Q4S_DM_Q5K(1); break;
            case 2: Q4S_DM_Q5K(2); break;
            case 4: Q4S_DM_Q5K(4); break;
            default: Q4S_DM_Q5K(8); break;
        }
#    undef Q4S_DM_Q5K
#endif
    } else {
        throw q4::error("q4s_dec_mm_multi: unsupported type");
    }
}

bool q4s_shexp_gu_swiglu_supported(const q4a_mm & gate, const q4a_mm & up, const float * y) {
    return q4g_shexp_gu_swiglu_supported(gate, up, y);
}

void q4s_shexp_gu_swiglu(sycl::queue & q, const q4a_mm & gate, const q4a_mm & up, float * y) {
    q4a_check_mm(gate, "gemv");
    q4a_check_mm(up, "gemv");
    const int tc = q4_gemv_tc(gate.T);
#if Q4_SYCL_SG == 16
    const size_t grid = (size_t) ((gate.w.n_out + 7) / 8);
    switch (tc) {
        case 1: launch_shexp_q5k_sg16<1>(q, gate, up, y, grid); break;
        case 2: launch_shexp_q5k_sg16<2>(q, gate, up, y, grid); break;
        case 4: launch_shexp_q5k_sg16<4>(q, gate, up, y, grid); break;
        default: launch_shexp_q5k_sg16<8>(q, gate, up, y, grid); break;
    }
#else
    const int    rpb  = 2;
    const size_t grid = (size_t) ((gate.w.n_out + rpb - 1) / rpb);
    const size_t lds  = (size_t) (32 * tc) * sizeof(float);
    switch (tc) {
        case 1: launch_shexp_q5k<4, 1>(q, gate, up, y, grid, lds); break;
        case 2: launch_shexp_q5k<4, 2>(q, gate, up, y, grid, lds); break;
        case 4: launch_shexp_q5k<4, 4>(q, gate, up, y, grid, lds); break;
        default: launch_shexp_q5k<4, 8>(q, gate, up, y, grid, lds); break;
    }
#endif
}

void q4s_dec_mm_check(sycl::queue & q) {
#define Q4S_DEC_CHK_TC(K, G, NAME)                                          \
    q4s_check_kernel<K<G, 1>>(q, q4k_dec_nt, NAME "<" #G ", 1>");           \
    q4s_check_kernel<K<G, 2>>(q, q4k_dec_nt, NAME "<" #G ", 2>");           \
    q4s_check_kernel<K<G, 4>>(q, q4k_dec_nt, NAME "<" #G ", 4>");           \
    q4s_check_kernel<K<G, 8>>(q, q4k_dec_nt, NAME "<" #G ", 8>");
    Q4S_DEC_CHK_TC(q4s_k_dec_f32, 1, "q4k_dec_f32")
    Q4S_DEC_CHK_TC(q4s_k_dec_f32, 4, "q4k_dec_f32")
    Q4S_DEC_CHK_TC(q4s_k_dec_f32_multi, 1, "q4k_dec_f32_multi")
    Q4S_DEC_CHK_TC(q4s_k_dec_f32_multi, 4, "q4k_dec_f32_multi")
    Q4S_DEC_CHK_TC(q4s_k_dec_bf16, 1, "q4k_dec_bf16")
    Q4S_DEC_CHK_TC(q4s_k_dec_bf16, 4, "q4k_dec_bf16")
    Q4S_DEC_CHK_TC(q4s_k_dec_bf16_multi, 1, "q4k_dec_bf16_multi")
    Q4S_DEC_CHK_TC(q4s_k_dec_bf16_multi, 4, "q4k_dec_bf16_multi")
#if Q4_SYCL_SG == 16
#    define Q4S_DEC_CHK_SG16(K, NT, NAME)                          \
        q4s_check_kernel<K<1>>(q, NT, NAME "<1>");                 \
        q4s_check_kernel<K<2>>(q, NT, NAME "<2>");                 \
        q4s_check_kernel<K<4>>(q, NT, NAME "<4>");                 \
        q4s_check_kernel<K<8>>(q, NT, NAME "<8>");
    Q4S_DEC_CHK_SG16(q4s_k_dec_q4k_sg16, q4s_dec_sg16_nt, "q4s_dec_q4k_sg16")
    Q4S_DEC_CHK_SG16(q4s_k_dec_q4k_multi_sg16, q4s_dec_sg16_nt, "q4s_dec_q4k_multi_sg16")
    Q4S_DEC_CHK_SG16(q4s_k_dec_q5k_sg16, q4s_dec_sg16_nt, "q4s_dec_q5k_sg16")
    Q4S_DEC_CHK_SG16(q4s_k_dec_q5k_multi_sg16, q4s_dec_sg16_nt, "q4s_dec_q5k_multi_sg16")
    Q4S_DEC_CHK_SG16(q4s_k_shexp_gu_swiglu_q5k_sg16, q4s_dec_sg16_nt, "q4s_shexp_gu_swiglu_q5k_sg16")
    Q4S_DEC_CHK_SG16(q4s_k_dec_q8_0_sg16, q4k_dec_nt, "q4s_dec_q8_0_sg16")
    Q4S_DEC_CHK_SG16(q4s_k_dec_iq4xs_lut_sg16, q4s_dec_sg16_nt, "q4s_dec_iq4xs_lut_sg16")
    q4s_check_kernel<q4s_k_dec_q8_0_rows_sg16<1>>(q, q4s_dec_sg16_nt, "q4s_dec_q8_0_rows_sg16<1>");
    q4s_check_kernel<q4s_k_dec_q8_0_rows_sg16<2>>(q, q4s_dec_sg16_nt, "q4s_dec_q8_0_rows_sg16<2>");
    q4s_check_kernel<q4s_k_dec_q8_0_split_sg16<8, 1>>(q, q4s_dec_sg16_nt, "q4s_dec_q8_0_split_sg16<8, 1>");
    q4s_check_kernel<q4s_k_dec_q8_0_split_sg16<4, 2>>(q, q4s_dec_sg16_nt, "q4s_dec_q8_0_split_sg16<4, 2>");
#    undef Q4S_DEC_CHK_SG16
#else
    Q4S_DEC_CHK_TC(q4s_k_dec_q4k, 1, "q4k_dec_q4k")
    Q4S_DEC_CHK_TC(q4s_k_dec_q4k, 2, "q4k_dec_q4k")
    Q4S_DEC_CHK_TC(q4s_k_dec_q4k, 4, "q4k_dec_q4k")
    Q4S_DEC_CHK_TC(q4s_k_dec_q4k_multi, 1, "q4k_dec_q4k_multi")
    Q4S_DEC_CHK_TC(q4s_k_dec_q4k_multi, 2, "q4k_dec_q4k_multi")
    Q4S_DEC_CHK_TC(q4s_k_dec_q4k_multi, 4, "q4k_dec_q4k_multi")
    Q4S_DEC_CHK_TC(q4s_k_dec_q5k, 1, "q4k_dec_q5k")
    Q4S_DEC_CHK_TC(q4s_k_dec_q5k, 2, "q4k_dec_q5k")
    Q4S_DEC_CHK_TC(q4s_k_dec_q5k, 4, "q4k_dec_q5k")
    Q4S_DEC_CHK_TC(q4s_k_dec_q5k_multi, 1, "q4k_dec_q5k_multi")
    Q4S_DEC_CHK_TC(q4s_k_dec_q5k_multi, 2, "q4k_dec_q5k_multi")
    Q4S_DEC_CHK_TC(q4s_k_dec_q5k_multi, 4, "q4k_dec_q5k_multi")
    Q4S_DEC_CHK_TC(q4s_k_shexp_gu_swiglu_q5k, 4, "q4k_shexp_gu_swiglu_q5k")
#endif
    Q4S_DEC_CHK_TC(q4s_k_dec_q8_0, 8, "q4k_dec_q8_0")
#undef Q4S_DEC_CHK_TC
}
