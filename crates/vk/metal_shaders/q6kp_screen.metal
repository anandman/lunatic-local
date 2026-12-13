// LMTL_SLOTS: 0, 1, 2, 3, 4, 5, 6, 7
// LMTL_PUSH: 30
// Native Apple Silicon Metal 4 Bit-Exact Planar Q6_K (`Q6KP`) Screened `lm_head` (`q6kp_screen.metal`).
// - Threadgroup SRAM activation + metadata caching (`sh_x`, `sh_xm`)
// - 128-bit `uint4` `hi4` + 64-bit `uint2` `lo2` + direct `half`/`char` `params` loads
// - Single-pass `M = 1..8` `FULL_LOGITS` weight reuse for `T > 0` speculative rejection sampling
// - Hardware `simd_sum`, `simd_ballot`, and `ctz`
#include <metal_stdlib>
using namespace metal;

#ifndef SPEC_0
#define SPEC_0 0u
#endif
#ifndef SPEC_1
#define SPEC_1 1u
#endif

constexpr constant uint SPEC_OP = SPEC_0;
constexpr constant uint BATCH_M = SPEC_1;

struct Pc {
    uint n_rows;
    uint k;
    uint lo2_off_u32; // n_rows * (k / 256) * 32
    uint pad;
};

constexpr constant uint N_SCREEN_WG  = 128u;
constexpr constant uint N_RESCORE_WG = 64u;
constexpr constant uint META_CAP_M   = (BATCH_M > 4u) ? 8u : 4u;
constexpr constant uint OFF_SEED     = META_CAP_M * N_SCREEN_WG * 3u;
constexpr constant uint OFF_WIN      = OFF_SEED + META_CAP_M * 4u;

inline uint f32_to_ord(float f) {
    uint u = as_type<uint>(f);
    return ((u & 0x80000000u) != 0u) ? ~u : (u ^ 0x80000000u);
}

inline float ord_to_f32(uint o) {
    uint u = ((o & 0x80000000u) != 0u) ? (o ^ 0x80000000u) : ~o;
    return as_type<float>(u);
}

inline bool better_ord(uint oa, uint ra, uint ob, uint rb) {
    return (oa > ob) || (oa == ob && ra < rb);
}

inline int sub32_4(uint q) {
    uint low5 = q & 0x1F1F1F1Fu;
    uint neg_mask = (~q) & 0x20202020u;
    uint sign_ext = neg_mask | (neg_mask << 1u) | (neg_mask << 2u);
    return int(low5 | sign_ext);
}

inline float dot4_s8_f(int a, int b) {
    return dot(float4(as_type<char4>(a)), float4(as_type<char4>(b)));
}

inline float dot4_u8_s8_f(uint a, int b) {
    return dot(float4(as_type<uchar4>(a)), float4(as_type<char4>(b)));
}

inline float q6kp_warp_exact_dot(
    uint tok,
    uint row,
    uint lane,
    uint k,
    uint lo2_off_u32,
    device const uint* b0u,
    device const uchar* params8,
    device const int* b2i,
    device const float* b4f
) {
    uint nb = k >> 8u;
    uint n_sub16 = k >> 4u;
    uint hi_base = row * nb * 32u;
    uint lo_base = lo2_off_u32 + row * nb * 16u;
    uint p_base  = row * nb * 18u;
    uint x_base  = tok * (k >> 2u);
    uint xm_base = tok * n_sub16 * 4u;

    uint p = lane & 7u;
    uint b0 = lane >> 3u;
    float acc = 0.0f;
    for (uint blk = b0; blk < nb; blk += 4u) {
        device const uchar* pb8 = params8 + p_base + blk * 18u;
        device const char*  ps8 = reinterpret_cast<device const char*>(pb8);
        float dt = float(*reinterpret_cast<device const half*>(pb8 + 16u));
        uint s0 = p * 2u;
        uint s1 = s0 + 1u;
        float dw0 = dt * float(ps8[s0]);
        float dw1 = dt * float(ps8[s1]);

        uint4 hv = *reinterpret_cast<device const uint4*>(b0u + hi_base + blk * 32u + p * 4u);
        uint2 lv = *reinterpret_cast<device const uint2*>(b0u + lo_base + blk * 16u + p * 2u);

        uint g0 = blk * 16u + s0;
        uint g1 = g0 + 1u;
        int4 xv0 = *reinterpret_cast<device const int4*>(b2i + x_base + g0 * 4u);
        int4 xv1 = *reinterpret_cast<device const int4*>(b2i + x_base + g1 * 4u);
        float dx0 = b4f[xm_base + g0 * 4u];
        float dx1 = b4f[xm_base + g1 * 4u];

        float id0 = dot4_s8_f(sub32_4(((hv.x & 0x0F0F0F0Fu) << 2u) | (lv.x & 0x03030303u)), xv0.x)
                  + dot4_s8_f(sub32_4(((hv.y & 0x0F0F0F0Fu) << 2u) | ((lv.x >> 2u) & 0x03030303u)), xv0.y)
                  + dot4_s8_f(sub32_4((((hv.x >> 4u) & 0x0F0F0F0Fu) << 2u) | ((lv.x >> 4u) & 0x03030303u)), xv0.z)
                  + dot4_s8_f(sub32_4((((hv.y >> 4u) & 0x0F0F0F0Fu) << 2u) | ((lv.x >> 6u) & 0x03030303u)), xv0.w);

        float id1 = dot4_s8_f(sub32_4(((hv.z & 0x0F0F0F0Fu) << 2u) | (lv.y & 0x03030303u)), xv1.x)
                  + dot4_s8_f(sub32_4(((hv.w & 0x0F0F0F0Fu) << 2u) | ((lv.y >> 2u) & 0x03030303u)), xv1.y)
                  + dot4_s8_f(sub32_4((((hv.z >> 4u) & 0x0F0F0F0Fu) << 2u) | ((lv.y >> 4u) & 0x03030303u)), xv1.z)
                  + dot4_s8_f(sub32_4((((hv.w >> 4u) & 0x0F0F0F0Fu) << 2u) | ((lv.y >> 6u) & 0x03030303u)), xv1.w);

        acc = fma(dw0 * dx0, id0, acc);
        acc = fma(dw1 * dx1, id1, acc);
    }
    return simd_sum(acc);
}

kernel void main0(
    device uint*        b0u [[buffer(0)]],
    device const uint*  b1u [[buffer(1)]],
    device const int*   b2i [[buffer(2)]],
    device const float* b3f [[buffer(3)]],
    device float*       b4f [[buffer(4)]],
    device float*       b5f [[buffer(5)]],
    device uint*        b6u [[buffer(6)]],
    device uint*        b7u [[buffer(7)]],
    constant Pc&        pc  [[buffer(30)]],
    uint3               wg_id [[threadgroup_position_in_grid]],
    uint                tid   [[thread_index_in_threadgroup]],
    uint                lane  [[thread_index_in_simdgroup]],
    uint                wid   [[simdgroup_index_in_threadgroup]]
) {
    device const uchar* params8 = reinterpret_cast<device const uchar*>(b1u);
    device float* b7f = reinterpret_cast<device float*>(b7u);

#if SPEC_0 == 0u
    // OP 0: One-time GPU repack: raw Q6_K codes (b1u) -> planar hi4 + lo2 (b0u)
    uint nb = pc.k >> 8u;
    uint total_sub16 = pc.n_rows * nb * 16u;
    uint idx = wg_id.x * 128u + tid;
    if (idx >= total_sub16) return;

    uint s = idx & 15u;
    uint row_blk = idx >> 4u;
    uint half128 = s >> 3u;
    uint q_grp = (s >> 1u) & 3u;
    uint hi16 = s & 1u;

    uint bc = row_blk * 48u;
    uint ql_o = bc + half128 * 16u + (q_grp & 1u) * 8u + hi16 * 4u;
    uint qh_o = bc + 32u + half128 * 8u + hi16 * 4u;
    uint nib_sh = (q_grp >> 1u) * 4u;
    uint qh_sh = q_grp * 2u;

    uint4 qlv = *reinterpret_cast<device const uint4*>(b1u + ql_o);
    uint4 qhv = *reinterpret_cast<device const uint4*>(b1u + qh_o);
    uint u0 = ((qlv.x >> nib_sh) & 0x0F0F0F0Fu) | (((qhv.x >> qh_sh) & 0x03030303u) << 4u);
    uint u1 = ((qlv.y >> nib_sh) & 0x0F0F0F0Fu) | (((qhv.y >> qh_sh) & 0x03030303u) << 4u);
    uint u2 = ((qlv.z >> nib_sh) & 0x0F0F0F0Fu) | (((qhv.z >> qh_sh) & 0x03030303u) << 4u);
    uint u3 = ((qlv.w >> nib_sh) & 0x0F0F0F0Fu) | (((qhv.w >> qh_sh) & 0x03030303u) << 4u);

    uint h0 = (u0 >> 2u) & 0x0F0F0F0Fu;
    uint h1 = (u1 >> 2u) & 0x0F0F0F0Fu;
    uint h2 = (u2 >> 2u) & 0x0F0F0F0Fu;
    uint h3 = (u3 >> 2u) & 0x0F0F0F0Fu;

    uint dst_hi = row_blk * 32u + s * 2u;
    b0u[dst_hi + 0u] = h0 | (h2 << 4u);
    b0u[dst_hi + 1u] = h1 | (h3 << 4u);

    b0u[pc.lo2_off_u32 + row_blk * 16u + s] =
          (u0 & 0x03030303u)
        | ((u1 & 0x03030303u) << 2u)
        | ((u2 & 0x03030303u) << 4u)
        | ((u3 & 0x03030303u) << 6u);
    return;

#elif SPEC_0 == 1u
    // OP 1: XMETA — precompute per-16-elem `(dx, dx*sum16, dx*abs16*1.50015, 0)` from Q8_0 acts!
    uint tok = wg_id.x;
    uint n_sub16 = pc.k >> 4u;
    uint x_base = tok * (pc.k >> 2u);
    uint sa_base = tok * (pc.k >> 5u);
    uint xm_base = tok * n_sub16 * 4u;
    for (uint s = tid; s < n_sub16; s += 128u) {
        float dx = b3f[sa_base + (s >> 1u)];
        int4 xv = *reinterpret_cast<device const int4*>(b2i + x_base + s * 4u);
        char4 c0 = as_type<char4>(xv.x), c1 = as_type<char4>(xv.y);
        char4 c2 = as_type<char4>(xv.z), c3 = as_type<char4>(xv.w);
        int ssum = int(c0.x) + int(c0.y) + int(c0.z) + int(c0.w)
                 + int(c1.x) + int(c1.y) + int(c1.z) + int(c1.w)
                 + int(c2.x) + int(c2.y) + int(c2.z) + int(c2.w)
                 + int(c3.x) + int(c3.y) + int(c3.z) + int(c3.w);
        int asum = abs(int(c0.x)) + abs(int(c0.y)) + abs(int(c0.z)) + abs(int(c0.w))
                 + abs(int(c1.x)) + abs(int(c1.y)) + abs(int(c1.z)) + abs(int(c1.w))
                 + abs(int(c2.x)) + abs(int(c2.y)) + abs(int(c2.z)) + abs(int(c2.w))
                 + abs(int(c3.x)) + abs(int(c3.y)) + abs(int(c3.z)) + abs(int(c3.w));
        uint mo = xm_base + s * 4u;
        b4f[mo + 0u] = dx;
        b4f[mo + 1u] = dx * float(ssum);
        b4f[mo + 2u] = dx * float(asum) * 1.50015f;
        b4f[mo + 3u] = 0.0f;
    }
    return;

#elif SPEC_0 == 2u
    // OP 2: SCREEN — persistent 128-WG pass reading ONLY hi4 + params (`69.5%` bytes!)
    // Bank-conflict-free `STR16 = 9` (`gcd(9, 32) == 1`) `half2` activation SRAM + `XM_STR = 3` (`gcd(3, 32) == 1`) pre-scaled meta SRAM!
    constexpr uint MAX_SUB16 = (BATCH_M == 1u) ? 128u : ((BATCH_M == 2u) ? 256u : 512u);
    constexpr uint STR16     = 9u;
    constexpr uint XM_STR    = 3u;
    threadgroup half2 sh_af[MAX_SUB16 * STR16];
    threadgroup float sh_xm[MAX_SUB16 * XM_STR];
    threadgroup uint  sm_lb[4];
    threadgroup uint  sm_cv[4];
    threadgroup uint  sm_cr[4];

    uint wg = wg_id.x;
    uint nb = pc.k >> 8u;
    uint k4 = pc.k >> 2u;
    uint n_sub16 = pc.k >> 4u;
    uint tot_sub16 = BATCH_M * n_sub16;
    bool use_sh = (tot_sub16 <= MAX_SUB16);
    if (use_sh) {
        for (uint gs = tid; gs < tot_sub16; gs += 128u) {
            int4 xv = *reinterpret_cast<device const int4*>(b2i + gs * 4u);
            char4 c0 = as_type<char4>(xv.x), c1 = as_type<char4>(xv.y);
            char4 c2 = as_type<char4>(xv.z), c3 = as_type<char4>(xv.w);
            uint ab = gs * STR16;
            sh_af[ab + 0u] = half2(half(c0.x), half(c0.y));
            sh_af[ab + 1u] = half2(half(c0.z), half(c0.w));
            sh_af[ab + 2u] = half2(half(c1.x), half(c1.y));
            sh_af[ab + 3u] = half2(half(c1.z), half(c1.w));
            sh_af[ab + 4u] = half2(half(c2.x), half(c2.y));
            sh_af[ab + 5u] = half2(half(c2.z), half(c2.w));
            sh_af[ab + 6u] = half2(half(c3.x), half(c3.y));
            sh_af[ab + 7u] = half2(half(c3.z), half(c3.w));
            uint mb = gs * 4u;
            uint xb = gs * XM_STR;
            sh_xm[xb + 0u] = 4.0f * b4f[mb + 0u];
            sh_xm[xb + 1u] = -30.5f * b4f[mb + 1u];
            sh_xm[xb + 2u] = b4f[mb + 2u];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint s = lane & 15u;
    uint b0 = lane >> 4u;
    uint rows_per_wg = (((pc.n_rows + N_SCREEN_WG - 1u) / N_SCREEN_WG) + 3u) & ~3u;
    uint r_start = wg * rows_per_wg;
    uint r_end   = min(r_start + rows_per_wg, pc.n_rows);

    uint blb[BATCH_M];
    uint bcv[BATCH_M];
    uint bcr[BATCH_M];
    #pragma unroll
    for (uint t = 0u; t < BATCH_M; ++t) {
        blb[t] = 0u;
        bcv[t] = 0u;
        bcr[t] = 0xFFFFFFFFu;
    }

    for (uint row = r_start + wid; row < r_end; row += 4u) {
        uint hi_base = row * nb * 32u;
        uint p_base  = row * nb * 18u;
        float cv[BATCH_M];
        float mv[BATCH_M];
        #pragma unroll
        for (uint t = 0u; t < BATCH_M; ++t) {
            cv[t] = 0.0f;
            mv[t] = 0.0f;
        }

        for (uint blk = b0; blk < nb; blk += 2u) {
            device const uchar* pb8 = params8 + p_base + blk * 18u;
            device const char*  ps8 = reinterpret_cast<device const char*>(pb8);
            float dt = float(*reinterpret_cast<device const half*>(pb8 + 16u));
            float dw = dt * float(ps8[s]);
            float adw = fabs(dw);

            uint2 hv = *reinterpret_cast<device const uint2*>(b0u + hi_base + blk * 32u + s * 2u);
            float4 fw0 = float4(as_type<uchar4>(hv.x & 0x0F0F0F0Fu));
            float4 fw1 = float4(as_type<uchar4>(hv.y & 0x0F0F0F0Fu));
            float4 fw2 = float4(as_type<uchar4>((hv.x >> 4u) & 0x0F0F0F0Fu));
            float4 fw3 = float4(as_type<uchar4>((hv.y >> 4u) & 0x0F0F0F0Fu));

            uint g = blk * 16u + s;

            #pragma unroll
            for (uint t = 0u; t < BATCH_M; ++t) {
                uint gs = t * n_sub16 + g;
                float id0, m0x, m0y, m0z;
                if (use_sh) {
                    uint ab = gs * STR16;
                    id0 = dot(fw0, float4(half4(sh_af[ab + 0u], sh_af[ab + 1u])))
                        + dot(fw1, float4(half4(sh_af[ab + 2u], sh_af[ab + 3u])))
                        + dot(fw2, float4(half4(sh_af[ab + 4u], sh_af[ab + 5u])))
                        + dot(fw3, float4(half4(sh_af[ab + 6u], sh_af[ab + 7u])));
                    uint xb = gs * XM_STR;
                    m0x = sh_xm[xb + 0u];
                    m0y = sh_xm[xb + 1u];
                    m0z = sh_xm[xb + 2u];
                } else {
                    int4 xv = *reinterpret_cast<device const int4*>(b2i + t * k4 + g * 4u);
                    id0 = dot(fw0, float4(as_type<char4>(xv.x)))
                        + dot(fw1, float4(as_type<char4>(xv.y)))
                        + dot(fw2, float4(as_type<char4>(xv.z)))
                        + dot(fw3, float4(as_type<char4>(xv.w)));
                    uint mo = gs * 4u;
                    m0x = 4.0f * b4f[mo + 0u];
                    m0y = -30.5f * b4f[mo + 1u];
                    m0z = b4f[mo + 2u];
                }

                cv[t] = fma(dw, fma(m0x, id0, m0y), cv[t]);
                mv[t] = fma(adw, m0z, mv[t]);
            }
        }

        #pragma unroll
        for (uint t = 0u; t < BATCH_M; ++t) {
            float c = simd_sum(cv[t]);
            float m = simd_sum(mv[t]) + 1e-4f;
            if (lane == 0u) {
                b5f[t * pc.n_rows + row] = c + m;
                uint olb = f32_to_ord(c - m);
                if (olb > blb[t]) blb[t] = olb;
                uint oc = f32_to_ord(c);
                if (better_ord(oc, row, bcv[t], bcr[t])) {
                    bcv[t] = oc;
                    bcr[t] = row;
                }
            }
        }
    }

    for (uint t = 0u; t < BATCH_M; ++t) {
        if (lane == 0u) {
            sm_lb[wid] = blb[t];
            sm_cv[wid] = bcv[t];
            sm_cr[wid] = bcr[t];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint glb = sm_lb[0], gcv = sm_cv[0], gcr = sm_cr[0];
            for (uint w = 1u; w < 4u; ++w) {
                if (sm_lb[w] > glb) glb = sm_lb[w];
                if (better_ord(sm_cv[w], sm_cr[w], gcv, gcr)) {
                    gcv = sm_cv[w];
                    gcr = sm_cr[w];
                }
            }
            uint mo = (t * N_SCREEN_WG + wg) * 3u;
            b6u[mo + 0u] = glb;
            b6u[mo + 1u] = gcv;
            b6u[mo + 2u] = gcr;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return;

#elif SPEC_0 == 3u
    // OP 3: SEED — reduce 128 wg_meta -> exact dot(seed_row) -> thr = max(best_lb, ex)
    threadgroup uint sm_lb[128];
    threadgroup uint sm_cv[128];
    threadgroup uint sm_cr[128];

    uint tok = wg_id.x;
    uint mo = (tok * N_SCREEN_WG + tid) * 3u;
    sm_lb[tid] = b6u[mo + 0u];
    sm_cv[tid] = b6u[mo + 1u];
    sm_cr[tid] = b6u[mo + 2u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint step = 64u; step > 0u; step >>= 1u) {
        if (tid < step) {
            if (sm_lb[tid + step] > sm_lb[tid]) sm_lb[tid] = sm_lb[tid + step];
            if (better_ord(sm_cv[tid + step], sm_cr[tid + step], sm_cv[tid], sm_cr[tid])) {
                sm_cv[tid] = sm_cv[tid + step];
                sm_cr[tid] = sm_cr[tid + step];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (wid == 0u) {
        uint seed_row = sm_cr[0];
        if (seed_row >= pc.n_rows) seed_row = 0u;
        float ex = q6kp_warp_exact_dot(tok, seed_row, lane, pc.k, pc.lo2_off_u32, b0u, params8, b2i, b4f);
        if (lane == 0u) {
            float lb_v = ord_to_f32(sm_lb[0]);
            float thr = max(lb_v, ex);
            uint so = OFF_SEED + tok * 4u;
            b6u[so + 0u] = as_type<uint>(thr);
            b6u[so + 1u] = f32_to_ord(ex);
            b6u[so + 2u] = seed_row;
            b6u[so + 3u] = 0u;
        }
    }
    return;

#elif SPEC_0 == 4u
    // OP 4: RESCORE — persistent 64-WG scan of upper[tok, r] >= thr -> exact hi4+lo2 dot!
    threadgroup uint sm_cv[4];
    threadgroup uint sm_cr[4];

    uint wg = wg_id.x;
    uint tok = wg_id.y;
    float thr = as_type<float>(b6u[OFF_SEED + tok * 4u]);
    uint up_base = tok * pc.n_rows;
    uint rows_per_wg = (((pc.n_rows + N_RESCORE_WG - 1u) / N_RESCORE_WG) + 127u) & ~127u;
    uint r_start = wg * rows_per_wg;
    uint r_end   = min(r_start + rows_per_wg, pc.n_rows);

    uint best_o = 0u;
    uint best_r = 0xFFFFFFFFu;
    for (uint base = r_start + wid * 32u; base < r_end; base += 128u) {
        uint r = base + lane;
        bool surv = (r < pc.n_rows) && (b5f[up_base + r] >= thr);
        uint mask = uint(ulong(simd_ballot(surv)) & 0xFFFFFFFFul);
        while (mask != 0u) {
            uint b = uint(ctz(mask));
            mask &= (mask - 1u);
            uint sr = base + b;
            float ex = q6kp_warp_exact_dot(tok, sr, lane, pc.k, pc.lo2_off_u32, b0u, params8, b2i, b4f);
            if (lane == 0u) {
                uint oe = f32_to_ord(ex);
                if (better_ord(oe, sr, best_o, best_r)) {
                    best_o = oe;
                    best_r = sr;
                }
            }
        }
    }
    if (lane == 0u) {
        sm_cv[wid] = best_o;
        sm_cr[wid] = best_r;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint bo = sm_cv[0], br = sm_cr[0];
        for (uint w = 1u; w < 4u; ++w) {
            if (better_ord(sm_cv[w], sm_cr[w], bo, br)) {
                bo = sm_cv[w];
                br = sm_cr[w];
            }
        }
        uint wo = OFF_WIN + (tok * N_RESCORE_WG + wg) * 2u;
        b6u[wo + 0u] = bo;
        b6u[wo + 1u] = br;
    }
    return;

#elif SPEC_0 == 5u
    // OP 5: FINALIZE — reduce 64 wg_win + seed_st -> exact lowest-row argmax -> b7u[tok]
    threadgroup uint sm_cv[128];
    threadgroup uint sm_cr[128];

    uint tok = wg_id.x;
    if (tid < N_RESCORE_WG) {
        uint wo = OFF_WIN + (tok * N_RESCORE_WG + tid) * 2u;
        sm_cv[tid] = b6u[wo + 0u];
        sm_cr[tid] = b6u[wo + 1u];
    } else if (tid == N_RESCORE_WG) {
        uint so = OFF_SEED + tok * 4u;
        sm_cv[tid] = b6u[so + 1u];
        sm_cr[tid] = b6u[so + 2u];
    } else {
        sm_cv[tid] = 0u;
        sm_cr[tid] = 0xFFFFFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint step = 64u; step > 0u; step >>= 1u) {
        if (tid < step) {
            if (better_ord(sm_cv[tid + step], sm_cr[tid + step], sm_cv[tid], sm_cr[tid])) {
                sm_cv[tid] = sm_cv[tid + step];
                sm_cr[tid] = sm_cr[tid + step];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        b7u[tok] = sm_cr[0];
    }
    return;

#else
    // OP 6: Single-Pass Multi-Token FULL_LOGITS (`M = 1..8`, reads hi4 + lo2 ONCE across all M tokens!)
    constexpr uint SH_CAP_K4 = (BATCH_M <= 2u) ? 1024u : 2048u;
    threadgroup int   sh_x[SH_CAP_K4];
    threadgroup float sh_dx[512]; // up to 8 tokens * 64 Q8 blocks (K <= 2048)

    uint nb = pc.k >> 8u;
    uint k4 = pc.k >> 2u;
    uint k_sc = pc.k >> 5u;
    uint n_sub16 = pc.k >> 4u;
    uint tot_x4 = BATCH_M * k4;
    uint tot_sc = BATCH_M * k_sc;
    bool use_sh = (tot_x4 <= SH_CAP_K4) && (tot_sc <= 512u);
    if (use_sh) {
        for (uint i = tid; i < tot_x4; i += 128u) sh_x[i] = b2i[i];
        for (uint i = tid; i < tot_sc; i += 128u) {
            uint t = i / k_sc;
            uint s32 = i - t * k_sc;
            sh_dx[i] = b4f[(t * n_sub16 + s32 * 2u) * 4u];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row = wg_id.x * 4u + wid;
    if (row >= pc.n_rows) return;

    uint hi_base = row * nb * 32u;
    uint lo_base = pc.lo2_off_u32 + row * nb * 16u;
    uint p_base  = row * nb * 18u;
    uint p = lane & 7u;
    uint b0 = lane >> 3u;

    float acc[BATCH_M];
    #pragma unroll
    for (uint t = 0u; t < BATCH_M; ++t) acc[t] = 0.0f;

    for (uint blk = b0; blk < nb; blk += 4u) {
        device const uchar* pb8 = params8 + p_base + blk * 18u;
        device const char*  ps8 = reinterpret_cast<device const char*>(pb8);
        float dt = float(*reinterpret_cast<device const half*>(pb8 + 16u));
        uint s0 = p * 2u;
        uint s1 = s0 + 1u;
        float dw0 = dt * float(ps8[s0]);
        float dw1 = dt * float(ps8[s1]);

        uint4 hv = *reinterpret_cast<device const uint4*>(b0u + hi_base + blk * 32u + p * 4u);
        uint2 lv = *reinterpret_cast<device const uint2*>(b0u + lo_base + blk * 16u + p * 2u);

        int w00 = sub32_4(((hv.x & 0x0F0F0F0Fu) << 2u) | (lv.x & 0x03030303u));
        int w01 = sub32_4(((hv.y & 0x0F0F0F0Fu) << 2u) | ((lv.x >> 2u) & 0x03030303u));
        int w02 = sub32_4((((hv.x >> 4u) & 0x0F0F0F0Fu) << 2u) | ((lv.x >> 4u) & 0x03030303u));
        int w03 = sub32_4((((hv.y >> 4u) & 0x0F0F0F0Fu) << 2u) | ((lv.x >> 6u) & 0x03030303u));

        int w10 = sub32_4(((hv.z & 0x0F0F0F0Fu) << 2u) | (lv.y & 0x03030303u));
        int w11 = sub32_4(((hv.w & 0x0F0F0F0Fu) << 2u) | ((lv.y >> 2u) & 0x03030303u));
        int w12 = sub32_4((((hv.z >> 4u) & 0x0F0F0F0Fu) << 2u) | ((lv.y >> 4u) & 0x03030303u));
        int w13 = sub32_4((((hv.w >> 4u) & 0x0F0F0F0Fu) << 2u) | ((lv.y >> 6u) & 0x03030303u));

        uint g0 = blk * 16u + s0;
        uint g1 = g0 + 1u;

        #pragma unroll
        for (uint t = 0u; t < BATCH_M; ++t) {
            uint xo0 = t * k4 + g0 * 4u;
            int4 xv0 = use_sh
                ? *reinterpret_cast<threadgroup const int4*>(sh_x + xo0)
                : *reinterpret_cast<device const int4*>(b2i + xo0);
            int4 xv1 = use_sh
                ? *reinterpret_cast<threadgroup const int4*>(sh_x + xo0 + 4u)
                : *reinterpret_cast<device const int4*>(b2i + xo0 + 4u);
            float dx0 = use_sh ? sh_dx[t * k_sc + (g0 >> 1u)] : b4f[(t * n_sub16 + g0) * 4u];
            float dx1 = use_sh ? sh_dx[t * k_sc + (g1 >> 1u)] : b4f[(t * n_sub16 + g1) * 4u];

            float id0 = dot4_s8_f(w00, xv0.x) + dot4_s8_f(w01, xv0.y) + dot4_s8_f(w02, xv0.z) + dot4_s8_f(w03, xv0.w);
            float id1 = dot4_s8_f(w10, xv1.x) + dot4_s8_f(w11, xv1.y) + dot4_s8_f(w12, xv1.z) + dot4_s8_f(w13, xv1.w);
            acc[t] = fma(dw0 * dx0, id0, acc[t]);
            acc[t] = fma(dw1 * dx1, id1, acc[t]);
        }
    }

    #pragma unroll
    for (uint t = 0u; t < BATCH_M; ++t) {
        float v = simd_sum(acc[t]);
        if (lane == 0u) b7f[t * pc.n_rows + row] = v;
    }
    return;
#endif
}
