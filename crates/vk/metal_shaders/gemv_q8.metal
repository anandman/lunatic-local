// LMTL_SLOTS: 0,1,2,3,4
// LMTL_PUSH: 30
// Native Apple Silicon Metal Q8_0 decode/verify GEMV (`gemv_q8.metal`).
// - Fast 9.1 KiB / 18.1 KiB single-pass activation SRAM path when `M * n_blocks <= MAX_SH_BLKS`
// - Universal K-tiled `TILE_BLKS` SRAM path when `M * n_blocks > MAX_SH_BLKS` (e.g. M=4..8 @ K=4096..8192!)
// - Hoisted `int8 -> float4` weight unpack across all `m = 0..M` tokens + full `ONE_ROW` support for `M = 1..8`
#include <metal_stdlib>
using namespace metal;

#ifndef SPEC_0
#define SPEC_0 1u
#endif
#ifndef SPEC_1
#define SPEC_1 0u
#endif

constexpr constant uint M = SPEC_0;
constexpr constant uint ONE_ROW = SPEC_1;

struct Pc {
    uint n_rows;
    uint n_blocks;
    uint mode;
};

inline float h16_idx(device const uint* params, uint idx) {
    half2 hp = as_type<half2>(params[idx >> 1u]);
    return float(((idx & 1u) == 0u) ? hp.x : hp.y);
}

inline float dot8_wf(float4 wf0, float4 wf1, int2 av) {
    float4 s = wf0 * float4(as_type<char4>(av.x));
    s = fma(wf1, float4(as_type<char4>(av.y)), s);
    return (s.x + s.y) + (s.z + s.w);
}

kernel void main0(
    device const int2* codes [[buffer(0)]],
    device const uint* params [[buffer(1)]],
    device const int2* act [[buffer(2)]],
    device const float* asc [[buffer(3)]],
    device float* outv [[buffer(4)]],
    constant Pc& pc [[buffer(30)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint MAX_SH_BLKS = (M >= 2u) ? 512u : 256u; // M==1: 9.1 KiB (3 WGs/core); M>=2: 18.1 KiB
    threadgroup float sm[M][8];
    threadgroup int2  sh_act[MAX_SH_BLKS * 4u];
    threadgroup float sh_sa[MAX_SH_BLKS];

    uint row = (ONE_ROW != 0u) ? tgid.x : (tgid.x * 8u + warp);
    bool valid_row = (row < pc.n_rows);
    uint sub = tid & 3u;
    uint blk0 = (ONE_ROW != 0u) ? (tid >> 2u) : (lane >> 2u);
    uint blk_step = (ONE_ROW != 0u) ? 64u : 8u;
    uint cbase = valid_row ? (row * pc.n_blocks * 4u) : 0u;
    uint pbase = valid_row ? (row * pc.n_blocks) : 0u;

    float acc[M];
    #pragma unroll
    for (uint m = 0u; m < M; ++m) { acc[m] = 0.0f; }

    uint total_blks = M * pc.n_blocks;
    if (ONE_ROW == 0u && total_blks <= MAX_SH_BLKS) {
        uint total_i2 = total_blks * 4u;
        for (uint i = tid; i < total_i2; i += 256u) sh_act[i] = act[i];
        for (uint i = tid; i < total_blks; i += 256u) sh_sa[i] = asc[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!valid_row) { return; }

        for (uint blk = blk0; blk < pc.n_blocks; blk += blk_step) {
            int2 wv = codes[cbase + blk * 4u + sub];
            float4 wf0 = float4(as_type<char4>(wv.x));
            float4 wf1 = float4(as_type<char4>(wv.y));
            float d = h16_idx(params, pbase + blk);
            #pragma unroll
            for (uint m = 0u; m < M; ++m) {
                uint mb = m * pc.n_blocks + blk;
                acc[m] = fma(dot8_wf(wf0, wf1, sh_act[mb * 4u + sub]), d * sh_sa[mb], acc[m]);
            }
        }
    } else if (ONE_ROW == 0u && M <= 8u) {
        // K-tiled 18 KiB threadgroup SRAM path for large `M * n_blocks > 512` (`M=4..8` @ `K=4096..8192`)!
        constexpr uint TILE_BLKS = (512u / (M <= 8u ? M : 1u)) & ~7u;
        for (uint b_tile = 0u; b_tile < pc.n_blocks; b_tile += TILE_BLKS) {
            uint t_len = min(TILE_BLKS, pc.n_blocks - b_tile);
            uint tot_b = M * t_len;
            uint tot_i2 = tot_b * 4u;
            for (uint i = tid; i < tot_i2; i += 256u) {
                uint b_idx = i >> 2u;
                uint s_idx = i & 3u;
                uint m_idx = b_idx / t_len;
                uint l_blk = b_idx - m_idx * t_len;
                sh_act[i] = act[(m_idx * pc.n_blocks + b_tile + l_blk) * 4u + s_idx];
            }
            for (uint i = tid; i < tot_b; i += 256u) {
                uint m_idx = i / t_len;
                uint l_blk = i - m_idx * t_len;
                sh_sa[i] = asc[m_idx * pc.n_blocks + b_tile + l_blk];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (valid_row) {
                for (uint l_blk = blk0; l_blk < t_len; l_blk += blk_step) {
                    uint blk = b_tile + l_blk;
                    int2 wv = codes[cbase + blk * 4u + sub];
                    float4 wf0 = float4(as_type<char4>(wv.x));
                    float4 wf1 = float4(as_type<char4>(wv.y));
                    float d = h16_idx(params, pbase + blk);
                    #pragma unroll
                    for (uint m = 0u; m < M; ++m) {
                        uint mb = m * t_len + l_blk;
                        acc[m] = fma(dot8_wf(wf0, wf1, sh_act[mb * 4u + sub]), d * sh_sa[mb], acc[m]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (!valid_row) { return; }
    } else {
        if (!valid_row) { return; }
        for (uint blk = blk0; blk < pc.n_blocks; blk += blk_step) {
            int2 wv = codes[cbase + blk * 4u + sub];
            float4 wf0 = float4(as_type<char4>(wv.x));
            float4 wf1 = float4(as_type<char4>(wv.y));
            float d = h16_idx(params, pbase + blk);
            #pragma unroll
            for (uint m = 0u; m < M; ++m) {
                uint mb = m * pc.n_blocks + blk;
                acc[m] = fma(dot8_wf(wf0, wf1, act[mb * 4u + sub]), d * asc[mb], acc[m]);
            }
        }
    }

    #pragma unroll
    for (uint m = 0u; m < M; ++m) {
        acc[m] = simd_sum(acc[m]);
    }

    if (ONE_ROW != 0u) {
        if (lane == 0u) {
            #pragma unroll
            for (uint m = 0u; m < M; ++m) { sm[m][warp] = acc[m]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            #pragma unroll
            for (uint m = 0u; m < M; ++m) {
                float v = (sm[m][0]+sm[m][1]) + (sm[m][2]+sm[m][3]) + (sm[m][4]+sm[m][5]) + (sm[m][6]+sm[m][7]);
                uint oidx = m * pc.n_rows + row;
                if (pc.mode == 1u) { outv[oidx] *= 1.0f / (1.0f + exp(-v)); }
                else { outv[oidx] = v; }
            }
        }
    } else if (lane == 0u) {
        #pragma unroll
        for (uint m = 0u; m < M; ++m) {
            uint oidx = m * pc.n_rows + row;
            if (pc.mode == 1u) { outv[oidx] *= 1.0f / (1.0f + exp(-acc[m])); }
            else { outv[oidx] = acc[m]; }
        }
    }
}
