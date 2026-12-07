// Unit test for the Lightning Indexer kernels. Build: nvcc ... -I csrc idx_test.cu (includes v4_kernels.cu).
#include "v4_kernels.cu"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cmath>
#include <random>

static float bfr(float x) { return __bfloat162float(__float2bfloat16(x)); }
static float fp4_ref(float v) {
    const float grid[8] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
    float a = fabsf(v); int best = 0; float bd = 1e30f;
    for (int i = 0; i < 8; ++i) {
        float d = fabsf(a - grid[i]);
        // tie -> even mantissa: indices 0,2,4,6 are even-mantissa values (0,1,2,4)
        if (d < bd - 1e-12f || (fabsf(d - bd) <= 1e-12f && (i % 2 == 0))) { bd = d; best = i; }
    }
    return copysignf(grid[best], v);
}
static void rot_fp4_ref(float* x) { // x[128] in, out
    double y[128];
    for (int i = 0; i < 128; ++i) { double s = 0; for (int j = 0; j < 128; ++j) s += ((__builtin_popcount(i & j) & 1) ? -x[j] : x[j]); y[i] = s; }
    float v[128];
    for (int i = 0; i < 128; ++i) v[i] = bfr((float)(y[i] / sqrt(128.0)));
    for (int blk = 0; blk < 4; ++blk) {
        float amax = 0; for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(v[blk * 32 + i]));
        amax = fmaxf(amax, 6.0f * 1.1754943508222875e-38f);
        float s = exp2f(ceilf(log2f(amax / 6.0f)));
        for (int i = 0; i < 32; ++i) { float q = fminf(fmaxf(v[blk * 32 + i] / s, -6.f), 6.f); x[blk * 32 + i] = bfr(fp4_ref(q) * s); }
    }
}

int main() {
    std::mt19937 rng(123);
    std::normal_distribution<float> nd(0.f, 1.f);
    int fails = 0;
    // ---------- 1. q prep (RoPE + Hadamard + FP4) ----------
    {
        const int B = 4, H = 64, R = 64, half = 32, maxpos = 50000;
        std::vector<__nv_bfloat16> q(B * H * 128); std::vector<float> qf(B * H * 128);
        for (size_t i = 0; i < q.size(); ++i) { float v = bfr(nd(rng) * 2.f); qf[i] = v; q[i] = __float2bfloat16(v); }
        std::vector<float> cs(maxpos * half), sn(maxpos * half);
        for (int p = 0; p < maxpos; ++p) for (int i = 0; i < half; ++i) { float a = p * powf(160000.f, -2.f * i / 64.f); cs[p * half + i] = cosf(a); sn[p * half + i] = sinf(a); }
        int pos[B] = {0, 7, 4097, 49999};
        __nv_bfloat16* dq; float *dc, *ds; int* dp;
        cudaMalloc(&dq, q.size() * 2); cudaMalloc(&dc, cs.size() * 4); cudaMalloc(&ds, sn.size() * 4); cudaMalloc(&dp, B * 4);
        cudaMemcpy(dq, q.data(), q.size() * 2, cudaMemcpyHostToDevice); cudaMemcpy(dc, cs.data(), cs.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ds, sn.data(), sn.size() * 4, cudaMemcpyHostToDevice); cudaMemcpy(dp, pos, B * 4, cudaMemcpyHostToDevice);
        indexer_q_prep_kernel<<<dim3(H, B), 128>>>(dq, dc, ds, dp, H, R);
        cudaDeviceSynchronize();
        std::vector<__nv_bfloat16> out(q.size()); cudaMemcpy(out.data(), dq, q.size() * 2, cudaMemcpyDeviceToHost);
        int mism = 0, total = 0; double maxrel = 0;
        for (int b = 0; b < B; ++b) for (int h = 0; h < H; ++h) {
            float x[128]; for (int i = 0; i < 128; ++i) x[i] = qf[(b * H + h) * 128 + i];
            for (int i = 0; i < half; ++i) { float c = cs[pos[b] * half + i], s = sn[pos[b] * half + i]; float x0 = x[64 + 2 * i], x1 = x[65 + 2 * i]; x[64 + 2 * i] = bfr(x0 * c - x1 * s); x[65 + 2 * i] = bfr(x0 * s + x1 * c); }
            rot_fp4_ref(x);
            for (int i = 0; i < 128; ++i) { float g = __bfloat162float(out[(b * H + h) * 128 + i]); total++; if (g != x[i]) { mism++; double rel = fabs(g - x[i]) / (fabs(x[i]) + 1e-3); maxrel = std::max(maxrel, rel); } }
        }
        printf("[q_prep] mismatches %d / %d (%.4f%%), max rel among mismatches %.3f\n", mism, total, 100.0 * mism / total, maxrel);
        if (mism > total / 200) { printf("[q_prep] FAIL\n"); fails++; }
        // check FP4 grid property: every value in a 32-block is (grid value) * 2^k
    }
    // ---------- 2. score kernel + 3. topk ----------
    {
        const int rows = 6, H = 64, nseq = 2, stride = 135168 / 4 + 4, K = 512;
        int pos[rows] = {1000, 2051, 2052, 9000, 40003, 135000};
        int sid[rows] = {0, 1, 0, 1, 0, 1};
        std::vector<__nv_bfloat16> Q(rows * H * 128), C((size_t)nseq * stride * 128);
        std::vector<float> Qf(Q.size()), Cf(C.size()), W(rows * H);
        for (size_t i = 0; i < Q.size(); ++i) { float v = bfr(nd(rng)); Qf[i] = v; Q[i] = __float2bfloat16(v); }
        for (size_t i = 0; i < C.size(); ++i) { float v = bfr(nd(rng)); Cf[i] = v; C[i] = __float2bfloat16(v); }
        for (auto& w : W) w = nd(rng) * 0.1f;
        // force exact ties in row 4: copy one cache row into several slots of seq 0
        for (int t = 100; t < 2000; t += 3) for (int d = 0; d < 128; ++d) { C[(size_t)t * 128 + d] = C[(size_t)50 * 128 + d]; Cf[(size_t)t * 128 + d] = Cf[(size_t)50 * 128 + d]; }
        __nv_bfloat16 *dQ, *dC; float *dW, *dS; int *dp, *ds, *dT;
        cudaMalloc(&dQ, Q.size() * 2); cudaMalloc(&dC, C.size() * 2); cudaMalloc(&dW, W.size() * 4);
        cudaMalloc(&dS, (size_t)rows * stride * 4); cudaMalloc(&dp, rows * 4); cudaMalloc(&ds, rows * 4); cudaMalloc(&dT, rows * K * 4);
        cudaMemcpy(dQ, Q.data(), Q.size() * 2, cudaMemcpyHostToDevice); cudaMemcpy(dC, C.data(), C.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dW, W.data(), W.size() * 4, cudaMemcpyHostToDevice); cudaMemcpy(dp, pos, rows * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ds, sid, rows * 4, cudaMemcpyHostToDevice);
        cudaMemset(dS, 0, (size_t)rows * stride * 4);
        int n_tiles = (stride + IDX_TILE - 1) / IDX_TILE;
        // two passes of 3 rows to exercise row0
        for (int r0 = 0; r0 < rows; r0 += 3) {
            indexer_score_kernel<<<dim3(n_tiles, 3), 128>>>(dQ, dW, dC, dp, ds, dS + (size_t)0, r0, 4, K, stride, stride);
            cudaDeviceSynchronize();
            // copy this pass's scores to a holding place by re-running topk immediately (scores buffer is row-relative)
            indexer_topk_kernel<<<3, 512>>>(dS, dp, dT, r0, 4, K, stride);
            cudaDeviceSynchronize();
            std::vector<float> S((size_t)3 * stride); cudaMemcpy(S.data(), dS, S.size() * 4, cudaMemcpyDeviceToHost);
            std::vector<int> T(rows * K); cudaMemcpy(T.data(), dT, T.size() * 4, cudaMemcpyDeviceToHost);
            for (int rr = 0; rr < 3; ++rr) {
                int b = r0 + rr, n = (pos[b] + 1) / 4;
                if (n <= K) {
                    bool ok = true; for (int i = 0; i < K; ++i) ok &= (T[b * K + i] == (i < n ? i : -1));
                    printf("[topk] row %d n=%d (<=K) identity %s\n", b, n, ok ? "OK" : "FAIL"); if (!ok) fails++;
                    continue;
                }
                // score accuracy vs double CPU on a sample of slots
                double maxerr = 0, maxabs = 0;
                for (int tt = 0; tt < n; tt += std::max(1, n / 500)) {
                    double acc = 0;
                    for (int h = 0; h < H; ++h) { double d = 0; for (int k = 0; k < 128; ++k) d += (double)Qf[(b * H + h) * 128 + k] * Cf[((size_t)sid[b] * stride + tt) * 128 + k]; acc += std::max(d, 0.0) * W[b * H + h]; }
                    maxerr = std::max(maxerr, fabs(acc - S[(size_t)rr * stride + tt])); maxabs = std::max(maxabs, fabs(acc));
                }
                // topk set vs CPU (using GPU scores; ties broken by lower index)
                std::vector<int> idx(n); for (int i = 0; i < n; ++i) idx[i] = i;
                const float* sr = &S[(size_t)rr * stride];
                std::stable_sort(idx.begin(), idx.end(), [&](int a, int c) { return sr[a] > sr[c]; });
                std::vector<int> want(idx.begin(), idx.begin() + K), got(T.begin() + b * K, T.begin() + (b + 1) * K);
                std::sort(want.begin(), want.end()); std::vector<int> gs = got; std::sort(gs.begin(), gs.end());
                bool same = (want == gs);
                bool uniq = std::adjacent_find(gs.begin(), gs.end()) == gs.end();
                printf("[score] row %d n=%d max|err| %.2e (max|score| %.2e) | [topk] set %s, unique %s, min %d max %d\n",
                       b, n, maxerr, maxabs, same ? "MATCH" : "DIFF", uniq ? "yes" : "NO", gs.front(), gs.back());
                if (!same || !uniq || maxerr > 1e-3 * maxabs + 1e-3) fails++;
            }
        }
        // timing: 256 rows at n_comp ~ 14.5K (58K prompt), like a late prefill chunk
        {
            const int R = 256; std::vector<int> p2(R), s2(R, 0);
            for (int i = 0; i < R; ++i) p2[i] = 58000 - R + i;
            int *dp2, *ds2; float* dS2; int* dT2; __nv_bfloat16* dQ2; float* dW2;
            cudaMalloc(&dp2, R * 4); cudaMalloc(&ds2, R * 4); cudaMalloc(&dS2, (size_t)R * stride * 4); cudaMalloc(&dT2, R * K * 4);
            cudaMalloc(&dQ2, (size_t)R * H * 128 * 2); cudaMalloc(&dW2, R * H * 4);
            cudaMemset(dQ2, 0x3c, (size_t)R * H * 128 * 2); cudaMemset(dW2, 0, R * H * 4);
            cudaMemcpy(dp2, p2.data(), R * 4, cudaMemcpyHostToDevice); cudaMemcpy(ds2, s2.data(), R * 4, cudaMemcpyHostToDevice);
            cudaEvent_t e0, e1, e2; cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
            for (int it = 0; it < 2; ++it) {
                cudaEventRecord(e0);
                indexer_score_kernel<<<dim3(n_tiles, R), 128>>>(dQ2, dW2, dC, dp2, ds2, dS2, 0, 4, K, stride, stride);
                cudaEventRecord(e1);
                indexer_topk_kernel<<<R, 512>>>(dS2, dp2, dT2, 0, 4, K, stride);
                cudaEventRecord(e2); cudaEventSynchronize(e2);
            }
            float a, c; cudaEventElapsedTime(&a, e0, e1); cudaEventElapsedTime(&c, e1, e2);
            printf("[timing] 256 rows x 14.5K slots: score %.2f ms, topk %.2f ms\n", a, c);
            // decode-like: 4 rows at 135K
            for (int i = 0; i < 4; ++i) p2[i] = 135000; cudaMemcpy(dp2, p2.data(), 16, cudaMemcpyHostToDevice);
            cudaEventRecord(e0);
            indexer_score_kernel<<<dim3(n_tiles, 4), 128>>>(dQ2, dW2, dC, dp2, ds2, dS2, 0, 4, K, stride, stride);
            cudaEventRecord(e1);
            indexer_topk_kernel<<<4, 512>>>(dS2, dp2, dT2, 0, 4, K, stride);
            cudaEventRecord(e2); cudaEventSynchronize(e2);
            cudaEventElapsedTime(&a, e0, e1); cudaEventElapsedTime(&c, e1, e2);
            printf("[timing] 4 rows x 33.7K slots: score %.3f ms, topk %.3f ms\n", a, c);
        }
    }
    cudaError_t e = cudaGetLastError();
    printf("cuda: %s\n", cudaGetErrorString(e));
    printf(fails ? "RESULT: FAIL (%d)\n" : "RESULT: PASS\n", fails);
    return fails ? 1 : 0;
}
