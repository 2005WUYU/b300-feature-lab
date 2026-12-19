// 【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第4/6步】
// 背景：路由激活与专家权重都需要沿两个轴独立量化。
// 前因：复用量化后的行值会引入二次舍入，重复派发又会多读一次输入。
// 过程：按表查找专家，寄存器生成行，原始BF16经共享区转置后生成另一轴。
// 后果：可按显存预算选择保存面板或在反向重算，旧行接口仍支持无表查找。
#include "moe_mxfp8_transpose.cuh"

namespace mx {
// 【执行线程范围】每CTA覆盖单专家的32行和128列，256线程各取16个权重。
// 【片上物理坐标】两个方向分别在[N,K]与[K,N]内计算行刻度地址。
// 【硬件同步不变量】转置前全块同步，两个输出分别持有独立的缩放指数。
__global__ void weights(const Vec* w, Output row, Output trans, int N, int K) {
    __shared__ Tile tile;
    const int n = blockIdx.y * 128 + (blockIdx.x & 3) * 32, k = (blockIdx.x >> 2) * 128;
    const int r = n + threadIdx.x / 8, col = k + (threadIdx.x & 7) * 16;
    const size_t base = size_t(blockIdx.z) * N * K;
    row.q += base;
    row.sf += base / 32;
    trans.q += base;
    trans.sf += base / 32;
    Values v;
    v.bits = w[(base + size_t(r) * K + col) >> 4];
    const Pair peak = peak_pair(v);
    tile.put(v);
    write_row<false>(v, peak, row, r, col, K, 0);
    __syncthreads();
    read_panel<false, true, true>(tile, trans, n, k, K, 0, N);
}

template <int Rows, bool Table, bool Eight = true>
int dispatch_rows(const void* x, const int* order, Plan plan, Output row, int H, int cap, cudaStream_t stream) {
    if (!plan.valid(cap) || (Table && !plan.table) || !order || !aligned(x) || !row.valid() || !width(H) || H > 65535 * 512)
        return cudaErrorInvalidValue;
    const dim3 grid(cap * (128 / Rows), (H + 511) / 512);
    if (H == 2048)
        rows<Rows, true, Table, false, 2048, Eight><<<grid, 256, 0, stream>>>((const Vec*)x, order, plan, row, H, 0);
    else
        rows<Rows, true, Table, false, 0, Eight><<<grid, 256, 0, stream>>>((const Vec*)x, order, plan, row, H, 0);
    return cudaGetLastError();
}

template <bool Dual, bool Eight = true>
int dispatch_panels(const void* x, const int* order, Plan plan, Output row, Output panel, int H, int cap,
                    cudaStream_t stream) {
    if (!plan.valid(cap) || !plan.table || !order || !aligned(x) || !width(H) || H > 65535 * 512 || !panel.valid() ||
        !aligned(panel.q) || (Dual && !row.valid()))
        return cudaErrorInvalidValue;
    const dim3 grid(4 * cap, (H + 511) / 512);
    if (H == 2048)
        panels<true, Dual, false, 2048, Eight><<<grid, 256, 0, stream>>>((const Vec*)x, order, plan, row, panel, H, 0);
    else
        panels<true, Dual, false, 0, Eight><<<grid, 256, 0, stream>>>((const Vec*)x, order, plan, row, panel, H, 0);
    return cudaGetLastError();
}
} // namespace mx

extern "C" int fused_dispatch_mxfp8_row(const void* x, const int* order, const int* ends, const int* kb, void* q,
                                        void* sf, int H, int E, int cap, cudaStream_t stream) {
    return mx::dispatch_rows<32, false>(x, order, {ends, kb, nullptr, E}, {q, sf}, H, cap, stream);
}

extern "C" int fused_dispatch_mxfp8_row_v2(const void* x, const int* order, const int* ends, const int* kb,
                                           const int* table, void* q, void* sf, int H, int E, int cap,
                                           cudaStream_t stream) {
    return mx::dispatch_rows<32, true>(x, order, {ends, kb, table, E}, {q, sf}, H, cap, stream);
}

extern "C" int fused_dispatch_mxfp8_panel(const void* x, const int* order, const int* ends, const int* kb,
                                          const int* table, void* q, void* sf, int H, int E, int cap,
                                          cudaStream_t stream) {
    return mx::dispatch_panels<false>(x, order, {ends, kb, table, E}, {nullptr, nullptr}, {q, sf}, H, cap, stream);
}

extern "C" int fused_dispatch_mxfp8_dual(const void* x, const int* order, const int* ends, const int* kb,
                                         const int* table, void* rq, void* rs, void* pq, void* ps, int H, int E,
                                         int cap, cudaStream_t stream) {
    return mx::dispatch_panels<true>(x, order, {ends, kb, table, E}, {rq, rs}, {pq, ps}, H, cap, stream);
}

extern "C" int quantize_weight_mxfp8_dual(const void* w_bf16, void* w_row_q, void* w_row_sf, void* w_t_q,
                                          void* w_t_sf, int E, int N, int K, cudaStream_t stream) {
    const mx::Output row(w_row_q, w_row_sf), trans(w_t_q, w_t_sf);
    if (!mx::aligned(w_bf16) || !row.valid() || !trans.valid() || !mx::width(N) || !mx::width(K) || E <= 0 ||
        E > 65535 || N / 128 > 65535 || size_t(E) * N > INT64_MAX / sizeof(mx::BF) / K)
        return cudaErrorInvalidValue;
    mx::weights<<<dim3(K / 32, N / 128, E), 256, 0, stream>>>((const mx::Vec*)w_bf16, row, trans, N, K);
    return cudaGetLastError();
}

extern "C" int fused_dispatch_mxfp8_row_v3(const void* x, const int* order, const int* ends, const int* kb,
                                           const int* table, void* q, void* sf, int H, int E, int cap, int top_k,
                                           cudaStream_t stream) {
    if (top_k == 8) return fused_dispatch_mxfp8_row_v2(x, order, ends, kb, table, q, sf, H, E, cap, stream);
    return mx::dispatch_rows<32, true, false>(x, order, {ends, kb, table, E, top_k}, {q, sf}, H, cap, stream);
}

extern "C" int fused_dispatch_mxfp8_panel_v3(const void* x, const int* order, const int* ends, const int* kb,
                                             const int* table, void* q, void* sf, int H, int E, int cap, int top_k,
                                             cudaStream_t stream) {
    if (top_k == 8) return fused_dispatch_mxfp8_panel(x, order, ends, kb, table, q, sf, H, E, cap, stream);
    return mx::dispatch_panels<false, false>(x, order, {ends, kb, table, E, top_k}, {nullptr, nullptr}, {q, sf},
                                             H, cap, stream);
}

extern "C" int fused_dispatch_mxfp8_dual_v3(const void* x, const int* order, const int* ends, const int* kb,
                                            const int* table, void* rq, void* rs, void* pq, void* ps,
                                            int H, int E, int cap, int top_k, cudaStream_t stream) {
    if (top_k == 8) return fused_dispatch_mxfp8_dual(x, order, ends, kb, table, rq, rs, pq, ps, H, E, cap, stream);
    return mx::dispatch_panels<true, false>(x, order, {ends, kb, table, E, top_k}, {rq, rs}, {pq, ps},
                                            H, cap, stream);
}
