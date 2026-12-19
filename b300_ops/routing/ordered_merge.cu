// 【建议Review阅读顺序第2/3步】按特征宽度和槽数选择归约。
// 背景：补齐行数由调用方掌握，原生入口只接收逆表与词数。
// 前因：不对齐向量访问、槽数溢出或输出覆盖输入均会破坏结果。
// 过程：检查已知区间与首行，完整源行范围由张量接口核验。
// 后果：原生调用方也需保证所有有效源行存在且与输出分离。
#include "ordered_merge.cuh"

namespace b300::routing {
static bool separate(const void* src, size_t bytes, const void* dst, size_t size) {
    const auto a = uintptr_t(src), b = uintptr_t(dst);
    return a < b ? b - a >= bytes : a - b >= size;
}

template<bool Weighted>
static int launch(const void* rows, const int32_t* inverse, const void* prob, const void* extra,
                  void* dest, int T, int H, int top_k, cudaStream_t stream) {
    if (T <= 0 || H <= 0 || H % 16 || top_k <= 0 || T > INT32_MAX / top_k ||
        !rows || !inverse || !dest || (Weighted && !prob) ||
        (uintptr_t(rows) | uintptr_t(extra) | uintptr_t(dest)) % 32 ||
        uintptr_t(inverse) % 4 || uintptr_t(prob) % 2) return cudaErrorInvalidValue;
    const size_t slots = T * top_k, size = size_t(T) * H * sizeof(BF);
    if (!separate(rows, size_t(H) * sizeof(BF), dest, size) ||
        !separate(inverse, slots * sizeof(int32_t), dest, size) ||
        (prob && !separate(prob, slots * sizeof(BF), dest, size)) ||
        (extra && !separate(extra, size, dest, size))) return cudaErrorInvalidValue;
    const auto r = static_cast<const Vec*>(rows), x = static_cast<const Vec*>(extra);
    const auto p = static_cast<const BF*>(prob);
    auto y = static_cast<Vec*>(dest);
    if (H == 2048 && top_k == 8) {
        if constexpr (Weighted)
            ordered_merge<2048, 8><<<T, lanes, 0, stream>>>(r, inverse, p, x, y);
        else
            dispatch_bwd<2048, 8><<<T, lanes, 0, stream>>>(r, inverse, y);
    } else {
        gather<Weighted><<<T, lanes, 0, stream>>>(r, inverse, p, x, y, H / 16, top_k);
    }
    return cudaGetLastError();
}
} // namespace b300::routing

extern "C" int merge_by_row_gen(const void* rows, const int32_t* inverse, const void* prob, const void* extra,
                                void* dest, int T, int H, int top_k, cudaStream_t stream) {
    return b300::routing::launch<true>(rows, inverse, prob, extra, dest, T, H, top_k, stream);
}

extern "C" int undispatch_gen(const void* rows, const int32_t* inverse, void* dx, int T, int H, int top_k,
                              cudaStream_t stream) {
    return b300::routing::launch<false>(rows, inverse, nullptr, nullptr, dx, T, H, top_k, stream);
}
