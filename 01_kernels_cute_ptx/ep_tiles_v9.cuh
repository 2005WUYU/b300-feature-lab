// 【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/4步】
// 背景：64词每词8槽，本卡最多512行。每个专家最后一片最多补7行。
// 前因：按64段各一片再逐8行查找需128个候选位置，每个输出列块重复查找。
// 过程：扫描值低16位累计行数，高16位累计片数，按专家次序直接写描述字。
// 后果：两次投影共用同一张表，60组CTA各处理至多两片，图重放无需主机读数。
#pragma once
#include <cuda_runtime.h>

namespace ep_tiles {
constexpr int experts = 64, tokens = 64, slots = 8, bm = 8;
constexpr int limit = (tokens * slots + experts * (bm - 1)) / bm;
constexpr int groups = limit / 2, more = 1 << 19;
static_assert(limit == 120 && groups <= experts);

// 背景：17行需要3片。前因：逐段向上取整不能移到前缀和之后。
// 过程：返回17加上3左移16位。后果：最高512行与120片均无跨字段进位。
__device__ __forceinline__ int term(int rows) {
    return rows + (((rows + bm - 1) / bm) << 16);
}

// 背景：每个专家仅有一名写者。前因：空槽可能残留上一轮描述字。
// 过程：例如总共63片时仅前3个首片带续片标志，总共8片时写零到8至59号。
// 后果：第一轮始终可读60项，后续仅读本轮已覆盖的0至59号对应续片。
__device__ __forceinline__ void emit(int* work, int expert, int count, int inclusive, int total) {
    const int first_row = (inclusive & 65535) - count;
    const int start = (inclusive - term(count)) >> 16;
    if (expert < groups && expert >= total) work[expert] = 0;
    #pragma unroll 1
    for (int i = 0; i < count; i += bm) {
        const int job = start + i / bm;
        const int flags = job + groups < total ? more : 0;
        work[job] = flags | (min(bm, count - i) << 15) | ((first_row + i) << 6) | expert;
    }
}
}  // namespace ep_tiles
