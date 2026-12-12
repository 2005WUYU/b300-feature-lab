#include "common.cuh"
struct Result {
    u32 d[256][128], sf[2][8][128];
};
template <int G>
__global__ void probe(Result *r, int n, int guard0, int guard1, int patch, int payload, int reps) {
    alignas(1024) __shared__ u32 a[1024], b[2048];
    alignas(128) __shared__ u32 sf[256];
    __shared__ u32 slot;
    alignas(8) __shared__ u64 mb;
    const u32 t = threadIdx.x, bar = hal::cvta_smem_u32(&mb),
              rank = G == 1 ? 0 : hal::cluster_ctaid_x();
    for (int i = t; i < 1024; i += 128)
        a[i] = payload ? (0x3c003c00u ^ (i & 15u)) : 0x22222222;
    for (int i = t; i < 2048; i += 128)
        b[i] = payload ? (0x3c003c00u ^ (i & 15u)) : 0x22222222;
    for (int i = t; i < 256; i += 128)
        sf[i] = 0x38383838u;
    hal::fence_proxy_async_shared();
    if (!t)
        hal::mbarrier_init(bar, 1);
    sync_teams<G>();
    get_tile<G>(&slot);
    const u32 base = slot, lane = hal::tcgen05_tmem_warp_addr(base, t / 32);
    const u32 sa = base + 256, sb = base + 320;
    hal::tcgen05_fence_after_thread_sync();
    // Control initial contents before reproducing the 0547 copy sequence.
    const u32 v = (rank ? guard1 : guard0) * 0x01010101u;
    for (int i = 0; i < 8; i += 4) {
        hal::tcgen05_st_32x32b_x4(lane + 256 + i, v, v, v, v);
        hal::tcgen05_st_32x32b_x4(lane + 320 + i, v, v, v, v);
    }
    hal::tcgen05_wait_st();
    hal::tcgen05_fence_before_thread_sync();
    sync_teams<G>();
    u32 phase = 0;
    if (!rank && !t) {
        const u64 ds = hal::make_tcgen05_smem_desc(sf, 16, 128, hal::Tcgen05SmemSwizzle::kNone);
        hal::tcgen05_fence_after_thread_sync();
        if constexpr (G == 1) {
            hal::tcgen05_cp_32x128b_warpx4_1sm(sa, ds);
            hal::tcgen05_cp_32x128b_warpx4_1sm(sb, ds);
            if (patch)
                hal::tcgen05_cp_32x128b_warpx4_1sm(sb + 4, ds);
        } else {
            hal::tcgen05_cp_32x128b_warpx4_2sm(sa, ds);
            hal::tcgen05_cp_32x128b_warpx4_2sm(sb, ds);
            if (patch)
                hal::tcgen05_cp_32x128b_warpx4_2sm(sb + 4, ds);
        }
        flush_mma<G>(bar, phase);
        hal::tcgen05_fence_before_thread_sync();
    }
    sync_teams<G>();
    const u64 da = hal::make_tcgen05_smem_desc(a, 16, 128, hal::Tcgen05SmemSwizzle::k128B);
    const u64 db = hal::make_tcgen05_smem_desc(b, 16, 128, hal::Tcgen05SmemSwizzle::k128B);
    const u32 id = hal::make_tcgen05_mx_instr_desc(1, 1, 128 * G, n);
    sync_teams<G>();
    if (!rank && !t) {
        hal::tcgen05_fence_after_thread_sync();
#pragma unroll 1
        for (int i = 0; i < reps; i++) {
            if constexpr (G == 1)
                hal::tcgen05_mma_mxf4nvf4_1sm(base, da, db, id, sa, sb, i != 0);
            else
                hal::tcgen05_mma_mxf4nvf4_2sm(base, da, db, id, sa, sb, i != 0);
        }
        flush_mma<G>(bar, phase);
        hal::tcgen05_fence_before_thread_sync();
    }
    sync_teams<G>();
    hal::tcgen05_fence_after_thread_sync();
    for (int j = 0; j < n + 16; j += 4) {
        u32 v[4];
        u32 addr = (j < n ? 0 : j < n + 8 ? 256 - n : 320 - n - 8) + lane + j;
        hal::tcgen05_ld_32x32b_x4(v, addr);
        hal::tcgen05_wait_ld();
        for (int q = 0; q < 4; q++) {
            if (j < n)
                r[rank].d[j + q][t] = v[q];
            else
                r[rank].sf[(j - n) / 8][(j - n) % 8 + q][t] = v[q];
        }
    }
    hal::tcgen05_fence_before_thread_sync();
    free_tile<G>(base);
}
int main(int argc, char **argv) {
    if (argc != 2)
        return 2;
    device();
    DeviceBuffer<Result> result(2);
    std::vector<Result> host(2);
    FILE *out = fopen(argv[1], "wb");
    if (!out)
        return 3;
    puts("g,n,guard0,guard1,patch,payload,reps,trial");
    for (int g : {1, 2})
        for (int n : {128, 256})
            for (int guard : {1, 2, 4, 24, 42})
                for (int patch : {0, 1})
                    for (int payload : {0, 1})
                        for (int reps : {1, 33})
                            for (int j = 0; j < 3; j++) {
                                if (g == 1 && guard > 4)
                                    continue;
                                const int l = guard < 10 ? guard : guard / 10,
                                          h = guard < 10 ? guard : guard % 10;
                                auto enc = [](int i) { return i == 1 ? 56 : i == 2 ? 64 : 72; };
                                result.zero();
                                if (g == 1)
                                    launch<1>(probe<1>, 1, 128, result.data(), n, enc(l), enc(h),
                                              patch, payload, reps);
                                else
                                    launch<2>(probe<2>, 2, 128, result.data(), n, enc(l), enc(h),
                                              patch, payload, reps);
                                CUDA_CHECK(cudaMemcpy(host.data(), result.data(),
                                                      g * sizeof(Result), cudaMemcpyDeviceToHost));
                                if (fwrite(host.data(), sizeof(Result), g, out) != size_t(g))
                                    return 4;
                                printf("%d,%d,%d,%d,%d,%d,%d,%d\n", g, n, l, h, patch, payload,
                                       reps, j);
                            }
    return fclose(out) ? 5 : 0;
}
