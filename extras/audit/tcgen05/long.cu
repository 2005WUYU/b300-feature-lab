#include "common.cuh"
DEV bool pick() {
    u32 x;
    asm volatile("{.reg .pred p; elect.sync _|p, 0xffffffff; selp.b32 %0,1,0,p;}" : "=r"(x));
    return x != 0;
}
enum Op { BF, TS, F8, F8TS, MX, NV, M4, SP, SP8, SPMX, SPNV, SPM4 };
struct Input {
    int m, n, k, kind, fmt;
    u32 a, b, sfa, sfb, metadata;
    float expected;
};
struct Timing {
    u32 issue, complete, sm;
};
struct Check {
    u32 seen, bad;
    float first;
    u32 used[4], row0[8];
};
struct Args {
    u64 desc_a, b;
    u32 tile, id;
};
template <Op O, int G> DEV void issue(Args q, int accumulate) {
    const u32 sa = q.tile + 256, sb = q.tile + 320, aux = q.tile + 384;
#define EMIT(g, sp, kind, a, meta, sf)                                                             \
    asm volatile("{.reg .pred p;setp.ne.b32 p, %7, 0;tcgen05.mma" sp ".cta_group::" g              \
                 ".kind::" kind " [%0], " a ", %2, " meta "%3, " sf "p;}" ::"r"(q.tile),           \
                 "l"(q.desc_a), "l"(q.b), "r"(q.id), "r"(sa), "r"(sb), "r"(aux), "r"(accumulate)   \
                 : "memory")
#define BOTH(sp, kind, a, meta, sf)                                                                \
    do {                                                                                           \
        if constexpr (G == 1) {                                                                    \
            EMIT("1", sp, kind, a, meta, sf);                                                      \
        } else {                                                                                   \
            EMIT("2", sp, kind, a, meta, sf);                                                      \
        }                                                                                          \
    } while (0)
    if constexpr (O == BF)
        BOTH("", "f16", "%1", "", "");
    if constexpr (O == TS)
        BOTH("", "f16", "[%6]", "", "");
    if constexpr (O == F8)
        BOTH("", "f8f6f4", "%1", "", "");
    if constexpr (O == F8TS)
        BOTH("", "f8f6f4", "[%6]", "", "");
    if constexpr (O == MX)
        BOTH("", "mxf8f6f4.block_scale", "%1", "", "[%4], [%5], ");
    if constexpr (O == NV)
        BOTH("", "mxf4nvf4.block_scale.scale_vec::4X", "%1", "", "[%4], [%5], ");
    if constexpr (O == M4)
        BOTH("", "mxf4.block_scale.scale_vec::2X", "%1", "", "[%4], [%5], ");
    if constexpr (O == SP)
        BOTH(".sp", "f16", "%1", "[%6], ", "");
    if constexpr (O == SP8)
        BOTH(".sp", "f8f6f4", "%1", "[%6], ", "");
    if constexpr (O == SPMX)
        BOTH(".sp", "mxf8f6f4.block_scale", "%1", "[%6], ", "[%4], [%5], ");
    if constexpr (O == SPNV)
        BOTH(".sp", "mxf4nvf4.block_scale.scale_vec::4X", "%1", "[%6], ", "[%4], [%5], ");
    if constexpr (O == SPM4)
        BOTH(".sp", "mxf4.block_scale.scale_vec::2X", "%1", "[%6], ", "[%4], [%5], ");
#undef BOTH
#undef EMIT
}
template <Op O, int G>
__global__ void bench(Input p, Timing *times, Check *checks, int reps, int rounds) {
    alignas(1024) __shared__ u32 a[4096], b[8192];
    alignas(8) __shared__ u64 barrier;
    __shared__ u32 base;
    const u32 t = threadIdx.x, bar = hal::cvta_smem_u32(&barrier);
    // FP6 payload consists of 16 six-bit values per 16-byte SMEM atom.
    auto repack6 = [&](u32 word, int i) {
        if constexpr (O == F8 || O == MX) {
            if (p.fmt == 3 || p.fmt == 4) {
                if ((i & 3) == 3)
                    return 0u;
                u64 repeated = u64(word & 63u) * 0x0041041041041041ull;
                return u32(repeated >> ((i & 3) * 2));
            }
        }
        return word;
    };
    for (u32 i = t; i < 4096; i += 128)
        a[i] = repack6(p.a, i);
    for (u32 i = t; i < 8192; i += 128) {
        u32 bv = p.b;
        if constexpr (O == SP)
            bv = (i & 1) ? 0x40004000 : p.b;
        if constexpr (O == SP8 || O == SPMX)
            bv = (p.b & 65535u) | 0x40400000u;
        b[i] = repack6(bv, i);
    }
    hal::fence_proxy_async_shared();
    if (!t)
        hal::mbarrier_init(bar, 1);
    get_tile<G>(&base);
    const u32 tile = base, lane = hal::tcgen05_tmem_warp_addr(tile, t / 32);
    hal::tcgen05_fence_after_thread_sync();
    {
#pragma unroll 1
        for (int j = 0; j < 256; j += 4)
            hal::tcgen05_st_32x32b_x4(lane + j, 0, 0, 0, 0);
    }
#pragma unroll 1
    for (int j = 0; j < 32; j += 4) {
        const u32 x = p.sfa, y = p.sfb, z = (O == TS || O == F8TS) ? p.a : p.metadata;
        hal::tcgen05_st_32x32b_x4(lane + 256 + j, x, x, x, x);
        hal::tcgen05_st_32x32b_x4(lane + 320 + j, y, y, y, y);
        hal::tcgen05_st_32x32b_x4(lane + 384 + j, z, z, z, z);
    }
    hal::tcgen05_wait_st();
    hal::tcgen05_fence_before_thread_sync();
    sync_teams<G>();
    if (t < 32 && primary<G>() && pick()) {
        constexpr bool scaled =
            O == MX || O == NV || O == M4 || O == SPMX || O == SPNV || O == SPM4;
        constexpr bool fp4 = O == NV || O == M4 || O == SPNV || O == SPM4;
        constexpr bool sparse = O >= SP;
        const bool k96 = fp4 && p.k == 96;
        u32 id = scaled
                     ? hal::make_tcgen05_mx_instr_desc(p.fmt, p.fmt, p.m, p.n, O != NV && O != SPNV)
                     : hal::make_tcgen05_instr_desc(1, p.fmt, p.fmt, p.m, p.n);
        id |= k96 ? 1u << 31 : 0;
        id |= sparse ? 4 : 0;
        Args args{descriptor(a, k96), descriptor(b, k96), tile, id};
        u32 phase = 0;
        hal::tcgen05_fence_after_thread_sync();
        issue<O, G>(args, 0);
        flush_mma<G>(bar, phase);
        u64 x = hal::read_clock64();
#pragma unroll 1
        for (int i = 0; i < rounds; i++) {
#pragma unroll
            for (int j = 0; j < 32; j++)
                issue<O, G>(args, 1);
        }
        u64 y = hal::read_clock64();
        flush_mma<G>(bar, phase);
        u64 z = hal::read_clock64();
        times[blockIdx.x / G] = {u32(y - x), u32(z - x), hal::read_smid()};
        hal::tcgen05_fence_before_thread_sync();
    }
    sync_teams<G>();
    {
        hal::tcgen05_fence_after_thread_sync();
        u32 seen = 0, bad = 0;
#pragma unroll 1
        for (int j = 0; j < p.n; j += 4) {
            u32 v[4];
            hal::tcgen05_ld_32x32b_x4(v, lane + j);
            hal::tcgen05_wait_ld();
            for (int i = 0; i < 4; i++) {
                seen += v[i] != 0;
                const bool active =
                    G == 1 ? (p.m == 128 || t % 32 < 16) : (p.m == 256 || j + i < p.n / 2);
                bad += __uint_as_float(v[i]) != (active ? p.expected * (1 + 32 * rounds) : 0.f);
                if (t == 0 && v[i])
                    checks[blockIdx.x].row0[j / 32] |= 1u << ((j + i) % 32);
            }
            if (!j && !t)
                checks[blockIdx.x].first = __uint_as_float(v[0]);
        }
        atomicAdd(&checks[blockIdx.x].seen, seen);
        atomicAdd(&checks[blockIdx.x].bad, bad);
        u32 mask = __ballot_sync(0xffffffff, seen != 0);
        if (!(t % 32))
            checks[blockIdx.x].used[t / 32] = mask;
        hal::tcgen05_fence_before_thread_sync();
    }
    free_tile<G>(tile);
}
const char *case_name;
FILE *smfile;
int trials;
template <int G, Op O> void run(Input p, int, int) {
    constexpr int sms = 148, groups = sms / G;
    DeviceBuffer<Check> dc(sms);
    DeviceBuffer<Timing> dt(groups);
    std::vector<Check> h(sms);
    std::vector<Timing> ts(groups);
    Timer timer;
    int counts[] = {32, 64, 256, 4096, 2048, 8192};
    for (int sample = -1; sample < trials; sample++) {
        for (int pos = 0; pos < 6; pos++) {
            int count = counts[pos ^ (sample & 1)];
            dc.zero();
            double ms = timer.measure([&]() {
                launch<G>(bench<O, G>, sms, 128, p, dt.data(), dc.data(), 0, count / 32);
            });
            CUDA_CHECK(
                cudaMemcpy(h.data(), dc.data(), sizeof(Check) * sms, cudaMemcpyDeviceToHost));
            CUDA_CHECK(
                cudaMemcpy(ts.data(), dt.data(), sizeof(Timing) * groups, cudaMemcpyDeviceToHost));
            u32 fail = 0, bad = 0, seen = 0;
            for (int i = 0; i < sms; i++) {
                const Check &v = h[i];
                seen += v.seen;
                bad += v.bad;
                fail += v.bad != 0 || v.seen != p.m * p.n / G ||
                        std::memcmp(v.used, h[i % G].used, 16) ||
                        std::memcmp(v.row0, h[i % G].row0, 32);
            }
            if (sample < 0 && count == 32) {
                for (int rank = 0; rank < G; rank++) {
                    auto &v = h[rank];
                    std::fprintf(stderr, "case=%s rank=%d seen=%u bad=%u lane_masks=", case_name,
                                 rank, v.seen, v.bad);
                    for (auto m : v.used)
                        std::fprintf(stderr, "%08x.", m);
                    std::fprintf(stderr, " row0=");
                    for (auto m : v.row0)
                        std::fprintf(stderr, "%08x.", m);
                    std::fprintf(stderr, " first=%g expected=%g\n", v.first,
                                 p.expected * (count + 1));
                }
            }
            if (fail) {
                std::fprintf(stderr, "FAILED %s m=%d count=%d fail=%u bad=%u seen=%u\n", case_name,
                             p.m, count, fail, bad, seen);
                exit(4);
            }
            if (sample < 0)
                continue;
            for (auto &v : ts)
                if (!v.issue || v.complete <= v.issue) {
                    fprintf(stderr, "clock failure %s\n", case_name);
                    exit(5);
                }
            if (fwrite(ts.data(), sizeof(Timing), groups, smfile) != groups)
                exit(6);
            std::printf("%s,%d,%d,%d,%d,%u,%u,%u,%.10g,%u,%u,%u,%.9g,%.9g\n", case_name, sample,
                        pos, count, groups, ts[0].sm, ts[0].issue, ts[0].complete, ms * 1000, seen,
                        bad, fail, h[0].first, p.expected * (count + 1));
        }
    }
}
int single(int argc, char **argv) {
    if (argc != 15)
        return 2;

    auto arg = [&](int i) { return int(std::strtol(argv[i], nullptr, 0)); };
    int op = arg(1), g = arg(2), r = arg(13), full = arg(14);
    Input p{arg(3),
            arg(4),
            arg(5),
            op,
            arg(6),
            u32(arg(7)),
            u32(arg(8)),
            u32(arg(9)),
            u32(arg(10)),
            u32(arg(11)),
            float(std::atof(argv[12]))};
#define DISPATCH(o)                                                                                \
    case o:                                                                                        \
        if (g == 1)                                                                                \
            run<1, o>(p, r, full);                                                                 \
        else                                                                                       \
            run<2, o>(p, r, full);                                                                 \
        break;
    switch (op) {
        DISPATCH(BF)
        DISPATCH(TS) DISPATCH(F8) DISPATCH(F8TS) DISPATCH(MX) DISPATCH(NV) DISPATCH(M4) DISPATCH(SP)
            DISPATCH(SP8) DISPATCH(SPMX) DISPATCH(SPNV) DISPATCH(SPM4) default : return 2;
    }
    return 0;
}
#include <sstream>
#include <iostream>
int main(int argc, char **argv) {
    device();
    if (argc != 3)
        return 3;
    trials = atoi(argv[1]);
    smfile = fopen(argv[2], "wb");
    if (!smfile)
        return 7;
    puts("case,trial,pos,count,groups,smid,issue,complete,event_us,seen,bad,fail,first,expected");
    std::string text;
    while (std::getline(std::cin, text)) {
        if (text.empty())
            continue;
        std::istringstream line(text);
        std::string name;
        line >> name;
        std::vector<std::string> args{argv[0]};
        for (std::string item; line >> item;)
            args.push_back(item);
        std::vector<char *> words;
        for (auto &a : args)
            words.push_back(a.data());
        case_name = name.c_str();

        if (single(words.size(), words.data()) != 0)
            return 5;
        std::fflush(stdout);
    }
    if (fclose(smfile))
        return 8;
}
