// 【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/3步】
// 背景：短序列因果注意力支持128或256维头，每段不超过256词。
// 前因：将分数与概率依次写到显存会重复传输中间矩阵，短序列能在一个CTA内完成整行。
// 过程：CuTe发射两级BF16矩阵乘，逐行计算因果Softmax，比较共享内存与TMEM及打包BF16x2指数。
// 后果：计时只写最终BF16输出，独立诊断实例可取回舍入前的概率。仅处理多词因果前向，单步缓存与训练反向独立处理。
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cute/tensor.hpp>
#include <cute/arch/tmem_allocator_sm100.hpp>
#include <cute/arch/copy_sm100.hpp>
#include <cute/arch/mma_sm100_umma.hpp>
#include <cutlass/arch/barrier.h>
#include <cuda.h>
#include <cute/arch/copy_sm90_tma.hpp>
#include "b300_ptx.cuh"

namespace U = cute::UMMA;
namespace A = cutlass::arch;
using BF = cutlass::bfloat16_t;
using Word = uint32_t;
using Wide = uint64_t;
constexpr int Rows = 128;
constexpr auto K = U::Major::K, MN = U::Major::MN;
struct Input { const BF* ptr; int batch, head, token; };

// 【执行线程范围】首个Warp的选举线程负责发射一次128行的矩阵乘。
// 【片上物理坐标】按16字节编址。每行的64个BF16占128字节，8行占64个地址单位。
// 【硬件同步不变量】指针位于1024字节对齐的共享区，V以输出通道连续，其余输入以内积维连续。
__device__ __forceinline__ Wide descriptor(const BF* p, int lead = 1) {
    U::SmemDescriptor desc{};
    desc.version_ = 1;
    desc.layout_type_ = uint8_t(U::LayoutType::SWIZZLE_128B);
    desc.start_address_ = cute::cast_smem_ptr_to_uint(p) >> 4;
    desc.leading_byte_offset_ = lead;
    desc.stride_byte_offset_ = 64;
    return desc.desc_;
}

// 【执行线程范围】一个线程发射整块TMA，每64列一次。
// 【片上物理坐标】SW128按64个连续BF16与R行分片，共享地址以1024字节对齐。
// 【硬件同步不变量】张量映射自动补零，字节屏障分别跟踪Q加K与V。
template<int D, int R>
__device__ __forceinline__ void stage(const CUtensorMap* map, Wide* bar, BF* dst, int start, int head) {
    #pragma unroll
    for (int j = 0; j < D; j += 64) cute::SM90_TMA_LOAD_4D::copy(map, bar, 0, dst + R * j, j, start, head, blockIdx.z);
}

// 【执行线程范围】4个Warp各取32行的同一段16列，每线程持有一行。
// 【片上物理坐标】TMEM地址高16位选32行分区，低16位是FP32列号。
// 【硬件同步不变量】只有矩阵乘已提交且对应屏障反转后可以读，取完等待寄存器可用。
__device__ __forceinline__ void load16(Word addr, Word* x) {
    cute::SM100::TMEM::LOAD::SM100_TMEM_LOAD_32dp32b16x::copy(addr, x[0], x[1], x[2], x[3],
        x[4], x[5], x[6], x[7], x[8], x[9], x[10], x[11], x[12], x[13], x[14], x[15]);
    A::fence_view_async_tmem_load();
}

// 【执行线程范围】各线程独立计算已减行最大值的指数，输入以2为底，非正。
// 【片上物理坐标】输入与输出各占一个FP32寄存器，三次泰勒近似在最邻近整数处分段。
// 【硬件同步不变量】在行归约之前统一完成。屏蔽位置显式置零，遮罩以负128参与计算。
template<bool native>
__device__ __forceinline__ float exponent(float x) {
    if constexpr (native) {
        float p;
        asm volatile("ex2.approx.ftz.f32 %0, %1;"
                     : "=f"(p) // %0为以2为底的指数结果
                     : "f"(x)  // %1为行内差值
        );
        return p;
    }
    // 1.5乘2的23次方使此范围内的差值按整数舍入，取低8位后加偏置即可还原2的整数幂。
    float biased = fmaxf(-127.0f, x) + 12582912.0f;
    float dx = x - (biased - 12582912.0f);
    Word scale = (__float_as_uint(biased) + 127u) << 23;
    float r = fmaf(dx, 0.05550411f, 0.24022651f);
    r = fmaf(dx, r, 0.69314718f);
    return x < -126.0f ? 0.0f : fmaf(dx, r, 1.0f) * __uint_as_float(scale);
}

using b300_ptx::pack_bf2; using b300_ptx::ex2_bf2; using b300_ptx::fma2; using b300_ptx::add2; using b300_ptx::mul2;

// 【执行线程范围】Warp内32个线程各写16个BF16概率分子。
// 【片上物理坐标】每线程打包成8个32位字，TMEM从第256列开始，共享版复用已消费的Q区。
// 【硬件同步不变量】两种位置仅在第二次矩阵乘前统一发布，不允许提前覆盖分数。
template<bool resident>
__device__ __forceinline__ void put(Word* x, Word addr, BF* shared, int col) {
    if constexpr (resident) {
        cute::SM100::TMEM::STORE::SM100_TMEM_STORE_32dp32b8x::copy(
            x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], addr + 256 + col / 2);
    } else {
        const int row = threadIdx.x;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int ix = (col / 64 * Rows + row) * 8 + (((col / 8 + i) ^ row) & 7);
            reinterpret_cast<uint4*>(shared)[ix] = make_uint4(x[4*i], x[4*i+1], x[4*i+2], x[4*i+3]);
        }
    }
}

// 【执行线程范围】每线程处理完整的一行，按16列读取两遍；打包模式额外跳全遮蔽块并免内块掩码。
// 【片上物理坐标】分数与输出复用TMEM低256列。打包指数结合FFMA2/FADD2保持FP32行和精度。
// 【硬件同步不变量】因果边界包含当前词。全遮蔽列显式向TMEM写0后跳过加载，保证下级乘加精确。
template<int D, int N, bool resident, int exp_mode, bool inspect>
__device__ __forceinline__ float softmax(Word addr, BF* shared, int last, int wmin, int wmax, float* sample) {
    Word s[16];
    float high[8], total[8] = {};
    const float scale = 1.44269504089f / sqrtf(float(D));
    #pragma unroll
    for (int i = 0; i < 8; ++i) high[i] = -__int_as_float(0x7f800000);
    #pragma unroll 4
    for (int j = 0; j < N; j += 16) {
        if constexpr (exp_mode == 2) { if (j > wmax) continue; }
        load16(addr + j, s);
        if constexpr (exp_mode == 2) {
            if (j + 15 <= wmin) { for (int i = 0; i < 16; ++i) high[i & 7] = fmaxf(high[i & 7], __uint_as_float(s[i])); continue; }
        }
        #pragma unroll
        for (int i = 0; i < 16; ++i) high[i & 7] = fmaxf(high[i & 7], j + i <= last ? __uint_as_float(s[i]) : -__int_as_float(0x7f800000));
    }
    #pragma unroll
    for (int step = 4; step; step /= 2) for (int i = 0; i < step; ++i) high[i] = fmaxf(high[i], high[i+step]);
    float peak = high[0], neg = -peak * scale;
    #pragma unroll 4
    for (int j = 0; j < N; j += 16) {
        Word pair[8];
        if constexpr (exp_mode == 2) {
            if (j > wmax) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) pair[i] = 0u;
                if constexpr (inspect) for (int i = 0; i < 16; ++i) sample[j + i] = 0.0f;
                put<resident>(pair, addr, shared, j);
                continue;
            }
            load16(addr + j, s);
            if (j + 15 <= wmin) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float a, b;
                    fma2(__uint_as_float(s[2*i]), __uint_as_float(s[2*i+1]), scale, scale, neg, neg, a, b);
                    pair[i] = ex2_bf2(pack_bf2(a, b));
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float a, b;
                    fma2(__uint_as_float(s[2*i]), __uint_as_float(s[2*i+1]), scale, scale, neg, neg, a, b);
                    Word x = pack_bf2(a, b);
                    int col0 = j + 2 * i;
                    if (col0 > last) x = 0xc300c300u; else if (col0 == last) x = (x & 0x0000ffffu) | 0xc3000000u;
                    pair[i] = ex2_bf2(x);
                }
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float a0 = __uint_as_float(pair[2*i] << 16), a1 = __uint_as_float(pair[2*i] & 0xffff0000u);
                float b0 = __uint_as_float(pair[2*i+1] << 16), b1 = __uint_as_float(pair[2*i+1] & 0xffff0000u);
                float s0, s1;
                add2(a0, a1, b0, b1, s0, s1); add2(total[2*i], total[2*i+1], s0, s1, total[2*i], total[2*i+1]);
                if constexpr (inspect) { sample[j+4*i]=a0; sample[j+4*i+1]=a1; sample[j+4*i+2]=b0; sample[j+4*i+3]=b1; }
            }
        } else {
            load16(addr + j, s);
            float p[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) p[i] = exponent<exp_mode == 1>(j + i <= last ? (__uint_as_float(s[i]) - peak) * scale : -128.0f);
            #pragma unroll
            for (int i = 0; i < 8; ++i) { total[i] += p[2*i] + p[2*i+1]; pair[i] = pack_bf2(p[2*i], p[2*i+1]); }
            if constexpr (inspect) for (int i = 0; i < 16; ++i) sample[j+i] = p[i];
        }
        put<resident>(pair, addr, shared, j);
    }
    if constexpr (resident) A::fence_view_async_tmem_store(); else A::fence_view_async_shared();
    for (int step = 4; step; step /= 2) for (int i = 0; i < step; ++i) total[i] += total[i+step];
    float inv = 1.0f / total[0]; if constexpr (inspect) sample[256] = inv;
    return inv;
}

// 【执行线程范围】4个Warp各自等待两批矩阵乘，发布概率后全CTA同步。
// 【片上物理坐标】TMEM低256列从分数切换到输出，概率区始终独立。
// 【硬件同步不变量】概率写入必须在跨线程同步前完成，读分数或结果必须在对应屏障后。
__device__ __forceinline__ void before_sync() { asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void after_sync() { asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); }

// 【执行线程范围】首个Warp的32个线程共同申请和释放分配锁。
// 【片上物理坐标】基址写入CTA共享区，在第一次同步后对全部Warp可见。
// 【硬件同步不变量】512列的所有权持续到最后一次读完成，释放分配锁不会提前归还列。
__device__ __forceinline__ void reserve(cute::TMEM::Allocator1Sm& allocator, Word* base) {
    allocator.allocate(512, base); allocator.release_allocation_lock();
}

// 【执行线程范围】每线程写一个查询行，尾块中补齐的行只参与TMEM读取。
// 【片上物理坐标】每次读16个FP32，乘行分母倒数后以256位写入词优先输出。
// 【硬件同步不变量】第二次矩阵乘完成后读取，所有线程写完再释放TMEM。
template<int D, int exp_mode>
__device__ __forceinline__ void write_output(Word addr, BF* out, int length, int start, int h, int t, float inv) {
    #pragma unroll 4
    for (int j = 0; j < D; j += 16) {
        Word s[16];
        load16(addr + j, s);
        if (start + t < length) {
            int off = ((blockIdx.z * length + start + t) * gridDim.y + h) * D + j;
            Word pack[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if constexpr (exp_mode == 2) {
                    float o0, o1;
                    mul2(__uint_as_float(s[2*i]), __uint_as_float(s[2*i+1]), inv, inv, o0, o1);
                    pack[i] = pack_bf2(o0, o1);
                } else {
                    pack[i] = pack_bf2(__uint_as_float(s[2*i]) * inv, __uint_as_float(s[2*i+1]) * inv);
                }
            }
            *reinterpret_cast<ulonglong4_32a*>(out+off) = {Wide(pack[0]) | Wide(pack[1]) << 32,
                Wide(pack[2]) | Wide(pack[3]) << 32, Wide(pack[4]) | Wide(pack[5]) << 32, Wide(pack[6]) | Wide(pack[7]) << 32};
        }
    }
}

// 【执行线程范围】仅Warp0调用CuTe矩阵乘与提交，四个Warp共同等待两次相位变化。
// 【片上物理坐标】两次矩阵乘都以128行为单位，Q和K按64列分区，V按16行递增。
// 【硬件同步不变量】第一阶段完成后才能覆盖Q与K。第二次提交前必须发布概率和V。
template<int D, int N, bool resident, int exp_mode, bool inspect>
__global__ void attention(const __grid_constant__ CUtensorMap q, const __grid_constant__ CUtensorMap k,
                          const __grid_constant__ CUtensorMap v, BF* out, int length, int groups, float* probe) {
    extern __shared__ __align__(1024) BF tile[];
    __shared__ Wide ready, copies;
    __shared__ Word base;
    int t = threadIdx.x, start = blockIdx.x * Rows, h = blockIdx.y;
    auto kv = tile + Rows * (D > N ? D : N);
    cute::TMEM::Allocator1Sm allocator;
    if (t == 0) {
        A::ClusterBarrier::init(&ready, 1);
        A::ClusterBarrier::init(&copies, 1);
        A::fence_barrier_init();
        A::ClusterTransactionBarrier::arrive_and_expect_tx(&copies, 2 * (Rows + N) * D);
        stage<D, Rows>(&q, &copies, tile, start, h);
        stage<D, N>(&k, &copies, kv, 0, h / groups);
    }
    if (t < 32) reserve(allocator, &base);
    __syncthreads();
    if (t < 32) {
        A::ClusterBarrier::wait(&copies, 0);
        auto desc = U::make_runtime_instr_desc<BF, BF, float, Rows, N, K, K>();
        #pragma unroll
        for (int j = 0; j < D; j += 16) {
            Wide a = descriptor(tile + (j / 64) * Rows * 64 + j % 64);
            Wide b = descriptor(kv + (j / 64) * N * 64 + j % 64);
            cute::SM100_MMA_F16BF16_SS<BF,BF,float,Rows,N,K,K>::fma(a, b, base, j != 0, desc);
        }
        A::umma_arrive(&ready);
    }
    A::ClusterBarrier::wait(&ready, 0);
    after_sync();
    Word addr = base + ((t / 32 * 32) << 16);
    if (t == 0) {
        A::ClusterTransactionBarrier::arrive_and_expect_tx(&copies, 2 * N * D);
        stage<D, N>(&v, &copies, kv, 0, h / groups);
    }
    // 诊断缓冲按查询块补齐到128行，不影响正式实例的指令。
    if constexpr (inspect) probe += (((blockIdx.z * gridDim.y + h) * gridDim.x + blockIdx.x) * Rows + t) * 257;
    int wb = t & ~31;
    float inv = softmax<D, N, resident, exp_mode, inspect>(addr, tile, min(start + t, length - 1),
        min(start + wb, length - 1), min(start + wb + 31, length - 1), probe);
    A::ClusterBarrier::wait(&copies, 1);
    A::fence_view_async_shared();
    before_sync();
    __syncthreads();
    after_sync();
    if (t < 32) {
        auto desc = U::make_runtime_instr_desc<BF, BF, float, Rows, D, K, MN>();
        #pragma unroll
        for (int j = 0; j < N; j += 16) {
            Wide b = descriptor(kv + j * 64, N * 8);
            if constexpr (resident) {
                cute::SM100_MMA_F16BF16_TS<BF,BF,float,Rows,D,K,MN>::fma(base+256+j/2, b, base, j != 0, desc);
            } else {
                Wide a = descriptor(tile + (j / 64) * Rows * 64 + j % 64);
                cute::SM100_MMA_F16BF16_SS<BF,BF,float,Rows,D,K,MN>::fma(a, b, base, j != 0, desc);
            }
        }
        A::umma_arrive(&ready);
    }
    A::ClusterBarrier::wait(&ready, 1);
    after_sync();
    write_output<D, exp_mode>(addr, out, length, start, h, t, inv);
    __syncthreads();
    if (t < 32) allocator.free(base, 512);
}

// 按真实字节步长编码分组查询的四维TMA映射，无需额外重排Q、K、V。
int encode(CUtensorMap* map, Input input, int d, int t, int h, int b, int rows) {
    cuuint64_t sz[4] = {unsigned(d), unsigned(t), unsigned(h), unsigned(b)};
    cuuint64_t strides[3] = {2u*input.token, 2u*input.head, 2u*input.batch};
    cuuint32_t box[4] = {64, unsigned(rows), 1, 1};
    cuuint32_t step[4] = {1, 1, 1, 1};
    return cuTensorMapEncodeTiled(map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4, const_cast<BF*>(input.ptr),
        sz, strides, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

// 图捕获前按实例与设备设置动态共享区上限，再编码TMA并发射128线程的CTA。
template<int D, int N, bool resident, int exp_mode, bool inspect>
int run(Input q, Input k, Input v, BF* out, int length, int groups, dim3 grid, cudaStream_t stream, float* probe) {
    constexpr int bytes = 2 * (Rows * (D > N ? D : N) + N * D);
    auto kernel = attention<D, N, resident, exp_mode, inspect>;
    static thread_local int configured = -1;
    int device;
    if (auto err = cudaGetDevice(&device)) return err;
    if (configured != device) {
        if (auto err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)) return err;
        configured = device;
    }
    CUtensorMap qm, km, vm;
    if (encode(&qm, q, D, length, grid.y, grid.z, Rows) ||
        encode(&km, k, D, length, grid.y / groups, grid.z, N) ||
        encode(&vm, v, D, length, grid.y / groups, grid.z, N)) return cudaErrorInvalidValue;
    kernel<<<grid, Rows, bytes, stream>>>(qm, km, vm, out, length, groups, probe);
    return cudaGetLastError();
}

// 检查分组、尺寸与对齐，按头维、长度与指数模式选择分块。
extern "C" int launch(const BF* a, int ab, int ah, int at, const BF* b, int bb, int bh, int bt,
                      const BF* c, int cb, int ch, int ct, BF* out, int batch, int heads, int kv_heads,
                      int length, int dim, int mode, cudaStream_t stream, float* probe) {
    Input q{a,ab,ah,at}, k{b,bb,bh,bt}, v{c,cb,ch,ct};
    if (!q.ptr || !k.ptr || !v.ptr || !out || batch < 1 || heads < 1 || kv_heads < 1 || heads % kv_heads ||
        batch > 65535 || heads > 65535 || uintptr_t(out) % 32 || length < 2 || length > 256 || mode < 0 || mode > 3 ||
        ((uintptr_t(q.ptr) | uintptr_t(k.ptr) | uintptr_t(v.ptr) | uintptr_t(out)) & 15)) return cudaErrorInvalidValue;
    dim3 grid((length + Rows - 1) / Rows, heads, batch);
    int groups = heads / kv_heads;
    #define RUN(D,N) do { \
        if (probe && mode == 1) return run<D,N,true,0,true>(q,k,v,out,length,groups,grid,stream,probe); \
        if (probe && mode == 2) return run<D,N,true,1,true>(q,k,v,out,length,groups,grid,stream,probe); \
        if (probe && mode == 3) return run<D,N,true,2,true>(q,k,v,out,length,groups,grid,stream,probe); \
        if (probe) return cudaErrorInvalidValue; \
        if (mode == 0) return run<D,N,false,0,false>(q,k,v,out,length,groups,grid,stream,nullptr); \
        if (mode == 1) return run<D,N,true,0,false>(q,k,v,out,length,groups,grid,stream,nullptr); \
        if (mode == 2) return run<D,N,true,1,false>(q,k,v,out,length,groups,grid,stream,nullptr); \
        return run<D,N,true,2,false>(q,k,v,out,length,groups,grid,stream,nullptr); \
    } while (0)
    if (dim == 128 && length <= 128) RUN(128,128);
    if (dim == 128 && length <= 192) RUN(128,192);
    if (dim == 128 && length <= 256) RUN(128,256);
    if (dim == 256 && length <= 128) RUN(256,128);
    if (dim == 256 && length <= 192) RUN(256,192);
    if (dim == 256 && length <= 256) RUN(256,256);
    return cudaErrorInvalidValue;
    #undef RUN
}
