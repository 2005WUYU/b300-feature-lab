// 【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/3步】
// 背景：35B的专家投影由X[M,512]和W[2048,512]得到行主序Y[M,2048]。
// 前因：cuBLASLt的NVFP4路径要求TN，交换两个矩阵却不交换缩放表会静默算错。
// 过程：以列主序计算Y转置，先给W和权重缩放，再给X和激活缩放。每个形状独立搜索。
// 后果：无转置副本，复用白盒打包地址和BF16输出，算法搜索与工作区分配均在计时外。
#include <cublasLt.h>
#include <cstdint>
#include <cstdio>
#include <new>
#include <vector>

constexpr int limit = 128;
constexpr int capacity = 8192;

struct LtProblem {
    cublasLtHandle_t handle;
    cublasLtMatmulDesc_t op;
    cublasLtMatrixLayout_t x, w, y;
    cublasLtMatmulPreference_t pref;
    cublasLtMatmulHeuristicResult_t candidates[capacity];
    int count;
    size_t bytes;
    void *activation, *weight, *output, *scratch;
    float alpha, beta;
};

// 背景：同一台机器可安装多个cuBLASLt版本。
// 前因：编译头文件版本与动态加载版本可能不同。
// 过程：读取当前进程实际调用的库版本。
// 后果：记录精确的主、次与补丁版本号。
extern "C" size_t lt_version() {
    return cublasLtGetVersion();
}

// 背景：每个形状都独立创建3个矩阵描述符。
// 前因：即使中途创建失败也要释放已经持有的对象。
// 过程：按创建顺序逆序销毁描述符与句柄，张量生命周期由调用方管理。
// 后果：每次测量结束后不会累积原生句柄。
extern "C" void lt_close(LtProblem* p) {
    if (!p) return;
    if (p->pref) cublasLtMatmulPreferenceDestroy(p->pref);
    if (p->y) cublasLtMatrixLayoutDestroy(p->y);
    if (p->x) cublasLtMatrixLayoutDestroy(p->x);
    if (p->w) cublasLtMatrixLayoutDestroy(p->w);
    if (p->op) cublasLtMatmulDescDestroy(p->op);
    if (p->handle) cublasLtDestroy(p->handle);
    delete p;
}

#define LT_CHECK(expr) do { const auto status = (expr); if (status != CUBLAS_STATUS_SUCCESS) { \
    std::fprintf(stderr, "原生调用失败，行号%d，状态%d\n", __LINE__, int(status)); return -int(status); } } while (0)

// 背景：K=512的每行有256个FP4打包字节和32个UE4M3缩放字节。
// 前因：cuBLASLt的leading dimension仍然按逻辑FP4元素计数。
// 过程：设置FP32累加、每16个元素共用1个缩放、BF16回写，给定工作区上限后查询候选。
// 后果：固定物理布局和数据地址，返回的每个候选都可按索引单独测量。
extern "C" int lt_open(LtProblem** result, int m, int n, int k, void* x, void* w, void* sx, void* sw,
                       void* out, float gain, void* scratch, size_t bytes) {
    if (!result || m <= 0 || n <= 0 || k <= 0 || m % 16 || n % 16 || k % 64) return -1;
    if (!x || !w || !sx || !sw || !out || !scratch) return -1;
    auto* p = new(std::nothrow) LtProblem{};
    if (!p) return -1;
    *result = p;
    p->activation = x;
    p->weight = w;
    p->output = out;
    p->alpha = gain;
    p->scratch = scratch;
    p->bytes = bytes;
    LT_CHECK(cublasLtCreate(&p->handle));
    LT_CHECK(cublasLtMatmulDescCreate(&p->op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    const auto trans = CUBLAS_OP_T;
    const auto mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    LT_CHECK(cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)));
    LT_CHECK(cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode, sizeof(mode)));
    LT_CHECK(cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode, sizeof(mode)));
    LT_CHECK(cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sw, sizeof(sw)));
    LT_CHECK(cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sx, sizeof(sx)));
    // [K,N | 512,2048 | E2M1 | 列主序，转置后作为左操作数]
    LT_CHECK(cublasLtMatrixLayoutCreate(&p->w, CUDA_R_4F_E2M1, k, n, k));
    // [K,M | 512,8192 | E2M1 | 列主序，原始激活]
    LT_CHECK(cublasLtMatrixLayoutCreate(&p->x, CUDA_R_4F_E2M1, k, m, k));
    // [N,M | 2048,8192 | bf16 | 列主序，与行主序输出同址]
    LT_CHECK(cublasLtMatrixLayoutCreate(&p->y, CUDA_R_16BF, n, m, n));
    LT_CHECK(cublasLtMatmulPreferenceCreate(&p->pref));
    LT_CHECK(cublasLtMatmulPreferenceSetAttribute(p->pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &bytes, sizeof(bytes)));
    LT_CHECK(cublasLtMatmulAlgoGetHeuristic(p->handle, p->op, p->w, p->x, p->y, p->y, p->pref,
                                           limit, p->candidates, &p->count));
    return p->count;
}

// 背景：候选序号0只表示本次查询的首选项。
// 前因：更新库版本后同一个序号可能指向不同算法。
// 过程：读取算法编号、分块、K切分、归约、CTA顺序、变体、阶段和簇形状，附工作区大小。
// 后果：性能记录能识别同一编号下的不同配置。
extern "C" int lt_config(LtProblem* p, int id, uint32_t* fields) {
    if (!p || !fields || id < 0 || id >= p->count) return -1;
    const auto& pick = p->candidates[id];
    if (pick.state != CUBLAS_STATUS_SUCCESS || pick.workspaceSize > p->bytes) return -1;
    const cublasLtMatmulAlgoConfigAttributes_t keys[] = {
        CUBLASLT_ALGO_CONFIG_ID, CUBLASLT_ALGO_CONFIG_TILE_ID, CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
        CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION,
        CUBLASLT_ALGO_CONFIG_STAGES_ID, CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID
    };
    for (int j = 0; j < 9; ++j) {
        fields[j] = 0;
        size_t written = 0;
        LT_CHECK(cublasLtMatmulAlgoConfigGetAttribute(&pick.algo, keys[j], fields + j, j < 7 ? 4 : 2, &written));
    }
    fields[9] = pick.workspaceSize;
    return 0;
}

// 背景：一张计时图包含64个连续操作。
// 前因：只计一次CPU发射会高估短核耗时。
// 过程：在调用方的CUDA流上按同一配置重复提交，beta为0，复用输出与工作区。
// 后果：调用者可分别捕获完整图或单独发射一次供Nsight采集。
extern "C" int lt_run(LtProblem* p, int id, cudaStream_t stream, int times) {
    if (!p || id < 0 || id >= p->count || times <= 0) return -1;
    const auto& pick = p->candidates[id];
    if (pick.state != CUBLAS_STATUS_SUCCESS || pick.workspaceSize > p->bytes) return -1;
    for (int i = 0; i < times; ++i) {
        LT_CHECK(cublasLtMatmul(p->handle, p->op, &p->alpha, p->weight, p->w, p->activation, p->x,
                                &p->beta, p->output, p->y, p->output, p->y, &pick.algo, p->scratch, p->bytes, stream));
    }
    return 0;
}

// 背景：13.1.1的算法66报告634个分块编号，手写固定256项数组无法容纳。
// 前因：不同版本支持的阶段和分块数量不同，必须先读取所需字节数。
// 过程：按实际长度分配数组并核对接口返回值。
// 后果：只向后续枚举提供原生库公开的合法参数值。
static std::vector<uint32_t> values(const cublasLtMatmulAlgo_t& a, cublasLtMatmulAlgoCapAttributes_t key) {
    size_t bytes = 0;
    if (cublasLtMatmulAlgoCapGetAttribute(&a, key, nullptr, 0, &bytes) || !bytes || bytes % sizeof(uint32_t)) return {};
    std::vector<uint32_t> result(bytes / sizeof(uint32_t));
    if (cublasLtMatmulAlgoCapGetAttribute(&a, key, result.data(), bytes, &bytes)) return {};
    return result;
}

// 背景：小矩阵的推荐列表有时仅返回1个候选，另有多个公开的算法族。
// 前因：对不同M和K，分块、簇、流水线和并行归约的最优配置会变化。
// 过程：保留原推荐顺序，再枚举设备公开的分块、阶段、变体及常见簇形状，筛掉不支持的组合。
// 后果：通过AlgoCheck的候选仍需真实发射和数值复核，不把搜索范围当作理论全局最优。
extern "C" int lt_expand(LtProblem* p, int max_split) {
    if (!p) return -1;
    int ids[limit], count = 0;
    const auto fp4 = CUDA_R_4F_E2M1;
    const auto bf16 = CUDA_R_16BF;
    LT_CHECK(cublasLtMatmulAlgoGetIds(p->handle, CUBLAS_COMPUTE_32F, CUDA_R_32F, fp4, fp4, bf16, bf16, limit, ids, &count));
    const uint16_t clusters[] = {
        CUBLASLT_CLUSTER_SHAPE_AUTO, CUBLASLT_CLUSTER_SHAPE_1x1x1, CUBLASLT_CLUSTER_SHAPE_2x1x1,
        CUBLASLT_CLUSTER_SHAPE_4x1x1, CUBLASLT_CLUSTER_SHAPE_1x2x1, CUBLASLT_CLUSTER_SHAPE_2x2x1,
        CUBLASLT_CLUSTER_SHAPE_4x2x1, CUBLASLT_CLUSTER_SHAPE_1x4x1, CUBLASLT_CLUSTER_SHAPE_2x4x1,
        CUBLASLT_CLUSTER_SHAPE_4x4x1, CUBLASLT_CLUSTER_SHAPE_8x1x1, CUBLASLT_CLUSTER_SHAPE_1x8x1
    };
    for (int i = 0; i < count; ++i) {
        cublasLtMatmulAlgo_t base{};
        LT_CHECK(cublasLtMatmulAlgoInit(p->handle, CUBLAS_COMPUTE_32F, CUDA_R_32F, fp4, fp4, bf16, bf16, ids[i], &base));
        const auto tiles = values(base, CUBLASLT_ALGO_CAP_TILE_IDS);
        const auto stages = values(base, CUBLASLT_ALGO_CAP_STAGES_IDS);
        const auto custom = values(base, CUBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX);
        if (custom.empty() || tiles.empty() || stages.empty()) continue;
        for (uint32_t tile : tiles)
        for (uint32_t stage : stages)
        for (uint32_t option = 0; option <= custom.front(); ++option)
        for (uint16_t cluster : clusters)
        for (int split = 1; split <= max_split; split *= 2) {
            auto algo = base;
            const uint32_t reduce = split > 1 ? CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE : CUBLASLT_REDUCTION_SCHEME_NONE;
            if (cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile)) ||
                cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stage, sizeof(stage)) ||
                cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &option, sizeof(option)) ||
                cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &cluster, sizeof(cluster)) ||
                cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &split, sizeof(split)) ||
                cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &reduce, sizeof(reduce))) continue;
            cublasLtMatmulHeuristicResult_t candidate{};
            if (cublasLtMatmulAlgoCheck(p->handle, p->op, p->w, p->x, p->y, p->y, &algo, &candidate)) continue;
            if (candidate.workspaceSize > p->bytes || candidate.state != CUBLAS_STATUS_SUCCESS) continue;
            if (p->count == capacity) return -1;
            candidate.algo = algo;
            p->candidates[p->count++] = candidate;
        }
    }
    return p->count;
}
