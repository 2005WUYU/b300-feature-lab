# NVIDIA B300 (`sm_103a`) GPU 硬件性能参数采集器

本分支面向 NVIDIA B300 (Blackwell Ultra, `sm_103a` / `sm_100a`) 提供可直接在目标 GPU 节点拉取、编译、校验并运行的独立底层硬件微基准校准套件。

## 目录结构

```
b300-feature-lab/ (branch: b300-calibrator)
├── docs/                  # B300 微架构特性拆解与跨平台采集规范文档
├── include/
│   ├── core/              # 自适应扫描 AdaptiveSweeper、后台压力源、统计与 Profile Schema
│   └── hal/               # 统一 PTX / MACA HAL（含 Blackwell tcgen05/TMEM/NVFP4/CLC PTX）
├── probes/
│   ├── 01_compute/        # 单指令(含 FP4 CVT)、2x SFU ex2(f16x2/bf16x2)、tcgen05 1SM/2SM、重叠、Roofline
│   ├── 02_memory/         # 有状态 Sattolo 缓存穿透、双 Die NV-HBI L2 延迟分布、TLB、带载延迟
│   ├── 03_movement/       # TMEM ld/st/cp 带宽、CLC try_cancel、TMA 1D/2D/im2col/Cluster16 Multicast
│   ├── 04_interconnect_rdma/   # Cluster DSMEM、NVLink 5.0 P2P 扩展与 NVLS multimem、IBGDA
│   └── 05_consistency_atomics/ # Cluster/GPU/SYS Fence、Ordering 与四场景原子操作矩阵
├── runner/                # 统一校准驱动 (`gpu_calibrator`)
├── fitters/               # C++ 与 Python 白盒拟合器 (`b300_profile_fitter.py`)
├── scripts/               # 100% 模板实例 SASS 静态核验 (`verify_isa.py` / `verify_sass.py`)
├── Makefile
├── CMakeLists.txt
└── run_b300_calibration.sh
```

## 快速上机运行

需要 **CUDA Toolkit 12.9+ / 13.0+**（若节点仅安装 CUDA 12.8，`run_b300_calibration.sh` 会自动探测并降级为 `sm_100a` 编译）：

```bash
git clone -b b300-calibrator https://github.com/2005WUYU/b300-feature-lab.git
cd b300-feature-lab

# 1. 快速验证模式（约 1~3 分钟）
./run_b300_calibration.sh --quick

# 2. 全量高精度采集（输出 profiles/b300_<arch>_profile.json 与 profiles/b300_modeler_profile.json）
./run_b300_calibration.sh
```

## 手动分步命令

```bash
make -j$(nproc) GPU_ARCH=sm_103a
make verify-isa GPU_ARCH=sm_103a
./build/gpu_calibrator --suite all --output profiles/b300_sm103a_profile.json
make fit-b300-profile
```

### 按模块单独运行

```bash
./build/gpu_calibrator --suite compute --output profiles/b300_compute.json
./build/gpu_calibrator --suite memory --output profiles/b300_memory.json
./build/gpu_calibrator --suite movement --output profiles/b300_movement.json
./build/gpu_calibrator --suite interconnect --output profiles/b300_interconnect.json
./build/gpu_calibrator --suite consistency --output profiles/b300_consistency.json
```

## 设计与维度文档

- [docs/03_NVIDIA_B300_Blackwell_Ultra硬件参数采集方案与详细维度设计.md](docs/03_NVIDIA_B300_Blackwell_Ultra硬件参数采集方案与详细维度设计.md)：B300 `sm_103a` 微架构差异、五大采集域详细维度、实测陷阱规避策略与白盒拟合映射说明。
- [docs/01_GPU硬件性能校准与Microbench设计规范.md](docs/01_GPU硬件性能校准与Microbench设计规范.md)：通用硬件性能校准规范与微基准设计原则。
