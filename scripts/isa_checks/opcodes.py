"""Shared opcode groups for NVIDIA SASS and MetaX disassembly."""

# Common opcode groups for concise, maintainable rule definitions
NV_ALU_ALL = (
    "FADD",
    "FMUL",
    "FFMA",
    "DADD",
    "DFMA",
    "HADD2",
    "HFMA2",
    "IADD3",
    "IADD",
    "IMAD",
    "LOP3",
    "SHF",
    "F2FP",
    "F2F",
    "F2I",
    "I2F",
    "PRMT",
)
NV_MMA_SYNC = ("HMMA", "IMMA", "QMMA", "DMMA", "BMMA")
NV_WGMMA = ("HGMMA", "QGMMA", "IGMMA", "BGMMA", "GMMA")
NV_TCGEN05 = ("UTCMMA", "UTCHMMA", "UTCIMMA", "UTCQMMA", "UTCOMMA", "UTCCP", "UTCBAR")
NV_TMEM_LDST = ("LDTM", "STTM", "UTCCP", "UTCACK", "UTCBAR")
NV_CLC = ("UCLCCANCEL", "CLC", "UTCBAR", "SYNCS", "BAR")
NV_GLOBAL_LD = ("LDG", "LD")
NV_GLOBAL_ST = ("STG", "ST")
NV_GLOBAL_LDST = ("LDG", "LD", "STG", "ST")
NV_SMEM_LDST = ("LDS", "STS", "LD", "ST")
NV_ANY_LDST = ("LDG", "LD", "STG", "ST", "LDS", "STS", "LDL", "STL", "LDC", "ULDC")
NV_TMA_ALL = (
    "UTMALDG",
    "UTMASTG",
    "UTMAREDG",
    "UTMACMDFLUSH",
    "UTMAAVAIL",
    "UBLKCP",
    "UBLKRED",
    "CPASYNC",
    "SYNCS",
    "FENCE",
    "MEMBAR",
    "CCTL",
    "DEPBAR",
)
NV_FENCE_ALL = ("MEMBAR", "FENCE", "BAR", "SYNCS", "CCTL", "CGAERRBAR", "ARRIVES", "DEPBAR")
NV_ATOMIC_ALL = ("ATOM", "ATOMG", "ATOMS", "RED", "REDG", "REDS")

MX_ALU_ALL = (
    "v_add_f32",
    "v_mul_f32",
    "v_fma_f32",
    "v_add_f64",
    "v_fma_f64",
    "v_pk_add_f16",
    "v_pk_fma_f16",
    "v_pk_add_bf16",
    "v_pk_fma_bf16",
    "v_add_u32",
    "v_add_co_u32",
    "v_mad_u32_u24",
    "v_mul_lo_u32",
    "v_or_b32",
    "v_xor_b32",
    "v_alignbit_b32",
    "v_cvt_f16_f32",
    "v_cvt_f32_i32",
    "v_*",
)
MX_MMA_ALL = (
    "v_mma_f32_16x16x16_f16",
    "v_mma_f32_16x16x16_bf16",
    "v_mma_f32_16x16x8_xf32",
    "v_mma_i32_16x16x16_i8",
    "mxc_mma",
    "v_fma_f32",
    "v_*",
)
MX_MEM_ALL = (
    "global_load_dword",
    "global_load_dwordx2",
    "global_load_dwordx4",
    "global_store_dword",
    "global_store_dwordx2",
    "global_store_dwordx4",
    "flat_load_dword",
    "flat_store_dword",
    "buffer_load_dword",
    "buffer_store_dword",
    "ds_read_b32",
    "ds_read_b64",
    "ds_read_b128",
    "ds_write_b32",
    "ds_write_b128",
    "global_*",
    "flat_*",
    "ds_*",
    "buffer_*",
)
MX_ATOMIC_ALL = (
    "global_atomic_add",
    "global_atomic_add_f32",
    "global_atomic_cmpswap",
    "global_atomic_umin",
    "ds_add_u32",
    "flat_atomic_add",
    "global_*",
    "ds_*",
)
MX_FENCE_ALL = ("s_waitcnt", "s_barrier", "buffer_wbinvl1_vol", "s_wakeup", "s_*")
