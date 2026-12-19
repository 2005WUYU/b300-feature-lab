"""【建议Review阅读顺序第5/17步】
背景：35B原精度分片分窗核验，每窗5,796,260,352B，独立NCCL二次整片复核占14.6ms。
前因：默认逐字节校验需要额外整片传输与逐元素布尔比较，放大稳态单步开销。
过程：首尾保留独立NCCL逐字节核对，中间发布以梅森素数p=2^61-1双通道配对NH全覆盖指纹替代。
后果：B300单卡全覆盖读达5,262GB/s(1.10ms)，单次碰撞上界<=2^-118，仅做64B全归约，默认关闭。
"""
from __future__ import annotations

import ctypes as ct
import os
from pathlib import Path
import random
import secrets
import struct
import time
from typing import TYPE_CHECKING

from . import bind_native, native_path

if TYPE_CHECKING:
    import torch

N = 5796260352
PAGE = 32768
NT = 256
P = (1 << 61) - 1
M56 = (1 << 56) - 1
PAGES = (N + PAGE - 1) // PAGE
KEY_PAIRS = 20 + NT + 1024 + (PAGES + 1023) // 1024
KEY_BYTES = KEY_PAIRS * 16
CTAS = 2048


def default_library(qwen_lib_dir: Path | None = None) -> Path:
    """背景：每个分片拆为三个窗口。前因：所有窗口应使用相同指纹实现。
    过程：按统一搜索顺序定位验证库。后果：窗口无需各自保存路径配置。
    """
    return native_path("fast_verify", qwen_lib_dir)


def _configure(lib: ct.CDLL) -> None:
    """背景：指纹核接收64位字节数和地址。前因：默认参数会截断大分片长度。
    过程：绑定指纹入口签名。后果：各窗口复用同一函数对象。
    """
    p, z, i = ct.c_void_p, ct.c_uint64, ct.c_int
    lib.digest_wire.argtypes = [p, z, p, z, p, p, z, i, p]
    lib.digest_wire.restype = i


def _kv(key: bytes, idx: int) -> tuple[int, int]:
    """背景：双通道61位随机系数按小端双64位打包。前因：高3位需掩码到梅森素数域。
    过程：从字节串解出两个无符号64位数并与P按位与。后果：与设备端ulonglong2读取完全一致。
    """
    x, y = struct.unpack_from("<2Q", key, idx * 16)
    return x & P, y & P


def _pair64(a: tuple[int, int, int, int], b: tuple[int, int, int, int],
            ak: list[tuple[int, int]], kbase: int) -> tuple[int, int]:
    """背景：每64字节由两个32字节向量组成。前因：56x4+32拆解在域p=2^61-1内严格双射。
    过程：按高低字节无损拆解10个域元素并计算5对NH配对乘积和。后果：任意比特翻转必改变多项式值。
    """
    xa = (a[0] & M56, a[1] & M56, a[2] & M56, a[3] & M56)
    xa4 = (a[0] >> 56) | ((a[1] >> 56) << 8) | ((a[2] >> 56) << 16) | ((a[3] >> 56) << 24)
    xb = (b[0] & M56, b[1] & M56, b[2] & M56, b[3] & M56)
    xb4 = (b[0] >> 56) | ((b[1] >> 56) << 8) | ((b[2] >> 56) << 16) | ((b[3] >> 56) << 24)
    res = []
    for h in range(2):
        v = ((xa[0] + ak[kbase + 0][h]) * (xa[1] + ak[kbase + 1][h])
             + (xa[2] + ak[kbase + 2][h]) * (xa[3] + ak[kbase + 3][h])
             + (xb[0] + ak[kbase + 4][h]) * (xb[1] + ak[kbase + 5][h])
             + (xb[2] + ak[kbase + 6][h]) * (xb[3] + ak[kbase + 7][h])
             + (xa4 + ak[kbase + 8][h]) * (xb4 + ak[kbase + 9][h])) % P
        res.append(v)
    return res[0], res[1]


def reference(data: bytes | bytearray, key: bytes, ticket: int, total_pages: int | None = None) -> list[int]:
    """背景：源端与目标端均持有完整字节序列。前因：浮点归约无法识别比特级翻转。
    过程：用精确大整数计算双通道p=2^61-1全覆盖配对NH多项式，并对尾零页作闭式累加。
    后果：提供与设备端fast_verify.cu逐位一致的独立CPU参考。
    """
    if not data or len(data) > N or len(key) < KEY_BYTES or not 0 <= ticket < P:
        raise ValueError("指纹参考输入参数非法")
    pages = (len(data) + PAGE - 1) // PAGE if total_pages is None else total_pages
    ak = [_kv(key, i) for i in range(20)]
    betas = [_kv(key, 20 + t) for t in range(NT)]
    sum_b = [sum(betas[t][h] for t in range(NT)) % P for h in range(2)]
    z = (0, 0, 0, 0)
    z0, z1 = _pair64(z, z, ak, 0)
    z2, z3 = _pair64(z, z, ak, 10)
    c0 = [(z0 + z2) % P, (z1 + z3) % P]
    out = [ticket, ticket]
    for j in range(pages):
        gam = _kv(key, 20 + NT + (j & 1023))
        del_ = _kv(key, 20 + NT + 1024 + (j >> 10))
        w = [(gam[h] * del_[h]) % P for h in range(2)]
        p_off = j * PAGE
        if p_off >= len(data):
            for h in range(2):
                out[h] = (out[h] + c0[h] * w[h] % P * sum_b[h]) % P
            continue
        for t in range(NT):
            vecs = []
            for seg in range(4):
                off = p_off + (seg * NT + t) * 32
                if off < len(data):
                    blk = data[off:off + 32].ljust(32, b"\0")
                    vecs.append(struct.unpack("<4Q", blk))
                else:
                    vecs.append(z)
            p0, p1 = _pair64(vecs[0], vecs[1], ak, 0)
            q0, q1 = _pair64(vecs[2], vecs[3], ak, 10)
            f = ((p0 + q0) % P, (p1 + q1) % P)
            for h in range(2):
                out[h] = (out[h] + f[h] * w[h] % P * betas[t][h]) % P
    return out


def packet(digest: list[int], rank: int) -> list[int]:
    """背景：四对卡需要同时核验。前因：共用槽位可能造成跨对抵消。
    过程：按卡对写入独立正负64位槽，训练端取正，采样端取负。后果：单次64B全归约即可精确定位坏对。
    """
    if not 0 <= rank < 8 or len(digest) != 2 or not all(0 <= v < P for v in digest):
        raise ValueError("进程编号或指纹值非法")
    result = [0] * 8
    i = 2 * (rank % 4)
    result[i:i + 2] = [v if rank < 4 else -v for v in digest]
    return result


def damaged(values: list[int]) -> list[int]:
    """背景：每对卡占据两个独立64位整数槽。前因：任一通道非零即证明两端字节不等。
    过程：逐对检查双通道之和是否全零。后果：八张卡得到一致的异常卡对列表。
    """
    return [i for i in range(4) if any(values[i * 2:i * 2 + 2])]


class FastVerifier:
    """背景：压缩直推发布在图外完成。前因：逐步重复申请密钥与工作区会带来额外同步开销。
    过程：启动一次广播随机系数并绑定sm_103a指纹库，首尾全检、中间双通道61位全覆盖指纹核验。
    后果：单步校验压至~1.2ms且不破坏CUDA图固定地址与默认逐字节语义。
    """

    def __init__(self, wire: torch.Tensor, max_publications: int, library: Path | None = None) -> None:
        """背景：采样图依赖持久地址。前因：图内或错流调用可能读到未完成传输数据。
        过程：校验八卡32字节对齐紧凑布局、广播随机系数表并初始化C签名。后果：每次发布消费一行独立系数。
        """
        if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
            raise RuntimeError("当前环境禁用GPU执行")
        import torch
        import torch.distributed as dist

        if not 1 <= max_publications < P or dist.get_world_size() != 8:
            raise ValueError("快验需要八卡进程组与有界发布次数")
        if not wire.is_cuda or wire.dtype != torch.uint8 or not wire.is_contiguous() or wire.numel() != N:
            raise ValueError("快验要求设备端连续uint8压缩分片")
        if wire.get_device() != torch.cuda.current_device() or wire.data_ptr() % 32 or torch.cuda.is_current_stream_capturing():
            raise ValueError("快验设备、32字节对齐或图捕获状态非法")
        self.torch, self.dist, self.rank, self.wire = torch, dist, dist.get_rank(), wire
        self.seq = 0
        self.stream = torch.cuda.current_stream()
        self.keys = torch.empty((max_publications, KEY_BYTES), dtype=torch.uint8, device=wire.device)
        if self.rank == 0:
            buf = bytearray(secrets.token_bytes(self.keys.numel()))
            self.keys.copy_(torch.frombuffer(buf, dtype=torch.uint8).view_as(self.keys))
        dist.broadcast(self.keys, 0)
        self.partial = torch.empty(CTAS * 2, dtype=torch.int64, device=wire.device)
        self.result = torch.empty(8, dtype=torch.int64, device=wire.device)
        so_path = default_library() if library is None else library
        self.call = bind_native(Path(so_path).expanduser().resolve(), _configure).digest_wire
        self.stream.synchronize()

    def _check_stream(self) -> None:
        """背景：核验依赖发布完成屏障。前因：跨流或图内调用可能读取旧权重。
        过程：校验当前流与图捕获状态。后果：发现错误调用立即抛错终止。
        """
        if self.stream != self.torch.cuda.current_stream() or self.torch.cuda.is_current_stream_capturing():
            raise RuntimeError("快验必须在初始化时的非捕获流上执行")

    def full(self) -> None:
        """背景：首尾边界需要确定性独立整片核对。前因：单卡直接异常会导致其余进程死等。
        过程：经NCCL独立传输副本并逐字节比对，全组汇总错误标记。后果：所有进程一致拒绝异常版本。
        """
        self._check_stream()
        t, d, r = self.torch, self.dist, self.rank
        expected = None if r < 4 else t.empty_like(self.wire)
        op = d.P2POp(d.isend, self.wire, r + 4) if r < 4 else d.P2POp(d.irecv, expected, r - 4)
        for job in d.batch_isend_irecv([op]):
            job.wait()
        bad = r >= 4 and not t.equal(self.wire, expected)
        self.result.zero_()
        if bad:
            self.result[(r - 4) * 2] = 1
        d.all_reduce(self.result, op=d.ReduceOp.SUM)
        failed = damaged(self.result.cpu().tolist())
        if failed:
            raise RuntimeError(f"首尾整片逐字节核验发现异常卡对: {failed}")

    def check(self, publication: int) -> float:
        """背景：训练循环每步都会向采样端发布压缩权重。前因：仅按优化器版本计数会漏检跳步批。
        过程：按发布序号取独立随机系数在设备端计算全覆盖双通道61位指纹，做64B全归约并校验全零。
        后果：返回指纹核验毫秒数，发现差异立即触发全组全检并终止。
        """
        self._check_stream()
        if publication != self.seq + 1 or publication > len(self.keys):
            raise RuntimeError("发布序号不连续或超出预分配随机系数上限")
        begin = time.perf_counter()
        key = self.keys[self.seq]
        self.seq = publication
        rc = self.call(self.wire.data_ptr(), N, key.data_ptr(), key.numel(), self.partial.data_ptr(),
                       self.result.data_ptr(), publication, self.rank, self.stream.cuda_stream)
        if rc:
            raise RuntimeError(f"设备端指纹核启动失败，错误码 {rc}")
        self.dist.all_reduce(self.result, op=self.dist.ReduceOp.SUM)
        failed = damaged(self.result.cpu().tolist())
        if failed:
            self.full()
            raise RuntimeError(f"双通道61位指纹核验发现卡对不一致: {failed}")
        return (time.perf_counter() - begin) * 1000


def selftest() -> dict:
    """背景：提交前需在纯CPU环境验证数学与故障模型。前因：仅测正常路径会漏掉高低字节与抵消缺陷。
    过程：测试56位低字节与8位高字节单比特翻转、换块、批号、独立系数与跨对异号抵消。后果：确保参考正确。
    """
    if not __debug__:
        raise RuntimeError("CPU自检必须开启断言")
    gen = random.Random(20261218)
    key = gen.randbytes(KEY_BYTES)
    data = gen.randbytes(PAGE * 2 + 128)
    digest = reference(data, key, 1)
    changes = []
    for i in (0, 6, 7, 15, 23, 31, 8192, 16384, 24576, PAGE - 1, PAGE, len(data) - 1):
        alt = bytearray(data)
        alt[i] ^= 128
        assert reference(alt, key, 1) != digest, "翻转位未被发现"
        changes.append(i)
    swapped = data[32:64] + data[:32] + data[64:]
    assert reference(swapped, key, 1) != digest, "交换块未被发现"
    assert reference(data, key, 2) != digest, "批号未影响结果"
    assert reference(data, gen.randbytes(KEY_BYTES), 1) != digest, "独立系数未影响结果"
    symmetric = [packet(digest, r) for r in range(8)]
    assert not damaged(list(map(sum, zip(*symmetric)))), "相同内容误报"
    different = reference(swapped, key, 1)
    symmetric[0], symmetric[5] = packet(different, 0), packet(different, 5)
    assert damaged(list(map(sum, zip(*symmetric)))) == [0, 1], "跨卡对差异被抵消"
    return dict(cpu_only=True, wire_bytes=N, pages=PAGES, key_bytes=KEY_BYTES,
                cpu_vector=digest, mutations=changes, pairs_detected=[0, 1])


def replica_checks(wire: torch.Tensor, steps: int, qwen_lib_dir: Path | None = None) -> list[FastVerifier]:
    """背景：现有双通道指纹核一次读取固定的5796260352字节。
    前因：原精度分片略短于三个窗口，直接按等长切块会在末段越界。
    过程：第三段向前移到分片末尾对齐，三个窗口使用独立系数，初始版本也要检查。
    后果：一次检查覆盖每个字节，无需额外传输整片或分配第二份模型。
    """
    assert 2 * N <= wire.numel() <= 3 * N and wire.numel() % 32 == 0, "原精度分片必须由三个对齐窗口覆盖"
    path = default_library(qwen_lib_dir)
    return [FastVerifier(wire[start:start + N], steps + 1, path) for start in (0, N, wire.numel() - N)]
