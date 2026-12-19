"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第3/6步】
背景：每个有效行块恰好属于一个专家。
前因：连续任务段使相邻常驻CTA在不同时间读取同一权重。
过程：各角色以网格宽度为步长轮转任务，在专家内按最多G个行块重排。
后果：同一轮可复用权重，末组无需填充，也不访问下一专家。
"""

import cutlass as cl
import cutlass.cute as cute

from moe_mxfp8_layout import GRID_N

SWIZZLE_GROUPS = (1, 2, 4, 8)


@cute.jit
def cyclic_grid(kb: cute.Tensor, cols: cl.Constexpr) -> tuple:
    """背景：一个任务覆盖一个行块和一个输出列块。
    前因：实际行块数保存在设备前缀和的末项。
    过程：返回常驻CTA的起始序号、排他终点和固定步长。
    后果：三个角色无需主机回读即可按相同顺序推进。
    """
    bid, _, _ = cute.arch.block_idx()
    return bid, kb[cute.size(kb) - 1] * cols, GRID_N


@cute.jit
def expert_tile(work: cl.Int32, kb: cute.Tensor, table: cute.Tensor, cols: cl.Constexpr,
                swizzle_g: cl.Constexpr) -> tuple:
    """背景：每个专家的任务区间由行块前缀乘以列块数确定。
    前因：专家最后一组的实际高度可能小于G，不能直接对G取余。
    过程：从原始行块找到所属专家，在组内先遍历行块再切换列块。
    后果：每个有效坐标只出现一次，G等于1时省去前缀读取。
    """
    row = work // cols
    expert = table[row]
    if cl.const_expr(swizzle_g == 1):
        bx, by = row, work % cols
    else:
        start = kb[expert]
        first = start + ((row - start) // swizzle_g) * swizzle_g
        remaining = kb[expert + 1] - first
        height = remaining if remaining < swizzle_g else swizzle_g
        within = work - first * cols
        by = within // height
        bx = first + (within - by * height)
    return bx, by, expert
