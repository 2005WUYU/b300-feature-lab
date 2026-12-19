"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第3/3步】复核V11题库清单和判分进程。
背景：题库隔离与判分器都影响训练奖励。
前因：单看总行数无法识别验证题移动，单看错误奖励无法区分语法错误和进程退出。
过程：在真实题库上核对原序、外测重合和冲突标签，并主动终止独立判分进程。
后果：数据、统计、重试次数或回收时机发生变化时可定位失败项。
"""
from collections import Counter, defaultdict
from dataclasses import replace
import io
from itertools import combinations, product
from math import comb, lcm
import re
import runpy
import subprocess
import sys
from unittest.mock import patch

import hard_math_expr as expr
from hard_math_data import (HardMath, TRAIN, V11_LABEL_EXCLUSIONS, Verifier, canonical_prompt, dataset_digest,
                            grade_answer, load_dataset, problem_key, run_verifier_canaries,
                            verifier_stats, verify, verify_batch)

LEGACY_DIGEST = "4093fb8b863b0b0281833a94bcefd771a46fd3fb58fde0faaa9e94e482d77f84"
CLEAN_DIGEST = "2a931e0edc28fcf4cfce64545f487fcba8e48a95b7f17ae69842985f7f4f017f"


def check_grading() -> None:
    """背景：旧代码先比较50和50，再换算百分号。前因：只测等价比例无法暴露错误正例。
    过程：正反两向逐项比较，混入带框、无标记和整数答案。后果：单条与批量结果及统计必须一致。"""
    cases = [("50%", "50", False), ("50%", "0.5", True), ("50%", "50%", True), ("50%", "1/2", True),
             (r"50\%", r"\frac{1}{2}", True), ("[50%,1)", "[50,1)", False), ("[50%,1)", "[0.5,1)", True)]
    for a, b, expected in cases:
        assert grade_answer(a, b) is expected and grade_answer(b, a) is expected, (a, b, expected)
    assert run_verifier_canaries() and verifier_stats()["canary_failures"] == 0, "共享判分器自检失败"
    pairs = [(r"\boxed{50%}", "0.5"), ("#### 003", 3), ("42", 42), ("<answer>2/0</answer>", "2")]
    before = verifier_stats()
    scores = verify_batch(pairs)
    after = verifier_stats()
    assert scores == [1., 1., 0., 0.] and all(type(s) is float for s in scores), "批量答案标记或类型错误"
    assert after["calls"] - before["calls"] == 4 and after["fast_int"] - before["fast_int"] == 1, "整数路径计数错误"
    assert after["sympy"] - before["sympy"] == 2 and after["restarts"] == before["restarts"], "语法错误触发重启"
    assert scores == [float(verify(a, b)) for a, b in pairs] and verify_batch([]) == [], "单题与批量奖励不同"
    print("PASS percentages, interval endpoints, integer fast path, canaries and ordered batch scores")


def check_pool() -> None:
    """背景：4个进程各处理2题后应释放资源。前因：仅检查计数无法确认进程退出和管道关闭。
    过程：比较两轮交错正负例，再终止1个实例并检查其对应题。后果：只重试故障题且不重复统计请求。"""
    pool = Verifier(recycle_every=2)
    pairs = [(r"\boxed{\sqrt{8}}", r"2\sqrt{2}"), (r"\boxed{50%}", "50"),
             ("#### 2/4", "0.5"), ("<answer>[1,2)</answer>", "[1,2]")]
    try:
        assert pool.verify_batch(pairs) == [1., 0., 1., 0.], "首轮并发判分错序"
        old = [worker.proc for worker in pool.workers]
        assert len({proc.pid for proc in old if proc and proc.poll() is None}) == 4, "未并行启动4个进程"
        assert pool.verify_batch(pairs[::-1]) == [0., 1., 0., 1.], "回收边界错序"
        assert all(p.poll() is not None and p.stdin.closed and p.stdout.closed for p in old), "回收后进程或管道残留"
        assert pool.verifier_stats()["recycles"] == 4, "未按各自完成数回收"
        positives = [(r"\boxed{1/2}", "0.5")] * 4
        assert pool.verify_batch(positives) == [1.] * 4, "回收后未自动启动"
        killed = pool.workers[0].proc
        killed.kill()
        killed.wait()
        assert pool.verify_batch(positives) == [1.] * 4, "进程死亡后丢失当前题"
        assert pool.workers[0].proc.pid != killed.pid and killed.stdout.closed, "未替换死亡进程"
        expected = dict(calls=16, sympy=16, fast_int=0, timeouts=0, restarts=1, recycles=7, canary_failures=0)
        assert pool.verifier_stats() == expected, pool.verifier_stats()
        with patch.object(pool, "check", return_value=False):
            assert not pool.run_verifier_canaries() and pool.verifier_stats()["canary_failures"] > 0, "漏记判分故障"
        print("PASS four workers, per-worker recycle, forced kill, ordered retry", expected)
    finally:
        pool.close()
    assert all(worker.proc is None for worker in pool.workers), "关闭后仍持有进程"


def check_faults() -> None:
    """背景：进程内存不足不能发出0回复。前因：单纯杀进程无法核实异常处理顺序。
    过程：在真实子进程内令JSON读取抛出MemoryError，再模拟连续故障和超时。
    后果：第一次退出码为2且重试成功，连续故障只尝试2次，超时后的新题不读旧回复。"""
    pool = Verifier(workers=1)
    worker = pool.workers[0]
    script = ("import runpy, json, sys\n"
              "def fail(line): raise MemoryError\n"
              "json.loads = fail\n"
              "runpy.run_path(sys.argv[1], run_name='__main__')")
    try:
        proc = subprocess.Popen([sys.executable, "-I", "-B", "-u", "-c", script, expr.__file__],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
        worker.proc = proc
        assert pool.check("1/2", "0.5") and proc.returncode == 2, "内存错误被当成语法错误"
        assert pool.verifier_stats()["restarts"] == 1, "内存不足没有重试"
        with patch.object(worker, "exchange", side_effect=BrokenPipeError) as broken:
            assert not pool.check("1/2", "0.5") and broken.call_count == 2, "连续崩溃没有限制重试次数"
        assert not pool.check("sqrt(4)", 2, timeout=1e-9), "超过截止时间仍然判对"
        assert pool.verifier_stats()["timeouts"] == 1 and pool.verifier_stats()["restarts"] == 2, "混淆崩溃与超时"
        assert pool.check("sqrt(4)", 2), "超时后无法恢复"
        print("PASS MemoryError exit 2, one retry, repeated crash limit and timeout recovery")
    finally:
        pool.close()


def check_cache() -> None:
    """背景：进程配额大于缓存释放周期。前因：仅测试回收不会执行第256次清理。
    过程：以模拟的标准输入运行513次真实比较，记录清理时已经输出的行数。后果：只在第256和512题回复前清理。"""
    stream = io.StringIO('["1/2","0.5"]\n' * 513)
    output = io.StringIO()
    cleared = []
    with patch.object(sys, "stdin", stream), patch.object(sys, "stdout", output), \
            patch.object(expr.resource, "setrlimit"), \
            patch.object(expr.sp.core.cache, "clear_cache", side_effect=lambda: cleared.append(output.tell() // 2)):
        runpy.run_path(expr.__file__, run_name="__main__")
    assert cleared == [255, 511] and output.getvalue() == "1\n" * 513, "缓存清理时机或判分回复错误"
    print("PASS cache cleared at comparisons 256 and 512")


def audit_overlaps(data: HardMath) -> dict[str, set[int]]:
    """背景：生产实现只访问部分倒排表。前因：复用相同筛选条件会遗漏共同错误。
    过程：对4组评估题建立索引，统计所有共有片段的次数，逐对计算交并比。后果：独立验证完整隔离集合。"""
    evaluation = data.validation + tuple(row for rows in data.held_out.values() for row in rows)
    postings = defaultdict(list)
    sizes = []
    found = {source: set() for source in (TRAIN, *data.held_out)}
    for i, row in enumerate(evaluation + data.train):
        key = re.sub("[^a-z0-9]", "", canonical_prompt(problem_key(row.problem)))
        grams = {key[j:j+5] for j in range(len(key)-4)} or {key}
        if i < len(evaluation):
            sizes.append(len(grams))
            for gram in grams:
                postings[gram].append(i)
            continue
        shared = [gram for gram in grams if gram in postings]
        if len(shared) / len(grams) < 0.8:
            continue
        counts = Counter(j for gram in shared for j in postings[gram])
        for j, common in counts.items():
            if common / (len(grams) + sizes[j] - common) >= 0.8:
                found[evaluation[j].source].add(row.index)
    return found


def check_label_evidence(data: HardMath) -> None:
    """背景：相同题干给出不同数字。前因：判分不等价只能证明标签冲突，无法选出正确值。
    过程：例如5×5点阵枚举2300组三点，剔除152组共线点得2148，与3个标签都不同。
    后果：保留可验证答案，两侧均错或给出互斥单解且两者均成立时隔离整组。"""
    answers = {row.index: row.answer for row in data.train}
    parity = [1]
    for n in range(1, 2048):
        parity.append(sum(parity[n - (1 << k)] for k in range(n.bit_length())) % 2)
    assert next(n for n in range(2014, 2048) if parity[n]) == 2047, "307的2016不满足有序拆分奇偶性"
    terms = [i*i-1 for i in range(2, 3000) if i % 3]
    assert terms[1993] % 1000 == 63, "2092的935不是第1994项余数"
    assert comb(300, 150) % 97 == 0, "97已是最大两位素数，24794的89不可能最大"
    assert sum(n % 9 != 0 for n in range(1, 21)) == 18, "21401未正确约去分母18的因子9"
    assert 2**16 % 500 == int(answers[18976]) == 36 and int(answers[16655]) >= 500, "余数不能超过除数"
    valid = [m for m in range(1, 121) if lcm(40, m) == 120 and lcm(m, 45) == 180]
    assert valid == [12, 60] and int(answers[22577]) not in valid, "16892的60可行，22577的24不满足公倍数条件"
    # cos的7次幂展开中4个非零系数为35、21、7、1分别除以64，故30628的分子1555不成立。
    assert sum(comb(7, k)**2 for k in range(4)) == 4 * 429, "18508的系数平方和错误"
    assert min(-d-72//d for d in range(1, 73) if 72 % d == 0) == -73, "27661忽略负因子"
    points = product(range(5), repeat=2)
    triangles = sum((a-e)*(d-f) != (b-f)*(c-e) for (a, b), (c, d), (e, f) in combinations(points, 3))
    assert triangles == 2148, "24381、26700和28024都不等于非共线三点组数"
    assert next(k for k in range(1, 361) if k*(k+1)*(2*k+1) % 2160 == 0) == 80, "25236与27618均不是最小值"
    nonsquarefree = {k for k in range(1, 200) if any(k % (i*i) == 0 for i in range(2, 15))}
    assert len(set(range(3, 200, 2)) - nonsquarefree) == 80, "25609与25926均不符合奇数计数"
    assert len(nonsquarefree & set(range(1, 101))) == 39, "26233的平方因子计数错误"
    # 等腰三角形腰长a、底长b，内心距底端点的平方为ab²除以2a+b，故a=100b除以b²-200且14<b<20。
    perimeters = [200*b//(b*b-200)+b for b in range(15, 20) if 100*b % (b*b-200) == 0]
    assert min(perimeters) == 135, "27357与29182均不是最小周长"
    assert comb(100, 2) + 50**2 == 7450, "27767与28320应同时计入两个偶次幂及相反的两个奇次幂"
    # 803取AM=6-3√3，得到75度。2818取全部正整数1至n即可超过其上限。8274的原式化为√5。
    # 9680与9840满足同一个方程16r²=1。12164与12338均不满足2+3x=100乘以1-x的平方。
    # 12555的比值等于面积比15除以5√3。16496违反柯西不等式给出的4d²-20d-80≤0。
    # 17137与18369的目标等于sinB乘以sinC，至多为1。23039用均值不等式得到3除以162的立方根。
    # 24933与25905应为5的阶乘120。25027与26905的方程要求2倍次数等于3倍次数，只剩常数0和1。
    # 27602与31493取673、1、673、1、672可达674。20994、28134与31512的精确值为4503.75减去0.75除以3的3000次幂。
    # 28517中4个向量和为零时达到16。29190由直径25和两段弦长15得CD=25乘以1-2×0.6²，等于7。


def audit_labels(data: HardMath, kept: set[int]) -> None:
    """背景：题干去掉正负号会把不同算式合并。前因：只按答案原串比较还会误删等价分数。
    过程：保留运算符和括号，按题干分组后核验所有不同标签，分别检查同值的两种表达。
    后果：只隔离经数学复核的冲突行，保留有确定依据的正确同题答案。"""
    groups = defaultdict(list)
    for row in data.train:
        key = re.sub("[^a-z0-9+*/=^()<>-]", "", canonical_prompt(problem_key(row.problem)))
        groups[key].append(row)
    conflicts = set()
    for group in groups.values():
        for a, b in combinations(group, 2):
            if a.answer == b.answer:
                continue
            # 3820把同一数值写成平方与分数，1998²=3992004且1997²=3988009，两式都必须等于36023的答案。
            forms = [s for r in (a, b) for s in r.answer.split(r"\text{ or }")]
            if not all(grade_answer(forms[0], s) for s in forms[1:]):
                assert not {a.index, b.index} <= kept, f"仍有冲突标签{a.index},{b.index}"
                conflicts.add(tuple(r.index for r in group))
    removed = set().union(*conflicts) - kept
    assert len(conflicts) == 29 and removed == V11_LABEL_EXCLUSIONS, (len(conflicts), sorted(removed))
    assert {18976, 2767, 1854, 6321, 5718, 7630, 8274, 12309, 30102, 16892, 18508, 18560,
            24432, 26174, 28913, 3006, 11288, 17347, 17419, 35289, 36075, 3820, 36023} <= kept, "误删正确标签"
    print(f"PASS {len(conflicts)} conflicting groups, {len(removed)} excluded source indices", sorted(removed))


def check_dataset() -> None:
    """背景：先删除再洗牌会改变固定验证集。前因：总数相同也可能改变题号或次序。
    过程：核对旧版摘要、验证行与外测原序，逐行核算新旧差集并重算清单。
    后果：缺行、重复、误删、剩余重合或内容变动都能定位。"""
    legacy = load_dataset(clean_v11=False)
    clean = load_dataset(clean_v11=True)
    assert (len(legacy.train), len(legacy.validation), len(legacy.excluded)) == (38571, 512, 11), "旧版题数改变"
    assert dataset_digest(legacy) == LEGACY_DIGEST, "旧版题序或标签改变"
    assert clean.validation == legacy.validation and clean.held_out == legacy.held_out, "验证或外测被修改"
    assert len(clean.train) == 38442 and len(clean.excluded) == 140, "V11清单题数变化"
    kept = {row.index for row in clean.train}
    excluded = {row.index for row in clean.excluded}
    assert clean.train == tuple(row for row in legacy.train if row.index in kept), "隔离后训练顺序变化"
    assert kept | excluded | {row.index for row in clean.validation} == set(range(39094)), "来源行遗漏或重复"
    assert {6333, 6896, 5536, 3742, 3683, 26534, 16655} <= excluded, "确认的污染行未移除"
    assert 28432 in {row.index for row in clean.validation}, "近重复题替换了固定验证行"
    overlaps = audit_overlaps(legacy)
    counts = {name: len(indices) for name, indices in overlaps.items()}
    assert counts == {TRAIN: 55, "MATH-500": 31, "AIME_2024": 0, "AIME_2025": 0}, counts
    flagged = set().union(*overlaps.values())
    assert not flagged & kept, f"仍有重合题{flagged & kept}"
    assert excluded == flagged | V11_LABEL_EXCLUSIONS | {row.index for row in legacy.excluded}, "隔离集合错误"
    check_label_evidence(legacy)
    audit_labels(legacy, kept)
    digest = dataset_digest(clean)
    assert digest == CLEAN_DIGEST, digest
    changed = replace(clean.validation[0], answer="changed")
    assert dataset_digest(replace(clean, validation=(changed,) + clean.validation[1:])) != digest, "摘要遗漏验证标签"
    print("PASS zero remaining overlaps, exclusions by evaluation split", counts)
    print("PASS legacy 38571/512/11", LEGACY_DIGEST)
    print("PASS V11 38442/512/140", digest)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("CPU检查必须启用断言")
    check_grading()
    check_pool()
    check_faults()
    check_cache()
    check_dataset()
    print("V11 DATA CPU PASS")
