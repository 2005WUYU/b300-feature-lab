"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/3步】隔离判分，随后读hard_math_data.py。
背景：生成文本不可信，任意字符串解析和无界化简都不适合作为训练奖励。
前因：合法答案含嵌套根式、隐式乘法和区间，删除所有括号或逗号会造成误判。
过程：逐记号构造数字、符号和白名单算子，保留有序坐标及端点类型。
后果：拒绝未知指令和非有限值，外部调用者对整个计算施加墙钟时间限制。
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import resource
import select
import subprocess
import sys
import threading
import time

import sympy as sp

NUM = r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)"
TOKEN = re.compile(r"\\frac|\\[a-zA-Z]+|sqrt|pi|sin|cos|cot|tan|sec|csc|ln|log|" + NUM + r"|[a-zA-Z]|[{}()\[\]+*/^-]")
FUNCTIONS = {"sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "cot": sp.cot, "ln": sp.log, "log": sp.log,
             "sec": sp.sec, "csc": sp.csc}
CONSTANTS = {"pi": sp.pi, "i": sp.I, "infty": sp.oo}
CLOSE = {"(": ")", "{": "}", "[": "]"}


def normalize(text: str) -> str:
    """背景：同一答案存在显示模式、短分数、单位和不同空格写法。
    前因：盲删字母会改变变量名，盲删逗号会把坐标拼成整数。
    过程：只消除排版指令与明确的末尾单位，千分位留到标量阶段再处理。
    后果：百分号保留至比较阶段，度数视作角度数值。"""
    text = text.strip().removesuffix(".").strip()
    text = text.replace(r"\$", "").replace("$", "").replace("~", " ").strip()
    text = re.sub(r"\\\\(?=frac|pi|sqrt|dfrac|tfrac)", r"\\", text)
    if (text.startswith(r"\(") and text.endswith(r"\)")) or (text.startswith(r"\[") and text.endswith(r"\]")):
        text = text[2:-2]
    text = text.translate(str.maketrans({"−": "-", "–": "-", "π": "pi", "√": "sqrt", "×": "*", "·": "*", "÷": "/"}))
    text = re.sub(r"\\(?:left|right|displaystyle|quad|qquad|,|;|!|:| )", "", text)
    text = re.sub(r"\\[dt]frac", r"\\frac", text).replace("**", "^")
    text = re.sub(r"\\(sin|cos|tan|cot|sec|csc|ln|log|pi|sqrt)\b", r"\1", text)
    text = text.replace(r"\cdot", "*").replace(r"\times", "*").replace(r"\div", "/")
    text = text.replace(r"\%", "%").replace("{,}", ",")
    text = re.sub(r"\^\s*(?:\{\\circ\}|\\circ)|°", "", text)
    text = re.sub(r"\\(?:text|mbox|mathrm)\s*\{\s*([^{}]*?)\s*\}", r" \1", text)
    text = re.sub(r"^\\mathbf\{([+-]?\d+)\}$", r"\1", text)
    units = r"(?:degrees?|cm|mm|km|m|ft|yd|feet|inches|meters?|units?|dollars?|cents?|hours?|minutes?|seconds?)"
    text = re.sub(r"(?<=\d|\})\s+" + units + r"\.?\s*(?:\^\{?[23]\}?)?\s*$", "", text)
    text = re.sub(r"\{(\d{1,3}(?:,\s*\d{3})+)\}", lambda m: m[0].replace(",", ""), text)
    mixed = re.fullmatch(r"([+-]?\d+)(?:\s+(\d+\s*/\s*\d+)|\s*(\\frac\s*\{?\s*\d.*))(%?)", text)
    if mixed:
        sign = "-" if mixed[1].startswith("-") else "+"
        text = mixed[1] + sign + (mixed[2] or mixed[3]) + mixed[4]
    text = re.sub(r"\s+", "", text)
    return text


class Scalar:
    """递归下降只接受算术符号和显式函数，不把表达式字符串交给Python解释器。"""

    def __init__(self, text: str) -> None:
        """背景：词法扫描器可能跳过未知字符。前因：漏字符会将错误答案变成正确答案。
        过程：要求逐记号拼接后完整恢复输入并限制总规模。后果：非法字符在计算前即失败。"""
        tokens = TOKEN.findall(text)
        if not tokens or len(tokens) > 192 or "".join(tokens) != text:
            raise ValueError("invalid scalar")
        self.tokens = tokens[::-1]

    def pop(self) -> str:
        """背景：反向列表以末项为当前位置。前因：分数或幂可能缺失操作数。
        过程：统一弹出一项。后果：越界异常由判分边界转换为失败。"""
        return self.tokens.pop()

    def argument(self) -> sp.Expr:
        """背景：TeX允许省略单字符参数的括号。前因：短分数的两个数字不能读作一个整数。
        过程：无括号时只消费一个数字，分组则解析整个子式。后果：兼容短分数和多层根式。"""
        token = self.tokens[-1]
        if token.isdigit() and len(token) > 1:
            self.tokens[-1] = token[1:]
            return sp.Integer(int(token[0]))
        return self.atom()

    def atom(self) -> sp.Expr:
        """背景：分数和根号是前缀运算。前因：分母和根次数需要各自的合法性检查。
        过程：构造精确有理数或指定符号，只对白名单函数解析参数。
        后果：任意属性、调用、下标及未闭合分组都不进入化简器。"""
        token = self.pop()
        if token in CLOSE:
            value = self.expression()
            if self.pop() != CLOSE[token]:
                raise ValueError("unbalanced group")
            return value
        if re.fullmatch(NUM, token):
            if len(token) > 100:
                raise ValueError("numeric literal too long")
            return sp.Rational(token)
        name = token.removeprefix("\\")
        if name == "frac":
            a, b = self.argument(), self.argument()
            if b.is_zero:
                raise ValueError("division by zero")
            return a / b
        if name == "sqrt":
            degree = self.atom() if self.tokens[-1] == "[" else sp.Integer(2)
            if not degree.is_Integer or not 1 <= degree <= 64:
                raise ValueError("invalid root")
            return self.argument() ** (1 / degree)
        if name in FUNCTIONS:
            exponent = sp.Integer(1)
            if self.tokens[-1] == "^":
                self.pop()
                exponent = self.argument()
                if not exponent.is_Integer or not 0 < exponent <= 64:
                    raise ValueError("invalid function exponent")
            return FUNCTIONS[name](self.atom()) ** exponent
        if name in CONSTANTS:
            return CONSTANTS[name]
        if token.isalpha() and len(token) == 1:
            return sp.Symbol(token)
        raise ValueError("unsupported symbol")

    def expression(self, minimum: int = 0) -> sp.Expr:
        """背景：幂右结合，符号负号优先级低于幂，邻接项表示乘法。
        前因：错置优先级会改变负平方或根式结果。
        过程：按结合方向递归读取右项并限制昂贵指数。后果：非有限或超大运算被拒绝。"""
        if self.tokens[-1] in ("+", "-"):
            sign = self.pop()
            left = self.expression(3)
            left = -left if sign == "-" else left
        else:
            left = self.atom()
        while self.tokens and self.tokens[-1] not in CLOSE.values():
            op = self.tokens[-1]
            priority = {"+": 1, "-": 1, "*": 2, "/": 2, "^": 4}.get(op, 2)
            if priority < minimum:
                break
            if op in "+-*/^":
                self.pop()
            else:
                if re.fullmatch(NUM, op) and left.is_Number:
                    raise ValueError("adjacent numbers")
                op = "*"
            right = self.expression(priority + int(op != "^"))
            if op == "^":
                if right.is_number and (not right.is_Rational or abs(right) > 1000):
                    raise ValueError("unsafe exponent")
                if left.is_Rational and right.is_Rational and (left.p.bit_length() + left.q.bit_length()) * abs(right) > 8192:
                    raise ValueError("oversized power")
                left = left ** right
            elif op == "/":
                if right.is_zero:
                    raise ValueError("division by zero")
                left /= right
            elif op == "*":
                left *= right
            else:
                left += right if op == "+" else -right
        return left

    def read(self) -> sp.Expr:
        """背景：顶层没有外部结束符。前因：半截合法表达式不应通过。
        过程：检查记号耗尽和结果有限性，单独允许区间端点无穷大。
        后果：未消耗的右括号和未定义值返回失败。"""
        value = self.expression()
        if self.tokens or value.has(sp.nan, sp.zoo) or (value.has(sp.oo, -sp.oo) and value not in (sp.oo, -sp.oo)):
            raise ValueError("invalid arithmetic result")
        return value


def components(text: str) -> tuple[str, list[str]]:
    """背景：千位分隔符和有序对都使用逗号。前因：区间开闭端点也属于答案。
    过程：仅对整个数值去千分位，按最外层分隔符解析元组和区间。
    后果：有序对不会被当成一个整数，嵌套坐标保留各自括号。"""
    if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", text):
        return "", [text.replace(",", "")]
    if not text:
        raise ValueError("empty answer")
    wrap = text[0] + text[-1] if text[0] in "([" and text[-1] in ")]" else ""
    body = text[1:-1] if wrap else text
    depth = start = 0
    parts = []
    for i, char in enumerate(body):
        if char == "," and depth == 0:
            parts.append(body[start:i])
            start = i + 1
        depth += (char in "([{") - (char in ")]}")
    if not parts:
        return "", [text]
    return wrap, parts + [body[start:]]


def pair_equal(a: str, b: str) -> bool:
    """背景：答案可能是文字、有序对、百分数或含符号的精确值。
    前因：单独按数值近似会把大整数和不同符号误判为相同。
    过程：先将50%换算成50/100，再与0.5或50比较，近似只用于小数表达。
    后果：整数、分数和符号保持精确语义，未知文本只允许逐字等价。"""
    pending = [(a, b)]
    while pending:
        x, y = pending.pop()
        xwrap, xs = components(x)
        ywrap, ys = components(y)
        if xwrap != ywrap or len(xs) != len(ys):
            return False
        if len(xs) > 1:
            pending.extend(zip(xs, ys, strict=True))
            continue
        x, y = xs[0], ys[0]
        if x.casefold() == y.casefold() and re.fullmatch(r"[A-Za-z]{3,}", x):
            continue
        u = Scalar(x.removesuffix("%")).read()
        v = Scalar(y.removesuffix("%")).read()
        if x.endswith("%"):
            u /= 100
        if y.endswith("%"):
            v /= 100
        if u == v:
            continue
        diff = sp.simplify(u - v)
        if diff == 0:
            continue
        if "." in x + y and diff.is_real and diff.is_number and abs(diff.evalf(20)) < 1e-7:
            continue
        return False
    return True


def compare(a: str, b: str) -> bool:
    """背景：简短赋值式常用来标明答案变量。前因：无条件只保留最后一个等号会误收错误推导。
    过程：仅移除单字母赋值或区间归属，双方均带变量时核对变量，结构化答案允许相同规范文本。
    后果：错误等式不会依靠相同尾项得分。"""
    a, b = normalize(a), normalize(b)
    prefix = re.compile(r"^[a-zA-Z](?:=|\\in(?=[(\[]))")
    left, right = prefix.match(a), prefix.match(b)
    if left and right and left[0] != right[0]:
        return False
    a, b = a[left.end():] if left else a, b[right.end():] if right else b
    if not a or not b:
        return False
    if re.fullmatch(r"[a-zA-Z]{3,}", a) and re.fullmatch(r"[a-zA-Z]{3,}", b):
        return a.casefold() == b.casefold()
    # 标准答案可能是矩阵、日期或极大幂。与可信参考同串时无需展开运算。
    if a == b:
        return a.count("{") == a.count("}") and not re.search(r"/0(?![.\d])", a)
    return pair_equal(a, b)


class Worker:
    """一组专用管道只允许一题在途，多个实例可同时运行。"""

    def __init__(self, recycle_every: int) -> None:
        """背景：4个进程的完成速度不同。前因：按总数回收可能提前中断其他题。
        过程：每个实例独立记录进程、锁和已完成次数。后果：只有收到有效回复才计入本轮配额。"""
        self.lock = threading.Lock()
        self.recycle_every = recycle_every
        self.proc: subprocess.Popen | None = None
        self.completed = self.timeouts = self.restarts = self.recycles = 0

    def close(self) -> None:
        """背景：超时后仍可能写回结果。前因：复用管道会串题。
        过程：持锁者终止并等待子进程，关闭两端。后果：下一题从空管道和零计数开始。"""
        proc, self.proc = self.proc, None
        self.completed = 0
        if proc is not None:
            proc.kill()
            proc.wait()
            proc.stdin.close()
            proc.stdout.close()

    def exchange(self, payload: bytes, deadline: float) -> bool:
        """背景：两段2048字符转义后可能超过管道容量。前因：子进程停顿时阻塞写也会超时。
        过程：启动、分段写和读取2字节共用截止时刻。后果：仅接受完整的0或1，管道关闭单独报错。"""
        if self.proc is None:
            command = [sys.executable, "-I", "-B", "-u", str(Path(__file__).resolve())]
            self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
            os.set_blocking(self.proc.stdin.fileno(), False)
        proc = self.proc
        writable, readable = select.poll(), select.poll()
        writable.register(proc.stdin, select.POLLOUT)
        readable.register(proc.stdout, select.POLLIN)
        while payload:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not writable.poll(remaining * 1000):
                raise TimeoutError
            written = os.write(proc.stdin.fileno(), payload)
            payload = payload[written:]
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not readable.poll(remaining * 1000):
            raise TimeoutError
        result = proc.stdout.read(2)
        if time.monotonic() > deadline:
            raise TimeoutError
        if result not in (b"0\n", b"1\n"):
            raise BrokenPipeError
        return result == b"1\n"

    def check(self, given: str, gold: str, timeout: float) -> bool:
        """背景：语法错误有明确的0回复，崩溃或内存不足则无回复。前因：重算语法错误会浪费判分时间。
        过程：故障只重试1次，超时立即结束，正常回复满2500次主动回收。后果：3类事件分开计数。"""
        payload = json.dumps([given, gold]).encode() + b"\n"
        with self.lock:
            deadline = time.monotonic() + timeout
            for attempt in range(2):
                try:
                    result = self.exchange(payload, deadline)
                except TimeoutError:
                    self.timeouts += 1
                    self.close()
                    return False
                except OSError:
                    self.close()
                    if attempt == 0:
                        self.restarts += 1
                    continue
                self.completed += 1
                if self.completed == self.recycle_every:
                    self.recycles += 1
                    self.close()
                return result
        return False


if __name__ == "__main__":
    # 长驻进程每256次比较释放缓存。语法错误返回0，内存不足退出，父进程据此重试未收到回复的题。
    resource.setrlimit(resource.RLIMIT_AS, (512 << 20, 512 << 20))
    cache_period = 256
    for count, line in enumerate(sys.stdin, 1):
        try:
            given, gold = json.loads(line)
            result = compare(given, gold)
        except MemoryError:
            sys.exit(2)
        except Exception:
            result = False
        if count % cache_period == 0:
            sp.core.cache.clear_cache()
        sys.stdout.write(f"{int(result)}\n")
        sys.stdout.flush()
