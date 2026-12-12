"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/2步】
背景：同一份main含架构文档、Python与CUDA源码。
前因：规范文档包含故意写错的反例，且权重缓存可能含上千个外部文件。
过程：只读Git列出的源码与新增非忽略文件，分别检查注释、语法树和内核标注。
后果：违规报告附文件与行号，语义、维度真值和屏障时序仍需人工核对。
"""

import ast
import io
from pathlib import Path
import re
import subprocess
import tokenize

ROOT = Path(__file__).resolve().parents[1]
CAUSE = ("背景", "前因", "过程", "后果")
PHASE = ("【执行线程范围】", "【片上物理坐标】", "【硬件同步不变量】")
LAYOUT = re.compile(r"\[[^|\]\n]+\|[^|\]\n]*\d[^|\]\n]*\|[^|\]\n]+\|[^|\]\n]+\]")
STYLE = re.compile(
    r"[\u4e00-\u9fff] +[a-zA-Z0-9]|[a-zA-Z0-9] +[\u4e00-\u9fff]|[（）]|" + chr(96) + r"\d+" + chr(96)
    + r"|餐厅|水桶|搬运工|高速公路|喂饱|吐出|吃满|咽喉|天花板|踩坑"
)
SHAPE = {"view", "reshape", "split", "permute", "cat", "transpose", "unflatten", "flatten"}
MAX_FILE, MAX_FUNCTION, MAX_DEPTH = 350, 80, 3


def check_python(source: str) -> list[tuple[int, str]]:
    """背景：同一行可含多个张量变换。
    前因：文本搜索会把注释示例误算为调用。
    过程：逐个检查语法树中的函数、类、语句和分支，再按行号查对应注释。
    后果：即使函数没有运行，缺失的类型和物理维度也会报错。
    """
    tree = ast.parse(source)
    lines = source.splitlines()
    errors = []
    transforms = set()
    prose = [(t.start[0], t.string) for t in tokenize.generate_tokens(io.StringIO(source).readline)
             if t.type == tokenize.COMMENT]
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)):
            doc = ast.get_docstring(node, clean=False) or ""
            if doc:
                prose.append((node.body[0].lineno, doc))
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = node.args
            if node.end_lineno - node.lineno + 1 > MAX_FUNCTION:
                errors.append((node.lineno, "函数超过80行"))
            if not all(word in doc for word in CAUSE):
                errors.append((node.lineno, "缺少四段因果注释"))
            params = args.posonlyargs + args.args + args.kwonlyargs
            if not node.returns or any(not arg.annotation for arg in params if arg.arg not in {"self", "cls"}):
                errors.append((node.lineno, "缺少参数或返回类型"))
            if args.kwarg or args.vararg:
                errors.append((node.lineno, "禁止不定参数透传"))
            if any("cute.kernel" in ast.unparse(d) for d in node.decorator_list):
                if not all(tag in "\n".join(lines[node.lineno - 1:node.end_lineno]) for tag in PHASE):
                    errors.append((node.lineno, "CuTeDSL内核缺三栏注释"))
        if isinstance(node, ast.ClassDef) and node.bases:
            if len(node.bases) != 1 or ast.unparse(node.bases[0]) not in {"torch.nn.Module", "torch.autograd.Function"}:
                errors.append((node.lineno, "禁止多层继承或非白名单基类"))
        if isinstance(node, (ast.If, ast.IfExp, ast.While)):
            condition = ast.unparse(node.test)
            flags = set(re.findall(r"\b(?:cfg|config)\.(\w+)", condition))
            if len(flags) > 1 or re.search(r"\b(?:ablation_)?version\s*[<>!=]=?", condition):
                errors.append((node.lineno, "禁止绑定多个开关或按版本分支"))
        if isinstance(node, ast.Call):
            name = ast.unparse(node.func)
            if name in {"getattr", "setattr", "eval", "exec"} or any(k.arg is None for k in node.keywords):
                errors.append((node.lineno, "禁止动态注入与参数透传"))
            text_split = (name.endswith(".split") and node.args and isinstance(node.args[0], ast.Constant)
                          and isinstance(node.args[0].value, str))
            if isinstance(node.func, ast.Attribute) and node.func.attr in SHAPE and not text_split:
                if node.lineno in transforms or not LAYOUT.search("\n".join(lines[max(0, node.lineno-2):node.end_lineno])):
                    errors.append((node.lineno, "变形重复或缺四要素标注"))
                transforms.add(node.lineno)
        if isinstance(node, ast.Assert) and not node.msg:
            errors.append((node.lineno, "断言须解释原因"))
    for first, block in prose:
        for offset, line in enumerate(block.splitlines()):
            if STYLE.search(line):
                errors.append((first + offset, "注释排版或用词违规"))
    return errors


def check_depth(tree: ast.Module) -> list[tuple[int, str]]:
    """背景：直接调用A到B到C已有3层。
    前因：再调用D就需要跨4层核对同一个开关。
    过程：从每个函数出发追踪同文件可解析的直接调用，最多展开3次。
    后果：超过3层与直接递归都会报告，跨文件调用留给人工核查。
    """
    functions = {f.name: f for f in tree.body if isinstance(f, ast.FunctionDef)}
    edges = {name: {call.func.id for call in ast.walk(fn) if isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Name) and call.func.id in functions}
             for name, fn in functions.items()}
    errors = []
    for name, fn in functions.items():
        reach = {name}
        for _ in range(MAX_DEPTH):
            reach = {child for parent in reach for child in edges[parent]}
        if reach:
            errors.append((fn.lineno, f"{name}直接调用超过3层"))
    return errors


def check_cuda(source: str) -> list[tuple[int, str]]:
    """背景：内联汇编的第0个和第1个操作数可能同为32位整数。
    前因：编译器无法判断两者指向的物理位置是否相反。
    过程：逐段匹配三栏注释与每个百分号编号的变量说明。
    后果：仅声明指令而未标记线程或地址的代码不能通过。
    """
    errors = []
    lines = source.splitlines()
    for number, line in enumerate(lines, 1):
        if "//" in line and STYLE.search(line.partition("//")[2]):
            errors.append((number, "注释排版或用词违规"))
        if "asm volatile" in line:
            context = "\n".join(lines[max(0, number-20):number])
            block = "\n".join(lines[number-1:]).partition(");")[0]
            if not all(tag in context for tag in PHASE):
                errors.append((number, "PTX缺三栏注释"))
            for operand in set(re.findall(r"(?<!%)%\d+", block)):
                if not re.search(r"//\s*" + operand + r"\D.+", block):
                    errors.append((number, f"{operand}缺少物理含义"))
    return errors


if __name__ == "__main__":
    files = subprocess.check_output(["git", "ls-files", "-coz", "--exclude-standard"], cwd=ROOT)
    checked = 0
    violations = []
    for relative in sorted(set(files.decode().split("\0"))):
        path = ROOT / relative
        if path.suffix not in {".py", ".cu", ".cuh", ".md"} or not path.is_file():
            continue
        checked += 1
        content = path.read_text()
        if path.suffix == ".md":
            if any(line.rstrip() != line for line in content.splitlines()):
                violations.append(f"{relative}文档行末多余空白")
            continue
        if len(content.splitlines()) > MAX_FILE or "【建议Review阅读顺序第" not in content.partition("\n")[0]:
            violations.append(f"{relative}超过350行或缺阅读顺序")
        if path.suffix == ".py":
            findings = check_python(content) + check_depth(ast.parse(content))
        else:
            findings = check_cuda(content)
        violations.extend(f"{relative}:{line} {reason}" for line, reason in findings)
    for violation in violations:
        print(violation)
    print(f"扫描{checked}个文件，违规{len(violations)}项")
    raise SystemExit(int(bool(violations)))
