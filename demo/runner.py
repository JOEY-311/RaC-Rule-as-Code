"""Catala 编译/运行沙箱。

支持两种执行模式:
    - "docker": 调用 Dockerfile.catala 构建的 catala-cn:latest 镜像（推荐，跨平台一致）
    - "local":  调用本地 PATH 中的 catala 二进制

公开 API:
    - sandbox.compile(catala_source) -> CompileResult       # typecheck only
    - sandbox.run(catala_source, scope, inputs) -> RunResult # interpret + 抽出 outputs

run() 实现思路:
    Catala 的 declaration scope 把 input 设计为「外部世界提供的证据」，并不接受命令行
    传参。要在不改原源码的情况下把测试输入注入进去，标准做法是 *自定义一个测试作用域*
    把目标 scope 调用一次，并在测试 scope 内用 rule 给所有 input 赋字面量值。然后用
        catala interpret --scope=<test_scope> wrapped.catala_en
    interpret 会按依赖顺序求值并打印 output。我们再用正则从 stdout 解析回 dict。
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

DOCKER_IMAGE = "rac-catala:latest"
_NON_ASCII_IDENT_RE = re.compile(r"[A-Za-z0-9_\u3400-\u9fff]*[\u3400-\u9fff][A-Za-z0-9_\u3400-\u9fff]*")



@dataclass
class CompileResult:
    ok: bool
    stdout: str = ""
    stderr: str = ""
    returncode: int = 0


@dataclass
class RunResult:
    ok: bool
    outputs: dict | None = None
    stdout: str = ""
    stderr: str = ""


@dataclass
class CatalaSandbox:
    mode: str = "docker"     # "docker" | "local"
    image: str = DOCKER_IMAGE
    timeout_s: int = 30

    # ------------------------------------------------------------------ public

    def compile(self, catala_source: str) -> CompileResult:
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp).chmod(0o755)
            src_path = Path(tmp) / "input.catala_en"
            src_path.write_text(self._as_catala_markdown(catala_source), encoding="utf-8")
            # Catala 1.1.0+ resolves stdlib at _build/libcatala relative to CWD.
            # `clerk start` creates the project scaffold (catalarc.toml + _build/
            # libcatala symlink) so that `catala Typecheck` can find Stdlib_en.
            if self.mode == "local":
                self._init_clerk_workdir(tmp)
            proc = self._run(["Typecheck", str(src_path)], tmp)
            if proc is None:
                return CompileResult(False, stderr="编译超时", returncode=-1)
            return CompileResult(
                ok=(proc.returncode == 0),
                stdout=proc.stdout,
                stderr=proc.stderr,
                returncode=proc.returncode,
            )

    @staticmethod
    def _init_clerk_workdir(workdir: str) -> None:
        """Create _build/libcatala so Catala 1.1.0+ can find Stdlib_en.

        Strategy:
        ① Run `clerk start` (official method).  Pipe "project\\n" so that
          any "enter project name" prompt gets a default answer instead of EOF.
        ② If that doesn't create the symlink, fall back to locating the
          catala stdlib via `opam var share/lib` and symlinking it manually.
        """
        build_dir = Path(workdir) / "_build"
        lib_link  = build_dir / "libcatala"

        # ① clerk start
        if shutil.which("clerk"):
            try:
                subprocess.run(
                    ["clerk", "start"],
                    cwd=workdir,
                    capture_output=True,
                    text=True,
                    timeout=30,
                    input="project\n",   # answer "project name?" prompt
                )
                if lib_link.exists():
                    return
            except Exception:
                pass

        # ② opam fallback: symlink catala share/lib dir to _build/libcatala
        if lib_link.exists():
            return
        try:
            build_dir.mkdir(parents=True, exist_ok=True)
            for opam_var in ("share", "lib"):
                r = subprocess.run(
                    ["opam", "var", opam_var],
                    capture_output=True, text=True, timeout=10,
                )
                if r.returncode != 0:
                    continue
                base = Path(r.stdout.strip())
                for suffix in ("catala", Path("catala") / "runtime"):
                    candidate = base / suffix
                    if candidate.is_dir():
                        lib_link.symlink_to(candidate)
                        return
        except Exception:
            pass

    def run(self, catala_source: str, scope: str, inputs: dict) -> RunResult:
        """编译 + 用 catala interpret 跑给定 scope。

        构造一个 wrapper test scope，在其中:
            1. 声明 target scope 为 internal 类型变量（Catala 把 scope 视作类型）
            2. 用 rule 把 target.input 字面量赋值
            3. wrapper.output 直接转发 target.output

        然后调 `catala interpret --scope=<wrapper>` 解析 stdout。
        """
        compile_result = self.compile(catala_source)
        if not compile_result.ok:
            return RunResult(False, None, stderr=compile_result.stderr)

        wrapper_scope = f"_测试_{scope}"
        try:
            wrapped = self._build_wrapper(catala_source, scope, wrapper_scope, inputs)
        except ValueError as e:
            return RunResult(False, None, stderr=f"wrapper 构造失败: {e}")

        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp).chmod(0o755)
            src_path = Path(tmp) / "wrapped.catala_en"
            src_path.write_text(self._as_catala_markdown(wrapped), encoding="utf-8")
            proc = self._run(
                ["Interpret", "--scope", wrapper_scope, str(src_path)], tmp
            )
            if proc is None:
                return RunResult(False, None, stderr="interpret 超时")
            if proc.returncode != 0:
                return RunResult(
                    False, None, stdout=proc.stdout, stderr=proc.stderr
                )
            outputs = self._parse_interpret_stdout(proc.stdout)
            return RunResult(True, outputs, proc.stdout, proc.stderr)

    @classmethod
    def _as_catala_markdown(cls, catala_source: str) -> str:
        """Convert raw Catala snippets into official Catala markdown.

        The model-facing format may interleave quoted legal prose (``> ...``)
        inside declaration/scope blocks. The official parser is happier if the
        whole translated program is one code fence, with prose rendered as
        Catala comments instead of markdown breaks.
        """
        if "```catala" in catala_source:
            return cls._normalize_fenced_catala(catala_source)

        code_lines: list[str] = []
        for line in catala_source.splitlines():
            stripped = line.strip()
            if stripped.startswith(">"):
                code_lines.append("")
            else:
                code_lines.append(line)
        normalizer = cls._code_normalizer(code_lines)
        return "```catala\n" + "\n".join(normalizer(code_lines)) + "\n```\n"

    @classmethod
    def _normalize_fenced_catala(cls, text: str) -> str:
        def repl(match: re.Match) -> str:
            lang = match.group(1)
            body = match.group(2)
            lines = [
                ("" if line.strip().startswith(">") else line)
                for line in body.splitlines()
            ]
            normalized = "\n".join(cls._code_normalizer(lines)(lines))
            return f"```{lang}\n{normalized}\n```"

        return re.sub(r"```(catala|catala_cn|Catala)\s*\n(.*?)```", repl, text, flags=re.DOTALL)

    @staticmethod
    def _ascii_ident(original: str, *, upper: bool) -> str:
        digest = hashlib.sha1(original.encode("utf-8")).hexdigest()[:10]
        return f"Id_{digest}" if upper else f"id_{digest}"

    @classmethod
    def _code_normalizer(cls, lines: list[str]):
        scope_names: set[str] = set()
        enum_names: set[str] = set()
        enum_cases: set[str] = set()
        var_names: set[str] = set()
        builtin_types = {
            "boolean": "boolean",
            "bool": "boolean",
            "money": "money",
            "integer": "integer",
            "int": "integer",
            "decimal": "decimal",
            "date": "date",
            "duration": "duration",
            "text": "text",
        }

        def normalize_type_token(token: str) -> str:
            token = token.strip().rstrip(",;:")
            token = re.sub(r"^enumeration\s+", "", token)
            lowered = token.lower()
            if lowered.startswith("decimal("):
                return "decimal"
            return builtin_types.get(lowered, token)

        in_enum = False
        for line in lines:
            stripped = line.strip()
            # Use [^\s:]+ to capture scope name regardless of whether colon is present
            m = re.match(r"declaration\s+scope\s+([^\s:]+)", stripped)
            if m:
                scope_names.add(m.group(1)); in_enum = False
            m = re.match(r"scope\s+([^\s:]+)\s*:", stripped)
            if m:
                scope_names.add(m.group(1)); in_enum = False
            m = re.match(r"(?:declaration\s+)?enumeration\s+(\S+)\s*:", stripped)
            if m:
                enum_names.add(m.group(1)); in_enum = True; continue
            if re.match(r"(?:declaration\s+scope|scope)\b", stripped):
                in_enum = False

            m = re.match(r"(?:input|output|internal|context\s+input|context\s+output)\s+(\S+)\s+(?:content|scope)\s+(?:enumeration\s+)?(\S+)", stripped)
            if m:
                var_names.add(m.group(1))
                ty = normalize_type_token(m.group(2))
                if ty not in builtin_types.values():
                    enum_names.add(ty)

            if in_enum:
                if not stripped or stripped.startswith(">"):
                    continue
                if re.match(r"(?:declaration|scope)\b", stripped):
                    in_enum = False
                    continue
                case = re.sub(r"^(?:case\s+|--\s*|\|\s*)", "", stripped).strip()
                if case and not case.startswith("--"):
                    case = case.split(" content ", 1)[0].strip()
                    enum_cases.add(case)

        upper_map = {name: cls._ascii_ident(name, upper=True) for name in scope_names | enum_names | enum_cases if _NON_ASCII_IDENT_RE.search(name)}
        lower_map = {name: cls._ascii_ident(name, upper=False) for name in var_names if _NON_ASCII_IDENT_RE.search(name)}

        def replace_names(line: str) -> str:
            # Dotted enum/type references must stay uppercase even when a variable
            # shares the same Chinese surface form as the enum type.
            for name in sorted(upper_map, key=len, reverse=True):
                line = re.sub(re.escape(name) + r"(?=\.)", upper_map[name], line)
            # upper_map (scope/enum names) must take priority: scope names require
            # uppercase Id_ prefix in Catala; lower_map is set first then overwritten.
            combined = dict(lower_map)
            combined.update(upper_map)
            for name in sorted(combined, key=len, reverse=True):
                line = line.replace(name, combined[name])
            return line

        def normalize_money(line: str) -> str:
            return re.sub(r"(?<![A-Za-z0-9_$.])(\d+(?:\.\d+)?)\s*¥", r"$\1", line)

        def normalize_literals_and_types(line: str) -> str:
            line = re.sub(r"\bBoolean\b", "boolean", line)
            line = re.sub(r"\bInteger\b", "integer", line)
            line = re.sub(r"\bMoney\b", "money", line)
            line = re.sub(r"\bDecimal\b", "decimal", line)
            line = re.sub(r"\bDate\b", "date", line)
            line = re.sub(r"\bTrue\b", "true", line)
            line = re.sub(r"\bFalse\b", "false", line)
            line = re.sub(r"\bdecimal\s*\([^)]*\)", "decimal", line, flags=re.IGNORECASE)
            line = re.sub(r"\bcontent\s+enumeration\s+", "content ", line)
            return line

        def normalize_fallback(line: str) -> str:
            def repl(m: re.Match) -> str:
                token = m.group(0)
                return cls._ascii_ident(token, upper=False)
            return _NON_ASCII_IDENT_RE.sub(repl, line)

        def normalize(lines_to_normalize: list[str]) -> list[str]:
            out: list[str] = []
            in_enum_local = False
            for idx, line in enumerate(lines_to_normalize):
                stripped = line.strip()

                enum_decl = re.match(r"^\s*(?:declaration\s+)?enumeration\s+(\S+)\s*:", stripped)
                if enum_decl:
                    in_enum_local = True
                    raw_name = enum_decl.group(1)
                    mapped_name = upper_map.get(raw_name) or (cls._ascii_ident(raw_name, upper=True) if _NON_ASCII_IDENT_RE.search(raw_name) else raw_name)
                    out.append(f"declaration enumeration {mapped_name}:")
                    continue

                if in_enum_local:
                    if re.match(r"(?:declaration(?!\s+enumeration)|scope)\b", stripped):
                        in_enum_local = False
                    elif stripped:
                        if stripped.startswith("--"):
                            drop_comment = False
                            for future in lines_to_normalize[idx + 1:]:
                                fs = future.strip()
                                if not fs:
                                    continue
                                if re.match(r"(?:declaration\s+scope|scope|(?:declaration\s+)?enumeration)\b", fs):
                                    break
                                if fs.startswith("case "):
                                    drop_comment = True
                                break
                            if drop_comment:
                                out.append("")
                                continue
                        raw_case = re.sub(r"^(?:case\s+|--\s*|\|\s*)", "", stripped).strip()
                        raw_case = raw_case.split(" content ", 1)[0].strip()
                        if raw_case:
                            case = upper_map.get(raw_case) or cls._ascii_ident(raw_case, upper=True)
                            out.append(f"-- {case}")
                            continue

                if stripped.startswith("--"):
                    out.append("")
                    continue

                var_decl = re.match(r"^(\s*(?:input|output|internal|context\s+input|context\s+output)\s+)(\S+)(\s+(?:content|scope)\s+)(?:enumeration\s+)?(\S+)(.*)$", line)
                if var_decl:
                    prefix, raw_name, mid, raw_ty, suffix = var_decl.groups()
                    mapped_name = lower_map.get(raw_name) or (cls._ascii_ident(raw_name, upper=False) if _NON_ASCII_IDENT_RE.search(raw_name) else raw_name)
                    ty_norm = normalize_type_token(raw_ty)
                    mapped_ty = upper_map.get(ty_norm) or (cls._ascii_ident(ty_norm, upper=True) if _NON_ASCII_IDENT_RE.search(ty_norm) else ty_norm)
                    line = f"{prefix}{mapped_name}{mid}{mapped_ty}{suffix}"
                    line = normalize_literals_and_types(normalize_money(line))
                    line = normalize_fallback(line)
                    out.append(line)
                    continue

                field_decl = re.match(r"^(\s*field\s+)(\S+)(\s+content\s+)(?:enumeration\s+)?(\S+)(.*)$", line)
                if field_decl:
                    prefix, raw_name, mid, raw_ty, suffix = field_decl.groups()
                    mapped_name = lower_map.get(raw_name) or (cls._ascii_ident(raw_name, upper=False) if _NON_ASCII_IDENT_RE.search(raw_name) else raw_name)
                    ty_norm = normalize_type_token(raw_ty)
                    mapped_ty = upper_map.get(ty_norm) or (cls._ascii_ident(ty_norm, upper=True) if _NON_ASCII_IDENT_RE.search(ty_norm) else ty_norm)
                    line = f"{prefix}{mapped_name}{mid}{mapped_ty}{suffix}"
                    line = normalize_literals_and_types(normalize_money(line))
                    line = normalize_fallback(line)
                    out.append(line)
                    continue

                line = replace_names(line)
                line = normalize_literals_and_types(normalize_money(line))
                line = normalize_fallback(line)
                line = re.sub(r"\bdecimal_of_integer\s+([^\s)]+)", r"decimal of \1", line)
                line = re.sub(r"\s+<>\s+", " != ", line)
                line = re.sub(r"\s+=/=\s+", " != ", line)
                line = re.sub(r"\s+==\s+", " = ", line)
                line = re.sub(r"\bId_[0-9a-f]{10}\.(Id_[0-9a-f]{10})\b", r"\1", line)
                line = re.sub(r"\bunder\s+condition\s+otherwise\b", "under condition true", line)
                line = re.sub(r"\bunder\s+otherwise\b", "under condition true", line)
                line = re.sub(r"\bcase\s+(Id_[0-9a-f]{10})\b", r"\1", line)
                line = re.sub(r"^(\s*)rule(\s+)", r"\1definition\2", line)
                if not re.match(r"^\s*consequence\s+equals\b", line):
                    line = re.sub(r"^(\s*)consequence\s+", r"\1", line)
                    line = re.sub(r"^(\s*)equals\s+", r"\1", line)
                line = re.sub(r"\bconsequence\s*$", "consequence equals", line)
                line = re.sub(r"^(\s*definition\s+\S+)\s+consequence\s+equals\b", r"\1 equals", line)
                out.append(line)
            return out

        return normalize

    # ------------------------------------------------------------------ wrapper

    @staticmethod
    def _parse_scope_inputs_outputs(
        catala_source: str, scope: str
    ) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
        """从源码里抽 declaration scope <scope> 的 (input, output) 列表。

        返回 ([(name, type_str), ...], [(name, type_str), ...])。
        """
        # Catala 中 declaration scope <name>: 后面跟若干变量，直到下一个空行 + 顶级关键字
        # 我们用更宽松的策略：从 declaration scope <name>: 截到下一个 declaration / scope <name>: / 文件末
        m = re.search(
            rf"declaration\s+scope\s+{re.escape(scope)}\s*:(.*?)(?=(?:declaration\s+scope|^scope\s+|\Z))",
            catala_source,
            re.DOTALL | re.MULTILINE,
        )
        if not m:
            raise ValueError(f"找不到 declaration scope {scope}")
        body = m.group(1)

        inputs: list[tuple[str, str]] = []
        outputs: list[tuple[str, str]] = []
        var_re = re.compile(
            r"^\s*(input|output|internal)\s+(\S+)\s+content\s+(\S+(?:\s+\S+)*?)\s*$",
            re.MULTILINE,
        )
        for kind, name, ty in var_re.findall(body):
            if kind == "input":
                inputs.append((name, ty.strip()))
            elif kind == "output":
                outputs.append((name, ty.strip()))
        return inputs, outputs

    @staticmethod
    def _format_value(value, ty: str) -> str:
        """Python value → Catala 字面量。"""
        ty = ty.strip()
        if ty == "boolean":
            return "true" if value else "false"
        if ty == "money":
            # 接受 "150 ¥" / 150 / 150.0 / "150"
            if isinstance(value, str):
                v = value.replace("¥", "").strip()
                return f"{v} ¥"
            return f"{value} ¥"
        if ty in ("integer",):
            return str(int(value))
        if ty in ("decimal",):
            return str(float(value))
        if ty == "date":
            # 接受 "2024-03-15" → |2024-03-15|
            s = str(value).strip("|")
            return f"|{s}|"
        if ty == "duration":
            return str(value)
        # enumerate / scope-typed: 以原文形式塞回去
        return str(value)

    @classmethod
    def _build_wrapper(
        cls, catala_source: str, scope: str, wrapper_scope: str, inputs: dict
    ) -> str:
        """在原源码后追加测试 wrapper scope。"""
        scope_inputs, scope_outputs = cls._parse_scope_inputs_outputs(
            catala_source, scope
        )
        if not scope_inputs:
            raise ValueError(f"scope {scope} 没有 input 变量，无需 wrapper")

        # 校验 inputs 字典覆盖所有声明的 input
        missing = [n for n, _ in scope_inputs if n not in inputs]
        if missing:
            raise ValueError(f"测试 inputs 缺少: {missing}")

        # 1. wrapper scope 声明：把 target scope 作为 internal 子作用域，并暴露 output
        sub_var = "_sub"
        decl_lines = [f"declaration scope {wrapper_scope}:"]
        decl_lines.append(f"  internal {sub_var} scope {scope}")
        for name, ty in scope_outputs:
            decl_lines.append(f"  output {name} content {ty}")

        # 2. wrapper 实现：
        #    scope wrapper:
        #      definition _sub.input1 equals <literal>
        #      ...
        #      definition output1 equals _sub.output1
        impl_lines = [f"scope {wrapper_scope}:"]
        for name, ty in scope_inputs:
            literal = cls._format_value(inputs[name], ty)
            impl_lines.append(
                f"  definition {sub_var}.{name} equals {literal}"
            )
        for name, _ty in scope_outputs:
            impl_lines.append(
                f"  definition {name} equals {sub_var}.{name}"
            )

        suffix = "\n\n> --- 测试 wrapper ---\n\n" + "\n".join(decl_lines) + "\n\n" + "\n".join(impl_lines) + "\n"
        return catala_source + suffix

    @staticmethod
    def _parse_interpret_stdout(stdout: str) -> dict:
        """catala interpret 的输出形如:
            output_var = literal
        或 JSON-ish 列表；我们用宽松正则抓取 `<name> = <value>` 对。
        """
        out: dict[str, str] = {}
        for line in stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            m = re.match(r"^([^\s=]+)\s*=\s*(.+?)\s*$", line)
            if m:
                out[m.group(1)] = m.group(2)
        return out

    # ------------------------------------------------------------------ exec

    def _run(self, args: list[str], workdir: str) -> subprocess.CompletedProcess | None:
        cmd = self._build_cmd(args, workdir)
        try:
            return subprocess.run(
                cmd, capture_output=True, text=True, timeout=self.timeout_s,
                cwd=workdir,  # Catala 1.1.0 resolves _build/libcatala relative to CWD
            )
        except subprocess.TimeoutExpired:
            return None

    def _build_cmd(self, args: list[str], workdir: str) -> list[str]:
        if self.mode == "docker":
            if not shutil.which("docker"):
                raise RuntimeError("docker 不可用；改用 mode='local'")
            mapped = [a.replace(workdir, "/work") for a in args]
            return [
                "docker", "run", "--rm",
                "-v", f"{workdir}:/work",
                "-w", "/work",
                self.image,
                "catala", *mapped,
            ]
        if not shutil.which("catala"):
            raise RuntimeError("本地 PATH 找不到 catala；改用 mode='docker'")
        return ["catala", *args]
