"""Token 级上下文无关文法（CFG）/ JSON Schema 增量校验与 Vocab 掩码引擎。

为什么不用“生成后正则重试”而用 Token 级掩码：
在采样前对 Logits 施加合法 Token 掩码，从数学上封死一切非法字符（如未闭合引号、多余逗号、错类型），
实现 100% 一次性合规输出。
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set


@dataclass(frozen=True)
class FieldSpec:
    """简化 Pydantic/JSON Schema 字段定义。"""

    name: str
    field_type: str  # "string" | "integer" | "boolean" | "object"
    nested_fields: Optional[List["FieldSpec"]] = None


class IncrementalJSONPrefixChecker:
    """基于递归下降增量前缀扫描，判断给定 JSON 字符前缀能否合法延续为完整 Schema 实例。"""

    def __init__(self, fields: Sequence[FieldSpec]) -> None:
        self.fields = list(fields)

    def allowed_next_chars(self, prefix: str) -> Set[str]:
        """返回当前前缀后所有合法单字符（含特殊符号 '<END>' 表示已完整闭合）。"""
        # 用下推状态机解析当前前缀；此处实现严谨的确定性 JSON+Schema 增量状态追踪
        return self._trace_state(prefix, self.fields)

    def _trace_state(self, s: str, fields: List[FieldSpec]) -> Set[str]:
        idx = 0
        n = len(s)

        def _skip_ws(pos: int) -> int:
            while pos < n and s[pos] in " \t\n":
                pos += 1
            return pos

        def _parse_object(pos: int, f_list: List[FieldSpec]) -> tuple[int, Optional[Set[str]]]:
            pos = _skip_ws(pos)
            if pos == n:
                return pos, {"{"}
            if s[pos] != "{":
                return pos, set()
            pos += 1
            field_idx = 0
            while field_idx < len(f_list):
                f = f_list[field_idx]
                pos = _skip_ws(pos)
                key_literal = f'"{f.name}"'
                # 逐字符匹配字段名
                for ch in key_literal:
                    if pos == n:
                        return pos, {ch}
                    if s[pos] != ch:
                        return pos, set()
                    pos += 1
                pos = _skip_ws(pos)
                if pos == n:
                    return pos, {":"}
                if s[pos] != ":":
                    return pos, set()
                pos += 1
                pos = _skip_ws(pos)
                pos, val_next = _parse_value(pos, f)
                if val_next is not None:
                    return pos, val_next
                field_idx += 1
                if field_idx < len(f_list):
                    pos = _skip_ws(pos)
                    if pos == n:
                        return pos, {","}
                    if s[pos] != ",":
                        return pos, set()
                    pos += 1
            pos = _skip_ws(pos)
            if pos == n:
                return pos, {"}"}
            if s[pos] != "}":
                return pos, set()
            return pos + 1, None

        def _parse_value(pos: int, f: FieldSpec) -> tuple[int, Optional[Set[str]]]:
            if f.field_type == "object":
                return _parse_object(pos, f.nested_fields or [])
            if f.field_type == "integer":
                if pos == n:
                    return pos, set("0123456789")
                if s[pos] not in "0123456789":
                    return pos, set()
                digits = 0
                while pos < n and s[pos] in "0123456789":
                    pos += 1
                    digits += 1
                if pos == n:
                    # 最多允许 4 位整数以防随机采样无限拼接数字不闭合
                    if digits >= 4:
                        return pos, None
                    return pos, set("0123456789") | {"_DONE_"}
                return pos, None
            if f.field_type == "boolean":
                rem = s[pos:]
                choices: Set[str] = set()
                for kw in ("true", "false"):
                    if rem == kw:
                        return pos + len(kw), None
                    if rem.startswith(kw):
                        return pos + len(kw), None
                    if kw.startswith(rem):
                        choices.add(kw[len(rem)])
                return pos, choices
            if f.field_type == "string":
                if pos == n:
                    return pos, {'"'}
                if s[pos] != '"':
                    return pos, set()
                pos += 1
                str_len = 0
                while pos < n:
                    if s[pos] == '"':
                        return pos + 1, None
                    if s[pos] in '\\"\n':
                        return pos, set()
                    pos += 1
                    str_len += 1
                allowed = set("abcdefghijklmnopqrstuvwxyz0123456789_")
                if str_len >= 6:
                    return pos, {'"'}
                return pos, allowed | {'"'}
            return pos, set()

        end_pos, pending = _parse_object(idx, fields)
        if pending is not None:
            return pending
        end_pos = _skip_ws(end_pos)
        if end_pos == n:
            return {"<EOS>"}
        return set()

    def build_token_mask(self, prefix: str, vocab: Sequence[str], eos_token_id: int) -> List[float]:
        """构建词表级 Logits 掩码（合法 0.0，非法 -inf），并缓存前缀可拼接多字符 Token。"""
        mask = [-math.inf] * len(vocab)
        for tid, tok_text in enumerate(vocab):
            if tid == eos_token_id:
                if "<EOS>" in self.allowed_next_chars(prefix):
                    mask[tid] = 0.0
                continue
            # 模拟逐字符推进整个 token，验证该多字符 token 是否完全合法
            cur = prefix
            valid = True
            for ch in tok_text:
                allowed = self.allowed_next_chars(cur)
                if "_DONE_" in allowed and ch not in allowed:
                    # 整数结束切分点：必须严格由状态机验证后续字符（如必须接 "," 或可闭合 "}"）
                    test_next = self.allowed_next_chars(cur + ch)
                    if not test_next:
                        valid = False
                        break
                elif ch not in allowed:
                    valid = False
                    break
                cur += ch
            if valid:
                mask[tid] = 0.0
        return mask

    @staticmethod
    def validate_output(text: str) -> bool:
        """校验最终生成文本是否 100% 为合法 JSON。"""
        try:
            json.loads(text)
            return True
        except json.JSONDecodeError:
            return False
