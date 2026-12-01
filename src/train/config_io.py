"""Helper đọc/ghi file cấu hình YAML.

Ưu tiên dùng ``PyYAML`` khi đã cài đặt, đồng thời có bộ phân tích/ghi dự phòng
thuần Python cho tập con YAML (mapping lồng nhau, danh sách inline, scalar) để
unit test luôn chạy ổn định kể cả trong môi trường CI tối giản.
"""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

try:
    import yaml as _pyyaml
except ImportError:  # pragma: no cover - fallback cho môi trường chưa cài PyYAML
    _pyyaml = None


def _strip_inline_comment(text: str) -> str:
    in_single = False
    in_double = False
    for idx, ch in enumerate(text):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or text[idx - 1].isspace():
                return text[:idx].rstrip()
    return text.rstrip()


def _parse_scalar(raw: str) -> Any:
    value = raw.strip()
    if value in ("", "null", "Null", "NULL", "~"):
        return None
    if value in ("true", "True", "TRUE"):
        return True
    if value in ("false", "False", "FALSE"):
        return False
    if (value.startswith('"') and value.endswith('"')) or (
        value.startswith("'") and value.endswith("'")
    ):
        return value[1:-1]
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(item) for item in inner.split(",")]
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def _fallback_load_yaml(text: str) -> dict[str, Any]:
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]

    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        cleaned = _strip_inline_comment(raw_line)
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        content = cleaned.lstrip(" ")
        if ":" not in content:
            raise ValueError(f"Invalid YAML syntax at line {line_no}: {raw_line!r}")

        key, rest = content.split(":", 1)
        key = key.strip()
        rest = rest.strip()

        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        current = stack[-1][1]

        if rest == "":
            child: dict[str, Any] = {}
            current[key] = child
            stack.append((indent, child))
        else:
            current[key] = _parse_scalar(rest)

    return root


def _format_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_format_scalar(v) for v in value) + "]"
    text = str(value)
    if text == "" or any(ch in text for ch in (":", "#", "[", "]", "{", "}", "\n")):
        escaped = text.replace('"', '\\"')
        return f'"{escaped}"'
    return text


def _fallback_dump_yaml(data: Mapping[str, Any], indent: int = 0) -> str:
    lines: list[str] = []
    prefix = " " * indent
    for key, value in data.items():
        if isinstance(value, Mapping):
            lines.append(f"{prefix}{key}:")
            lines.append(_fallback_dump_yaml(value, indent=indent + 2))
        else:
            lines.append(f"{prefix}{key}: {_format_scalar(value)}")
    return "\n".join(lines)


def load_yaml(path: str | Path) -> dict[str, Any]:
    text = Path(path).read_text(encoding="utf-8")
    if _pyyaml is not None:
        loaded = _pyyaml.safe_load(text)
        return {} if loaded is None else dict(loaded)
    return _fallback_load_yaml(text)


def save_yaml(path: str | Path, data: Mapping[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if _pyyaml is not None:
        dumped = _pyyaml.safe_dump(
            dict(data),
            allow_unicode=True,
            sort_keys=False,
            default_flow_style=False,
        )
    else:
        dumped = _fallback_dump_yaml(data) + "\n"
    target.write_text(dumped, encoding="utf-8", newline="\n")
