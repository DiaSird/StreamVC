"""Editor support for the training config: completion schema and YAML formatting.

The completion schema comes from the real LightningCLI of train.py, so it
always matches the code:

* `train.py fit --print_config` gives every key and its default value.
* `train.py fit --help` gives a description, the type and, for class
  arguments (callbacks, logger, optimizer, ...), the known subclasses.

`init_args` of a class (e.g. a callback) are read from the class signature,
but only for classes listed by the CLI or defined in this project.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import re
import subprocess
import sys
import threading
import typing
from http import HTTPStatus
from pathlib import Path

import yaml

from api_error import ApiError

ROOT = Path(__file__).resolve().parents[1]
PROJECT_PACKAGES = ("models.", "dataloaders.", "utils.")
CLI_TIMEOUT_S = 300


# ------------------------------------------------------------------ helpers
def _run_cli(*args: str) -> str:
    from trainer_process import child_env  # avoid a circular import at load time

    env = child_env()
    env["COLUMNS"] = "100000"  # one help entry per line is easier to parse
    proc = subprocess.run(
        [sys.executable, "train.py", "fit", *args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=CLI_TIMEOUT_S,
    )
    if proc.returncode != 0:
        raise ApiError("schema_failed", proc.stderr.strip()[-500:])
    return proc.stdout


def _literal_values(text: str) -> list[str]:
    """Values of every Literal[...] in a type string, as YAML text."""
    values: list[str] = []
    for body in re.findall(r"Literal\[([^\]]*)\]", text):
        try:
            items = ast.literal_eval(f"[{body}]")
        except (ValueError, SyntaxError):
            continue
        values.extend(str(v) for v in items)
    return values


def _values_from_type(type_text: str, choices: list[str]) -> list[str]:
    """Suggested values for a type string such as 'bool | null'."""
    values = list(choices) or _literal_values(type_text)
    words = set(re.findall(r"\w+", re.sub(r"Literal\[[^\]]*\]", "", type_text)))
    if "bool" in words:
        values += ["true", "false"]
    if "null" in words or "None" in words or "Optional" in words:
        values.append("null")
    return list(dict.fromkeys(values))  # unique, keep order


def _yaml_scalar(value) -> str:
    """Default value as it would be written in YAML (one line)."""
    if isinstance(value, tuple):
        value = list(value)
    try:
        return (
            yaml.safe_dump(value, default_flow_style=True, width=1000)
            .strip()
            .removesuffix("...")
            .strip()
        )
    except yaml.YAMLError:
        return repr(value)


# ------------------------------------------------------------------- schema
HELP_OPTION = re.compile(r"^  (--[\w.]+)(?:, --[\w.+]+)*(?:\s+(.*?))?\s*$")


def _parse_help(text: str) -> dict[str, dict]:
    """`--help` output -> {key: {doc, type, default, values, classes, required}}."""
    entries: dict[str, dict] = {}
    current: dict | None = None
    for line in text.splitlines():
        match = HELP_OPTION.match(line)
        if match and not line.startswith("   "):
            key = match.group(1)[2:]
            metavar = match.group(2) or ""
            # A short description may follow the metavar on the same line.
            parts = re.split(r"\s{2,}", metavar, maxsplit=1)
            current = None
            if key.endswith(".help") or key in ("help", "config", "print_config"):
                continue
            current = {"metavar": parts[0], "text": parts[1] if len(parts) > 1 else ""}
            entries[key] = current
        elif current is not None and line.startswith("    "):
            current["text"] += " " + line.strip()
        elif not line.strip():
            current = None

    out: dict[str, dict] = {}
    for key, raw in entries.items():
        text = raw["text"].strip()
        info: dict = {}
        start = max(text.rfind("(type:"), text.rfind("(required, type:"))
        if start >= 0 and text.endswith(")"):
            meta = text[start + 1 : -1]
            text = text[:start].strip()
            info["required"] = meta.startswith("required")
            meta = meta.removeprefix("required, ")
            known = ""
            if ", known subclasses: " in meta:
                meta, known = meta.split(", known subclasses: ", 1)
            type_text, _, default = meta.removeprefix("type: ").partition(", default: ")
            info["type"] = type_text
            if default:
                info["default"] = default
            if known:
                info["classes"] = [c.strip() for c in known.split(",") if c.strip()]
        if text:
            info["doc"] = text
        choices = re.fullmatch(r"\{(.*)\}", raw["metavar"])
        info["values"] = _values_from_type(
            info.get("type", ""), choices.group(1).split(",") if choices else []
        )
        if "CLASS_PATH" in raw["metavar"] and "classes" not in info:
            info["classes"] = []
        out[key] = info
    return out


def _flatten(tree, prefix: str = "") -> dict[str, object]:
    """Nested dict -> {"a.b.c": leaf_value}; sections are listed too (value None)."""
    out: dict[str, object] = {}
    if isinstance(tree, dict):
        for key, value in tree.items():
            path = f"{prefix}{key}"
            if isinstance(value, dict):
                out[path] = None
                out.update(_flatten(value, path + "."))
            else:
                out[path] = value
    return out


def _build_schema() -> dict:
    results: dict[str, str] = {}
    errors: list[Exception] = []

    def run(name: str, *args: str) -> None:
        try:
            results[name] = _run_cli(*args)
        except Exception as exc:  # reported after both finished
            errors.append(exc)

    threads = [
        threading.Thread(target=run, args=("config", "--print_config")),
        threading.Thread(target=run, args=("help", "--help")),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        raise errors[0]

    defaults = _flatten(yaml.safe_load(results["config"]) or {})
    help_entries = _parse_help(results["help"])
    keys: dict[str, dict] = {}
    for path in dict.fromkeys([*defaults, *help_entries]):
        info = dict(help_entries.get(path, {}))
        info.setdefault("values", [])
        if path in defaults:
            if defaults[path] is None and any(
                k.startswith(path + ".") for k in defaults
            ):
                info["section"] = True
                info.pop("default", None)
            elif info.get("required"):
                info.pop("default", None)  # print_config shows null for missing values
            else:
                # Prefer the YAML form from --print_config over the help text's repr.
                info["default"] = _yaml_scalar(defaults[path])
        if info.get("required"):
            info["values"] = [v for v in info["values"] if v != "null"]
        if "default" in info and info["default"] not in info["values"]:
            info["values"].append(info["default"])
        keys[path] = info
    for path in list(keys):  # parents of nested keys are sections
        parent = path.rpartition(".")[0]
        while parent:
            keys.setdefault(parent, {"values": []})["section"] = True
            parent = parent.rpartition(".")[0]
    return {"keys": keys}


_schema: dict | None = None
_schema_lock = threading.Lock()


def schema() -> dict:
    """Cached completion schema (first call runs the CLI twice, ~10-20 s)."""
    global _schema
    with _schema_lock:
        if _schema is None:
            _schema = _build_schema()
        return _schema


def prefetch_schema() -> None:
    """Build the schema in the background so the first completion is fast."""

    def work() -> None:
        try:
            schema()
        except Exception as exc:  # the UI asks again and shows the error then
            print(f"config schema: {exc}", file=sys.stderr, flush=True)

    threading.Thread(target=work, daemon=True).start()


# ----------------------------------------------------------- class init_args
def _allowed_classes() -> set[str]:
    allowed: set[str] = set()
    for info in schema()["keys"].values():
        allowed.update(info.get("classes", []))
    return allowed


def _type_text(annotation) -> str:
    if annotation is inspect.Parameter.empty:
        return ""
    if isinstance(annotation, str):
        return annotation
    if isinstance(annotation, type):
        return annotation.__name__
    return str(annotation).replace("typing.", "")


def _annotation_values(annotation) -> list[str]:
    values: list[str] = []
    origin = typing.get_origin(annotation)
    if origin is typing.Literal:
        values.extend(_yaml_scalar(v) for v in typing.get_args(annotation))
    elif annotation is bool:
        values += ["true", "false"]
    elif annotation is type(None):
        values.append("null")
    elif origin is not None:
        for arg in typing.get_args(annotation):
            values.extend(_annotation_values(arg))
    elif isinstance(annotation, str):
        values.extend(_values_from_type(annotation, []))
    return values


def _param_docs(cls) -> dict[str, str]:
    """Google-style "Args:" sections of the class and __init__ docstrings."""
    docs: dict[str, str] = {}
    for doc in (inspect.getdoc(cls), inspect.getdoc(cls.__init__)):
        if not doc or "Args:" not in doc:
            continue
        name = None
        for line in doc.split("Args:", 1)[1].splitlines()[1:]:
            match = re.match(r"^ {4}(\w+)(?: \([^)]*\))?:\s*(.*)$", line)
            if match:
                name = match.group(1)
                docs.setdefault(name, match.group(2))
            elif line.startswith("        ") and name:
                docs[name] += " " + line.strip()
            elif line.strip() and not line.startswith(" "):
                break  # next section (Returns:, Raises:, ...)
    return docs


def class_args(class_path: str) -> dict:
    """init_args of a class: {name: {type, default, values, doc}}."""
    allowed = _allowed_classes()
    if class_path not in allowed:
        # Short names ("ModelCheckpoint") are accepted by the CLI too.
        matches = [c for c in allowed if c.rpartition(".")[2] == class_path]
        if len(matches) == 1:
            class_path = matches[0]
        elif not class_path.startswith(PROJECT_PACKAGES):
            raise ApiError("unknown_class", class_path, HTTPStatus.NOT_FOUND)
    module_name, _, name = class_path.rpartition(".")
    try:
        cls = getattr(importlib.import_module(module_name), name)
        signature = inspect.signature(cls.__init__)
    except (ImportError, AttributeError, ValueError, TypeError) as exc:
        raise ApiError("unknown_class", class_path, HTTPStatus.NOT_FOUND) from exc
    docs = _param_docs(cls)
    args: dict[str, dict] = {}
    for param in list(signature.parameters.values())[1:]:  # skip self
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue
        info: dict = {"type": _type_text(param.annotation), "values": []}
        if param.default is not param.empty:
            info["default"] = _yaml_scalar(param.default)
        else:
            info["required"] = True
        info["values"] = list(
            dict.fromkeys(
                _annotation_values(param.annotation) + [info.get("default", "")]
            )
        )
        info["values"] = [v for v in info["values"] if v]
        if param.name in docs:
            info["doc"] = docs[param.name]
        args[param.name] = info
    return {"class_path": class_path, "args": args}


# --------------------------------------------------------------- formatting
KEY_SPACING = re.compile(
    r"^((?:- )*(?:[\w./-]+|\"[^\"]*\"|'[^']*')):[ \t]{2,}(?=[^\s#])"
)
BLOCK_SCALAR = re.compile(r"(?:^|:\s|- )[|>][+-]?\d*\s*(?:#.*)?$")


def format_yaml(text: str) -> str:
    """Re-indent with 2 spaces per level and tidy spacing, keeping comments.

    The result is checked with PyYAML: if it would load differently from the
    input, an error is raised and nothing is changed.
    """
    try:
        before = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ApiError("yaml_error", str(exc)) from exc

    out: list[str] = []
    stack: list[tuple[int, int]] = [(-1, -2)]  # (original indent, new indent)
    block: tuple[int, int, int | None] | None = (
        None  # owner indent, new indent, first content indent
    )
    for raw in text.replace("\r\n", "\n").split("\n"):
        line = raw.rstrip()
        stripped = line.lstrip(" \t")
        indent = len(line) - len(stripped)

        if block is not None:  # literal / folded block scalar content
            owner, new_owner, first = block
            if not stripped:
                out.append("")
                continue
            if indent > owner:
                first = indent if first is None else first
                block = (owner, new_owner, first)
                out.append(" " * (new_owner + 2 + max(0, indent - first)) + stripped)
                continue
            block = None

        if not stripped:
            if out and out[-1] != "":
                out.append("")  # at most one blank line in a row
            continue

        if stripped.startswith("#"):
            # A comment takes the indent of the block it is in, without changing it.
            level = [entry for entry in stack if entry[0] <= indent][-1]
            new_indent = level[1] if level[0] == indent else level[1] + 2
            out.append(" " * max(0, new_indent) + stripped)
            continue

        while stack[-1][0] > indent:
            stack.pop()
        if stack[-1][0] == indent:
            new_indent = stack[-1][1]
        else:
            new_indent = stack[-1][1] + 2
            stack.append((indent, new_indent))

        body = re.sub(r"^-[ \t]+", "- ", stripped)
        while re.match(r"^(- )+-[ \t]{2,}", body):  # nested "- - item"
            body = re.sub(r"^((?:- )+)-[ \t]+", r"\1- ", body)
        body = KEY_SPACING.sub(r"\1: ", body)
        out.append(" " * new_indent + body)
        if BLOCK_SCALAR.search(body):
            block = (indent, new_indent, None)

    while out and out[0] == "":
        out.pop(0)
    while out and out[-1] == "":
        out.pop()
    result = "\n".join(out) + "\n"

    try:
        after = yaml.safe_load(result)
    except yaml.YAMLError as exc:
        raise ApiError("format_changed", str(exc)) from exc
    if after != before:
        raise ApiError("format_changed")
    return result
