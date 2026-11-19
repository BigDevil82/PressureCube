"""Format and read the workspace's editable parameter tables."""

import re

from jsonschema import ValidationError

from src.app.chat_jobs import FIELDS, LOAD_CASES, SETTING_LABELS
from src.app.design_chat import DRAFT_FIELDS, SECTION_KEYS, WINDOW_KEYS

MODEL_LABELS = {
    "L": "舱长 (m)",
    "W": "舱宽 (m)",
    "H": "舱高 (m)",
    "beam_spacing": "主梁间距 (m)",
    "support_beam_max_spacing": "支撑梁最大间距 (m)",
    "add_brace": "支撑梁",
    "front_spans": "前窗跨",
    "back_spans": "后窗跨",
    "right_spans": "右端窗跨",
    "frame_idx": "框架梁",
    "main_idx": "主梁",
    "sec_idx": "次梁",
    "brace_idx": "支撑梁截面",
}
CHOICES = {
    "add_brace": {True: "添加", False: "不添加"},
    "load_case": LOAD_CASES,
    "eval_mode": {"surrogate": "代理模型", "fea": "有限元"},
}
LOAD_ALIASES = dict(zip(("恒载", "活载", "内压", "强度组合", "使用组合"), LOAD_CASES))


def display_value(key, value, catalog):
    if key in CHOICES:
        return CHOICES[key][value]
    if key in SECTION_KEYS:
        return f"{value}: {catalog[key][value]}"
    if key in WINDOW_KEYS:
        return "、".join(str(i + 1) for i in value) or "无"
    if key == "group_counts":
        return " / ".join(map(str, value))
    return str(value)


def model_rows(draft, catalog):
    return [
        {
            "参数": label,
            "值": display_value(key, draft[key], catalog),
            "选项": [f"{i}: {name}" for i, name in enumerate(catalog[key])]
            if key in SECTION_KEYS
            else list(CHOICES.get(key, {}).values()),
        }
        for key, label in MODEL_LABELS.items()
    ]


def calculation_rows(job):
    return [
        {
            "参数": SETTING_LABELS[key],
            "值": display_value(key, value, {}),
            "选项": list(CHOICES.get(key, {}).values()),
        }
        for key, value in job["settings"].items()
    ]


def parse_value(key, raw, schema, catalog):
    value = (raw or "").strip()
    if key == "load_case" and value in LOAD_ALIASES:
        return LOAD_ALIASES[value]
    if key in CHOICES:
        choices = CHOICES[key]
        for code, name in choices.items():
            if value in (name, str(code)):
                return code
        raise ValueError("可选值：" + "、".join(choices.values()))
    if key in SECTION_KEYS:
        index = value.split(":", 1)[0].strip()
        if index.isdecimal():
            return int(index)
        matches = [i for i, name in enumerate(catalog[key]) if name == value]
        if len(matches) == 1:
            return matches[0]
        raise ValueError("请输入截面编号，或填写截面库中唯一的完整名称。")
    if key in WINDOW_KEYS and value in ("", "无"):
        return []
    try:
        if key in WINDOW_KEYS or key == "group_counts":
            return [int(x) for x in re.split(r"[,，、/\s]+", value)]
        return int(value) if schema.get("type") == "integer" else float(value)
    except ValueError:
        if key in WINDOW_KEYS:
            raise ValueError("请输入跨号，多个跨号用顿号分隔，例如 2、4。") from None
        if key == "group_counts":
            raise ValueError("请按顺序填写四个组数，例如 1 / 2 / 2 / 2。") from None
        raise ValueError("请输入数字。") from None


def edited_patch(fields, labels, values, edits, catalog):
    keys = list(labels)
    patch = {}
    for index, value in edits.items():
        key = keys[int(index)]
        if value == display_value(key, values[key], catalog):
            continue
        try:
            patch[key] = parse_value(key, value, fields[key], catalog)
        except ValueError as exc:
            raise ValueError(f"{labels[key]}：{exc}") from None
    return patch


def model_patch(draft, edits, catalog):
    return edited_patch(DRAFT_FIELDS, MODEL_LABELS, draft, edits, catalog)


def calculation_patch(job, edits):
    settings = job["settings"]
    labels = {key: SETTING_LABELS[key] for key in settings}
    return edited_patch(FIELDS[job["kind"]], labels, settings, edits, {})


def validation_message(exc: ValidationError):
    key = next(iter(exc.path), "")
    label = MODEL_LABELS.get(key, SETTING_LABELS.get(key, "参数"))
    if (
        exc.validator in ("minimum", "maximum")
        and "minimum" in exc.schema
        and "maximum" in exc.schema
    ):
        return f"{label}：请输入 {exc.schema['minimum']} 至 {exc.schema['maximum']} 范围内的值。"
    return f"{label}不符合要求的格式或范围。"
