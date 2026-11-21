"""Load and sample the synth3d YAML subset without Blender or PyYAML."""

import json
import math
from pathlib import Path
import random
import re
import warnings


MODELS = ("x500", "cf2", "mavic", "fpv", "hex")
PATHS = ("free", "pass_behind_tree", "pass_behind_house", "cross", "exit_return")
DISTRACTORS = ("bird", "aircraft", "insect")

DEFAULT_PRESET = Path(__file__).with_name("presets") / "demo3d.yaml"


def _split(text, separator):
    """Split outside quotes/brackets and discard an unquoted YAML comment."""
    parts = []
    start, depth, quote, escaped = 0, 0, None, False
    for i, ch in enumerate(text):
        if quote:
            if ch == quote and not escaped:
                quote = None
            escaped = ch == "\\" and quote == '"' and not escaped
        elif ch in "\"'" and (i == 0 or text[i - 1] in " :,[{"):
            quote = ch
        elif ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
        elif ch == "#" and (i == 0 or text[i - 1].isspace()):
            text = text[:i]
            break
        elif ch == separator and depth == 0:
            parts.append(text[start:i].strip())
            start = i + 1
    if depth or quote:
        raise ValueError(f"Unclosed brackets or quote in {text!r}")
    return parts + [text[start:].strip()]


def _pair(text):
    key, separator, value = text.partition(":")
    if not separator or not re.fullmatch(r"[a-zA-Z_][a-zA-Z_0-9]*", key.strip()):
        raise ValueError(f"Expected a key and colon in {text!r}")
    return key.strip(), value.strip()


def _value(text):
    text = _split(text, None)[0]
    if text[:1] in ("[", "{"):
        is_list = text[0] == "["
        parts = _split(text[1:-1], ",") if text[1:-1].strip() else []
        if is_list:
            return [_value(part) for part in parts]
        result = {}
        for part in parts:
            key, value = _pair(part)
            if key in result:
                raise ValueError(f"Duplicate key {key!r}")
            result[key] = _value(value)
        return result
    if text.startswith('"'):
        return json.loads(text)
    if text.startswith("'"):
        return text[1:-1].replace("''", "'")
    if text.lower() in ("", "null", "~"):
        return None
    if text.lower() in ("true", "false"):
        return text.lower() == "true"
    if re.fullmatch(r"[+-]?\d+", text):
        return int(text)
    try:
        return float(text)
    except ValueError:
        return text


def _read_yaml(path):
    """Read indented mappings, scalar block lists, and inline lists/maps."""
    lines = []
    for number, raw in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        try:
            value = _split(raw, None)[0]
        except ValueError as exc:
            raise ValueError(f"{path}:{number}: {exc}") from exc
        if value:
            lines.append((len(raw) - len(raw.lstrip()), value, number))

    def block(i, indent):
        is_list = lines[i][1].startswith("- ")
        result = [] if is_list else {}
        while i < len(lines) and lines[i][0] >= indent:
            offset, text, number = lines[i]
            if offset != indent or text.startswith("- ") != is_list:
                raise ValueError(f"{path}:{number}: Unexpected indentation or list entry")
            i += 1
            if is_list:
                result.append(_value(text[2:]))
                continue
            key, value = _pair(text)
            if key in result:
                raise ValueError(f"{path}:{number}: Duplicate key {key!r}")
            if not value and i < len(lines) and lines[i][0] > indent:
                result[key], i = block(i, lines[i][0])
            else:
                result[key] = _value(value)
        return result, i

    if not lines:
        return {}
    if lines[0][0]:
        raise ValueError(f"{path}: Top-level keys must be unindented")
    result, _ = block(0, 0)
    if not isinstance(result, dict):
        raise ValueError(f"{path}: Expected a mapping")
    return result


# Numeric rules are type and inclusive limits. A pair is always a range.
SCHEMA = {
    "assets_root": str, "camera": str, "model": MODELS, "path_mode": PATHS,
    "n_drones": (int, 1, 8), "seconds": (float, .001, None), "fps": (int, 1, 32767),
    "width": (int, 4, 16384), "height": (int, 4, 16384), "samples": (int, 1, 4096),
    "engine": ("EEVEE", "CYCLES"),
    "wingspan_m": (float, .001, None), "size_px": (float, 1, None),
    "distance_m": (float, .1, None), "speed_mps": (float, 0, None),
    "distractors": DISTRACTORS,
}


class Preset(dict):
    """A flat mapping with the legacy recipe reader's section lookup."""

    def __missing__(self, key):
        prefixes = {"drone": ("model", "n_drones", "wingspan_m", "distance_m", "speed_mps", "path_mode"),
                    "clip": ("seconds", "fps", "width", "height"), "render": ("engine", "samples")}
        if key not in prefixes:
            raise KeyError(key)
        return {name: self[name] for name in prefixes[key]}


def _legacy_override(key, value):
    section, separator, field = key.partition(".")
    if not separator:
        return key, value
    groups = {"drone": ("model", "n_drones", "wingspan_m", "distance_m", "speed_mps", "path_mode"),
              "clip": ("seconds", "fps", "width", "height"), "render": ("engine", "samples")}
    fixed_scene = {"sky": ("hdri", "strength", "rotation"),
                   "trees": ("count", "distance_m", "model", "scale"),
                   "camera": ("fov_deg", "height_m", "shake", "pitch")}
    if field in fixed_scene.get(section, ()):
        return None, None
    if field not in groups.get(section, ()):
        return key, value
    if key == "drone.path_mode":
        def name(choice):
            return "pass_behind_tree" if choice == "pass_behind" else choice

        if isinstance(value, dict):
            value = {name(mode): weight for mode, weight in value.items()}
        elif isinstance(value, list):
            value = [name(mode) for mode in value]
        else:
            value = name(value)
    return field, value


def _validate(key, value):
    rule = SCHEMA[key]
    if key == "distractors":
        values = value.keys() if isinstance(value, dict) else value
        if not isinstance(value, (dict, list)) or any(v not in rule for v in values):
            raise ValueError(f"distractors choices must be in {', '.join(rule)}")
        if isinstance(value, dict) and any(type(p) not in (int, float) or not 0 <= p <= 1
                                           for p in value.values()):
            raise ValueError("distractor probabilities must be within [0, 1]")
    elif rule is str:
        if not (key == "assets_root" and value is None) and (not isinstance(value, str) or not value):
            raise ValueError(f"{key} must be a non-empty string")
    elif isinstance(rule[0], str):
        choices = list(value) if isinstance(value, (list, dict)) else [value]
        if not choices or any(choice not in rule for choice in choices):
            raise ValueError(f"{key} choices must be in {', '.join(rule)}")
        if isinstance(value, dict):
            weights = list(value.values())
            if any(type(w) not in (int, float) or not math.isfinite(w) or w < 0 for w in weights):
                raise ValueError(f"{key} weights must be finite non-negative numbers")
            if not 0 < sum(weights) < math.inf:
                raise ValueError(f"{key} weights must have a positive finite sum")
    elif value is not None or key not in ("distance_m", "size_px"):
        values = value if isinstance(value, list) else [value]
        kind, low, high = rule
        if isinstance(value, list) and len(value) != 2:
            raise ValueError(f"{key} range must be [min,max]")
        for item in values:
            if (type(item) not in ((int,) if kind is int else (int, float)) or not math.isfinite(item)
                    or item < low or (high is not None and item > high)):
                raise ValueError(f"{key} expects {kind.__name__} values within [{low}, {high}], got {item!r}")
            if key in ("width", "height") and item % 2:
                raise ValueError(f"{key} must be even for yuv420p")
        if len(values) == 2 and values[0] > values[1]:
            raise ValueError(f"{key} range must be ordered")


def load_preset(path=DEFAULT_PRESET, overrides=()):
    """Layer the user's flat preset and ordered key=value overrides over defaults."""
    values = _read_yaml(DEFAULT_PRESET)
    if Path(path).resolve() != DEFAULT_PRESET.resolve():
        values.update(_read_yaml(path))
    ignored = []
    for override in overrides:
        key, sep, value = override.partition("=")
        if not sep:
            raise ValueError(f"Expected key=value, got {override!r}")
        field, parsed = _legacy_override(key.strip(), _value(value))
        if field is None:
            ignored.append(key.strip())
        else:
            values[field] = parsed
    for key, value in values.items():
        if key not in SCHEMA:
            raise ValueError(f"Unknown preset key {key!r}")
        _validate(key, value)
    if values["size_px"] is None and values["distance_m"] is None:
        raise ValueError("Set size_px or distance_m")
    if ignored:
        warnings.warn(f"The fixed village uses its built-in settings for {', '.join(ignored)}", stacklevel=2)
    return Preset(values)


def sample_preset(preset, seed):
    rng = random.Random(seed)
    settings = {}
    for key, value in preset.items():
        rule = SCHEMA[key]
        if key == "distractors":
            settings[key] = ([kind for kind, p in value.items() if rng.random() < p]
                             if isinstance(value, dict) else list(value))
        elif isinstance(value, dict):
            settings[key] = rng.choices(list(value), weights=list(value.values()))[0]
        elif not isinstance(value, list):
            settings[key] = value
        elif rule[0] is int:
            step = 2 if key in ("width", "height") else 1
            settings[key] = rng.randrange(value[0], value[1] + 1, step)
        elif rule[0] is float:
            settings[key] = rng.uniform(*value)
        else:
            settings[key] = rng.choice(value)
    if settings["path_mode"] == "cross":
        settings["n_drones"] = max(2, settings["n_drones"])
    return settings
