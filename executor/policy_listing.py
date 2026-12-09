"""Read installed policy declarations without importing packages or executing .pth files."""

import ast
from email.parser import HeaderParser
import json
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname


def _plugin_package(package):
    return package.startswith("lerobot_policy_") and package != "lerobot_policy_tinyvla"


def is_custom_policy(name, config):
    """Match registered LeRobot policy plugins, keeping TinyVLA on its worker path."""
    return name != "tinyvla" and _plugin_package(config.__module__.split(".", 1)[0])


def _source_paths(site):
    yield site
    # Legacy editable installs and literal .pth paths are data, never code.
    for pointer in [*site.glob("*.pth"), *site.glob("lerobot*.egg-link")]:
        try:
            for line in pointer.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith(("#", "import ", "import\t")):
                    yield site / line
        except (OSError, UnicodeError):
            continue


def _local_source(info):
    try:
        entry = json.loads((info / "direct_url.json").read_text(encoding="utf-8"))
        url = urlparse(entry.get("url", "")) if isinstance(entry, dict) else None
        if url and url.scheme == "file" and not url.netloc:
            return Path(url2pathname(url.path))
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    return None


def _plugin_roots(paths):
    for path in paths:
        for file in [*path.glob("lerobot_policy_*.dist-info/METADATA"), *path.glob("lerobot_policy_*.egg-info/PKG-INFO")]:
            try:
                with file.open(encoding="utf-8") as stream:
                    package = HeaderParser().parse(stream).get("Name", "")
            except (OSError, UnicodeError):
                continue
            # LeRobot imports distribution Name literally, including underscores.
            if not package.isidentifier() or not _plugin_package(package):
                continue
            for base in paths:
                yield base / package
            source = _local_source(file.parent)
            if source:
                yield source / package
                yield source / "src" / package


def _declarations(paths):
    for path in paths:
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except (OSError, ValueError, SyntaxError, UnicodeError):
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            for decorator in node.decorator_list:
                if (isinstance(decorator, ast.Call) and isinstance(decorator.func, ast.Attribute)
                        and isinstance(decorator.func.value, ast.Name)
                        and decorator.func.value.id == "PreTrainedConfig"
                        and decorator.func.attr == "register_subclass" and decorator.args
                        and isinstance(decorator.args[0], ast.Constant)
                        and isinstance(decorator.args[0].value, str) and decorator.args[0].value):
                    yield decorator.args[0].value


def _sites(prefix):
    prefix = Path(prefix)
    return [prefix / "Lib/site-packages", *sorted((prefix / "lib").glob("python*/site-packages"))]


def _plugin_names(prefix):
    roots = {root for site in _sites(prefix) for root in _plugin_roots(set(_source_paths(site)))}
    return set(_declarations(path for root in roots for path in root.rglob("configuration_*.py"))) - {"tinyvla"}


def _builtin_names(prefix):
    roots = set()
    for site in _sites(prefix):
        roots.update(path / "lerobot" for path in _source_paths(site))
        for info in site.glob("lerobot-*.dist-info"):
            if source := _local_source(info):
                roots.update((source / "src/lerobot", source / "lerobot"))
    builtins = _declarations(path for root in roots for path in (root / "policies").glob("*/configuration*.py"))
    return set(builtins)


def custom_policy_names_in_prefix(prefix):
    names = _plugin_names(prefix)
    return names - _builtin_names(prefix) if names else set()


def policy_names_in_prefix(prefix):
    return _builtin_names(prefix) | _plugin_names(prefix)
