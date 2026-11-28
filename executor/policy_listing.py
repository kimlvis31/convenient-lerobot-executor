"""Discover installed configuration names by reading files, without importing models."""

import ast
import json
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname


def policy_names_in_prefix(prefix):
    prefix = Path(prefix)
    sites = [prefix / "Lib/site-packages", *sorted((prefix / "lib").glob("python*/site-packages"))]
    roots = set()
    for site in sites:
        roots.add(site / "lerobot")
        for pointer in site.glob("lerobot-*.dist-info/direct_url.json"):
            try:
                entry = json.loads(pointer.read_text(encoding="utf-8"))
                url = urlparse(entry.get("url", ""))
                if url.scheme == "file" and not url.netloc:
                    source = Path(url2pathname(url.path))
                    roots.update((source / "src/lerobot", source / "lerobot"))
            except (OSError, ValueError, TypeError):
                continue
        # Legacy editable installs and literal .pth paths are data, never code.
        for pointer in [*site.glob("*.pth"), *site.glob("lerobot.egg-link")]:
            try:
                for line in pointer.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if line and not line.startswith(("#", "import ", "import\t")):
                        roots.add((site / line) / "lerobot")
            except (OSError, UnicodeError):
                continue
    names = set()
    for root in roots:
        for path in (root / "policies").glob("*/configuration*.py"):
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
                            and isinstance(decorator.args[0].value, str)):
                        names.add(decorator.args[0].value)
    return names
