"""Check the licences of everything that ``pip install pytorch-testing-suite`` brings along.

Run it in an environment in which the suite is installed::

    python scripts/check_licenses.py

It follows the dependencies from the package itself, so other packages in the environment do not
matter. The exit code is 1 if a licence is unknown or not on the list. This is a reminder to look,
not legal advice.
"""

from __future__ import annotations

import re
import sys
from importlib import metadata

from packaging.requirements import Requirement

ROOT = "pytorch-testing-suite"

# Licences that let anyone use, change and pass on the software if the notice is kept.
PERMISSIVE = {
    "0BSD",
    "Apache-2.0",
    "Apache-2.0 WITH LLVM-exception",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "BSL-1.0",
    "CC0-1.0",
    "ISC",
    "MIT",
    "PSF-2.0",
    "Python-2.0",
    "Zlib",
}

# These only say "BSD" or nothing. Their licence files hold the text with three clauses.
KNOWN = {"jinja2": "BSD-3-Clause", "mpmath": "BSD-3-Clause", "sympy": "BSD-3-Clause"}

FREE_TEXT = {
    "Apache Software License": "Apache-2.0",
    "Apache 2.0": "Apache-2.0",
    "MIT License": "MIT",
    "Python Software Foundation License": "PSF-2.0",
}


def normal(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def dependencies(root: str) -> list[str]:
    """All installed packages that ``root`` needs, directly or through others."""
    found: set[str] = set()
    waiting: list[tuple[str, frozenset[str]]] = [(root, frozenset())]
    seen: set[tuple[str, frozenset[str]]] = set()
    while waiting:
        name, extras = waiting.pop()
        if (name, extras) in seen:
            continue
        seen.add((name, extras))
        try:
            requirements = metadata.requires(name) or []
        except metadata.PackageNotFoundError:
            print(f"warning: {name} is needed but not installed", file=sys.stderr)
            continue
        if name != normal(root):
            found.add(name)
        for text in requirements:
            requirement = Requirement(text)
            marker = requirement.marker
            wanted = [{"extra": extra} for extra in extras] or [{"extra": ""}]
            if marker is None or any(marker.evaluate(extra) for extra in wanted):
                waiting.append((normal(requirement.name), frozenset(requirement.extras)))
    return sorted(found)


def license_of(name: str) -> str:
    """The licence as an SPDX expression, or the free text that the package gives."""
    if name in KNOWN:
        return KNOWN[name]
    data = metadata.metadata(name)
    if "License-Expression" in data:
        return data["License-Expression"]
    for classifier in data.get_all("Classifier") or []:
        if classifier.startswith("License ::"):
            text = classifier.split(" :: ")[-1]
            if text in FREE_TEXT:
                return FREE_TEXT[text]
    free_text = data["License"] if "License" in data else ""  # noqa: SIM401 - it has no get()
    text = free_text.strip().splitlines()
    first = text[0] if text else "unknown"
    return FREE_TEXT.get(first, first)


def is_permissive(expression: str) -> bool:
    """True if every part of the expression is on the list. OR counts like AND, to be strict."""
    parts = re.split(r"\s+(?:AND|OR)\s+", expression.replace("(", "").replace(")", ""))
    return all(part.strip() in PERMISSIVE for part in parts)


def is_nvidia(name: str, license_text: str) -> bool:
    return name.startswith(("nvidia-", "cuda-")) or "nvidia" in license_text.lower()


def main() -> int:
    unclear = 0
    for name in dependencies(ROOT):
        license_text = license_of(name)
        if is_permissive(license_text):
            verdict = "ok"
        elif is_nvidia(name, license_text):
            verdict = "NVIDIA's own terms: read them before you pass it on"
        else:
            verdict = "LOOK AT THIS"
            unclear += 1
        print(f"{name:<24} {license_text[:58]:<60} {verdict}")
    return 1 if unclear else 0


if __name__ == "__main__":
    sys.exit(main())
