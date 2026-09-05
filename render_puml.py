#!/usr/bin/env python3
"""
render_puml — Render py2dataset's .puml diagrams to PNG or SVG.

Kept separate from py2dataset.py on purpose: dataset generation must not
depend on a Java install. This script only needs to run when you want images.

Usage:
    python render_puml.py [options]

Optional arguments:
    --start <path>      Directory to scan for .puml files. Default: ./dataset/.
    --format <fmt>      png or svg. Default: svg (smaller, scales, text is
                        selectable; large activity diagrams exceed PNG limits).
    --summary_only      Render only *.summary.puml. Default: False.
    --full_only         Render only the full *.puml. Default: False.
    --java <path>       java executable. Default: java on PATH, else the
                        bundled Temurin JRE under ~/tools.
    --jar <path>        plantuml.jar. Default: ~/tools/plantuml.jar.
    --limit <px>        PLANTUML_LIMIT_SIZE. Default: 65536. Full diagrams of
                        large modules are tens of thousands of pixels tall.
    --quiet             Limit logging. Default: False.
    --help, -h          Show this help and exit.

PlantUML renders in batches, so one JVM handles many files.
"""

import os
import shutil
import subprocess
import sys
import logging
from pathlib import Path
from typing import Dict, List, Optional

DEFAULT_TOOLS = Path.home() / "tools"
DEFAULT_JAR = DEFAULT_TOOLS / "plantuml.jar"
BATCH_SIZE = 40  # files per JVM invocation

logging.basicConfig(level=logging.INFO, format="%(message)s")


def find_java(explicit: str = "") -> Optional[str]:
    """Locate a java executable: explicit path, then PATH, then bundled JRE."""
    if explicit:
        return explicit if Path(explicit).is_file() else None
    on_path = shutil.which("java")
    if on_path:
        return on_path
    bundled = sorted(DEFAULT_TOOLS.glob("*/bin/java.exe")) + sorted(
        DEFAULT_TOOLS.glob("*/bin/java")
    )
    return str(bundled[0]) if bundled else None


def collect_puml(start: Path, summary_only: bool, full_only: bool) -> List[Path]:
    """Find .puml files under `start`, honouring the summary/full filters."""
    files = []
    for path in sorted(start.rglob("*.puml")):
        is_summary = path.name.endswith(".summary.puml")
        if summary_only and not is_summary:
            continue
        if full_only and is_summary:
            continue
        files.append(path)
    return files


def render(
    files: List[Path], java: str, jar: str, fmt: str, limit: int
) -> Dict[str, int]:
    """Render `files` in batches; returns {'ok': n, 'failed': n}."""
    stats = {"ok": 0, "failed": 0}
    for index in range(0, len(files), BATCH_SIZE):
        batch = files[index : index + BATCH_SIZE]
        command = [
            java,
            f"-DPLANTUML_LIMIT_SIZE={limit}",
            "-Xmx2g",
            "-jar",
            jar,
            f"-t{fmt}",
            *[str(path) for path in batch],
        ]
        logging.info(
            f"Rendering {index + 1}-{index + len(batch)} of {len(files)} to {fmt}"
        )
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode != 0:
            # PlantUML reports per-file errors but keeps going; count outputs.
            message = (result.stdout + result.stderr).strip()
            if message:
                logging.warning(message[:2000])
        for path in batch:
            if path.with_suffix(f".{fmt}").exists():
                stats["ok"] += 1
            else:
                stats["failed"] += 1
                logging.warning(f"No output produced for {path}")
    return stats


def parse_args(argv: List[str]) -> Dict:
    """Parse CLI arguments (same --flag / --arg value / --arg=value forms as py2dataset)."""
    params: Dict = {
        "start": "./dataset/",
        "format": "svg",
        "java": "",
        "jar": str(DEFAULT_JAR),
        "limit": "65536",
        "summary_only": False,
        "full_only": False,
        "quiet": False,
    }
    arg_string = " ".join(argv[1:])
    for arg in list(params.keys()):
        eq_token = f"--{arg}="
        if eq_token in arg_string:
            value = arg_string.split(eq_token, 1)[1].split(" --", 1)[0].strip('"')
            params[arg] = (
                value.lower() in ("true", "1", "yes", "t", "y")
                if isinstance(params[arg], bool)
                else value
            )
            continue
        space_token = f"--{arg} "
        if space_token in arg_string:
            if isinstance(params[arg], bool):
                params[arg] = True
            else:
                params[arg] = (
                    arg_string.split(space_token, 1)[1].split(" --", 1)[0].strip('"')
                )
        elif arg_string.endswith(f"--{arg}") or f" --{arg} " in f" {arg_string} ":
            if isinstance(params[arg], bool):
                params[arg] = True
    return params


def main() -> None:
    if "-h" in sys.argv or "--help" in sys.argv:
        print(__doc__)
        sys.exit(0)

    params = parse_args(sys.argv)
    if params["quiet"]:
        logging.getLogger().setLevel(logging.WARNING)

    fmt = params["format"].lower().lstrip(".")
    if fmt not in ("png", "svg"):
        logging.error(f"--format must be png or svg, got: {fmt}")
        sys.exit(1)

    java = find_java(params["java"])
    if not java:
        logging.error(
            "No java found. Install a JRE, or pass --java <path>.\n"
            "  Portable option: unzip Temurin from https://adoptium.net into "
            f"{DEFAULT_TOOLS}"
        )
        sys.exit(1)

    jar = params["jar"]
    if not Path(jar).is_file():
        logging.error(
            f"plantuml.jar not found at: {jar}\n"
            "  Download it from https://github.com/plantuml/plantuml/releases "
            "or pass --jar <path>."
        )
        sys.exit(1)

    start = Path(params["start"])
    if not start.is_dir():
        logging.error(f"Not a directory: {start}")
        sys.exit(1)

    files = collect_puml(start, params["summary_only"], params["full_only"])
    if not files:
        logging.warning(f"No .puml files found under {start}")
        sys.exit(0)

    logging.info(f"java: {java}")
    logging.info(f"jar:  {jar}")
    stats = render(files, java, jar, fmt, int(params["limit"]))
    logging.info(f"Rendered {stats['ok']} diagrams ({stats['failed']} failed) to {fmt}")
    sys.exit(1 if stats["failed"] else 0)


if __name__ == "__main__":
    main()
