#!/usr/bin/env python3
"""
render_puml — Render py2dataset's .puml diagrams to PNG or SVG.

Kept separate from py2dataset.py on purpose: dataset generation must not
depend on a Java install. This script only needs to run when you want images.

Usage:
    python render_puml.py [options]
    python render_puml.py --help    (lists every option)

PlantUML renders in batches, so one JVM handles many files.
"""

import argparse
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


def collect_puml(start: Path, summary_only: bool, detailed_only: bool) -> List[Path]:
    """Find .puml files under `start`, honouring the summary/detailed filters."""
    files = []
    for path in sorted(start.rglob("*.puml")):
        is_summary = path.name.endswith(".summary.puml")
        if summary_only and not is_summary:
            continue
        if detailed_only and is_summary:
            continue
        files.append(path)
    return files


def _mtime(path: Path) -> Optional[int]:
    """Modification time of `path` in nanoseconds, or None if it is absent."""
    return path.stat().st_mtime_ns if path.exists() else None


def _add_background(svg: Path) -> None:
    """Give an SVG a real white background.

    PlantUML sets the background only as a CSS style on the <svg> element.
    Viewers that ignore it show the diagram's black text on their own
    background - on a dark one, that looks like an empty image.
    """
    text = svg.read_text(encoding="utf-8")
    if '<rect id="background"' in text:
        return
    opening_end = text.find(">", text.find("<svg")) + 1
    rect = '<rect id="background" width="100%" height="100%" fill="#FFFFFF"/>'
    svg.write_text(text[:opening_end] + rect + text[opening_end:], encoding="utf-8")


def render(
    files: List[Path], java: str, jar: str, fmt: str, limit: int
) -> Dict[str, int]:
    """Render `files` in batches; returns {'ok': n, 'failed': n}.

    `fmt` is png, svg or auto. auto renders summary diagrams to PNG and
    detailed diagrams to SVG: a detailed diagram of a large module is taller
    than a PNG can be, and would be cut off at `limit` pixels.
    """
    if fmt == "auto":
        groups = {"png": [], "svg": []}
        for path in files:
            is_summary = path.name.endswith(".summary.puml")
            groups["png" if is_summary else "svg"].append(path)
    else:
        groups = {fmt: files}

    stats = {"ok": 0, "failed": 0}
    for fmt, group in groups.items():
        for index in range(0, len(group), BATCH_SIZE):
            batch = group[index : index + BATCH_SIZE]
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
                f"Rendering {index + 1}-{index + len(batch)} of {len(group)} to {fmt}"
            )
            outputs = [path.with_suffix(f".{fmt}") for path in batch]
            before = [_mtime(output) for output in outputs]
            result = subprocess.run(command, capture_output=True, text=True)
            if result.returncode != 0:
                # PlantUML reports per-file errors but keeps going; count outputs.
                message = (result.stdout + result.stderr).strip()
                if message:
                    logging.warning(message[:2000])
            # Written by this run, not merely present: a file left by an
            # earlier run must not count as a success.
            for path, output, old_mtime in zip(batch, outputs, before):
                if _mtime(output) not in (None, old_mtime):
                    stats["ok"] += 1
                    if fmt == "svg":
                        _add_background(output)
                else:
                    stats["failed"] += 1
                    logging.warning(f"No output produced for {path}")
    return stats


# (name, default, help). A bool default makes a flag; anything else takes a value.
CLI_OPTIONS = (
    ("start", "./datasets/", "Directory to scan for .puml files."),
    (
        "format",
        "auto",
        "auto, png or svg. auto renders summary diagrams to PNG and detailed "
        "diagrams to SVG, since a PNG is cut off at --limit pixels.",
    ),
    ("summary_only", False, "Render only *.summary.puml."),
    ("detailed_only", False, "Render only *.detailed.puml."),
    ("java", "", "java executable. Default: java on PATH, else a JRE under ~/tools."),
    ("jar", str(DEFAULT_JAR), "plantuml.jar."),
    (
        "limit",
        "65536",
        "PLANTUML_LIMIT_SIZE in pixels. Full diagrams of large modules are "
        "tens of thousands of pixels tall.",
    ),
    ("quiet", False, "Limit logging."),
)


def parse_args(argv: List[str]) -> Dict:
    """Parse CLI arguments. A path may span several words (unquoted spaces)."""
    parser = argparse.ArgumentParser(
        description="Render py2dataset's .puml diagrams to PNG or SVG.",
        allow_abbrev=False,
    )
    for name, default, help_text in CLI_OPTIONS:
        if isinstance(default, bool):
            parser.add_argument(f"--{name}", action="store_true", help=help_text)
        else:
            parser.add_argument(
                f"--{name}",
                nargs="+",
                default=[default],
                metavar="VALUE",
                help=f"{help_text} Default: {default}" if default else help_text,
            )
    return {
        name: " ".join(value).strip('"') if isinstance(value, list) else value
        for name, value in vars(parser.parse_args(argv[1:])).items()
    }


def main() -> None:
    params = parse_args(sys.argv)
    if params["quiet"]:
        logging.getLogger().setLevel(logging.WARNING)

    fmt = params["format"].lower().lstrip(".")
    if fmt not in ("auto", "png", "svg"):
        logging.error(f"--format must be auto, png or svg, got: {fmt}")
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

    files = collect_puml(start, params["summary_only"], params["detailed_only"])
    if not files:
        logging.warning(f"No .puml files found under {start}")
        sys.exit(0)

    logging.info(f"java: {java}")
    logging.info(f"jar:  {jar}")
    stats = render(files, java, jar, fmt, int(params["limit"]))
    logging.info(f"Rendered {stats['ok']} diagrams ({stats['failed']} failed)")
    sys.exit(1 if stats["failed"] else 0)


if __name__ == "__main__":
    main()
