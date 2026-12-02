#!/usr/bin/env python3
"""
consolidate_outputs - Fold a py2dataset output tree into one JSONL per library.

py2dataset writes one record set per source file: <name>.py.details.yaml (the
structured AST facts), <name>.py.instruct.json (question/answer rows, including
the model-written documentation) and the graph/diagram renders. Across a corpus
such as algs/ that is tens of thousands of small files, and most of the bytes
are PNG and HTML views. This script keeps the data and leaves the views behind:
one gzip-compressed JSONL per library, one record per analysed source file.

Record schema (one JSON object per line):
    library, path, sha1, source, code, doc, dependencies, constants,
    functions: [{name, inputs, defaults, returns, calls, call_inputs,
                 variables, decorators, annotations, docstring, purpose,
                 code}],
    classes:   [{name, bases, attributes, variables, decorators, annotations,
                 docstring, code, methods: [<function record>]}],
    call_graph: {nodes, edges: [{source, target, target_inputs, target_returns}]},
    logic_flow: [{title, flow}]   (the summary diagram's flow; 3.2+ outputs)
    summary_puml   (only when a sibling .summary.puml exists - v3 outputs)

`doc` is the file_purpose answer: file_info.purpose when the details file
carries it, else the matching row of the .instruct.json. Older outputs stored
list fields as their repr strings; those are parsed back into lists.

Recovery. Versions before 3.0 wrote YAML in the Windows locale encoding, so a
details file is either cp1252 (decoded as such) or, when the source held a
character outside cp1252, cut off mid-write. The .instruct.json beside it was
written ASCII-safe by json.dump, so its code and documentation survive; the
structure is then re-derived with py2dataset's own AST analysis. `source`
records which path produced each record:
    details              parsed from <name>.py.details.yaml
    instruct+reanalysis  code and doc from .instruct.json, structure re-derived
    instruct             code and doc only (source did not parse, e.g. Python 2)

Usage:
    python consolidate_outputs.py [options]
    python consolidate_outputs.py --help    (lists every option)
"""

import argparse
import ast
import gzip
import hashlib
import json
import logging
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

# libyaml is several times faster than the pure-Python loader and the corpus
# is gigabytes of YAML; fall back silently when the binding is absent.
YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)

DEFAULT_PURPOSE_PREFIX = "I) Describe the Purpose"
MEMBER_FIELDS = (
    "inputs",
    "defaults",
    "returns",
    "calls",
    "call_inputs",
    "variables",
    "decorators",
    "annotations",
    "docstring",
    "purpose",
    "code",
)
COUNTERS = (
    "files",
    "records",
    "from_details",
    "recovered_reanalyzed",
    "recovered_code_only",
    "with_doc",
    "functions",
    "methods",
    "classes",
    "code_bytes",
    "doc_chars",
    "output_bytes",
)

logging.basicConfig(level=logging.INFO, format="%(message)s")


# ============================================================
# Field normalisation
# ============================================================


def as_list(value: Any) -> List:
    """Return `value` as a list, parsing the repr strings older outputs stored."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("[") and text.endswith("]"):
            try:
                parsed = ast.literal_eval(text)
                if isinstance(parsed, (list, tuple)):
                    return list(parsed)
            except (ValueError, SyntaxError):
                pass
        return [text] if text else []
    return [value]


def as_dict(value: Any) -> Dict:
    """Return `value` as a dict, parsing the repr strings older outputs stored."""
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value.strip().startswith("{"):
        try:
            parsed = ast.literal_eval(value.strip())
            if isinstance(parsed, dict):
                return parsed
        except (ValueError, SyntaxError):
            pass
    return {}


def as_text(value: Any) -> str:
    return value if isinstance(value, str) else ("" if value is None else str(value))


def member_record(name: str, prefix: str, info: Dict) -> Dict:
    """Normalise a function/method/class detail dict into the record schema."""
    record: Dict[str, Any] = {"name": name}
    for field in MEMBER_FIELDS:
        value = info.get(f"{prefix}_{field}")
        if field == "call_inputs":
            record[field] = as_dict(value)
        elif field == "purpose":  # {aspect: model-written text} from --detailed
            record[field] = value if isinstance(value, dict) else {}
        elif field in ("docstring", "code"):
            record[field] = as_text(value)
        else:
            record[field] = as_list(value)
    return record


def class_record(name: str, info: Dict) -> Dict:
    """Class record: class-level fields plus one member record per method."""
    record = member_record(name, "class", info)
    for field in ("inputs", "defaults"):  # meaningless for a class body
        record.pop(field, None)
    record["bases"] = as_list(info.get("class_inheritance"))
    record["attributes"] = as_list(info.get("class_attributes"))
    record["methods"] = [
        member_record(key[len("class_method_") :], "method", method_info)
        for key, method_info in info.items()
        if key.startswith("class_method_") and isinstance(method_info, dict)
    ]
    return record


# ============================================================
# Loading and recovery
# ============================================================


def load_details(path: Path) -> Dict:
    """Parse a details.yaml, accepting the cp1252 encoding older versions wrote."""
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")
    details = yaml.load(text, Loader=YAML_LOADER)
    if not isinstance(details, dict) or "file_info" not in details:
        raise ValueError("no file_info mapping")
    return details


def read_instruct(instruct_path: Path) -> List[Dict]:
    if not instruct_path.is_file():
        return []
    try:
        rows = json.loads(instruct_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(rows, list):
        return []
    return [row for row in rows if isinstance(row, dict)]


def find_doc(file_info: Dict, rows: List[Dict], purpose_prefix: str) -> str:
    """The file_purpose answer: from file_info when present, else the instruct row."""
    doc = file_info.get("purpose")
    if isinstance(doc, str) and doc.strip():
        return doc.strip()
    for row in rows:
        if as_text(row.get("instruction")).startswith(purpose_prefix):
            return as_text(row.get("output")).strip()
    return ""


def strip_fence(text: str) -> str:
    """Undo the ```python fence the instruct rows wrap their input in."""
    if text.startswith("```"):
        newline = text.find("\n")
        text = text[newline + 1 :] if newline != -1 else ""
        if text.endswith("\n```"):
            text = text[: -len("\n```")]
        elif text.endswith("```"):
            text = text[: -len("```")]
    return text


_ANALYZER: Any = None


def _analyzer() -> Any:
    """py2dataset's own AST analysis, imported lazily (it pulls in matplotlib)."""
    global _ANALYZER
    if _ANALYZER is None:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        try:
            import py2dataset

            _ANALYZER = py2dataset
        except Exception:
            _ANALYZER = False
    return _ANALYZER or None


def reanalyze(code: str) -> Optional[Dict]:
    """Re-derive functions, classes and the call graph from source with py2dataset."""
    module = _analyzer()
    if module is None:
        return None
    try:
        tree = ast.parse(code)
        visitor = module.CodeVisitor(code, tree)
        visitor.analyze()
        graph = module.code_graph(
            visitor.file_info["file_summary"],
            module.CallResolver(
                visitor.functions, visitor.classes, visitor.assigned_calls
            ),
        )
    except Exception:  # Python 2 syntax, or anything else the analyser rejects
        return None
    return {
        "file_info": {
            "file_dependencies": visitor.file_info["file_dependencies"],
            "file_constants": visitor.file_info["file_constants"],
            "entire_code_graph": graph,
        },
        "functions": visitor.functions,
        "classes": visitor.classes,
    }


def recover_from_instruct(
    rows: List[Dict], purpose_prefix: str
) -> Tuple[Optional[Dict], str]:
    """Rebuild a details-shaped dict from the instruct rows. Returns (details, source)."""
    # File-level rows carry the whole file as their input; function and method
    # rows carry a fragment of it, so the longest input is the file.
    longest = max((as_text(row.get("input")) for row in rows), key=len, default="")
    code = strip_fence(longest)
    if not code.strip():
        return None, ""
    details = reanalyze(code)
    source = "instruct+reanalysis" if details else "instruct"
    details = details or {"file_info": {}, "functions": {}, "classes": {}}
    details["file_info"]["file_code"] = code
    details["file_info"]["purpose"] = find_doc({}, rows, purpose_prefix)
    return details, source


# ============================================================
# Per-library worker
# ============================================================


def build_record(
    library: str, rel_path: str, details: Dict, doc: str, source: str
) -> Dict:
    file_info = details.get("file_info") or {}
    code = as_text(file_info.get("file_code"))
    graph = file_info.get("entire_code_graph") or {}
    return {
        "library": library,
        "path": rel_path,
        "sha1": hashlib.sha1(code.encode("utf-8")).hexdigest(),
        "source": source,
        "code": code,
        "doc": doc,
        "dependencies": as_list(file_info.get("file_dependencies")),
        "constants": as_list(file_info.get("file_constants")),
        "functions": [
            member_record(name, "function", info)
            for name, info in (details.get("functions") or {}).items()
            if isinstance(info, dict)
        ],
        "classes": [
            class_record(name, info)
            for name, info in (details.get("classes") or {}).items()
            if isinstance(info, dict)
        ],
        "call_graph": {
            "nodes": list(graph.get("nodes") or []),
            "edges": list(graph.get("edges") or []),
        },
        "logic_flow": list(file_info.get("logic_flow") or []),
    }


def consolidate_library(
    root: str, library: str, output_dir: str, purpose_prefix: str
) -> Dict:
    """Write <library>.jsonl.gz from every *.details.yaml in root/library/data."""
    started = time.time()
    lib_dir = Path(root) / library / "data"
    out_path = Path(output_dir) / f"{library}.jsonl.gz"
    stats: Dict[str, Any] = {"library": library, "output": out_path.name}
    stats.update({key: 0 for key in COUNTERS})
    stats["failures"] = []
    details_files = sorted(lib_dir.rglob("*.details.yaml"))
    stats["files"] = len(details_files)

    with gzip.open(out_path, "wt", encoding="utf-8", compresslevel=6) as out:
        for details_path in details_files:
            source_name = details_path.name[: -len(".details.yaml")]  # foo.py
            rel_path = (
                (details_path.parent / source_name).relative_to(lib_dir).as_posix()
            )
            instruct_path = details_path.with_name(f"{source_name}.instruct.json")
            rows: List[Dict] = []
            source = "details"
            try:
                details = load_details(details_path)
            except Exception as e:
                rows = read_instruct(instruct_path)
                details, source = recover_from_instruct(rows, purpose_prefix)
                if details is None:
                    stats["failures"].append(
                        {"path": rel_path, "error": str(e).splitlines()[0][:200]}
                    )
                    continue

            file_info = details.get("file_info") or {}
            if not str(file_info.get("purpose") or "").strip() and not rows:
                rows = read_instruct(instruct_path)
            doc = find_doc(file_info, rows, purpose_prefix)
            record = build_record(library, rel_path, details, doc, source)
            summary_puml = details_path.with_name(f"{source_name}.summary.puml")
            if summary_puml.is_file():
                record["summary_puml"] = summary_puml.read_text(encoding="utf-8")

            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            stats["records"] += 1
            stats[
                {
                    "details": "from_details",
                    "instruct+reanalysis": "recovered_reanalyzed",
                    "instruct": "recovered_code_only",
                }[source]
            ] += 1
            stats["with_doc"] += bool(doc)
            stats["functions"] += len(record["functions"])
            stats["classes"] += len(record["classes"])
            stats["methods"] += sum(len(c["methods"]) for c in record["classes"])
            stats["code_bytes"] += len(record["code"].encode("utf-8"))
            stats["doc_chars"] += len(doc)

    stats["output_bytes"] = out_path.stat().st_size
    stats["seconds"] = round(time.time() - started, 1)
    return stats


# ============================================================
# CLI
# ============================================================


# (name, default, help). A bool default makes a flag; anything else takes a value.
CLI_OPTIONS = (
    (
        "root",
        "./datasets/",
        "Output tree to consolidate; each top-level directory is one library.",
    ),
    ("output_dir", "./consolidated/", "Where <library>.jsonl.gz and manifest.json go."),
    (
        "questions_pathname",
        "./py2dataset_questions.json",
        "Questions file, used to recognise the documentation row.",
    ),
    ("libs", "", "Comma-separated libraries to process. Default: all."),
    ("workers", "", "Libraries processed in parallel. Default: CPU count."),
    ("quiet", False, "Limit logging."),
)


def parse_args(argv: List[str]) -> Dict:
    """Parse CLI arguments. A path may span several words (unquoted spaces)."""
    parser = argparse.ArgumentParser(
        description="Fold a py2dataset output tree into one JSONL per library.",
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


def purpose_prefix_from(questions_pathname: str) -> str:
    """Text of the file_purpose question up to {filename}, or the historic default."""
    try:
        questions = json.loads(Path(questions_pathname).read_text(encoding="utf-8"))
        for question in questions:
            if question.get("id") == "file_purpose":
                return str(question["text"]).split("{filename}")[0]
    except (OSError, ValueError, KeyError, AttributeError, TypeError):
        pass
    return DEFAULT_PURPOSE_PREFIX


def _log_library(stats: Dict) -> None:
    if "error" in stats:
        return
    recovered = stats["recovered_reanalyzed"] + stats["recovered_code_only"]
    logging.info(
        f"{stats['library']}: {stats['records']}/{stats['files']} files, "
        f"{stats['with_doc']} with doc, {stats['functions'] + stats['methods']} "
        f"functions+methods, {stats['classes']} classes, "
        f"{stats['output_bytes'] / 1e6:.1f} MB, {stats['seconds']}s"
        + (f", {recovered} recovered from instruct" if recovered else "")
        + (f", {len(stats['failures'])} FAILED" if stats["failures"] else "")
    )


def main() -> None:
    params = parse_args(sys.argv)
    if params["quiet"]:
        logging.getLogger().setLevel(logging.WARNING)

    root = Path(params["root"])
    if not root.is_dir():
        logging.error(f"Not a directory: {root}")
        sys.exit(1)
    # Every top-level directory but composite/ (the combined datasets).
    libraries = sorted(
        d.name for d in root.iterdir() if d.is_dir() and d.name != "composite"
    )
    if params["libs"]:
        wanted = [name.strip() for name in params["libs"].split(",") if name.strip()]
        missing = [name for name in wanted if name not in libraries]
        if missing:
            logging.error(f"Not under {root}: {', '.join(missing)}")
            sys.exit(1)
        libraries = wanted
    if not libraries:
        logging.error(f"No library directories under {root}")
        sys.exit(1)

    output_dir = Path(params["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    purpose_prefix = purpose_prefix_from(params["questions_pathname"])
    requested = int(params["workers"] or os.cpu_count() or 1)
    workers = max(1, min(requested, len(libraries)))
    loader = "libyaml" if YAML_LOADER is not yaml.SafeLoader else "pure-Python yaml"
    logging.info(
        f"Consolidating {len(libraries)} libraries from {root} into {output_dir} "
        f"({workers} workers, {loader})"
    )

    started = time.time()
    results: List[Dict] = []
    if workers == 1:
        for library in libraries:
            results.append(
                consolidate_library(str(root), library, str(output_dir), purpose_prefix)
            )
            _log_library(results[-1])
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    consolidate_library,
                    str(root),
                    library,
                    str(output_dir),
                    purpose_prefix,
                ): library
                for library in libraries
            }
            for future in as_completed(futures):
                try:
                    stats = future.result()
                except Exception as e:  # report and keep going
                    stats = {"library": futures[future], "error": str(e), "records": 0}
                    logging.error(f"{stats['library']}: FAILED - {e}")
                results.append(stats)
                _log_library(stats)

    results.sort(key=lambda s: s["library"])
    totals = {key: sum(s.get(key, 0) for s in results) for key in COUNTERS}
    totals["failures"] = sum(len(s.get("failures", [])) for s in results)
    totals["seconds"] = round(time.time() - started, 1)
    manifest = {
        "root": str(root.resolve()),
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "schema": "consolidate_outputs v1",
        "totals": totals,
        "libraries": results,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    recovered = totals["recovered_reanalyzed"] + totals["recovered_code_only"]
    logging.info(
        f"Done: {totals['records']:,} records from {totals['files']:,} files in "
        f"{len(results)} libraries, {totals['with_doc']:,} with documentation, "
        f"{recovered:,} recovered from instruct, {totals['failures']} failures, "
        f"{totals['output_bytes'] / 1e9:.2f} GB written in {totals['seconds']}s. "
        f"Manifest: {output_dir / 'manifest.json'}"
    )


if __name__ == "__main__":
    main()
