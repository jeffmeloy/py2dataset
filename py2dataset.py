#!/usr/bin/env python3
"""
py2dataset - Generate structured datasets from Python source code.

Analyzes Python files via AST and produces JSON/YAML/HTML datasets
(instruction/input/output triplets, document/code pairs, ShareGPT-style
conversations) suitable for understanding codebases or training LLMs.

Usage:
    python py2dataset.py [options]

Optional arguments:
    --start <path>              Starting directory or GitHub repo URL. Default: cwd.
    --output_dir <path>         Output directory. Default: ./dataset/.
    --questions_pathname <path> Questions JSON file. Default: ./py2dataset_questions.json.
    --model_config_pathname <path>
                                Model config YAML. Default: ./py2dataset_model_config.yaml.
    --use_llm                   Use LLM for file-purpose answers. Default: False.
    --quiet                     Limit logging. Default: False.
    --single_process            Process all files in one process (faster, may leak
                                memory on large repos). Default: False (each file
                                gets its own process when --use_llm).
    --detailed                  Per-code-object LLM analysis; requires --use_llm.
                                Default: False.
    --html                      Also write HTML versions of JSON outputs. Default: False.
    --render                    Also render every .puml to .svg via render_puml.py.
                                Needs Java + plantuml.jar; skipped with a warning
                                if either is missing. Default: False.
    --skip_regen                Skip files whose source hash is unchanged. Default: False.
    --I                         Interactive mode. Default: False.
    --version                   Print version and exit.
    --help, -h                  Show this help and exit.

Requires Python 3.10+.

Version: 3.1.0
"""

__version__ = "3.1.0"

# ============================================================
# Imports
# ============================================================

import os
import sys
import re
import ast
import string
import copy
import json
import math
import queue
import hashlib
import logging
import importlib
import textwrap
import tokenize
from pathlib import Path
from html import escape
from typing import Dict, Iterator, List, Set, Union, Optional, Tuple
from multiprocessing import Process, Queue

import yaml
import networkx as nx
import matplotlib.pyplot as plt

from git import Repo, GitCommandError, InvalidGitRepositoryError, NoSuchPathError


# ============================================================
# Constants & Defaults
# ============================================================

QUESTIONS_FILE = "py2dataset_questions.json"
MODEL_CONFIG_FILE = "py2dataset_model_config.yaml"
OUTPUT_DIR = "dataset"

# Directories to skip when walking for .py files
EXCLUDE_DIRS = (
    "env",
    "venv",
    ".venv",
    ".git",
    ".tox",
    ".eggs",
    "site-packages",
    "node_modules",
    "__pycache__",
    "build",
    "dist",
)

# Placeholders each question type may use in its text. Checked up front by
# get_questions; see DatasetGenerator.process_question_type for how they fill.
QUESTION_PLACEHOLDERS = {
    "file": ("filename",),
    "function": ("filename", "function_name"),
    "class": ("filename", "class_name"),
    "method": ("filename", "class_name", "method_name"),
}

# Default model config (used when model_config_pathname is missing or invalid)
DEFAULT_MODEL_CONFIG = {
    "system_prompt": (
        "Lang: English. Output Format: unformatted, outline. "
        "Task: Create detailed software documentation for publication "
        "using this entire code module Context:\n'{context}'\n"
    ),
    "instruction_prompt": (
        "Analyze Context considering these objects:\n'{code_objects}'\n"
        " to comply with this instruction:\n'{query}'\n"
    ),
    "prompt_template": "SYSTEM: {system_prompt} USER: {instruction_prompt} ASSISTANT:",
    "inference_model": {
        "model_import_path": "llama_cpp.Llama",
        "model_inference_function": "",
        # model_params go to the constructor; generation_params go to each call.
        # llama.cpp splits them, and Llama.__init__ takes **kwargs - so a
        # generation setting left in model_params is silently swallowed rather
        # than rejected. This config previously carried ctransformers parameter
        # names against a llama_cpp import path, so every one was ignored and
        # the model loaded with a 512-token default context.
        "model_params": {
            "model_path": "models/WestLake-7B-v2.Q8_0.gguf",
            "n_ctx": 40000,
            "n_threads": 16,
            "n_batch": 512,
            "n_gpu_layers": -1,  # -1 offloads every layer
            "verbose": False,
        },
        "generation_params": {
            # llama.cpp defaults max_tokens to 16, so this must be explicit.
            # The 0.70 context gate reserves 30% of n_ctx for output; staying
            # well inside that keeps generation from running into the window.
            "max_tokens": 4096,
            "temperature": 0.2,
        },
    },
}

logging.basicConfig(level=logging.INFO)

# Graph labels are raw source text, and matplotlib parses `$...$` as LaTeX
# mathtext - an underscore inside then reads as a subscript and raises
# ParseSyntaxException mid-render, leaving a degraded .entire_code_graph.png.
# networkx 3.2 has no per-call parse_math override, so switch it off globally.
# Guarded: the rcParam only exists from matplotlib 3.7.
if "text.parse_math" in plt.rcParams:
    plt.rcParams["text.parse_math"] = False


# ============================================================
# File I/O
# ============================================================


class _NoAliasDumper(yaml.SafeDumper):
    """SafeDumper that never emits `&id001` anchors.

    write_file used to monkeypatch yaml.SafeDumper.ignore_aliases on first
    use, so whether format_response saw anchors depended on whether a write
    had already happened in that process.
    """

    def ignore_aliases(self, data) -> bool:
        return True


def read_file(file_path: Path) -> Dict:
    """Read a JSON or YAML file and return its contents as a dictionary.

    Always UTF-8: write_file emits UTF-8, and on Windows the default locale
    encoding (cp1252) cannot read back non-ASCII model output.
    """
    file_type = file_path.suffix[1:]
    with file_path.open(encoding="utf-8") as f:
        if file_type == "json":
            return json.load(f)
        if file_type == "yaml":
            return yaml.load(f, Loader=yaml.SafeLoader)
        return {}


def write_file(data: Union[List, Dict], file_path: Path) -> None:
    """Write data to a JSON or YAML file (dispatch by extension)."""
    file_type = file_path.suffix[1:]
    with file_path.open("w", encoding="utf-8") as f:
        if file_type == "json":
            json.dump(data, f, indent=4)
        elif file_type == "yaml":
            yaml.dump(
                data,
                f,
                Dumper=_NoAliasDumper,
                width=float("inf"),
                sort_keys=False,
                default_flow_style=False,
                indent=4,
                allow_unicode=True,
                encoding="utf-8",
            )


def file_hash(path: Path) -> str:
    """Return SHA-1 hex digest of a file's contents (for skip_regen)."""
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


# ============================================================
# HTML Conversion
# ============================================================


def convert_json_to_html(directory: str) -> None:
    """Convert every JSON file under `directory` to an HTML table sibling."""

    def preserve_spacing(text: str, tab_width: int = 4) -> str:
        """Render source whitespace visibly inside an HTML table cell."""
        return text.replace(" ", "&nbsp;").replace("\t", "&nbsp;" * tab_width)

    for json_file in Path(directory).rglob("*.json"):
        try:
            dataset = read_file(json_file)
        except Exception:
            continue
        # Only row-oriented datasets render as a table; report.json and friends
        # are mappings and would raise on dataset[0].
        if not dataset or not isinstance(dataset, list):
            continue
        if not all(isinstance(entry, dict) for entry in dataset):
            continue

        html_content = (
            "<html><head><style>\n"
            "table {border-collapse: collapse; width: 100%; table-layout: fixed;}\n"
            "th, td {border: 1px solid black; padding: 8px; text-align: left;\n"
            "  white-space: pre-line; vertical-align: top; word-wrap: break-word;}\n"
            "</style></head><body><table><thead><tr>\n"
        )
        column_count = len(dataset[0].keys())
        column_width = round(100 / column_count, 2)
        for key in dataset[0].keys():
            html_content += f'<th style="width: {column_width}%;">{key}</th>\n'
        html_content += "</tr></thead><tbody>\n"

        for entry in dataset:
            row = ["<tr>"]
            for key in entry:
                value = escape(str(entry[key]))
                value = preserve_spacing(value).replace("\n", "<br/>")
                row.append(f"<td>{value}</td>")
            row.append("</tr>")
            html_content += "".join(row) + "\n"

        html_content += "</tbody></table></body></html>\n"
        html_file_path = json_file.with_suffix(".html")
        try:
            with open(html_file_path, "w", encoding="utf-8") as f:
                f.write(html_content)
        except Exception:
            logging.info(f"Failed saving: {html_file_path}")


# ============================================================
# Dataset Combination (instruct.json, document_code.json, sharegpt.json)
# ============================================================


def combine_json_files(
    directory: str, html: bool, questions: List[Dict]
) -> Dict[str, List[Dict]]:
    """Aggregate per-file .instruct.json files into composite datasets.

    Produces:
      - instruct.json       (instruction/input/output triplets)
      - document_code.json  (document/code pairs, if file_purpose answers exist)
      - sharegpt.json       (system/human/gpt conversations)
      - code_details.yaml   (merged per-file YAMLs)
      - *.html              (optional, if html=True)
    """
    logging.info(f"Combining JSON files in {directory}")
    out_dir = Path(directory)

    # --- instruct.json ---
    # code_filenames is parallel to combined_data *entry for entry*: a source
    # file contributes N entries, so its name must be repeated N times. Appending
    # once per file silently truncated document_code/sharegpt to a single row.
    combined_data: List[Dict] = []
    code_filenames: List[str] = []
    # Only the per-file outputs, in sorted order: rglob yields directory order,
    # which is alphabetical on NTFS but hash order on ext4, so an unsorted walk
    # made instruct.json differ between platforms.
    for json_file in sorted(out_dir.rglob("*.instruct.json")):
        try:
            file_data = read_file(json_file)
        except Exception as e:
            logging.info(f"Failed reading: {json_file}. Error: {e}")
            continue
        if not file_data:
            continue
        if not isinstance(file_data, list):
            # Not a per-file instruct list (e.g. a stray report or config).
            logging.info(f"Skipping non-list JSON: {json_file}")
            continue
        cleaned_name = (
            json_file.relative_to(out_dir)
            .with_suffix("")
            .as_posix()
            .replace(".instruct", "")
        )
        combined_data.extend(file_data)
        code_filenames.extend([cleaned_name] * len(file_data))
    write_file(combined_data, out_dir / "instruct.json")

    # --- document_code.json ---
    logging.info(f"Generating document_code.json file in {directory}")
    purpose_question = next(
        (q["text"] for q in questions if q["id"] == "file_purpose"), ""
    ).split("{filename}")[0]

    # Guarded: without a file_purpose question the prefix is "", and every
    # string startswith(""), which turned the whole instruct set into pairs.
    document_code = [
        {
            "document": item["output"],
            "code": item["input"],
            "code_filename": filename,
        }
        # strict: the two lists are built in lockstep, so any future desync
        # should raise here rather than silently truncate the dataset again.
        for item, filename in zip(combined_data, code_filenames, strict=True)
        if purpose_question
        and isinstance(item, dict)
        and str(item.get("instruction", "")).startswith(purpose_question)
    ]
    write_file(document_code, out_dir / "document_code.json")

    # --- sharegpt.json ---
    logging.info(f"Generating sharegpt.json file in {directory}")
    system_value = (
        "Generate functional Python code that meets the intent of the Code Documentation. "
        "If the Code Documentation is incomplete or unclear, use your judgement to complete the code."
    )
    sharegpt = []
    for item in document_code:
        conversations = [
            {"from": "system", "value": system_value},
            {
                "from": "human",
                "value": f"Create Python code based on this documentation: {item['document']}",
            },
            {"from": "gpt", "value": item["code"]},
        ]
        sharegpt.append(
            {
                "conversations": conversations,
                "nbytes": sum(
                    len(conv["value"].encode("utf-8")) for conv in conversations
                ),
                "source": item["code_filename"],
            }
        )
    write_file(sharegpt, out_dir / "sharegpt.json")
    logging.info(
        f"Combined {len(combined_data)} instruct entries into "
        f"{len(document_code)} document/code pairs"
    )

    # --- code_details.yaml (concatenated) ---
    logging.info(f"Combining *.code_details.yaml files in {directory}")
    code_details_chunks = []
    for yaml_file in sorted(out_dir.rglob("*.code_details.yaml")):
        try:
            code_details_chunks.append(yaml_file.read_text(encoding="utf-8"))
        except Exception as e:
            logging.info(f"Failed reading: {yaml_file}. Error: {e}")
    (out_dir / "code_details.yaml").write_text(
        "\n".join(code_details_chunks), encoding="utf-8"
    )

    if html:
        logging.info("Converting JSON files to HTML")
        convert_json_to_html(directory)

    return {"instruct_list": combined_data}


# ============================================================
# Code Graph Visualization
# ============================================================


_GRAPHVIZ_WARNED = False


def _call_depth(G: nx.DiGraph) -> Dict[str, int]:
    """Assign each node a layer: callers above the things they call.

    Condensing strongly-connected components first means recursion and mutual
    recursion collapse to a single layer instead of making the graph
    untopological - `nx.topological_generations` alone raises on any cycle.
    """
    condensed = nx.condensation(G)
    depth_of_component = {}
    for depth, generation in enumerate(nx.topological_generations(condensed)):
        for component in generation:
            depth_of_component[component] = depth
    return {
        node: depth_of_component[component]
        for node, component in condensed.graph["mapping"].items()
    }


def _layered_layout(G: nx.DiGraph) -> Dict:
    """Rank nodes by call depth so the graph reads top-down like the code."""
    for node, depth in _call_depth(G).items():
        G.nodes[node]["layer"] = depth
    pos = nx.multipartite_layout(G, subset_key="layer", align="horizontal")
    # multipartite_layout grows downward; flip so callers sit at the top.
    return {node: (x, -y) for node, (x, y) in pos.items()}


def _get_graph_layout(G: nx.DiGraph) -> Dict:
    """Lay out the call graph, best available method first.

    dot (pygraphviz) > layered call-depth ranking > spring. A force-directed
    layout has no notion of call direction, so it settles into a hairball;
    ranking by depth is what makes a call graph readable.
    """
    global _GRAPHVIZ_WARNED
    try:
        from networkx.drawing.nx_agraph import graphviz_layout

        return graphviz_layout(G, prog="dot")
    except Exception:
        if not _GRAPHVIZ_WARNED:
            # Warn once per run, not once per file.
            logging.warning(
                "pygraphviz not available - using layered call-depth layout. "
                "Install pygraphviz for dot's edge routing."
            )
            _GRAPHVIZ_WARNED = True
    try:
        return _layered_layout(G)
    except Exception as e:
        logging.warning(f"Layered layout failed ({e}); using spring layout")
        # Seeded: spring_layout is randomised, so an unseeded call redrew every
        # graph differently on each run and no PNG was reproducible.
        return nx.spring_layout(G, seed=0)


def _graph_palette() -> List[int]:
    """Flat RGB palette: the semantic node colours plus a grey ramp for text."""
    entries = [(255, 255, 255)]
    for hex_colour, _ in GRAPH_NODE_STYLE.values():
        entries.append(
            tuple(int(hex_colour.lstrip("#")[i : i + 2], 16) for i in (0, 2, 4))
        )
    entries.append((134, 142, 150))  # node borders
    # A grey ramp carries the antialiased labels and arrows.
    entries += [(v, v, v) for v in range(0, 256, 5)]
    flat: List[int] = []
    for red, green, blue in entries[:256]:
        flat += [red, green, blue]
    return flat + [0] * (768 - len(flat))


def quantize_png(path: Path) -> None:
    """Re-encode a PNG as an indexed-colour image against a fixed palette.

    Graph renders are line art on white using a handful of flat colours, which
    is exactly what indexed PNG is for - far smaller than matplotlib's RGBA
    output, and unlike 8-bit greyscale it keeps the colour coding that
    distinguishes functions, classes and methods.

    The palette is fixed rather than derived: an adaptive quantizer allocates
    slots by pixel count, so a rare node type (three classes in a 422-node
    graph) loses its hue to the antialiasing greys. Best-effort - a failure
    leaves the original file untouched.
    """
    try:
        from PIL import Image
    except ImportError:
        return
    try:
        palette_image = Image.new("P", (1, 1))
        palette_image.putpalette(_graph_palette())
        with Image.open(path) as image:
            image.convert("RGB").quantize(
                palette=palette_image, dither=Image.Dither.NONE
            ).save(path, optimize=True)
    except Exception as e:
        logging.warning(f"Could not quantize {path.name}: {e}")


def classify_graph_nodes(file_details: Dict, nodes) -> Dict[str, str]:
    """Label each graph node function / class / method / external.

    Everything the module does not define is external - a call out to a library
    or builtin. Those are leaves and get styled down so the module's own
    structure stays legible.
    """
    functions = set(file_details.get("functions", {}))
    class_details = file_details.get("classes", {})
    methods = {
        f"{class_name}.{key[len('class_method_') :]}"
        for class_name, class_info in class_details.items()
        for key in class_info
        if key.startswith("class_method_")
    }
    kinds = {}
    for node in nodes:
        if node in class_details:
            kinds[node] = "class"
        elif node in methods:
            kinds[node] = "method"
        elif node in functions:
            kinds[node] = "function"
        else:
            kinds[node] = "external"
    return kinds


def build_call_graph(file_details: Dict) -> nx.DiGraph:
    """Rebuild the entire_code_graph dict as a networkx DiGraph."""
    graph_type = "entire_code_graph"
    G = nx.DiGraph()
    G.add_nodes_from(file_details["file_info"][graph_type]["nodes"])
    for edge in file_details["file_info"][graph_type]["edges"]:
        source, target = edge["source"], edge["target"]
        if source in G.nodes and target in G.nodes:
            G.add_edge(
                source,
                target,
                **{
                    k: v
                    for k, v in edge.items()
                    if k in ("target_inputs", "target_returns")
                },
            )
    return G


def create_code_graph(file_details: Dict, base_name: str, output_subdir: Path) -> None:
    """Render the call graph as a full PNG plus an internals-only summary.

    Library and builtin calls are typically most of the graph - 312 of 422
    nodes for py2dataset.py itself - so they dominate the layout and bury the
    module's own structure. Mirrors the .puml/.summary.puml split: the full
    graph keeps everything, the summary drops external leaves.
    """
    G = build_call_graph(file_details)
    if not G.nodes:
        return  # nothing to draw; skip the blank PNG

    kinds = classify_graph_nodes(file_details, G.nodes)
    graph_type = "entire_code_graph"
    _render_call_graph(G, kinds, output_subdir / f"{base_name}.{graph_type}.png")

    # Built explicitly rather than with G.subgraph(): that stores the node
    # filter as a set and, when the filter is much smaller than the graph,
    # iterates the set instead of the graph - so node order came out
    # hash-randomised and the summary PNG differed on every run.
    internal = nx.DiGraph()
    internal.add_nodes_from(node for node in G.nodes if kinds[node] != "external")
    internal.add_edges_from(
        (source, target, data)
        for source, target, data in G.edges(data=True)
        if kinds[source] != "external" and kinds[target] != "external"
    )
    # Only worth a second file when it actually differs from the full graph.
    if internal.nodes and internal.number_of_nodes() < G.number_of_nodes():
        _render_call_graph(
            internal, kinds, output_subdir / f"{base_name}.{graph_type}.summary.png"
        )


def _render_call_graph(G: nx.DiGraph, kinds: Dict[str, str], output_file: Path) -> None:
    """Draw one call graph to `output_file`."""
    node_color = [GRAPH_NODE_STYLE[kinds[node]][0] for node in G.nodes]
    node_size = [GRAPH_NODE_STYLE[kinds[node]][1] for node in G.nodes]

    # Scale the canvas with the graph: a fixed 20x20 left small graphs stranded
    # in white space and crushed large ones into an unreadable knot.
    side = max(8, min(40, round(2.2 * math.sqrt(len(G.nodes)))))

    # The figure must be closed on every path - a savefig failure used to leak
    # a figure per file, which is what made long single-process runs grow.
    fig = plt.figure(figsize=(side, side))
    try:
        pos = _get_graph_layout(G)
        # Curving separates overlapping A->B / B->A pairs, but this networkx
        # cannot curve edge *labels* to match - so curve only when labels are
        # suppressed, and keep edges straight when they carry text.
        label_edges = len(G.edges) <= GRAPH_EDGE_LABEL_MAX
        nx.draw(
            G,
            pos,
            with_labels=True,
            font_weight="bold",
            font_size=8,
            node_shape="s",
            node_color=node_color,
            node_size=node_size,
            edgecolors="#868E96",
            linewidths=0.8,
            width=1,
            arrowsize=12,
            connectionstyle="arc3,rad=0.0" if label_edges else "arc3,rad=0.12",
        )
        if label_edges:
            edge_labels = {}
            for source, target, data in G.edges(data=True):
                label = []
                if data.get("target_inputs"):
                    label.append(f"Inputs: {', '.join(data['target_inputs'])}")
                if data.get("target_returns"):
                    label.append(f"\nReturns: {', '.join(data['target_returns'])}")
                edge_labels[(source, target)] = "\n".join(label)
            nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=6)
        plt.savefig(output_file)
        plt.close(fig)
        quantize_png(output_file)
    except Exception as e:
        logging.error(f"Error saving graph {output_file.name}: {e}", exc_info=True)
    finally:
        plt.close(fig)


def save_python_data(
    file_details: dict, instruct_list: list, relative_path: Path, output_dir: str
) -> None:
    """Save per-file outputs: .instruct.json, .details.yaml, .code_details.yaml,
    .puml and .summary.puml (PlantUML sources), and .entire_code_graph.png.

    Two diagrams are written per file: .puml renders every statement, and
    .summary.puml keeps only definitions, their signatures and their internal
    calls. Large modules produce a full diagram that is neither readable nor
    small enough for the PlantUML web renderer, which carries the diagram in
    the URL; the summary stays usable at any file size.

    The plant_uml fields and control_flow_structure are popped from file_details
    before writing .details.yaml to keep the YAML compact - the canonical
    PlantUML sources live in the standalone .puml files.
    """
    output_subdir = Path(output_dir) / relative_path.parent
    output_subdir.mkdir(parents=True, exist_ok=True)
    base_name = relative_path.name

    # Extract diagrams before writing details.yaml (so they don't bloat the YAML)
    plant_uml = file_details["file_info"].pop("plant_uml", "")
    plant_uml_summary = file_details["file_info"].pop("plant_uml_summary", "")
    file_details["file_info"].pop("control_flow_structure", None)

    write_file(instruct_list, output_subdir / f"{base_name}.instruct.json")
    write_file(file_details, output_subdir / f"{base_name}.details.yaml")

    output_text = file_details["file_info"].get("code_qa_response", "")
    (output_subdir / f"{base_name}.code_details.yaml").write_text(
        output_text, encoding="utf-8"
    )

    # Standalone PlantUML source files
    if plant_uml:
        (output_subdir / f"{base_name}.puml").write_text(plant_uml, encoding="utf-8")
    if plant_uml_summary:
        (output_subdir / f"{base_name}.summary.puml").write_text(
            plant_uml_summary, encoding="utf-8"
        )

    try:
        create_code_graph(file_details, base_name, output_subdir)
    except Exception as e:
        logging.error(f"Error creating graph for {base_name}: {e}", exc_info=True)


# ============================================================
# Utility: get_unique_elements
# ============================================================


def get_unique_elements(input_str: str) -> str:
    """Clean a stringified list into comma-separated unique elements, in order.

    One outer pair of list brackets and one pair of quotes per element are
    removed, and the split respects every bracket type and quoted strings.
    `strip("[]'\"")` was greedy: it ate the brackets of `return [x for x in y]`
    and dropped `return []` altogether - and nothing ever deduplicated.
    """

    def element_generator(s: str) -> Iterator[str]:
        """Yield the top-level comma-separated parts of `s`."""
        start, depth, quote = 0, 0, ""
        for i, char in enumerate(s):
            if quote:
                if char == quote:
                    quote = ""
            elif char in "'\"":
                quote = char
            elif char in "([{":
                depth += 1
            elif char in ")]}":
                depth -= 1
            elif char == "," and depth == 0:
                yield s[start:i]
                start = i + 1
        yield s[start:]

    text = input_str.strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    unique: Dict[str, None] = {}
    for element in element_generator(text):
        element = element.strip()
        if len(element) >= 2 and element[0] == element[-1] and element[0] in "'\"":
            element = element[1:-1]
        if element:
            unique.setdefault(element, None)
    return ", ".join(unique)


# ============================================================
# Dataset Generator
# ============================================================


class DatasetGenerator:
    """Generate instruction/input/output triplets for a single Python file."""

    QUESTION_MAPPING = {
        "file": "file",
        "function": "functions",
        "class": "classes",
        "method": "classes",
    }

    def __init__(
        self,
        file_path: str,
        file_details: dict,
        base_name: str,
        questions: List[dict],
        model_config: Optional[dict],
        detailed: bool,
    ) -> None:
        self.file_path = file_path
        self.file_details = file_details
        self.base_name = base_name
        self.questions = questions
        self.model_config = model_config
        self.llm = model_config["model"] if model_config else None
        self.use_llm = bool(model_config)
        self.detailed = detailed if self.use_llm else False
        self.instruct_list: List[dict] = []
        self.code_qa_list: List[dict] = []
        self.code_qa_response = ""
        self.code_qa_dict: dict = {}

    # --- response formatting ---

    def format_response(self) -> None:
        """Serialize code_qa_dict to YAML and store on file_details."""
        self.code_qa_response = (
            re.sub(
                r"\n\s*\n",
                "\n",
                yaml.dump(
                    self.code_qa_dict,
                    Dumper=_NoAliasDumper,
                    width=float("inf"),
                    sort_keys=False,
                    default_flow_style=False,
                    indent=2,
                ),
            )
            .replace("''", "'")
            .strip('"')
            .strip("'")
            .strip()
        )
        self.file_details["file_info"]["code_qa_response"] = self.code_qa_response

    # --- LLM interaction ---

    def _build_prompt(
        self, context: str, query: str, code_objects: Optional[str] = None
    ) -> str:
        """Fill the prompt template. `code_objects` defaults to the whole QA block.

        The detailed pass overrides it with a single object: substituting the
        full block and then string-replacing it back out put the entire
        code_qa_response into every per-object prompt, which is what made
        --detailed overflow context on large files.
        """
        template = self.model_config["prompt_template"].format(
            system_prompt=self.model_config["system_prompt"],
            instruction_prompt=self.model_config["instruction_prompt"],
        )
        return template.format(
            context=context,
            query=query,
            code_objects=(
                self.code_qa_response if code_objects is None else code_objects
            ),
        )

    def _generate(self, prompt: str) -> str:
        """Run one completion and return its text.

        llama.cpp returns a CreateCompletionResponse mapping and defaults
        max_tokens to 16, so generation settings must be passed per call rather
        than at construction. A backend that returns a plain string still works.
        """
        params = self.model_config["inference_model"].get("generation_params", {})
        response = self.llm(prompt, **params)
        if isinstance(response, str):
            return response
        try:
            return response["choices"][0]["text"]
        except (KeyError, IndexError, TypeError):
            return str(response)

    def _token_count(self, prompt: str) -> int:
        """Length of `prompt` in tokens; llama.cpp tokenizes bytes, not str."""
        try:
            return len(self.llm.tokenize(prompt.encode("utf-8")))
        except TypeError:
            return len(self.llm.tokenize(prompt))

    def _clean_llm_response(self, raw: str) -> str:
        """Strip stop tokens and normalize whitespace in LLM output."""
        return (
            re.sub(r"\n\s*\n", "\n\n", raw)
            .replace("<|im_end|>", "")
            .replace("</|im_end|>", "")
        )

    def get_response_from_llm(self, query: str, context: str) -> str:
        """Get LLM response with tiered context-length management."""
        context_strategies = [
            lambda: str(context),
            lambda: (
                f"```python\n{self.file_details['file_info']['file_code_simplified']}\n```"
            ),
            lambda: (
                f"```python\n{self.get_info_string(self.file_details['file_info'], 'file_summary')}\n```"
            ),
            lambda: "",
        ]

        # .get, matching _fits_context: a config without n_ctx means unlimited
        # rather than a KeyError reported as a per-file failure.
        max_context_length = self.model_config["inference_model"]["model_params"].get(
            "n_ctx", 0
        )

        for strategy in context_strategies:
            context = strategy()
            prompt = self._build_prompt(context, query)
            context_size = self._token_count(prompt)
            logging.info(f"***Context Size: {context_size}")
            if not max_context_length or context_size <= 0.70 * max_context_length:
                break
        else:
            needed = math.ceil(context_size / 0.70)
            logging.error(
                f"Model response failed, increase py2dataset_model_config.yaml "
                f"n_ctx > {needed}"
            )
            return ""

        context = self.code_qa_list if context == "" else context
        response = ""
        try:
            response = self._clean_llm_response(self._generate(prompt))
            response = "\n".join(line.lstrip() for line in response.split("\n"))
            logging.info(f"***Overall Response: {response}")
        except Exception as error:
            logging.error(f"Failed to generate model response: {error}")

        if self.detailed:
            self.get_detailed_response(context, response)

        basename = str(self.base_name).replace("\\", "/")
        self.code_qa_dict = {basename: self.code_qa_dict}
        self.code_qa_dict[basename] = {
            "Code Documentation": [response],
            **self.code_qa_dict[basename],
        }
        self.format_response()
        self.file_details["file_info"]["purpose"] = response
        return response

    def _group_code_qa(self) -> Dict[str, List[Tuple[str, str, object]]]:
        """Bucket code_qa_list entries by the code object each describes.

        code_qa_list holds one entry per (object x question type) - "Inputs to
        `f`", "Calls made in `f`", "Returns from `f`" and so on. Grouping them
        lets a single completion describe the whole object.
        """
        groups: Dict[str, List[Tuple[str, str, object]]] = {}
        for item in self.code_qa_list:
            key = list(item.keys())[0]
            value = list(item.values())[0]
            if "`" in key:
                code_object, aspect = key.split("`")[1], key.split()[0]
            else:
                code_object, aspect = key, ""
            groups.setdefault(code_object, []).append((key, aspect, value))
        return groups

    def _fits_context(self, prompt: str) -> bool:
        """True if `prompt` leaves the configured room for generation."""
        max_context = self.model_config["inference_model"]["model_params"].get(
            "n_ctx", 0
        )
        return not max_context or self._token_count(prompt) <= 0.70 * max_context

    def get_detailed_response(self, context: str, response: str) -> None:
        """Document each code object with one completion per object.

        One call per object rather than per question type: describing `f` used
        to take a separate round trip for its inputs, its calls, its variables
        and its returns - 397 calls for 116 objects in this module - each
        re-sending the same context to describe one slice of one function.
        Grouping is ~3.4x fewer calls and gives the model the whole object.
        """
        summary_context = f"{context}\nCode Summary:\n{response}"
        for code_object, entries in self._group_code_qa().items():
            try:
                facts = "; ".join(
                    f"{aspect or key}: {value}" for key, aspect, value in entries
                )
                query = (
                    f"Describe the Purpose and Significance of `{code_object}` and "
                    f"explain what it does in the code."
                )
                prompt = self._build_prompt(
                    context=summary_context, query=query, code_objects=facts
                )
                # A gate the itemised path never had: drop the shared summary
                # before giving up, mirroring the main ladder.
                if not self._fits_context(prompt):
                    prompt = self._build_prompt(
                        context="", query=query, code_objects=facts
                    )
                    if not self._fits_context(prompt):
                        logging.warning(
                            f"Skipping detailed response for {code_object}: "
                            f"prompt exceeds the context budget"
                        )
                        continue

                item_response = self._clean_llm_response(self._generate(prompt))
                logging.info(f"\n***Itemized Response: {query}\n{item_response}")

                # Annotate every instruct row belonging to this object.
                keys = tuple(key for key, _, _ in entries)
                for instruct_item in self.instruct_list:
                    if instruct_item["instruction"].startswith(keys):
                        instruct_item["output"] += f"\n\nPurpose:\n{item_response}"

                # Record the purpose against the object itself.
                if code_object not in self.code_qa_dict:
                    self.code_qa_dict[code_object] = {}
                elif not isinstance(self.code_qa_dict[code_object], dict):
                    self.code_qa_dict[code_object] = {
                        "Value": self.code_qa_dict[code_object]
                    }
                self.code_qa_dict[code_object]["Purpose"] = item_response.strip()
            except Exception as error:
                logging.error(f"Failed to generate detailed response: {error}")

    # --- code QA assembly ---

    def get_code_qa(self) -> None:
        """Build code_qa_list and code_qa_dict from instruct_list."""
        excluded = {"Call code graph", "Docstring"}
        self.code_qa_list = []
        responses: dict = {}
        for item in self.instruct_list:
            instruction = item["instruction"].split(" in Python file:")[0]
            output = (item["output"],)
            if not any(instruction.startswith(prefix) for prefix in excluded):
                self.code_qa_list.append({instruction: output})
                if "`" in instruction:
                    code_object = instruction.split("`")[1]
                    code_type = instruction.split()[0]
                    responses.setdefault(code_object, []).append((code_type, output))
                else:
                    responses.setdefault(instruction, []).append((instruction, output))

        self.code_qa_dict = {}
        for code_object, type_responses in responses.items():
            self.code_qa_dict[code_object] = {}
            for code_type, response in type_responses:
                if code_object == code_type:
                    self.code_qa_dict[code_object] = response
                else:
                    self.code_qa_dict.setdefault(code_object, {})[code_type] = response

        if not self.use_llm:
            basename = str(self.base_name).replace("\\", "/")
            self.code_qa_dict = {basename: self.code_qa_dict}

        self.format_response()

    # --- question processing ---

    def process_question(
        self, question_id: str, query: str, context: str, info: dict
    ) -> None:
        """Process a single question and append the result to instruct_list."""
        if question_id.endswith(("code_graph", "docstring")):
            response = info.get(question_id, {})
        elif question_id.endswith("file_purpose"):
            self.get_code_qa()
            response = (
                self.get_response_from_llm(query, context) if self.use_llm else ""
            )
        else:
            response = get_unique_elements(str(info.get(question_id, "")))

        if response and response != "None":
            self.instruct_list.append(
                {
                    "instruction": query,
                    "input": context,
                    "output": str(response).strip(),
                }
            )

    @staticmethod
    def get_info_string(info: dict, item_type: str) -> str:
        """Get a cleaned, comma-joined string from info[item_type]."""
        return ", ".join(
            item.strip() for item in str(info.get(item_type, "")).split(",") if item
        )

    def process_question_type(
        self, question_type: str, question_id: str, question_text: str
    ) -> None:
        """Dispatch a question across all matching code objects."""
        if question_type == "file":
            query = question_text.format(filename=self.base_name)
            info = self.file_details["file_info"]
            context = f"```python\n{info['file_code']}\n```"
            self.process_question(question_id, query, context, info)

        elif question_type == "method":
            for class_name, class_info in self.file_details["classes"].items():
                for key, method_info in class_info.items():
                    if key.startswith("class_method_"):
                        method_name = f"{class_name}.{key[len('class_method_') :]}"
                        context = f"```python\n{method_info['method_code']}\n```"
                        query = question_text.format(
                            filename=self.base_name,
                            class_name=class_name,
                            method_name=method_name,
                        )
                        self.process_question(question_id, query, context, method_info)
        else:  # function or class
            for name, info in self.file_details[
                self.QUESTION_MAPPING[question_type]
            ].items():
                context = f"```python\n{info[f'{question_type}_code']}\n```"
                mapping = {f"{question_type}_name": name}
                if question_id == f"{question_type}_purpose" and self.use_llm:
                    variables = self.get_info_string(info, f"{question_type}_variables")
                    inputs = self.get_info_string(info, f"{question_type}_inputs")
                    combined = ", ".join(filter(None, [variables, inputs]))
                    mapping[f"{question_type}_variables"] = get_unique_elements(
                        combined
                    )
                    if question_type == "class":
                        mapping["class_methods"] = self.get_info_string(
                            info, "class_methods"
                        )
                query = question_text.format(filename=self.base_name, **mapping)
                self.process_question(question_id, query, context, info)

    def generate(self) -> List[dict]:
        """Run all questions and return the instruct_list (sorted by input length desc)."""
        # file_purpose always runs last, whatever its position in the file:
        # get_code_qa summarises every answer collected so far, so a question
        # listed after it would be missing from code_details.yaml and the prompt.
        ordered = sorted(self.questions, key=lambda q: q["id"] == "file_purpose")
        for question in ordered:
            self.process_question_type(
                question["type"], question["id"], question["text"]
            )
        self.instruct_list.sort(key=lambda x: len(x["input"]), reverse=True)
        return self.instruct_list


def get_python_datasets(
    file_path: str,
    file_details: dict,
    base_name: str,
    questions: List[dict],
    model_config: Optional[dict],
    detailed: bool,
) -> List[dict]:
    """Instantiate DatasetGenerator and run it."""
    return DatasetGenerator(
        file_path, file_details, base_name, questions, model_config, detailed
    ).generate()


# ============================================================
# Code Graph (networkx DiGraph builder)
# ============================================================


def code_graph(
    file_summary: Dict[str, Union[Dict, str]],
) -> Dict[str, Union[List[str], List[Dict]]]:
    """Build a directed graph of function/method/class calls from file_summary."""
    G = nx.DiGraph()

    # Lookups for function and class-method details
    function_lookup: Dict[str, dict] = {}
    for function_def in file_summary["function_defs"]:
        function_lookup.update(function_def)

    class_method_lookup: Dict[str, dict] = {}
    for class_def in file_summary["class_defs"]:
        for class_name, class_details in class_def.items():
            G.add_node(class_name)
            for method_name, method_details in class_details["method_defs"].items():
                qualified = f"{class_name}.{method_name}"
                G.add_node(qualified)
                class_method_lookup[qualified] = method_details
                G.add_edge(class_name, qualified)

    def get_edge_data(
        target_details: Optional[dict], source_details: Optional[dict], target: str
    ) -> dict:
        """Annotate an edge with the callee's signature, or the real call args."""
        edge_data = {}
        if target_details:
            edge_data["target_inputs"] = target_details.get("inputs")
            # sorted, not list(set(...)): set order varies per process with
            # hash randomization, which made output non-reproducible.
            edge_data["target_returns"] = sorted(set(target_details.get("returns", [])))
        if (
            source_details
            and "call_inputs" in source_details
            and target in source_details["call_inputs"]
        ):
            edge_data["target_inputs"] = source_details["call_inputs"][target]
        return edge_data

    def add_edge_with_data(
        source: str, target: str, init_method: Optional[str] = None
    ) -> None:
        """Add source -> target, resolving instantiations to the class __init__."""
        target_details = class_method_lookup.get(
            init_method or target
        ) or function_lookup.get(target)
        source_details = function_lookup.get(source) or class_method_lookup.get(source)
        G.add_edge(
            source,
            target,
            **get_edge_data(target_details, source_details, target),
        )

    def resolve_nested(source_name: str, called: str) -> Optional[str]:
        """Resolve a bare name to a helper defined in the caller or an enclosing scope.

        Nested functions are keyed `outer.inner`, and Python resolves a name
        innermost-first: `walk` inside `own_nodes` is `own_nodes.walk`, and
        `walk` inside that helper is its own recursive call.
        """
        scope = source_name
        while scope:
            candidate = f"{scope}.{called}"
            if candidate in function_lookup:
                return candidate
            scope = scope.rpartition(".")[0]
        return None

    def add_edges_for_calls(source_name: str, calls: List[str]) -> None:
        """Add an edge for each call, resolving `self.x` against the caller's class."""
        class_names = [next(iter(c)) for c in file_summary["class_defs"]]
        for called in calls:
            called_class_name = called.split(".")[0]
            if called.startswith("self."):
                method_name = called.replace("self.", "")
                qualified = f"{source_name.split('.')[0]}.{method_name}"
                if qualified in class_method_lookup:
                    add_edge_with_data(source_name, qualified)
                    continue
            nested = resolve_nested(source_name, called)
            if nested is not None:
                add_edge_with_data(source_name, nested)
                continue
            if (
                called in function_lookup
                or called in class_method_lookup
                or f"{source_name.split('.')[0]}.{called}" in class_method_lookup
            ):
                add_edge_with_data(source_name, called)
            elif called_class_name in class_names:
                init_method = None
                init_name = f"{called}.__init__"
                if init_name in class_method_lookup:
                    init_method = init_name
                add_edge_with_data(source_name, called, init_method)
            else:
                G.add_node(called)
                add_edge_with_data(source_name, called)

    # Add function nodes and their call edges
    for func_name in function_lookup:
        G.add_node(func_name)
    for func_name, details in function_lookup.items():
        add_edges_for_calls(func_name, details["calls"])

    # Add method call edges
    for qualified, details in class_method_lookup.items():
        add_edges_for_calls(qualified, details["calls"])

    # Ensure all edges have full data
    for edge in G.edges:
        source, target = edge
        target_details = function_lookup.get(target) or class_method_lookup.get(target)
        source_details = function_lookup.get(source) or class_method_lookup.get(source)
        G[source][target].update(get_edge_data(target_details, source_details, target))

    return {
        "nodes": list(G.nodes),
        "edges": [{"source": s, "target": t, **d} for s, t, d in G.edges.data()],
    }


# ============================================================
# Control Flow IR (AST -> typed nodes -> PlantUML activity diagram)
# ============================================================
#
# Control flow used to be untyped nested dicts, and the renderer dispatched on
# substrings of the first key ("def" in key, "class" in key). That mis-read
# statements such as `for item in defaults:` as definitions, and it could not
# represent a node with more than one branch at all, so elif/else and
# except/finally were dropped before rendering.
#
# Every node is now a dict with an explicit "kind", so rendering is a lookup
# rather than a guess:
#
#   stmt    {text, calls}                 import  {text}
#   def     {name, qualname, signature, args, returns, is_async, is_method,
#            owner, decorators, body}
#   class   {name, qualname, bases, decorators, body}
#   if      {branches: [{type: if|elif|else, label, calls, body}]}
#   loop    {loop: for|while, label, calls, body, orelse}
#   with    {label, calls, body}
#   try     {body, handlers: [{label, body}], orelse, finalbody}
#   match   {label, cases: [{label, guard, body}]}
#   return  {value, calls}                raise   {text, calls}

PUML_MAX_LABEL = 80

# Section separator. `==label==` is sequence-diagram syntax and is rejected by
# the activity parser; `--label--` is the activity-diagram form. Verified
# against PlantUML 1.2026.6 with -checkonly.
PUML_SECTION = "-- {label} --"

# todo4/todo8/todo10: color is the encoding - one hue per element category.
PUML_COLOR = {
    "globals": "#F1F3F5",
    "function": "#D0EBFF",
    "class": "#FFF3BF",
    "method": "#D3F9D8",
    "module": "#FFE8CC",
    "with": "#E3FAFC",
    "except": "#FFE3E3",
    "else": "#EBFBEE",
    "finally": "#F3F0FF",
    "return": "#B2F2BB",
    "raise": "#FFC9C9",
    "call": "#DBE4FF",
    "method_call": "#E5DBFF",
    "new": "#FFDEEB",
}

# Call-graph node styling, keyed by what the node is. Shares the diagram palette
# so a graph PNG and its .puml read as the same colour language. External calls
# are deliberately drab and small - they are leaves, not part of the module.
GRAPH_NODE_STYLE = {
    "function": (PUML_COLOR["function"], 900),
    "class": (PUML_COLOR["class"], 1200),
    "method": (PUML_COLOR["method"], 900),
    "external": ("#E9ECEF", 350),
}

# Above this many edges, per-edge input/return labels stop being legible and
# become a grey wash; the data is still in the .details.yaml either way.
GRAPH_EDGE_LABEL_MAX = 40

# todo6: a distinct arrow style per call type.
PUML_ARROW = {
    "call": ("-[#1971C2]->", "calls"),
    "method_call": ("-[#6741D9,dashed]->", "invokes"),
    "new": ("-[#C92A2A,dotted]->", "instantiates"),
}

PUML_STYLE = (
    "skinparam shadowing false",
    "skinparam defaultFontName Consolas",
    "skinparam defaultFontSize 11",
    "skinparam ActivityBorderColor #495057",
    "skinparam ActivityDiamondBackgroundColor #FFF9DB",
    "skinparam PartitionBorderColor #868E96",
    "skinparam NoteBackgroundColor #FFFDF0",
    "skinparam NoteBorderColor #CED4DA",
)

_SCOPE_NODES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
_TRY_NODES = tuple({ast.Try, getattr(ast, "TryStar", ast.Try)})


def _unparse(node: ast.AST) -> str:
    """ast.unparse that degrades to a type tag instead of raising."""
    try:
        return ast.unparse(node)
    except Exception:
        return f"<{type(node).__name__}>"


def _is_docstring(node: ast.AST) -> bool:
    """True if `node` is a bare string expression (a docstring)."""
    return (
        isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    )


def own_nodes(node: ast.AST) -> List[ast.AST]:
    """Walk `node` without descending into nested function/class definitions.

    ast.walk() crosses scope boundaries, which made a function inherit the
    docstring, returns and variables of anything defined inside it.
    """
    collected: List[ast.AST] = []

    def walk(current: ast.AST, is_root: bool) -> None:
        """Collect `current`, stopping at any nested definition."""
        if not is_root and isinstance(current, _SCOPE_NODES):
            return
        collected.append(current)
        for child in ast.iter_child_nodes(current):
            walk(child, False)

    walk(node, True)
    return collected


def call_tuples(node: ast.AST, scoped: bool = True) -> List[Tuple[str, List[str]]]:
    """Return (target, args) for every call in `node`, in source order."""
    nodes = own_nodes(node) if scoped else list(ast.walk(node))
    return [
        (_unparse(n.func), [_unparse(arg) for arg in n.args])
        for n in nodes
        if isinstance(n, ast.Call)
    ]


def _owner(class_stack: List[str]) -> str:
    """Innermost enclosing class name ('' inside a function scope)."""
    return class_stack[-1] if class_stack else ""


def build_control_flow(
    nodes: List[ast.AST], class_stack: Optional[List[str]] = None
) -> List[dict]:
    """Convert a list of AST statements into control-flow IR nodes."""
    class_stack = list(class_stack or [])
    structure = []
    for index, node in enumerate(nodes):
        if index == 0 and _is_docstring(node):
            continue  # documented elsewhere; only noise on a diagram
        structure.append(_build_node(node, class_stack))
    return structure


def _build_node(node: ast.AST, class_stack: List[str]) -> dict:
    """Convert one AST statement into an IR node."""
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return {"kind": "import", "text": _unparse(node)}

    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        owner = _owner(class_stack)
        name = node.name
        return {
            "kind": "def",
            "name": name,
            "qualname": f"{owner}.{name}" if owner else name,
            "signature": _unparse(node.args),
            "args": [arg.arg for arg in node.args.args],
            "returns": [
                _unparse(sub.value) if sub.value is not None else "None"
                for sub in own_nodes(node)
                if isinstance(sub, ast.Return)
            ],
            "is_async": isinstance(node, ast.AsyncFunctionDef),
            "is_method": bool(owner),
            "owner": owner,
            "decorators": [_unparse(dec) for dec in node.decorator_list],
            # Push "" so a def nested in a def is not mistaken for a method.
            "body": build_control_flow(node.body, class_stack + [""]),
        }

    if isinstance(node, ast.ClassDef):
        owner = _owner(class_stack)
        qualname = f"{owner}.{node.name}" if owner else node.name
        return {
            "kind": "class",
            "name": node.name,
            "qualname": qualname,
            "bases": [_unparse(base) for base in node.bases],
            "decorators": [_unparse(dec) for dec in node.decorator_list],
            "body": build_control_flow(node.body, class_stack + [qualname]),
        }

    if isinstance(node, ast.If):
        branches = [
            {
                "type": "if",
                "label": _unparse(node.test),
                "calls": call_tuples(node.test),
                "body": build_control_flow(node.body, class_stack),
            }
        ]
        orelse = node.orelse
        # A sole nested If is `elif`; an If alongside other statements is a real
        # `else` body that happens to start with an if.
        while len(orelse) == 1 and isinstance(orelse[0], ast.If):
            branches.append(
                {
                    "type": "elif",
                    "label": _unparse(orelse[0].test),
                    "calls": call_tuples(orelse[0].test),
                    "body": build_control_flow(orelse[0].body, class_stack),
                }
            )
            orelse = orelse[0].orelse
        if orelse:
            branches.append(
                {
                    "type": "else",
                    "label": "",
                    "calls": [],
                    "body": build_control_flow(orelse, class_stack),
                }
            )
        return {"kind": "if", "branches": branches}

    if isinstance(node, (ast.For, ast.AsyncFor)):
        prefix = "async for" if isinstance(node, ast.AsyncFor) else "for"
        return {
            "kind": "loop",
            "loop": "for",
            "label": f"{prefix} {_unparse(node.target)} in {_unparse(node.iter)}",
            "calls": call_tuples(node.iter),
            "body": build_control_flow(node.body, class_stack),
            "orelse": build_control_flow(node.orelse, class_stack),
        }

    if isinstance(node, ast.While):
        return {
            "kind": "loop",
            "loop": "while",
            "label": f"while {_unparse(node.test)}",
            "calls": call_tuples(node.test),
            "body": build_control_flow(node.body, class_stack),
            "orelse": build_control_flow(node.orelse, class_stack),
        }

    if isinstance(node, (ast.With, ast.AsyncWith)):
        prefix = "async with" if isinstance(node, ast.AsyncWith) else "with"
        return {
            "kind": "with",
            "label": f"{prefix} {', '.join(_unparse(item) for item in node.items)}",
            "calls": [call for item in node.items for call in call_tuples(item)],
            "body": build_control_flow(node.body, class_stack),
        }

    if isinstance(node, _TRY_NODES):
        handlers = []
        for handler in node.handlers:
            # handler.name is a plain str in Python 3; the old isinstance check
            # against ast.Name never matched, so `as err` was always dropped.
            label = "except"
            if handler.type is not None:
                label += f" {_unparse(handler.type)}"
            if handler.name:
                label += f" as {handler.name}"
            handlers.append(
                {"label": label, "body": build_control_flow(handler.body, class_stack)}
            )
        return {
            "kind": "try",
            "body": build_control_flow(node.body, class_stack),
            "handlers": handlers,
            "orelse": build_control_flow(node.orelse, class_stack),
            "finalbody": build_control_flow(node.finalbody, class_stack),
        }

    match_node = getattr(ast, "Match", None)
    if match_node is not None and isinstance(node, match_node):
        cases = [
            {
                "label": _unparse(case.pattern),
                "guard": _unparse(case.guard) if case.guard is not None else "",
                "body": build_control_flow(case.body, class_stack),
            }
            for case in node.cases
        ]
        if cases:
            return {
                "kind": "match",
                "label": f"match {_unparse(node.subject)}",
                "cases": cases,
            }

    if isinstance(node, ast.Return):
        return {
            "kind": "return",
            "value": _unparse(node.value) if node.value is not None else "",
            "calls": call_tuples(node),
        }

    if isinstance(node, ast.Raise):
        return {"kind": "raise", "text": _unparse(node), "calls": call_tuples(node)}

    return {"kind": "stmt", "text": _unparse(node), "calls": call_tuples(node)}


def ir_children(node: dict) -> List[dict]:
    """Every IR node nested inside `node`, across all of its body slots."""
    children: List[dict] = []
    for key in ("body", "orelse", "finalbody"):
        children.extend(node.get(key) or [])
    for group in ("branches", "handlers", "cases"):
        for item in node.get(group) or []:
            children.extend(item.get("body") or [])
    return children


def collect_symbols(structure: List[dict]) -> Dict[str, Set[str]]:
    """Collect names defined in this file so calls can be classified as internal."""
    symbols: Dict[str, Set[str]] = {
        "functions": set(),
        "classes": set(),
        "methods": set(),
    }

    def walk(nodes: List[dict]) -> None:
        """Record any definitions in `nodes`, then recurse into their bodies."""
        for node in nodes:
            kind = node.get("kind")
            if kind == "def":
                key = "methods" if node.get("is_method") else "functions"
                symbols[key].add(node.get("qualname", ""))
            elif kind == "class":
                symbols["classes"].add(node.get("qualname", ""))
            walk(ir_children(node))

    walk(structure)
    return symbols


# ============================================================
# Execution Ordering
# ============================================================


def execution_order(code_graph_dict: Dict) -> List[str]:
    """Depth-first node order from the call graph, entry points first.

    Iterative: the recursive version rescanned every edge per node (O(V*E)) and
    was the reason the module raised its own recursion limit.
    """
    adjacency: Dict[str, List[str]] = {}
    targets = set()
    for edge in code_graph_dict.get("edges", []):
        adjacency.setdefault(edge["source"], []).append(edge["target"])
        targets.add(edge["target"])

    nodes = list(code_graph_dict.get("nodes", []))
    roots = [node for node in nodes if node not in targets] or nodes

    order: List[str] = []
    visited: Set[str] = set()
    for root in roots:
        stack = [root]
        while stack:
            current = stack.pop()
            if current in visited:
                continue
            visited.add(current)
            order.append(current)
            stack.extend(reversed(adjacency.get(current, [])))
    order.extend(node for node in nodes if node not in visited)
    return order


def entry_point_names(control_flow_structure: List[dict]) -> List[str]:
    """Names called from module-level code, in the order they are called.

    These are what actually runs when the file is executed - typically `main`
    from an `if __name__ == "__main__":` block - so the diagram should open
    with them rather than with whichever node the call graph happened to visit
    first. Returns an empty list for a module with no executable body.
    """
    names: List[str] = []

    def walk(nodes: List[dict]) -> None:
        for node in nodes:
            if node.get("kind") in ("def", "class"):
                continue  # a definition is not an invocation
            for target, _ in node.get("calls") or []:
                if target not in names:
                    names.append(target)
            for branch in node.get("branches") or []:
                for target, _ in branch.get("calls") or []:
                    if target not in names:
                        names.append(target)
            walk(ir_children(node))

    walk(control_flow_structure)
    return names


def reorganize_control_flow(
    code_graph_dict: Dict, control_flow_structure: List[dict]
) -> List[dict]:
    """Order top-level definitions: entry points first, then execution order.

    Matching is by exact qualified name, and unmatched elements keep their
    source order instead of being discarded. The old substring match paired
    `get` with `get_all_calls` and silently dropped every element that matched
    no graph node - including `if __name__ == "__main__":` blocks.
    """
    ranks = {name: index for index, name in enumerate(execution_order(code_graph_dict))}
    unranked = len(ranks)
    entry = entry_point_names(control_flow_structure)

    def sort_key(index: int, node: dict) -> Tuple[int, int, int]:
        name = node.get("qualname") or node.get("name", "")
        if name in entry:
            return (0, entry.index(name), index)
        return (1, ranks.get(name, unranked), index)

    definitions = [
        (index, node)
        for index, node in enumerate(control_flow_structure)
        if node.get("kind") in ("def", "class")
    ]
    definitions.sort(key=lambda item: sort_key(item[0], item[1]))
    others = [
        node
        for node in control_flow_structure
        if node.get("kind") not in ("def", "class")
    ]
    return others + [node for _, node in definitions]


# ============================================================
# PlantUML Activity Diagram Renderer
# ============================================================


class PlantUMLRenderer:
    """Render control-flow IR as a PlantUML activity diagram.

    Completes the diagram work carried as todos in earlier versions:
      todo3   every function, class and method is its own partition
      todo4   partition color distinguishes functions, classes and methods
      todo5   internal calls are drawn as labelled arrows to the callee
      todo6   call / method call / instantiation each get a distinct arrow style
      todo7   try/except renders as switch/case instead of stacked partitions
      todo8   else and finally sections get their own colored markers
      todo9   imports and module globals are grouped in their own partition
      todo10  ==separators== divide imports, functions, classes and module body
      todo11  signatures, arguments and return values are shown on the diagram
    """

    def __init__(
        self, symbols: Optional[Dict[str, Set[str]]] = None, title: str = ""
    ) -> None:
        symbols = symbols or {}
        self.functions = set(symbols.get("functions", ()))
        self.classes = set(symbols.get("classes", ()))
        self.methods = set(symbols.get("methods", ()))
        self.title = title
        self.lines: List[str] = []
        self.depth = 0
        self.owner_stack: List[str] = []

    # --- text helpers ---

    @staticmethod
    def _escape(text: str) -> str:
        """Flatten a code fragment into a safe one-line PlantUML label.

        `__text__` is Creole for underline, so Python dunders render as an
        underlined stub with the underscores eaten: `__init__` becomes a
        underlined "init", and `__name__` vanishes from the diagram entirely.
        Prefixing each `__` with the Creole escape `~` keeps them literal.
        `**` and `//` need no escaping - they only mark up when paired around
        text - and `~` is special only before a markup character, so a bitwise
        `~flags` survives untouched.
        """
        text = " ".join(str(text).split()).replace('"', "'")
        return text.replace("__", "~__")

    def _label(self, text: str) -> str:
        """Escape and hard-wrap; PlantUML renders a literal \\n as a line break."""
        text = self._escape(text)
        if len(text) <= PUML_MAX_LABEL:
            return text
        return "\\n".join(textwrap.wrap(text, PUML_MAX_LABEL) or [text])

    def _short(self, text: str) -> str:
        """Escape and truncate - for partition titles and switch/case labels."""
        text = self._escape(text)
        if len(text) <= PUML_MAX_LABEL:
            return text
        return text[: PUML_MAX_LABEL - 3] + "..."

    # --- emission ---

    def emit(self, text: str = "") -> None:
        """Append one line at the current indent depth."""
        self.lines.append(f"{'    ' * self.depth}{text}" if text else "")

    def _activity(self, label: str, color: str = "") -> None:
        """Emit an activity, optionally colored.

        The `#COLOR:text;` prefix form is deprecated: current PlantUML prints a
        warning *into the rendered diagram* and ignores the color. The
        stereotype form `:text; <<#COLOR>>` is the supported spelling and is
        what actually fills the box.
        """
        self.emit(f":{label}; <<{color}>>" if color else f":{label};")

    def _open_partition(self, name: str, color: str) -> None:
        self.emit(f'partition {color} "{self._short(name)}" {{')
        self.depth += 1

    def _close_partition(self) -> None:
        self.depth = max(0, self.depth - 1)
        self.emit("}")

    # --- call annotation (todo5, todo6, todo11) ---

    def _classify_call(self, target: str) -> Tuple[Optional[str], str]:
        """Resolve a call target to (kind, qualified name), or (None, '') if external."""
        owner = next((name for name in reversed(self.owner_stack) if name), "")
        if target.startswith("self.") and owner:
            qualified = f"{owner}.{target[len('self.') :]}"
            if qualified in self.methods:
                return "method_call", qualified
        if target in self.classes:
            return "new", target
        if target in self.functions:
            return "call", target
        if target in self.methods:
            return "method_call", target
        if owner and f"{owner}.{target}" in self.methods:
            return "method_call", f"{owner}.{target}"
        return None, ""

    def _render_calls(self, calls: List[Tuple[str, List[str]]]) -> None:
        """Draw an arrow to each distinct internal callee of a statement."""
        seen: Set[str] = set()
        for target, args in calls or []:
            kind, resolved = self._classify_call(target)
            if kind is None or resolved in seen:
                continue
            seen.add(resolved)
            arrow, verb = PUML_ARROW[kind]
            shown = self._short(", ".join(args))
            prefix = "new " if kind == "new" else ""
            self.emit(f"{arrow} {verb};")
            self._activity(f"{prefix}<b>{resolved}</b>({shown})", PUML_COLOR[kind])

    # --- element rendering ---

    def render_nodes(self, nodes: List[dict]) -> None:
        """Render every IR node in a body list."""
        for node in nodes or []:
            self.render_node(node)

    def render_node(self, node: dict) -> None:
        """Dispatch one IR node to its _render_<kind> handler."""
        handler = getattr(self, f"_render_{node.get('kind', 'stmt')}", None)
        (handler or self._render_stmt)(node)

    def _render_stmt(self, node: dict) -> None:
        self._activity(self._label(node.get("text", "")))
        self._render_calls(node.get("calls", []))

    _render_import = _render_stmt

    def _render_return(self, node: dict) -> None:
        self._render_calls(node.get("calls", []))
        value = self._label(node.get("value", ""))
        label = f"<b>return</b> {value}" if value else "<b>return</b>"
        self._activity(label, PUML_COLOR["return"])

    def _render_raise(self, node: dict) -> None:
        self._activity(self._label(node.get("text", "raise")), PUML_COLOR["raise"])

    def _render_if(self, node: dict) -> None:
        branches = node.get("branches") or []
        if not branches:
            return
        for position, branch in enumerate(branches):
            label = self._short(branch.get("label", ""))
            if position == 0:
                self._render_calls(branch.get("calls", []))
                self.emit(f"if ({label}) then (yes)")
            elif branch.get("type") == "else":
                self.depth = max(0, self.depth - 1)
                self.emit("else (no)")
            else:
                self.depth = max(0, self.depth - 1)
                self.emit(f"elseif ({label}) then (yes)")
            self.depth += 1
            self.render_nodes(branch.get("body", []))
        self.depth = max(0, self.depth - 1)
        self.emit("endif")

    def _render_loop(self, node: dict) -> None:
        self._render_calls(node.get("calls", []))
        marker = "each" if node.get("loop") == "for" else "true"
        self.emit(f"while ({self._short(node.get('label', 'loop'))}) is ({marker})")
        self.depth += 1
        self.render_nodes(node.get("body", []))
        self.depth = max(0, self.depth - 1)
        self.emit("endwhile (done)")
        if node.get("orelse"):
            self._activity("<b>else</b> - loop completed", PUML_COLOR["else"])
            self.render_nodes(node["orelse"])

    def _render_with(self, node: dict) -> None:
        self._render_calls(node.get("calls", []))
        self._open_partition(node.get("label", "with"), PUML_COLOR["with"])
        self._render_body_or_pass(node.get("body", []))
        self._close_partition()

    def _render_try(self, node: dict) -> None:
        # todo7: the try/except fan-out is a switch, not a stack of partitions.
        self.emit("switch (try)")
        self.emit("case (try body)")
        self.depth += 1
        self._render_body_or_pass(node.get("body", []))
        self.depth = max(0, self.depth - 1)
        handlers = node.get("handlers") or []
        for handler in handlers:
            self.emit(f"case ({self._short(handler.get('label', 'except'))})")
            self.depth += 1
            self._render_body_or_pass(handler.get("body", []))
            self.depth = max(0, self.depth - 1)
        if not handlers:
            self.emit("case (exception propagates)")
            self.depth += 1
            self._activity("propagate", PUML_COLOR["except"])
            self.depth = max(0, self.depth - 1)
        self.emit("endswitch")
        # todo8: else/finally are visually distinct rather than silently merged.
        if node.get("orelse"):
            self._activity("<b>else</b> - no exception raised", PUML_COLOR["else"])
            self.render_nodes(node["orelse"])
        if node.get("finalbody"):
            self._activity("<b>finally</b> - always runs", PUML_COLOR["finally"])
            self.render_nodes(node["finalbody"])

    def _render_match(self, node: dict) -> None:
        self.emit(f"switch ({self._short(node.get('label', 'match'))})")
        for case in node.get("cases") or []:
            label = case.get("label", "_")
            if case.get("guard"):
                label = f"{label} if {case['guard']}"
            self.emit(f"case ({self._short(label)})")
            self.depth += 1
            self._render_body_or_pass(case.get("body", []))
            self.depth = max(0, self.depth - 1)
        self.emit("endswitch")

    def _render_def(self, node: dict) -> None:
        # todo3/todo4: one partition per definition, colored by what it is.
        kind = "method" if node.get("is_method") else "function"
        keyword = "async def" if node.get("is_async") else "def"
        qualname = node.get("qualname") or node.get("name", "")
        signature = node.get("signature", "")
        self._open_partition(f"{kind} {qualname}({signature})", PUML_COLOR[kind])
        self._activity(f"<b>{keyword}</b> {self._short(qualname)}", PUML_COLOR[kind])
        self._emit_signature_note(node)
        self.owner_stack.append(node.get("owner", ""))
        self._render_body_or_pass(node.get("body", []))
        self.owner_stack.pop()
        self._close_partition()

    def _render_class(self, node: dict) -> None:
        bases = ", ".join(node.get("bases") or [])
        qualname = node.get("qualname") or node.get("name", "")
        title = f"class {qualname}({bases})" if bases else f"class {qualname}"
        self._open_partition(title, PUML_COLOR["class"])
        self._activity(f"<b>class</b> {self._short(qualname)}", PUML_COLOR["class"])
        if bases:
            self.emit("note right")
            self.emit(f"  <b>inherits</b>: {self._short(bases)}")
            self.emit("end note")
        self.owner_stack.append(qualname)
        self._render_body_or_pass(node.get("body", []))
        self.owner_stack.pop()
        self._close_partition()

    # --- shared fragments ---

    def _emit_signature_note(self, node: dict) -> None:
        """todo11: surface arguments, return values and decorators."""
        rows = []
        if node.get("args"):
            rows.append(f"<b>args</b>: {self._short(', '.join(node['args']))}")
        if node.get("returns"):
            unique = list(dict.fromkeys(node["returns"]))
            rows.append(f"<b>returns</b>: {self._short(', '.join(unique))}")
        if node.get("decorators"):
            rows.append(
                f"<b>decorators</b>: {self._short(', '.join(node['decorators']))}"
            )
        if not rows:
            return
        self.emit("note right")
        for row in rows:
            self.emit(f"  {row}")
        self.emit("end note")

    def _render_body_or_pass(self, body: List[dict]) -> None:
        """Render a body, guaranteeing at least one activity inside the block."""
        if body:
            self.render_nodes(body)
        else:
            self._activity("pass")

    # --- document assembly ---

    def render_document(self, structure: List[dict]) -> str:
        """Render a complete @startuml..@enduml activity diagram."""
        self.lines, self.depth, self.owner_stack = [], 0, []
        self.emit("@startuml")
        if self.title:
            self.emit(f"title {self._escape(self.title)}")
        for style in PUML_STYLE:
            self.emit(style)
        self.emit("start")

        sections = bucket_top_level(structure)
        if not any(sections.values()):
            self.emit(":empty module;")
        else:
            # todo9/todo10: grouped, separated, in execution reading order.
            # Module Body precedes the definitions because it is what actually
            # runs on import - the `if __name__ == "__main__":` entry point -
            # and reorganize_control_flow hoists whatever it calls to the front
            # of Functions, so the diagram opens the way the program does.
            self._emit_section("Imports and Globals", sections["globals"], "globals")
            self._emit_section("Module Body", sections["module"], "module")
            self._emit_section("Functions", sections["functions"], None)
            self._emit_section("Classes", sections["classes"], None)

        self.emit("stop")
        self.emit("@enduml")
        return "\n".join(self.lines) + "\n"

    def _emit_section(
        self, header: str, nodes: List[dict], wrapper: Optional[str]
    ) -> None:
        """Emit a separator plus the section's nodes, optionally in a partition."""
        if not nodes:
            return
        self.emit(PUML_SECTION.format(label=header))
        if wrapper:
            self._open_partition(header, PUML_COLOR[wrapper])
            self.render_nodes(nodes)
            self._close_partition()
        else:
            self.render_nodes(nodes)


def bucket_top_level(structure: List[dict]) -> Dict[str, List[dict]]:
    """Split top-level IR nodes into diagram sections."""
    sections: Dict[str, List[dict]] = {
        "globals": [],
        "functions": [],
        "classes": [],
        "module": [],
    }
    for node in structure or []:
        kind = node.get("kind")
        if kind in ("import", "stmt"):
            sections["globals"].append(node)
        elif kind == "def":
            sections["functions"].append(node)
        elif kind == "class":
            sections["classes"].append(node)
        else:
            sections["module"].append(node)
    return sections


# ============================================================
# Summary Diagram
# ============================================================
#
# A full activity diagram renders every statement. For a large module that is
# both unreadable (py2dataset.py itself is ~1,100 activities) and too large for
# the PlantUML web renderer, which carries the whole diagram in the URL. The
# summary keeps the structural skeleton - one partition per definition, its
# signature note, and its internal call arrows - and replaces each body with a
# single tally activity.

# key -> (singular, plural) for the tally label
_SUMMARY_KINDS = (
    ("statements", "statement", "statements"),
    ("branches", "branch", "branches"),
    ("loops", "loop", "loops"),
    ("try_blocks", "try block", "try blocks"),
    ("matches", "match", "matches"),
    ("returns", "return", "returns"),
    ("raises", "raise", "raises"),
)

# IR kind -> tally key
_SUMMARY_TALLY = {
    "stmt": "statements",
    "import": "statements",
    "if": "branches",
    "loop": "loops",
    "try": "try_blocks",
    "match": "matches",
    "return": "returns",
    "raise": "raises",
}


def _summary_label(stats: Dict[str, int]) -> str:
    """Render a tally dict as '12 statements | 3 branches | 1 loop'."""
    parts = []
    for key, singular, plural in _SUMMARY_KINDS:
        count = stats.get(key, 0)
        if count:
            parts.append(f"{count} {singular if count == 1 else plural}")
    return " | ".join(parts)


def _collect_summary(
    body: List[dict],
    stats: Dict[str, int],
    calls: List[Tuple[str, List[str]]],
    nested: List[dict],
) -> None:
    """Tally control flow in `body`, gathering its calls and nested definitions.

    Nested definitions are set aside rather than descended into: they become
    their own partitions, so their contents must not inflate the parent's tally.
    """
    for node in body or []:
        kind = node.get("kind")
        if kind in ("def", "class"):
            nested.append(node)
            continue
        tally = _SUMMARY_TALLY.get(kind)
        if tally:
            stats[tally] = stats.get(tally, 0) + 1
        calls.extend(node.get("calls") or [])
        for branch in node.get("branches") or []:
            calls.extend(branch.get("calls") or [])
        _collect_summary(ir_children(node), stats, calls, nested)


def _summarize_definition(node: dict) -> dict:
    """Replace a definition's body with a tally activity plus its nested defs."""
    if node.get("kind") not in ("def", "class"):
        return node
    stats: Dict[str, int] = {}
    calls: List[Tuple[str, List[str]]] = []
    nested: List[dict] = []
    _collect_summary(node.get("body") or [], stats, calls, nested)

    body: List[dict] = []
    label = _summary_label(stats)
    if label or calls:
        body.append({"kind": "stmt", "text": label or "calls", "calls": calls})
    body.extend(_summarize_definition(child) for child in nested)

    summarized = dict(node)
    summarized["body"] = body
    return summarized


def summarize_control_flow(structure: List[dict]) -> List[dict]:
    """Collapse statement detail, keeping definitions, calls and body tallies."""
    definitions, globals_nodes, module_nodes = [], [], []
    for node in structure or []:
        kind = node.get("kind")
        if kind in ("def", "class"):
            definitions.append(node)
        elif kind in ("import", "stmt"):
            globals_nodes.append(node)
        else:
            module_nodes.append(node)

    summary: List[dict] = []
    # "stmt" buckets to Imports and Globals; any other kind buckets to Module Body.
    for nodes, kind, fallback in (
        (globals_nodes, "stmt", "module globals"),
        (module_nodes, "module_summary", "module body"),
    ):
        if not nodes:
            continue
        stats: Dict[str, int] = {}
        calls: List[Tuple[str, List[str]]] = []
        nested: List[dict] = []
        _collect_summary(nodes, stats, calls, nested)
        summary.append(
            {"kind": kind, "text": _summary_label(stats) or fallback, "calls": calls}
        )
        summary.extend(_summarize_definition(child) for child in nested)

    summary.extend(_summarize_definition(node) for node in definitions)
    return summary


def get_plantuml(
    control_flow_structure: List[dict],
    symbols: Optional[Dict[str, Set[str]]] = None,
    title: str = "",
) -> str:
    """Render a control-flow IR as a complete PlantUML activity diagram."""
    return PlantUMLRenderer(symbols, title).render_document(control_flow_structure)


def get_code_graph(
    file_summary: dict, file_ast: ast.AST, title: str = ""
) -> Tuple[dict, List[dict], str, str]:
    """Build entire_code_graph, control_flow_structure, and both PlantUML sources."""
    try:
        entire_code_graph = code_graph(file_summary)
    except Exception as e:
        logging.warning(f"Failed building code graph for {title}: {e}")
        entire_code_graph = {"nodes": [], "edges": []}

    try:
        structure = reorganize_control_flow(
            entire_code_graph, build_control_flow(file_ast.body)
        )
        symbols = collect_symbols(structure)
        plant_uml = get_plantuml(structure, symbols, title)
        plant_uml_summary = get_plantuml(
            summarize_control_flow(structure), symbols, f"{title} (summary)"
        )
    except Exception as e:
        # A diagram failure must not cost the caller its code graph.
        logging.warning(f"Failed building control flow for {title}: {e}")
        structure = [{"kind": "stmt", "text": f"control flow unavailable: {e}"}]
        plant_uml = get_plantuml(structure, {}, title)
        plant_uml_summary = plant_uml

    return entire_code_graph, structure, plant_uml, plant_uml_summary


# ============================================================
# AST Analysis (CodeVisitor)
# ============================================================


def remove_docstring(tree: ast.AST) -> str:
    """Return the unparsed code of `tree` with every docstring removed.

    Operates on a copy: the caller's tree is reused for control-flow extraction,
    and stripping nodes out of it in place made that a hidden side effect.
    """
    tree = copy.deepcopy(tree)
    scopes = (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    for node in ast.walk(tree):
        if isinstance(node, scopes) and node.body and _is_docstring(node.body[0]):
            node.body.pop(0)
    return ast.unparse(tree)


def get_all_calls(node: ast.AST, scoped: bool = True) -> Dict[str, List[str]]:
    """Map each call target in `node` to the union of arguments it was called with.

    `scoped` keeps the walk inside the current function/class so a definition
    does not absorb the calls made by anything nested inside it.
    """
    merged: Dict[str, List[str]] = {}
    for target, args in call_tuples(node, scoped=scoped):
        # Repeated calls to the same target used to overwrite each other, so
        # only the last argument list survived.
        recorded = merged.setdefault(target, [])
        recorded.extend(arg for arg in args if arg not in recorded)
    return merged


class CodeVisitor(ast.NodeVisitor):
    """Traverse a Python AST and extract per-function/class/method details."""

    def __init__(self, code: str, tree: ast.AST) -> None:
        self.code = code
        self.tree = tree
        self.functions: Dict[str, Dict] = {}
        self.classes: Dict[str, Dict] = {}
        self.file_info: Dict[str, Union[str, list]] = {}
        # A stack, so a class nested in a class does not blank out the outer
        # one and re-file the rest of its methods as module-level functions.
        self.class_stack: List[str] = []
        self.function_depth = 0
        # Enclosing definitions, so a helper nested in `f` is keyed `f.helper`.
        # Keyed by bare name, this file's three `walk` helpers overwrote each
        # other: one survived, with another's inputs, as a single graph node.
        self.scope_stack: List[str] = []
        self.constants: List[str] = []

    @property
    def current_class(self) -> Optional[str]:
        """Innermost enclosing class, or None at module/function scope."""
        return self.class_stack[-1] if self.class_stack else None

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        """Record a function, or a method when inside a class."""
        node_type = "method" if self.current_class else "function"
        details = self.extract_details(node, node_type)
        if self.current_class:
            self.classes[self.current_class][f"class_method_{node.name}"] = details
            qualname = f"{self.current_class}.{node.name}"
        else:
            qualname = ".".join(self.scope_stack + [node.name])
            details["function_name"] = qualname
            self.functions[qualname] = details
        # Inside a function body, defs are functions and assignments are locals.
        self.class_stack.append("")
        self.scope_stack.append(qualname)
        self.function_depth += 1
        self.generic_visit(node)
        self.function_depth -= 1
        self.scope_stack.pop()
        self.class_stack.pop()

    # async def is a separate AST node; without this it was invisible to the
    # whole pipeline - absent from file_functions, the call graph and the diagram.
    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        """Record a class and push it so its methods qualify correctly."""
        owner = self.current_class
        qualname = f"{owner}.{node.name}" if owner else node.name
        self.classes[qualname] = self.extract_details(node, "class")
        self.class_stack.append(qualname)
        # Classes are keyed by their own qualname, so helpers nested in their
        # methods root at the class (`C.m.helper`), not at an enclosing function.
        saved_scope, self.scope_stack = self.scope_stack, []
        self.generic_visit(node)
        self.scope_stack = saved_scope
        self.class_stack.pop()

    def visit_Assign(self, node: ast.Assign) -> None:
        """Record module-level bindings as file constants."""
        # Only module-level bindings are file constants; this used to collect
        # every local variable in the file as well.
        if not self.function_depth and not self.current_class:
            for target in node.targets:
                if isinstance(target, ast.Name):
                    value = node.value
                    value_repr = (
                        f"'{value.value}'"
                        if isinstance(value, ast.Constant)
                        and isinstance(value.value, str)
                        else _unparse(value)
                    )
                    self.constants.append(f"{target.id}={value_repr}")
        self.generic_visit(node)

    # --- detail extraction (split into helpers for readability) ---

    def _base_fields(
        self, node: ast.AST, node_type: str, node_walk: List[ast.AST], call_data: dict
    ) -> dict:
        """Extract fields common to functions, methods, and classes."""
        node_inputs = (
            [arg.arg for arg in node.args.args]
            if node_type in ("function", "method")
            else None
        )
        node_variables = [
            ast.unparse(target)
            for subnode in node_walk
            if isinstance(subnode, ast.Assign)
            for target in subnode.targets
            if isinstance(target, ast.Name)
        ]
        # Always deduped and sorted; gating this on node_inputs left zero-arg
        # functions with duplicates in source order.
        node_variables = sorted(set((node_inputs or []) + node_variables))

        return {
            f"{node_type}_name": node.name,
            f"{node_type}_code": ast.unparse(node),
            # ast.get_docstring reads this node's own docstring. Scanning the
            # walk for the first string expression handed a function whatever
            # docstring its nested helper happened to declare.
            f"{node_type}_docstring": ast.get_docstring(node),
            f"{node_type}_inputs": node_inputs,
            f"{node_type}_defaults": (
                [ast.unparse(d) for d in node.args.defaults]
                if node_type in ("function", "method")
                else None
            ),
            f"{node_type}_returns": [
                ast.unparse(subnode.value) if subnode.value is not None else "None"
                for subnode in node_walk
                if isinstance(subnode, ast.Return)
            ],
            f"{node_type}_calls": list(call_data.keys()),
            f"{node_type}_call_inputs": call_data,
            f"{node_type}_variables": node_variables,
            f"{node_type}_decorators": (
                [ast.unparse(d) for d in node.decorator_list]
                if node.decorator_list
                else []
            ),
            f"{node_type}_annotations": [
                ast.unparse(subnode.annotation)
                for subnode in node_walk
                if isinstance(subnode, ast.AnnAssign) and subnode.annotation is not None
            ],
            f"{node_type}_properties": [
                ast.unparse(subnode)
                for subnode in node_walk
                if isinstance(subnode, ast.Attribute)
                and isinstance(subnode.ctx, ast.Store)
            ],
        }

    def _class_fields(self, node: ast.ClassDef) -> dict:
        """Extract class-specific fields: attributes, methods, inheritance, static methods."""
        return {
            "class_attributes": [
                target.attr
                for subnode in node.body
                if isinstance(subnode, ast.Assign)
                for target in subnode.targets
                if isinstance(target, ast.Attribute)
            ]
            + [
                # Annotated class-level names - dataclass and pydantic fields -
                # are attributes too; they were only ever listed as annotations.
                subnode.target.id
                for subnode in node.body
                if isinstance(subnode, ast.AnnAssign)
                and isinstance(subnode.target, ast.Name)
            ],
            "class_methods": [
                subnode.name
                for subnode in node.body
                if isinstance(subnode, (ast.FunctionDef, ast.AsyncFunctionDef))
            ],
            "class_inheritance": (
                [ast.unparse(base) for base in node.bases] if node.bases else []
            ),
            "class_static_methods": [
                subnode.name
                for subnode in node.body
                if isinstance(subnode, (ast.FunctionDef, ast.AsyncFunctionDef))
                and any(
                    isinstance(d, ast.Name) and d.id == "staticmethod"
                    for d in subnode.decorator_list
                )
            ],
        }

    def _collect_method_attributes(self, node_walk: List[ast.AST]) -> None:
        """Collect self.X = ... assignments from method bodies into class_attributes."""
        attributes = [
            target.attr
            for subnode in node_walk
            if isinstance(subnode, ast.Assign)
            for target in subnode.targets
            if isinstance(target, ast.Attribute)
            and isinstance(target.value, ast.Name)
            and target.value.id == "self"
        ]
        self.classes[self.current_class].setdefault("class_attributes", []).extend(
            attributes
        )

    def extract_details(self, node: ast.AST, node_type: str) -> dict:
        """Extract all details about a function/method/class node."""
        # Scope-limited: nested definitions are recorded separately, so their
        # returns, variables and calls must not also be attributed here.
        node_walk = own_nodes(node)
        call_data = get_all_calls(node)

        details = self._base_fields(node, node_type, node_walk, call_data)

        if node_type == "method" and self.current_class:
            self._collect_method_attributes(node_walk)
        elif node_type == "class":
            details.update(self._class_fields(node))

        return details

    def analyze(self) -> None:
        """Traverse the AST and populate file_info."""
        self.visit(self.tree)
        node_walk = list(ast.walk(self.tree))

        file_dependencies = {
            alias.name
            for subnode in node_walk
            if isinstance(subnode, ast.Import)
            for alias in subnode.names
        } | {
            # `from . import x` has module=None, which cannot be sorted against
            # the other names; record the relative package as dots instead.
            subnode.module or "." * subnode.level
            for subnode in node_walk
            if isinstance(subnode, ast.ImportFrom)
        }

        function_defs = [
            {
                func_name: {
                    "inputs": details["function_inputs"],
                    "calls": details["function_calls"],
                    "call_inputs": details["function_call_inputs"],
                    "returns": details["function_returns"],
                }
            }
            for func_name, details in self.functions.items()
        ]
        class_defs = [
            {
                class_name: {
                    "method_defs": {
                        method_name[len("class_method_") :]: {
                            "inputs": details["method_inputs"],
                            "calls": details["method_calls"],
                            "call_inputs": details["method_call_inputs"],
                            "returns": details["method_returns"],
                        }
                        for method_name, details in class_details.items()
                        if method_name.startswith("class_method_")
                    }
                }
            }
            for class_name, class_details in self.classes.items()
        ]

        self.file_info = {
            "file_code": self.code,
            "file_ast": self.tree,
            "file_dependencies": sorted(file_dependencies),
            "file_functions": list(self.functions.keys()),  # dict order = source order
            "file_classes": list(self.classes.keys()),
            "file_constants": self.constants,
            "file_summary": {
                "dependencies": sorted(file_dependencies),
                "function_defs": function_defs,
                "class_defs": class_defs,
            },
            "file_code_simplified": remove_docstring(self.tree),
        }


def get_python_file_details(file_path: str) -> Optional[Dict[str, Union[Dict, str]]]:
    """Parse a Python file and return a file_details dict (or None on failure)."""
    try:
        # tokenize.open honours a `# -*- coding: ... -*-` cookie and a BOM.
        # Reading as UTF-8 with errors="ignore" mis-decoded such files and
        # silently dropped every byte it could not decode.
        with tokenize.open(file_path) as f:
            code = f.read()
    except UnicodeDecodeError:
        logging.warning(f"Undecodable bytes replaced in file: {file_path}")
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            code = f.read()
    except (OSError, SyntaxError, LookupError) as e:
        logging.warning(f"{e} error in file: {file_path}")
        return None

    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        logging.warning(f"{e} error in file: {file_path}")
        return None

    visitor = CodeVisitor(code, tree)
    visitor.analyze()
    file_details = {
        "file_info": visitor.file_info,
        "functions": visitor.functions,
        "classes": visitor.classes,
    }

    file_summary = file_details["file_info"]["file_summary"]
    file_ast = file_details["file_info"]["file_ast"]
    entire_code_graph, control_flow_structure, plant_uml, plant_uml_summary = (
        get_code_graph(file_summary, file_ast, title=Path(file_path).name)
    )
    file_details["file_info"]["entire_code_graph"] = entire_code_graph
    file_details["file_info"]["control_flow_structure"] = control_flow_structure
    file_details["file_info"]["plant_uml"] = plant_uml
    file_details["file_info"]["plant_uml_summary"] = plant_uml_summary
    file_details["file_info"]["file_summary"] = json.dumps(file_summary).replace(
        '"', ""
    )
    del file_details["file_info"]["file_ast"]

    return file_details


# ============================================================
# Path Helpers
# ============================================================


def get_start_dir(start_dir: str = "") -> str:
    """Resolve the start directory, falling back to cwd if invalid."""
    if start_dir and not Path(start_dir).is_dir():
        logging.info(f"Start dir not valid, using cwd: {start_dir}")
        return str(Path.cwd())
    return str(Path(start_dir).resolve()) if start_dir else str(Path.cwd())


def get_output_dir(output_dir: str = "") -> str:
    """Resolve and create the output directory."""
    resolved = Path(output_dir or OUTPUT_DIR).resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    logging.info(f"Using output directory: {resolved}")
    return str(resolved)


# ============================================================
# Config Loading
# ============================================================


def get_questions(questions_pathname: str) -> List[Dict]:
    """Load questions from a JSON file. Hard-fail (sys.exit) if missing or invalid.

    Questions drive the entire dataset structure, so silent fallback to defaults
    would produce incomplete datasets without warning. Provide a valid
    py2dataset_questions.json (see the repo for the expected schema).
    """
    if not questions_pathname:
        questions_pathname = str(Path.cwd() / QUESTIONS_FILE)

    try:
        with open(questions_pathname, "r", encoding="utf-8") as f:
            questions = json.load(f)
    except FileNotFoundError:
        logging.error(
            f"Questions file not found: {questions_pathname}\n"
            f"  Provide --questions_pathname or create {QUESTIONS_FILE} in cwd.\n"
            f"  See the py2dataset repo for the expected schema."
        )
        sys.exit(1)
    except json.decoder.JSONDecodeError as e:
        logging.error(
            f"Questions file is not valid JSON: {questions_pathname}\n"
            f"  Parse error: {e}"
        )
        sys.exit(1)

    # Schema validation. Everything checked here used to surface only as the
    # same per-file failure repeated for every file in the run.
    if not isinstance(questions, list) or not questions:
        logging.error(f"Questions file must be a non-empty list: {questions_pathname}")
        sys.exit(1)
    for i, q in enumerate(questions):
        if not isinstance(q, dict) or not all(k in q for k in ("id", "text", "type")):
            logging.error(
                f"Question #{i} is missing required fields (id, text, type): {q}"
            )
            sys.exit(1)
        if q["type"] not in QUESTION_PLACEHOLDERS:
            logging.error(
                f"Question {q['id']!r} has unknown type {q['type']!r}; "
                f"expected one of {sorted(QUESTION_PLACEHOLDERS)}"
            )
            sys.exit(1)
        allowed = set(QUESTION_PLACEHOLDERS[q["type"]])
        if q["id"] == f"{q['type']}_purpose":
            allowed |= {f"{q['type']}_variables", "class_methods"}
        try:
            used = {
                field.split(".")[0].split("[")[0]
                for _, field, _, _ in string.Formatter().parse(str(q["text"]))
                if field
            }
        except ValueError as e:
            logging.error(f"Question {q['id']!r} text is not a valid template: {e}")
            sys.exit(1)
        if not used <= allowed:
            logging.error(
                f"Question {q['id']!r} uses placeholders {sorted(used - allowed)} "
                f"not available to type {q['type']!r}; allowed: {sorted(allowed)}"
            )
            sys.exit(1)
    if not any(q["id"] == "file_purpose" and q["type"] == "file" for q in questions):
        logging.error(
            f"Questions file has no 'file'-type question with id 'file_purpose': "
            f"{questions_pathname}\n  It is required: its answers build "
            f"code_details.yaml, document_code.json and sharegpt.json."
        )
        sys.exit(1)

    logging.info(f"Using questions from file: {questions_pathname}")
    return questions


def instantiate_model(model_config: Dict) -> object:
    """Import and instantiate the configured model class."""
    try:
        module_path = model_config["model_import_path"]
        module_name, class_name = module_path.rsplit(".", 1)
        ModelClass = getattr(importlib.import_module(module_name), class_name)
        # Copy before popping: model_config may be (or descend from) the module
        # level DEFAULT_MODEL_CONFIG, and consuming model_path from it made a
        # second instantiation in the same process fail with KeyError.
        model_params = dict(model_config["model_params"])
        model_path = model_params.pop("model_path")
        inference_fn_name = model_config.get("model_inference_function", "")

        if inference_fn_name:
            inference_fn = getattr(ModelClass, inference_fn_name)
            return inference_fn(model_path, **model_params)
        return ModelClass(model_path, **model_params)
    except Exception as e:
        logging.error(f"Failed to instantiate the model. Error: {e}")
        return None


def resolve_model_path(model_config: Dict, config_dir: Path) -> None:
    """Resolve a relative local model_path against the config file's directory.

    `models/foo.gguf` means "next to the config", not "next to wherever you
    happened to run from" - resolving against the cwd made --use_llm fail from
    any other directory, and the loader reports it as a confusing HuggingFace
    cache miss rather than a missing file.

    Only rewrites when the file is actually there, so a HuggingFace repo id
    (which has the same `org/name` shape as a relative path) is left alone.
    """
    params = model_config.get("inference_model", {}).get("model_params", {})
    model_path = params.get("model_path", "")
    if not model_path or Path(model_path).is_absolute():
        return
    candidate = (config_dir / model_path).resolve()
    if candidate.is_file():
        params["model_path"] = str(candidate)
        logging.info(f"Resolved model_path to: {candidate}")


def get_model(model_config_pathname: str) -> Dict:
    """Load model config from YAML, falling back to DEFAULT_MODEL_CONFIG if missing.

    Raises RuntimeError if the model cannot be instantiated. Returning a config
    with model=None only deferred the failure: every file then died on
    `NoneType has no attribute tokenize`, reported as thousands of unrelated
    per-file errors instead of one actionable message.
    """
    try:
        if not model_config_pathname:
            model_config_pathname = str(Path.cwd() / MODEL_CONFIG_FILE)
        with open(model_config_pathname, "r", encoding="utf-8") as f:
            model_config = yaml.safe_load(f)
        if not isinstance(model_config, dict) or "inference_model" not in model_config:
            raise yaml.YAMLError("not a mapping with an inference_model section")
        logging.info(f"Using model config from file: {model_config_pathname}")
        resolve_model_path(model_config, Path(model_config_pathname).resolve().parent)
    except (FileNotFoundError, yaml.YAMLError):
        logging.warning(
            f"Model config file not valid: {model_config_pathname}. "
            f"Using default model config."
        )
        model_config = copy.deepcopy(DEFAULT_MODEL_CONFIG)

    model = instantiate_model(model_config["inference_model"])
    if model is None:
        raise RuntimeError(
            f"Could not instantiate the inference model described by "
            f"{model_config_pathname}. Fix the config or drop --use_llm."
        )
    model_config["model"] = model
    return model_config


# ============================================================
# Per-File Processing
# ============================================================


def process_single_python_file(params: Dict) -> Optional[Dict]:
    """Process one Python file end-to-end. Returns a failure dict on error, None on success."""
    pathname = params["python_pathname"]
    logging.info(f"Processing file: {pathname}")

    try:
        file_details = get_python_file_details(pathname)
        if not file_details:
            return {
                "file": pathname,
                "stage": "get_python_file_details",
                "error": "returned None",
            }

        if params["model_config"] is None and params["use_llm"]:
            try:
                params["model_config"] = get_model(params["model_config_pathname"])
            except RuntimeError as e:
                # Tagged so the parent can stop the run: an unusable model fails
                # every file the same way, one spawned process at a time.
                return {"file": pathname, "stage": "get_model", "error": str(e)}

        instruct_data = get_python_datasets(
            pathname,
            file_details,
            # Posix form so the question text reads `pkg/mod.py` on every
            # platform, matching code_filename in document_code.json.
            params["relative_path"].as_posix(),
            params["questions"],
            params["model_config"],
            params["detailed"],
        )

        if not instruct_data:
            return {
                "file": pathname,
                "stage": "get_python_datasets",
                "error": "no instruct data",
            }

        save_python_data(
            file_details, instruct_data, params["relative_path"], params["output_dir"]
        )
        return None  # success
    except Exception as e:
        return {"file": pathname, "stage": "process", "error": str(e)}


def _subprocess_worker(params: Dict, result_queue: Queue) -> None:
    """Run one file in a child process and hand any failure back to the parent."""
    sys.setrecursionlimit(3000)  # the parent's raised limit does not reach a child
    try:
        result_queue.put(process_single_python_file(params))
    except Exception as e:  # the child must never die without reporting
        result_queue.put(
            {
                "file": params.get("python_pathname", ""),
                "stage": "subprocess",
                "error": str(e),
            }
        )


def process_file_in_subprocess(params: Dict) -> Optional[Dict]:
    """Process one file in its own process so the model's memory is reclaimed.

    Failures used to be unrecoverable here - a Process cannot return a value, so
    every error in --use_llm mode was invisible and report.json stayed empty.
    """
    result_queue: Queue = Queue()
    process = Process(target=_subprocess_worker, args=(params, result_queue))
    process.start()
    process.join()
    try:
        # The worker always writes exactly one item; payloads are small enough
        # to sit in the pipe buffer, so joining first cannot deadlock.
        failure = result_queue.get(timeout=5)
    except (queue.Empty, EOFError, OSError):
        failure = {
            "file": params.get("python_pathname", ""),
            "stage": "subprocess",
            "error": f"worker exited with code {process.exitcode} without reporting",
        }
    result_queue.close()
    process.close()
    return failure


def render_diagrams(output_dir: str, fmt: str = "svg") -> None:
    """Render every .puml under `output_dir` by delegating to render_puml.py.

    Imported lazily and failure is non-fatal: dataset generation must never
    depend on a Java install, so a missing JRE or plantuml.jar downgrades to a
    warning rather than losing a completed run.
    """
    try:
        import render_puml
    except ImportError:
        logging.warning("--render: render_puml.py not importable; skipping diagrams")
        return

    java = render_puml.find_java()
    jar = str(render_puml.DEFAULT_JAR)
    if not java or not Path(jar).is_file():
        logging.warning(
            "--render: need Java and plantuml.jar. Missing "
            f"{'java' if not java else jar}. Render later with: "
            f"python render_puml.py --start {output_dir}"
        )
        return

    files = render_puml.collect_puml(Path(output_dir), False, False)
    if not files:
        return
    stats = render_puml.render(files, java, jar, fmt, 65536)
    logging.info(f"Rendered {stats['ok']} diagrams ({stats['failed']} failed) to {fmt}")


def prune_orphaned_outputs(output_dir: str, start: Path, relative_root: str) -> int:
    """Delete per-file outputs whose source no longer exists under `start`.

    The composite datasets are rebuilt from every *.instruct.json in the output
    directory, so the outputs of a deleted or renamed source kept contributing
    rows on every later run. Only this run's subtree (`output_dir/<start name>`)
    is examined, so several --start targets can still share one output
    directory. Returns the number of files removed.
    """
    subtree = Path(output_dir) / start.name
    root = Path(relative_root)
    removed = 0
    for instruct in sorted(subtree.rglob("*.instruct.json")):
        relative = instruct.relative_to(output_dir)
        source = root / str(relative)[: -len(".instruct.json")]
        if source.is_file():
            continue
        stem = instruct.name[: -len(".instruct.json")]  # e.g. "module.py"
        for stale in instruct.parent.glob(f"{stem}.*"):
            if stale.is_file():
                stale.unlink()
                removed += 1
        logging.info(f"Removed stale outputs for missing source: {source}")
    if removed:
        logging.warning(
            f"Removed {removed} output files whose source is no longer under {start}"
        )
    return removed


# ============================================================
# Main Orchestrator
# ============================================================


def py2dataset(
    start: str = "",
    output_dir: str = "",
    questions_pathname: str = "",
    model_config_pathname: str = "",
    use_llm: bool = False,
    quiet: bool = False,
    single_process: bool = False,
    detailed: bool = False,
    html: bool = False,
    skip_regen: bool = False,
    render: bool = False,
) -> Dict[str, List[Dict]]:
    """Generate datasets by processing Python files within a directory.

    Args:
        start: Starting directory or GitHub repo URL. Default: cwd.
        output_dir: Output directory. Default: ./dataset/.
        questions_pathname: Questions JSON path. Default: ./py2dataset_questions.json.
        model_config_pathname: Model config YAML path. Default: ./py2dataset_model_config.yaml.
        use_llm: Use LLM for file-purpose answers. Default: False.
        quiet: Limit logging. Default: False.
        single_process: If True, all files in one process (faster, may leak memory
            on large repos). If False with use_llm, each file gets its own process
            (slower, bounded memory). Default: False.
        detailed: Per-code-object LLM analysis. Default: False.
        html: Also write HTML outputs. Default: False.
        render: Also render .puml diagrams to .svg (needs Java). Default: False.
        skip_regen: Skip files whose source hash is unchanged. Default: False.

    Returns:
        Dict with key "instruct_list" containing the combined instruction dataset.
    """
    sys.setrecursionlimit(3000)  # AST parsing of deeply-nested code can exceed default
    logging.getLogger().setLevel(logging.WARNING if quiet else logging.INFO)

    if detailed and not use_llm:
        # DatasetGenerator forces detailed off without a model, so the run would
        # otherwise succeed silently and produce exactly nothing extra.
        logging.warning(
            "--detailed has no effect without --use_llm: per-code-object "
            "documentation requires a model. Ignoring --detailed."
        )

    model_config = (
        get_model(model_config_pathname) if use_llm and single_process else None
    )
    resolved_output_dir = get_output_dir(output_dir)
    questions = get_questions(questions_pathname)

    params = {
        "output_dir": resolved_output_dir,
        "model_config_pathname": model_config_pathname,
        "questions": questions,
        "use_llm": use_llm,
        "model_config": model_config,
        "detailed": detailed,
    }

    failures: List[Dict] = []
    # Resolved once: these are constants for the whole walk.
    resolved_start = Path(get_start_dir(start))
    relative_root = str(resolved_start.parent)
    start_path = Path(start)
    processed = 0

    for python_pathname in sorted(start_path.rglob("*.py")):
        # Exclusions apply only *below* the start directory. Testing the whole
        # path made an explicit target exclude itself - pointing --start at
        # something inside site-packages produced no output at all.
        try:
            walked_parts = python_pathname.relative_to(start_path).parts
        except ValueError:
            walked_parts = python_pathname.parts
        if (
            any(d in walked_parts for d in EXCLUDE_DIRS)
            or python_pathname.name == "__init__.py"
            # rglob matches directories too, and repos really do contain
            # directories named like `QuantEcon.py`.
            or not python_pathname.is_file()
        ):
            continue

        params["python_pathname"] = str(python_pathname)
        # os.path.relpath, not Path.relative_to: the latter raises when the
        # target is not under the root, rather than walking up with "..".
        params["relative_path"] = Path(os.path.relpath(python_pathname, relative_root))
        instruct_pathname = Path(resolved_output_dir) / params[
            "relative_path"
        ].with_suffix(".py.instruct.json")
        hash_pathname = Path(str(instruct_pathname) + ".sha1")

        # --- skip_regen: hash-based ---
        if skip_regen and instruct_pathname.exists() and hash_pathname.exists():
            try:
                stored_hash = hash_pathname.read_text(encoding="utf-8").strip()
                if stored_hash == file_hash(python_pathname):
                    continue
            except Exception:
                pass  # If hash read fails, regenerate

        # --- process (own process per file, or inline) ---
        if model_config is None and use_llm:
            failure = process_file_in_subprocess(params)
        else:
            failure = process_single_python_file(params)
        if failure and failure.get("stage") == "get_model":
            # Not a per-file problem: nothing can succeed without the model, so
            # stop here instead of spawning one doomed process per file.
            raise RuntimeError(failure["error"])
        if failure:
            failures.append(failure)
        processed += 1

        # --- hash sidecar for skip_regen: only a successful run earns one ---
        # Writing it whenever an instruct file existed let a failed run stamp a
        # stale output as current, so the next --skip_regen skipped the file.
        try:
            if failure is None and instruct_pathname.exists():
                hash_pathname.write_text(file_hash(python_pathname), encoding="utf-8")
            elif failure and hash_pathname.exists():
                hash_pathname.unlink()
        except Exception:
            pass

    logging.info(f"Processed {processed} files ({len(failures)} failed)")

    # --- failure report: written on failure, removed again by a clean run ---
    report_path = Path(resolved_output_dir) / "report.json"
    if failures:
        write_file({"failures": failures, "total": len(failures)}, report_path)
        logging.warning(f"{len(failures)} files failed. See {report_path} for details.")
    elif report_path.exists():
        report_path.unlink()  # or a previous run's failures read as this run's

    prune_orphaned_outputs(resolved_output_dir, resolved_start, relative_root)
    combined = combine_json_files(resolved_output_dir, html, questions)
    if render:
        render_diagrams(resolved_output_dir)
    return combined


# ============================================================
# GitHub & CLI Helpers
# ============================================================


def clone_github_repo(url: str) -> str:
    """Clone (or fetch + reset) a GitHub repo and return the local path."""
    try:
        repo_name = Path(url).stem
        repo_path = Path.cwd() / "githubrepos" / repo_name
        if repo_path.exists():
            repo = Repo(repo_path)
            remote = repo.remote()
            remote.fetch()
            # Reset to the fetched remote tip. Resetting to the local branch's
            # own commit was a no-op, so a re-run never saw new upstream commits.
            try:
                upstream = f"{remote.name}/{repo.active_branch.name}"
            except TypeError:  # detached HEAD
                upstream = f"{remote.name}/HEAD"
            repo.git.reset("--hard", upstream)
        else:
            Repo.clone_from(url, repo_path)
        return str(repo_path)
    except (
        GitCommandError,
        InvalidGitRepositoryError,
        NoSuchPathError,
        ValueError,
    ) as e:
        logging.error(f"Error processing repository {url}: {e}")
        return ""


def get_bool_from_input(input_str: str, current_value: bool) -> bool:
    """Parse a yes/no/true/false string from interactive input."""
    s = input_str.lower()
    if s in ("t", "true", "y", "yes"):
        return True
    if s in ("f", "false", "n", "no"):
        return False
    return current_value


# ============================================================
# CLI Argument Parser (hand-rolled for Windows path compatibility)
# ============================================================
#
# We deliberately do NOT use argparse because it mishandles values that look
# like flags (e.g. --start C:\repo\-backup) and depends on the shell to do
# argv splitting correctly. This parser operates on the joined arg string and
# supports three forms:
#
#   --flag                  (boolean, no value)
#   --arg value             (space-separated, value may be quoted)
#   --arg=value             (equals form, value may be quoted)
#
# The space-separated form is what Windows tab-autocomplete produces (the shell
# wraps paths in quotes, which we strip). The equals form is a convenience.

# Default parameter values
_DEFAULT_PARAMS: Dict = {
    "start": ".",
    "output_dir": "./dataset/",
    "questions_pathname": "./py2dataset_questions.json",
    "model_config_pathname": "./py2dataset_model_config.yaml",
    "use_llm": False,
    "quiet": False,
    "single_process": False,
    "detailed": False,
    "html": False,
    "skip_regen": False,
    "render": False,
    "I": False,
}


def parse_args(argv: List[str]) -> Dict:
    """Parse CLI arguments. Supports --flag, --arg value, and --arg=value.

    See the module docstring above for rationale on not using argparse.
    """
    params = dict(_DEFAULT_PARAMS)
    arg_string = " ".join(argv[1:])

    for arg in list(params.keys()):
        # Form 1: --arg=value
        eq_token = f"--{arg}="
        if eq_token in arg_string:
            value = arg_string.split(eq_token, 1)[1]
            # Value ends at next " --" or end of string
            value = value.split(" --", 1)[0].strip('"')
            if isinstance(params[arg], bool):
                params[arg] = value.lower() in ("true", "1", "yes", "t", "y")
            else:
                params[arg] = value
            arg_string = arg_string.replace(f"{eq_token}{value}", "", 1)
            continue

        # Form 2: --arg value (space-separated)
        # Also handles --arg as the last token (boolean only)
        space_token = f"--{arg} "
        end_token = f"--{arg}"  # for boolean at end of string
        if space_token in arg_string:
            if isinstance(params[arg], bool):
                # Boolean flag with a trailing space - treat as flag, ignore value
                params[arg] = True
                arg_string = arg_string.replace(end_token, "", 1)
            else:
                value = (
                    arg_string.split(space_token, 1)[1].split(" --", 1)[0].strip('"')
                )
                params[arg] = value
                arg_string = arg_string.replace(f"{space_token}{value}", "", 1)
        elif (
            arg_string.endswith(end_token)
            or f" {end_token}" in arg_string
            or arg_string == end_token
        ):
            # Boolean flag at end of args or standalone
            if isinstance(params[arg], bool):
                params[arg] = True
                arg_string = arg_string.replace(end_token, "", 1)

    return params


# ============================================================
# Entry Point
# ============================================================


def main() -> None:
    """CLI entry point. See module docstring at top of file for options."""
    # --help / -h
    if len(sys.argv) == 1 or "-h" in sys.argv or "--help" in sys.argv:
        print(__doc__)
        sys.exit(0)

    # --version
    if "--version" in sys.argv:
        print(f"py2dataset {__version__}")
        sys.exit(0)

    params = parse_args(sys.argv)

    # Interactive mode
    if params.pop("I"):
        print("Interactive mode, enter new values or press enter to keep.")
        for arg, value in params.items():
            user_input = input(f"{arg} [{value}]: ").strip()
            params[arg] = (
                get_bool_from_input(user_input, value)
                if isinstance(value, bool)
                else user_input or value
            )
            print(f"{arg}: {params[arg]}")

    # Resolve start: GitHub URL -> clone; valid dir -> use as-is; else cwd
    if params["start"].startswith("https://github.com/"):
        params["start"] = clone_github_repo(params["start"])
        if not params["start"]:
            sys.exit(1)  # already logged; do not quietly fall back to the cwd
    elif not Path(params["start"]).is_dir():
        # Loud: a mistyped --start used to analyse the cwd without a word.
        logging.warning(
            f"--start {params['start']!r} is not a directory; using cwd {Path.cwd()}"
        )
        params["start"] = str(Path.cwd())

    try:
        py2dataset(**params)
    except RuntimeError as e:
        logging.error(str(e))
        sys.exit(1)


if __name__ == "__main__":
    main()
