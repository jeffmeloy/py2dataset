#!/usr/bin/env python3
"""
py2dataset - Generate structured datasets from Python source code.

Analyzes Python files via AST and produces JSON/YAML/HTML datasets
(instruction/input/output triplets, document/code pairs, ShareGPT-style
conversations) suitable for understanding codebases or training LLMs.

Usage:
    python py2dataset.py [options]
    python py2dataset.py --help     (lists every option)

Requires Python 3.10+.

Version: 3.3.0
"""

__version__ = "3.3.0"

# ============================================================
# Imports
# ============================================================

import sys
import re
import ast
import string
import argparse
import copy
import json
import queue
import hashlib
import logging
import importlib
import textwrap
import tokenize
from pathlib import Path
from html import escape
from typing import Dict, Iterator, List, NamedTuple, Set, Union, Optional, Tuple
from multiprocessing import Process, Queue

import yaml
import networkx as nx


# ============================================================
# Constants & Defaults
# ============================================================

QUESTIONS_FILE = "py2dataset_questions.json"
MODEL_CONFIG_FILE = "py2dataset_model_config.yaml"
OUTPUT_DIR = "datasets"
# Layout of an output directory:
#   composite/                the combined datasets (sharegpt.json, ...)
#   <repo>/<path>.py.html     one interactive page per source file
#   <repo>/data/<path>.py.*   every other per-file output
COMPOSITE_DIR = "composite"
DATA_DIR = "data"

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

logging.basicConfig(level=logging.INFO)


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
            # libyaml when present: details files are large, and the pure
            # Python loader is several times slower.
            return yaml.load(f, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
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


def file_hash(path: Path, salt: str = "") -> str:
    """SHA-1 hex digest of `salt` plus a file's contents (for skip_regen)."""
    h = hashlib.sha1(salt.encode("utf-8"))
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
        column_width = round(100 / len(dataset[0]), 2)
        for key in dataset[0]:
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


def combine_outputs(
    directory: str,
    html: bool = False,
    instruct: bool = False,
    document_code: bool = False,
    sharegpt: bool = True,
) -> Dict[str, List[Dict]]:
    """Build the combined datasets for an output directory.

    Each JSON dataset is written only when its flag is set:
      - instruct.json       instruction/input/output rows, from the per-file
                            .instruct.json files (which need --instruct too)
      - document_code.json  document/code pairs
      - sharegpt.json       system/human/gpt conversations
    The last two come from the per-file .details.yaml, which holds the source
    and the model-written documentation, so they exist only for files the
    model documented. code_details.yaml (merged per-file YAMLs) is always
    written. All of them go to <directory>/composite/. Returns the datasets
    built, keyed by name.
    """
    logging.info(f"Combining outputs in {directory}")
    out_dir = Path(directory)
    composite_dir = out_dir / COMPOSITE_DIR
    composite_dir.mkdir(parents=True, exist_ok=True)
    datasets: Dict[str, List[Dict]] = {}

    # Sorted: rglob yields directory order, which differs between filesystems.
    if instruct:
        rows: List[Dict] = []
        for json_file in sorted(out_dir.rglob("*.instruct.json")):
            try:
                file_rows = read_file(json_file)
            except Exception as e:
                logging.info(f"Failed reading: {json_file}. Error: {e}")
                continue
            if isinstance(file_rows, list):
                rows.extend(file_rows)
        datasets["instruct"] = rows

    if document_code or sharegpt:
        pairs = []
        for details_file in sorted(out_dir.rglob("*.details.yaml")):
            try:
                file_info = read_file(details_file)["file_info"]
            except Exception as e:
                logging.info(f"Failed reading: {details_file}. Error: {e}")
                continue
            if file_info.get("purpose"):
                # <repo>/data/pkg/mod.py.details.yaml -> <repo>/pkg/mod.py
                repo, _data, *rest = details_file.relative_to(out_dir).parts
                name = "/".join([repo, *rest])
                pairs.append(
                    {
                        "document": file_info["purpose"],
                        "code": f"```python\n{file_info['file_code']}\n```",
                        "code_filename": name[: -len(".details.yaml")],
                    }
                )
        if document_code:
            datasets["document_code"] = pairs
        if sharegpt:
            system_value = (
                "Generate functional Python code that meets the intent of the Code Documentation. "
                "If the Code Documentation is incomplete or unclear, use your judgement to complete the code."
            )
            datasets["sharegpt"] = []
            for pair in pairs:
                conversations = [
                    {"from": "system", "value": system_value},
                    {
                        "from": "human",
                        "value": f"Create Python code based on this documentation: {pair['document']}",
                    },
                    {"from": "gpt", "value": pair["code"]},
                ]
                datasets["sharegpt"].append(
                    {
                        "conversations": conversations,
                        "nbytes": sum(
                            len(conv["value"].encode("utf-8")) for conv in conversations
                        ),
                        "source": pair["code_filename"],
                    }
                )

    for name, data in datasets.items():
        write_file(data, composite_dir / f"{name}.json")
        logging.info(f"Wrote {len(data)} entries to {name}.json")

    # --- code_details.yaml (concatenated) ---
    code_details_chunks = []
    for yaml_file in sorted(out_dir.rglob("*.code_details.yaml")):
        try:
            code_details_chunks.append(yaml_file.read_text(encoding="utf-8"))
        except Exception as e:
            logging.info(f"Failed reading: {yaml_file}. Error: {e}")
    (composite_dir / "code_details.yaml").write_text(
        "\n".join(code_details_chunks), encoding="utf-8"
    )

    if html:
        logging.info("Converting JSON files to HTML")
        convert_json_to_html(str(composite_dir))

    return datasets


# ============================================================
# Code Graph Visualization
# ============================================================


CALL_GRAPH_TEMPLATE = Path(__file__).resolve().parent / "call_graph_template.html"


def _call_depth(G: nx.DiGraph) -> Dict[str, int]:
    """Assign each node a layer: callers before the things they call.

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


def definitions_of(file_details: Dict) -> Dict[str, Tuple[str, Dict]]:
    """Every definition in a file: qualified name -> (kind, its details dict).

    kind is function, class or method, which is also the prefix of that
    dict's keys (`function_code`, `method_inputs`, ...).
    """
    definitions = {
        name: ("function", info) for name, info in file_details["functions"].items()
    }
    for class_name, class_info in file_details["classes"].items():
        definitions[class_name] = ("class", class_info)
        for method_name, info in methods_of(class_info):
            definitions[f"{class_name}.{method_name}"] = ("method", info)
    return definitions


def write_call_graph_html(
    file_details: Dict, title: str, output_file: Path, diagram_dir: str = ""
) -> None:
    """Write the call graph as one self-contained, interactive HTML page.

    The page lays nodes out by call depth and lets the reader search, hide
    library and builtin calls (typically most of the graph), and click a
    definition to see its callers, callees, signature, docstring and source.
    A second view shows the file's logic flow as a collapsible outline, and a
    third browses everything details.yaml records: the AST facts for each
    definition and, when a model was used, its documentation. A fourth
    shows the rendered activity diagrams, which it loads from `diagram_dir`
    (a path relative to the page) once they have been rendered.
    Everything is inline - no network access, no dependencies.
    """
    graph = file_details["file_info"]["entire_code_graph"]
    if not graph["nodes"]:
        return  # nothing to draw

    G = nx.DiGraph()
    G.add_nodes_from(graph["nodes"])
    G.add_edges_from((edge["source"], edge["target"]) for edge in graph["edges"])
    depth = _call_depth(G)

    definitions = definitions_of(file_details)  # anything else is external
    nodes = []
    for name in graph["nodes"]:
        kind, info = definitions.get(name, ("external", {}))
        nodes.append(
            {
                "id": name,
                "kind": kind,
                "depth": depth[name],
                # Everything details.yaml records about the definition, with
                # the `function_` / `class_` / `method_` key prefix removed. A
                # class's methods are nodes of their own.
                "details": {
                    key[len(kind) + 1 :]: value
                    for key, value in info.items()
                    if not key.startswith(METHOD_KEY)
                },
            }
        )
    edges = [
        {
            "source": edge["source"],
            "target": edge["target"],
            "args": edge.get("target_inputs") or [],
        }
        for edge in graph["edges"]
    ]
    # "</" must not appear inside a <script> block.
    file_info = file_details["file_info"]
    data = json.dumps(
        {
            "nodes": nodes,
            "edges": edges,
            "flow": file_info.get("logic_flow", []),
            # The rendered activity diagrams, present once render_puml.py
            # (or --render) has run.
            "diagrams": {
                "summary": f"{diagram_dir}{title}.summary.png",
                "detailed": f"{diagram_dir}{title}.detailed.svg",
            },
            "file": {
                "purpose": file_info.get("purpose", ""),
                "dependencies": file_info.get("file_dependencies", []),
                "constants": file_info.get("file_constants", []),
            },
        }
    )
    data = data.replace("</", "<\\/")
    page = CALL_GRAPH_TEMPLATE.read_text(encoding="utf-8")
    page = page.replace("__TITLE__", escape(title)).replace("/*DATA*/null", data)
    output_file.write_text(page, encoding="utf-8")


def save_python_data(
    file_details: dict,
    instruct_list: list,
    relative_path: Path,
    output_dir: str,
    instruct: bool = False,
) -> None:
    """Save per-file outputs: .details.yaml, .code_details.yaml, the two
    PlantUML sources, the .html page, and - only when `instruct` is set -
    .instruct.json.

    `relative_path` starts with the repo's own directory name. The page is
    written to <output_dir>/<repo>/<path>.py.html and everything else to
    <output_dir>/<repo>/data/<path>.py.*, so the pages can be browsed without
    wading through the data files.

    Two diagrams are written per file. .detailed.puml draws every statement,
    one definition at a time. .summary.puml is the logic flow: it starts at
    the entry point, keeps only the branches and loops that lead to a call
    into the file's own code, and follows those calls. The same flow is kept
    in .details.yaml as file_info.logic_flow.

    The plant_uml fields and control_flow_structure are popped from file_details
    before writing .details.yaml to keep the YAML compact - the canonical
    PlantUML sources live in the standalone .puml files.
    """
    repo, *below_repo = relative_path.parent.parts
    page_dir = Path(output_dir, repo, *below_repo)
    output_subdir = Path(output_dir, repo, DATA_DIR, *below_repo)
    output_subdir.mkdir(parents=True, exist_ok=True)
    page_dir.mkdir(parents=True, exist_ok=True)
    base_name = relative_path.name

    # Extract diagrams before writing details.yaml (so they don't bloat the YAML)
    plant_uml = file_details["file_info"].pop("plant_uml", "")
    plant_uml_summary = file_details["file_info"].pop("plant_uml_summary", "")
    file_details["file_info"].pop("control_flow_structure", None)

    if instruct:
        write_file(instruct_list, output_subdir / f"{base_name}.instruct.json")
    write_file(file_details, output_subdir / f"{base_name}.details.yaml")

    output_text = file_details["file_info"].get("code_qa_response", "")
    (output_subdir / f"{base_name}.code_details.yaml").write_text(
        output_text, encoding="utf-8"
    )

    # Standalone PlantUML source files
    if plant_uml:
        (output_subdir / f"{base_name}.detailed.puml").write_text(
            plant_uml, encoding="utf-8"
        )
    if plant_uml_summary:
        (output_subdir / f"{base_name}.summary.puml").write_text(
            plant_uml_summary, encoding="utf-8"
        )

    try:
        write_call_graph_html(
            file_details,
            base_name,
            page_dir / f"{base_name}.html",
            # From the page up to <repo>/, then down into data/.
            "/".join([".."] * len(below_repo) + [DATA_DIR, *below_repo, ""]),
        )
    except Exception as e:
        logging.error(f"Error creating graph for {base_name}: {e}", exc_info=True)


# ============================================================
# Utility: unique_join
# ============================================================


def unique_join(items: object) -> str:
    """Comma-join the distinct, non-empty items of a list, in first-seen order."""
    if not isinstance(items, (list, tuple)):
        items = [] if items is None else [items]
    texts = (str(item).strip() for item in items)
    return ", ".join(dict.fromkeys(text for text in texts if text))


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
        file_details: dict,
        base_name: str,
        questions: List[dict],
        model_config: Optional[dict] = None,
        detailed: bool = False,
    ) -> None:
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
        # Why the model produced no documentation, when it did not. The
        # structural rows are still returned; the caller reports this.
        self.llm_error = ""

    # --- response formatting ---

    def format_response(self, documentation: Optional[str] = None) -> None:
        """Serialize code_qa_dict to YAML, under the file name, onto file_details."""
        body = self.code_qa_dict
        if documentation is not None:
            body = {"Code Documentation": [documentation], **body}
        text = yaml.dump(
            {self.base_name: body},
            Dumper=_NoAliasDumper,
            width=float("inf"),
            sort_keys=False,
            default_flow_style=False,
            indent=2,
        )
        self.code_qa_response = re.sub(r"\n\s*\n", "\n", text).strip()
        self.file_details["file_info"]["code_qa_response"] = self.code_qa_response

    # --- LLM interaction ---

    def _build_prompt(
        self, context: str, query: str, code_objects: Optional[str] = None
    ) -> Union[str, List[dict]]:
        """Build one prompt. `code_objects` defaults to the whole QA block; the
        detailed pass passes the values of a single fact instead.

        With `prompt_template: "chat"` the result is a system and a user
        message, and the model's own chat template (stored in the GGUF) does
        the formatting. Otherwise it is one string, laid out by the template
        text in the config.
        """
        values = {
            "context": context,
            "query": query,
            "code_objects": (
                self.code_qa_response if code_objects is None else code_objects
            ),
        }
        system_prompt = self.model_config["system_prompt"]
        instruction_prompt = self.model_config["instruction_prompt"]
        template = self.model_config["prompt_template"]
        if template == "chat":
            return [
                {"role": "system", "content": system_prompt.format(**values)},
                {"role": "user", "content": instruction_prompt.format(**values)},
            ]
        return template.format(
            system_prompt=system_prompt, instruction_prompt=instruction_prompt
        ).format(**values)

    def _generate(self, prompt: Union[str, List[dict]]) -> str:
        """Run one completion and return its text.

        llama.cpp returns a CreateCompletionResponse mapping and defaults
        max_tokens to 16, so generation settings must be passed per call rather
        than at construction. A backend that returns a plain string still works.
        """
        params = self.model_config["inference_model"].get("generation_params", {})
        if isinstance(prompt, list):  # chat messages: the model's own template
            response = self.llm.create_chat_completion(messages=prompt, **params)
            return response["choices"][0]["message"]["content"] or ""
        response = self.llm(prompt, **params)
        if isinstance(response, str):
            return response
        try:
            return response["choices"][0]["text"]
        except (KeyError, IndexError, TypeError):
            return str(response)

    def _token_count(self, prompt: Union[str, List[dict]]) -> int:
        """Length of `prompt` in tokens; llama.cpp tokenizes bytes, not str."""
        if isinstance(prompt, list):
            # The chat template adds a few role markers around each message.
            text = "\n".join(message["content"] for message in prompt)
            return self._token_count(text) + 8 * len(prompt)
        try:
            return len(self.llm.tokenize(prompt.encode("utf-8")))
        except TypeError:
            return len(self.llm.tokenize(prompt))

    def _clean_llm_response(self, raw: str) -> str:
        """Strip stop tokens, any thinking block, and extra blank lines."""
        raw = re.sub(r"<think>.*?</think>\s*", "", raw, flags=re.DOTALL)
        return (
            re.sub(r"\n\s*\n", "\n\n", raw)
            .replace("<|im_end|>", "")
            .replace("</|im_end|>", "")
        )

    def _prompt_budget(self) -> int:
        """Largest prompt, in tokens, that leaves room to generate; 0 = unlimited.

        At most 70% of the window, and never so much that max_tokens of output
        would run past the end of it.
        """
        inference = self.model_config["inference_model"]
        n_ctx = inference.get("model_params", {}).get("n_ctx") or 0
        max_tokens = inference.get("generation_params", {}).get("max_tokens") or 0
        return max(1, min(int(0.70 * n_ctx), n_ctx - max_tokens)) if n_ctx else 0

    def _fits_context(self, prompt: str) -> Tuple[bool, int]:
        """(whether `prompt` is within the budget, its size in tokens)."""
        budget = self._prompt_budget()
        size = self._token_count(prompt) if budget else 0
        return size <= budget, size

    def get_response_from_llm(self, query: str, context: str) -> str:
        """Ask the model to document the file, shrinking the context to fit.

        Tries the full source, then the source without docstrings, then the
        structural summary, then no context. On failure returns "" and records
        why in llm_error.
        """
        info = self.file_details["file_info"]
        for attempt in (
            str(context),
            f"```python\n{info['file_code_simplified']}\n```",
            f"```python\n{info['file_summary']}\n```",
            "",
        ):
            context = attempt
            prompt = self._build_prompt(context, query)
            fits, size = self._fits_context(prompt)
            logging.info(f"***Context Size: {size}")
            if fits:
                break
        else:
            self.llm_error = (
                f"prompt of {size} tokens exceeds the budget of "
                f"{self._prompt_budget()}; raise n_ctx in the model config"
            )

        response = ""
        if not self.llm_error:
            try:
                response = self._clean_llm_response(self._generate(prompt))
                response = "\n".join(line.lstrip() for line in response.split("\n"))
                if not response.strip():
                    self.llm_error = "model returned an empty response"
            except Exception as error:
                self.llm_error = f"generation failed: {error}"
        if self.llm_error:
            logging.error(f"No documentation for {self.base_name}: {self.llm_error}")
            return ""

        logging.info(f"***Overall Response: {response}")
        if self.detailed:
            # With no source context left, the collected facts stand in for it.
            self.get_detailed_response(context or str(self.code_qa_list), response)
        self.format_response(documentation=response)
        info["purpose"] = response
        return response

    def get_detailed_response(self, context: str, response: str) -> None:
        """Ask the model about each fact the analysis recorded, one at a time.

        One completion per code_qa_list entry - "Inputs to `f`", "Calls made
        in `f`", "Returns from `f`" and so on. Each prompt carries the source
        and the file's documentation as context, and the AST-derived values
        for that one fact as its code objects, so the model is asked a narrow
        question about names it has been handed rather than a broad one about
        a whole function.
        """
        summary_context = f"{context}\nCode Summary:\n{response}"
        definitions = definitions_of(self.file_details)
        for item in self.code_qa_list:
            try:
                key = list(item.keys())[0]  # e.g. "Inputs to `f`"
                value = list(item.values())[0][0]  # the AST answer, as text
                query = (
                    f"Describe the Purpose and Significance of these {key}: "
                    f"[{value}] and Explain what each of these {key} does in the code."
                )
                prompt = self._build_prompt(summary_context, query, code_objects=value)
                # Drop the shared context before giving up on the item.
                if not self._fits_context(prompt)[0]:
                    prompt = self._build_prompt("", query, code_objects=value)
                    if not self._fits_context(prompt)[0]:
                        logging.warning(
                            f"Skipping detailed response for {key}: "
                            f"prompt exceeds the context budget"
                        )
                        continue

                item_response = self._clean_llm_response(self._generate(prompt))
                logging.info(f"\n***Itemized Response: {query}\n{item_response}")

                # Annotate the instruct rows that state this fact.
                for instruct_item in self.instruct_list:
                    if instruct_item["instruction"].startswith(key):
                        instruct_item["output"] += f"\n\nPurpose:\n{item_response}"

                # Record the purpose beside the fact in code_details: under
                # object -> aspect for "Inputs to `f`", under the key itself
                # for file-level facts such as "Dependencies".
                purpose = item_response.strip()
                if "`" in key:
                    code_object, aspect = key.split("`")[1], key.split()[0]
                    facts = self.code_qa_dict.setdefault(code_object, {})
                    facts[aspect] = {"Value": facts.get(aspect, ""), "Purpose": purpose}
                    # ...and on the definition's entry in details.yaml, so a
                    # dataset can be built from that file alone.
                    if code_object in definitions:
                        kind, info = definitions[code_object]
                        info.setdefault(f"{kind}_purpose", {})[aspect] = purpose
                else:
                    self.code_qa_dict[key] = {
                        "Value": self.code_qa_dict.get(key, ""),
                        "Purpose": purpose,
                    }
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
            response = unique_join(info.get(question_id))

        if response and response != "None":
            self.instruct_list.append(
                {
                    "instruction": query,
                    "input": context,
                    "output": str(response).strip(),
                }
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
                for name, method_info in methods_of(class_info):
                    context = f"```python\n{method_info['method_code']}\n```"
                    query = question_text.format(
                        filename=self.base_name,
                        class_name=class_name,
                        method_name=f"{class_name}.{name}",
                    )
                    self.process_question(question_id, query, context, method_info)
        else:  # function or class
            for name, info in self.file_details[
                self.QUESTION_MAPPING[question_type]
            ].items():
                context = f"```python\n{info[f'{question_type}_code']}\n```"
                mapping = {f"{question_type}_name": name}
                if question_id == f"{question_type}_purpose" and self.use_llm:
                    # *_variables already includes the inputs.
                    mapping[f"{question_type}_variables"] = unique_join(
                        info.get(f"{question_type}_variables")
                    )
                    if question_type == "class":
                        mapping["class_methods"] = unique_join(
                            info.get("class_methods")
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


# ============================================================
# Code Graph (networkx DiGraph builder)
# ============================================================


# A class's details dict holds each of its methods under this key prefix.
METHOD_KEY = "class_method_"


def methods_of(class_info: Dict) -> Iterator[Tuple[str, Dict]]:
    """Yield (method name, method details) for each method of a class."""
    for key, value in class_info.items():
        if key.startswith(METHOD_KEY):
            yield key[len(METHOD_KEY) :], value


class CallResolver:
    """Decide what a name in this file refers to.

    The one place that answers "is this call internal, and to what?" - the call
    graph, both PlantUML diagrams and the graph colouring all ask here, so they
    cannot disagree. Names are the qualified names CodeVisitor assigns:
    `func`, `outer.inner`, `Class`, `Class.method`, `Class.method.helper`.
    """

    def __init__(
        self,
        functions: Dict[str, Dict],
        classes: Dict[str, Dict],
        assigned_calls: Optional[Dict[str, Dict[str, str]]] = None,
    ) -> None:
        # scope -> {variable: what was called to produce it}; see CodeVisitor.
        self.assigned_calls = assigned_calls or {}
        self.functions = set(functions)
        self.classes = set(classes)
        self.methods = {
            f"{class_name}.{method_name}"
            for class_name, class_info in classes.items()
            for method_name, _ in methods_of(class_info)
        }

    def kind(self, name: str) -> str:
        """function / class / method, or external for anything not defined here."""
        if name in self.classes:
            return "class"
        if name in self.methods:
            return "method"
        if name in self.functions:
            return "function"
        return "external"

    def owner_class(self, caller: str) -> str:
        """The innermost class enclosing `caller` ('' when there is none)."""
        owners = [
            name
            for name in self.classes
            if caller == name or caller.startswith(f"{name}.")
        ]
        return max(owners, key=len, default="")

    def resolve(self, caller: str, target: str) -> Tuple[str, str]:
        """Resolve a call made in `caller` to (kind, qualified name).

        `self.x` resolves against the caller's own class, and a bare name
        resolves innermost-first through the helpers nested in the caller and
        its enclosing functions. A bare name is never a sibling method: inside
        `C.open`, `open(path)` is the builtin. A call through a variable that
        was assigned an instance (`g = Gen()` ... `g.run()`) resolves to that
        class's method. Unresolved targets come back as ("external", target).
        """
        owner = self.owner_class(caller)
        if target.startswith("self."):
            qualified = f"{owner}.{target[len('self.') :]}"
            if owner and qualified in self.methods:
                return "method", qualified
        receiver, _, attribute = target.rpartition(".")
        if receiver:
            # Where the receiver may have been assigned: the caller and its
            # enclosing functions, its class (for self.x), then the module.
            scopes = [owner, ""]
            scope = caller
            while scope:
                scopes.insert(-2, scope)
                scope = scope.rpartition(".")[0]
            for scope in scopes:
                made_by = self.assigned_calls.get(scope, {}).get(receiver)
                if made_by and made_by != target:
                    kind, name = self.resolve(caller, made_by)
                    if kind == "class" and f"{name}.{attribute}" in self.methods:
                        return "method", f"{name}.{attribute}"
                    break
        scope = caller
        while scope:
            candidate = f"{scope}.{target}"
            if candidate in self.functions:
                return "function", candidate
            scope = scope.rpartition(".")[0]
        return self.kind(target), target


def code_graph(
    file_summary: Dict[str, Union[Dict, str]], resolver: CallResolver
) -> Dict[str, Union[List[str], List[Dict]]]:
    """Build a directed graph of function/method/class calls from file_summary."""
    G = nx.DiGraph()

    def signature_data(signature: Optional[dict]) -> dict:
        """Edge annotations describing the callee: its inputs and returns."""
        if not signature:
            return {}
        return {
            "target_inputs": signature.get("inputs"),
            # sorted, not list(set(...)): set order varies per process with
            # hash randomization, which would make output non-reproducible.
            "target_returns": sorted(set(signature.get("returns", []))),
        }

    # Details of every caller and callee, by qualified name. Classes and their
    # methods become nodes first, then functions, then externals as called.
    details: Dict[str, dict] = {}
    for class_def in file_summary["class_defs"]:
        for class_name, class_details in class_def.items():
            G.add_node(class_name)
            for method_name, method_details in class_details["method_defs"].items():
                qualified = f"{class_name}.{method_name}"
                details[qualified] = method_details
                G.add_edge(class_name, qualified, **signature_data(method_details))
    for function_def in file_summary["function_defs"]:
        details.update(function_def)
        G.add_nodes_from(function_def)

    for source, source_details in list(details.items()):
        call_inputs = source_details.get("call_inputs") or {}
        for called in source_details["calls"]:
            kind, target = resolver.resolve(source, called)
            # Instantiating a class is a call to its __init__.
            data = signature_data(
                details.get(f"{target}.__init__" if kind == "class" else target)
            )
            if called in call_inputs:
                data["target_inputs"] = call_inputs[called]  # the real arguments
            G.add_edge(source, target, **data)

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
}

# Keyed by what CallResolver says the callee is: (arrow, verb, activity color).
PUML_CALL = {
    "function": ("-[#1971C2]->", "calls", "#DBE4FF"),
    "method": ("-[#6741D9,dashed]->", "invokes", "#E5DBFF"),
    "class": ("-[#C92A2A,dotted]->", "instantiates", "#FFDEEB"),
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


def argument_names(args: ast.arguments) -> List[str]:
    """Every parameter name of a signature, in declaration order.

    `args.args` alone is only the plain positional-or-keyword parameters:
    `def f(a, b, /, c, *rest, key=None, **extra)` has six, not one.
    """
    names = [arg.arg for arg in args.posonlyargs + args.args]
    if args.vararg:
        names.append(args.vararg.arg)
    names += [arg.arg for arg in args.kwonlyargs]
    if args.kwarg:
        names.append(args.kwarg.arg)
    return names


def bound_names(nodes: List[ast.AST]) -> List[str]:
    """Names bound by the statements in `nodes`, in source order.

    Covers assignment in all its forms: plain, annotated, augmented, tuple
    unpacking, loop targets, `with ... as` and the walrus. Comprehension
    targets are left out - they are scoped to the comprehension.
    """
    targets: List[ast.AST] = []
    for node in nodes:
        if isinstance(node, ast.Assign):
            targets.extend(node.targets)
        elif isinstance(
            node, (ast.AnnAssign, ast.AugAssign, ast.NamedExpr, ast.For, ast.AsyncFor)
        ):
            targets.append(node.target)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            targets.extend(
                item.optional_vars for item in node.items if item.optional_vars
            )
    return [
        sub.id
        for target in targets
        for sub in ast.walk(target)
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store)
    ]


def return_values(nodes: List[ast.AST]) -> List[str]:
    """Source text of every `return` in `nodes`; a bare return reads 'None'."""
    return [
        _unparse(node.value) if node.value is not None else "None"
        for node in nodes
        if isinstance(node, ast.Return)
    ]


class Scope(NamedTuple):
    """Where a definition sits, which fixes its qualified name.

    Shared by CodeVisitor and the control-flow builder so both name a
    definition the same way: `func`, `outer.inner`, `Class`, `Class.method`,
    `Class.method.helper`.
    """

    owner: str = ""  # innermost enclosing class; '' inside any function body
    function: str = ""  # qualified name of the innermost enclosing function

    def qualify(self, name: str, is_class: bool = False) -> str:
        """Qualified name of a definition called `name` made in this scope."""
        if self.owner:
            return f"{self.owner}.{name}"
        if self.function and not is_class:
            return f"{self.function}.{name}"
        return name

    def in_function(self, qualname: str) -> "Scope":
        """Scope of a function body: its defs are helpers, not methods."""
        return Scope(function=qualname)

    def in_class(self, qualname: str) -> "Scope":
        """Scope of a class body: its defs are methods of `qualname`."""
        return Scope(owner=qualname)


def build_control_flow(nodes: List[ast.AST], scope: Scope = Scope()) -> List[dict]:
    """Convert a list of AST statements into control-flow IR nodes."""
    structure = []
    for index, node in enumerate(nodes):
        if index == 0 and _is_docstring(node):
            continue  # documented elsewhere; only noise on a diagram
        structure.append(_build_node(node, scope))
    return structure


def _build_node(node: ast.AST, scope: Scope) -> dict:
    """Convert one AST statement into an IR node."""
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return {"kind": "import", "text": _unparse(node)}

    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        qualname = scope.qualify(node.name)
        return {
            "kind": "def",
            "name": node.name,
            "qualname": qualname,
            "signature": _unparse(node.args),
            "args": argument_names(node.args),
            "returns": return_values(own_nodes(node)),
            "is_async": isinstance(node, ast.AsyncFunctionDef),
            "is_method": bool(scope.owner),
            "decorators": [_unparse(dec) for dec in node.decorator_list],
            "body": build_control_flow(node.body, scope.in_function(qualname)),
        }

    if isinstance(node, ast.ClassDef):
        qualname = scope.qualify(node.name, is_class=True)
        return {
            "kind": "class",
            "name": node.name,
            "qualname": qualname,
            "bases": [_unparse(base) for base in node.bases],
            "decorators": [_unparse(dec) for dec in node.decorator_list],
            "body": build_control_flow(node.body, scope.in_class(qualname)),
        }

    if isinstance(node, ast.If):
        branches = [
            {
                "type": "if",
                "label": _unparse(node.test),
                "calls": call_tuples(node.test),
                "body": build_control_flow(node.body, scope),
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
                    "body": build_control_flow(orelse[0].body, scope),
                }
            )
            orelse = orelse[0].orelse
        if orelse:
            branches.append(
                {
                    "type": "else",
                    "label": "",
                    "calls": [],
                    "body": build_control_flow(orelse, scope),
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
            "body": build_control_flow(node.body, scope),
            "orelse": build_control_flow(node.orelse, scope),
        }

    if isinstance(node, ast.While):
        return {
            "kind": "loop",
            "loop": "while",
            "label": f"while {_unparse(node.test)}",
            "calls": call_tuples(node.test),
            "body": build_control_flow(node.body, scope),
            "orelse": build_control_flow(node.orelse, scope),
        }

    if isinstance(node, (ast.With, ast.AsyncWith)):
        prefix = "async with" if isinstance(node, ast.AsyncWith) else "with"
        return {
            "kind": "with",
            "label": f"{prefix} {', '.join(_unparse(item) for item in node.items)}",
            "calls": [call for item in node.items for call in call_tuples(item)],
            "body": build_control_flow(node.body, scope),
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
                {"label": label, "body": build_control_flow(handler.body, scope)}
            )
        return {
            "kind": "try",
            "body": build_control_flow(node.body, scope),
            "handlers": handlers,
            "orelse": build_control_flow(node.orelse, scope),
            "finalbody": build_control_flow(node.finalbody, scope),
        }

    match_node = getattr(ast, "Match", None)
    if match_node is not None and isinstance(node, match_node):
        cases = [
            {
                "label": _unparse(case.pattern),
                "guard": _unparse(case.guard) if case.guard is not None else "",
                "body": build_control_flow(case.body, scope),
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

    def __init__(self, resolver: CallResolver, title: str = "") -> None:
        self.resolver = resolver
        self.title = title
        self.lines: List[str] = []
        self.depth = 0
        # Qualified names of the definitions being rendered, innermost last.
        self.scope_stack: List[str] = []

    # --- text helpers ---

    @staticmethod
    def _escape(text: str) -> str:
        """Flatten a code fragment into a safe one-line PlantUML label.

        Creole markup pairs would otherwise restyle code and eat characters:
        `__init__` underlines "init", `{**a, **b}` bolds "a, ", `a // b // c`
        italicises "b", and `"--x" "--y"` strikes text through. Prefixing each
        marker with the Creole escape `~` keeps it literal. `~` is special
        only before a markup character, so a bitwise `~flags` is untouched.
        """
        text = " ".join(str(text).split()).replace('"', "'")
        for marker in ("__", "**", "//", "--"):
            text = text.replace(marker, f"~{marker}")
        return text

    def _label(self, text: str) -> str:
        """Escape and hard-wrap; PlantUML renders a literal \\n as a line break."""
        text = self._escape(text)
        if len(text) <= PUML_MAX_LABEL:
            return text
        # A wrapped line that starts with * or # would become a Creole list item.
        lines = textwrap.wrap(text, PUML_MAX_LABEL) or [text]
        return "\\n".join(f"~{line}" if line[0] in "*#" else line for line in lines)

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

    def _render_calls(self, calls: List[Tuple[str, List[str]]]) -> None:
        """Draw an arrow to each distinct internal callee of a statement."""
        caller = self.scope_stack[-1] if self.scope_stack else ""
        seen: Set[str] = set()
        for target, args in calls or []:
            kind, resolved = self.resolver.resolve(caller, target)
            if kind == "external" or resolved in seen:
                continue
            seen.add(resolved)
            arrow, verb, color = PUML_CALL[kind]
            shown = self._short(", ".join(args))
            prefix = "new " if kind == "class" else ""
            self.emit(f"{arrow} {verb};")
            self._activity(f"{prefix}<b>{resolved}</b>({shown})", color)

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

    def _render_call(self, node: dict) -> None:
        """A logic-flow call: an activity, plus the callee's flow if expanded."""
        callee, name = node["callee"], node["name"]
        prefix = "new " if callee == "class" else ""
        label = f"{prefix}<b>{self._short(name)}</b>({self._short(', '.join(node['args']))})"
        if not node.get("body"):
            self._activity(label, PUML_CALL[callee][2])
            return
        self._open_partition(name, PUML_COLOR[callee])
        self._activity(label, PUML_CALL[callee][2])
        self.render_nodes(node["body"])
        self._close_partition()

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
        self.scope_stack.append(qualname)
        self._render_body_or_pass(node.get("body", []))
        self.scope_stack.pop()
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
        self.scope_stack.append(qualname)
        self._render_body_or_pass(node.get("body", []))
        self.scope_stack.pop()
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

    def render_document(
        self, sections: List[Tuple[str, List[dict], Optional[str]]]
    ) -> str:
        """Render a complete @startuml..@enduml activity diagram.

        `sections` is a list of (title, nodes, wrapper): a section with a
        wrapper is drawn inside a partition of that color and title.
        """
        self.lines, self.depth, self.scope_stack = [], 0, []
        self.emit("@startuml")
        if self.title:
            self.emit(f"title {self._escape(self.title)}")
        for style in PUML_STYLE:
            self.emit(style)
        self.emit("start")
        if not any(nodes for _, nodes, _ in sections):
            self.emit(":nothing to show;")
        for title, nodes, wrapper in sections:
            if nodes and wrapper:
                self._open_partition(title, PUML_COLOR[wrapper])
                self.render_nodes(nodes)
                self._close_partition()
            else:
                self.render_nodes(nodes)
        self.emit("stop")
        self.emit("@enduml")
        return "\n".join(self.lines) + "\n"


def detailed_sections(
    structure: List[dict],
) -> List[Tuple[str, List[dict], Optional[str]]]:
    """Sections of the detailed diagram: every statement of the file.

    Module Body precedes the definitions because it is what actually runs -
    the `if __name__ == "__main__":` entry point - and reorganize_control_flow
    hoists whatever it calls to the front of the functions, so the diagram
    opens the way the program does.
    """
    by_kind: Dict[str, List[dict]] = {}
    for node in structure or []:
        kind = node.get("kind")
        bucket = kind if kind in ("def", "class") else "module"
        if kind in ("import", "stmt"):
            bucket = "globals"
        by_kind.setdefault(bucket, []).append(node)
    return [
        ("Imports and Globals", by_kind.get("globals", []), "globals"),
        ("Module Body", by_kind.get("module", []), "module"),
        ("Functions", by_kind.get("def", []), None),
        ("Classes", by_kind.get("class", []), None),
    ]


# ============================================================
# Logic Flow (the summary diagram)
# ============================================================
#
# The detailed diagram draws every statement, one definition at a time. The
# logic flow answers "what does this file do": it starts where execution
# starts, keeps only the branches and loops that lead to a call into this
# file's own code, and follows each such call into the function it reaches.
#
# It is an IR of its own, built from the control-flow IR:
#   call  {callee: function|method|class|external, name, args, body}   body
#         is the callee's own flow when it is expanded here, else []. External
#         calls appear only in the full flow, never in the summary diagram.
#   if / loop / try / match   as in the control-flow IR, bodies pruned

# How many calls deep the summary *diagram* follows before it stops expanding,
# so the picture stays a summary. The flow kept in details.yaml and shown in
# the HTML page, where it can be collapsed, is followed all the way down.
# Either way a function is expanded once, where it is first reached.
FLOW_DEPTH = 4


def build_logic_flow(
    structure: List[dict],
    resolver: CallResolver,
    max_depth: Optional[int] = None,
    externals: bool = False,
) -> List[dict]:
    """Build the logic flow of a file as a list of {title, flow} sections.

    `max_depth` limits how many calls deep it follows; None means no limit.
    `externals` also keeps library and builtin calls, as leaves, along with
    the branches and loops that lead only to them.

    A script has one section, its entry point (the module-level code). A file
    with no module-level calls - most library modules - gets one section per
    function or method that nothing else in the file calls.
    """
    definitions: Dict[str, dict] = {}

    def collect(nodes: List[dict]) -> None:
        for node in nodes:
            if node.get("kind") == "def":
                definitions[node["qualname"]] = node
            collect(ir_children(node))

    collect(structure)
    expanded: Set[str] = set()

    def header_calls(node: dict) -> List[Tuple[str, List[str]]]:
        """Calls made by a node itself: its statement, test or loop header."""
        calls = list(node.get("calls") or [])
        for branch in node.get("branches") or []:
            calls += branch.get("calls") or []
        return calls

    def call_nodes(calls: List, caller: str, depth: int) -> List[dict]:
        """One `call` node per distinct internal callee, expanded if new."""
        nodes: List[dict] = []
        for target, args in calls:
            kind, name = resolver.resolve(caller, target)
            if any(node["name"] == name for node in nodes):
                continue
            if kind == "external" and not externals:
                continue
            # Instantiating a class runs its __init__.
            owner = f"{name}.__init__" if kind == "class" else name
            body: List[dict] = []
            within_depth = max_depth is None or depth < max_depth
            if owner in definitions and owner not in expanded and within_depth:
                expanded.add(owner)
                body = prune(definitions[owner]["body"], owner, depth + 1)
            nodes.append(
                {
                    "kind": "call",
                    "callee": kind,
                    "name": name,
                    "args": args,
                    "body": body,
                }
            )
        return nodes

    def prune(nodes: List[dict], caller: str, depth: int) -> List[dict]:
        """Keep internal calls and the control structures that lead to them."""
        flow: List[dict] = []
        for node in nodes:
            kind = node.get("kind")
            if kind in ("def", "class"):
                continue  # shown where it is called, not where it is defined
            flow += call_nodes(header_calls(node), caller, depth)
            if kind == "if":
                branches = [
                    {
                        **branch,
                        "calls": [],
                        "body": prune(branch["body"], caller, depth),
                    }
                    for branch in node["branches"]
                ]
                while branches and not branches[-1]["body"]:
                    branches.pop()
                if branches:
                    flow.append({"kind": "if", "branches": branches})
            elif kind == "loop":
                body = prune(node["body"], caller, depth)
                orelse = prune(node["orelse"], caller, depth)
                if body or orelse:
                    flow.append({**node, "calls": [], "body": body, "orelse": orelse})
            elif kind == "try":
                parts = {
                    key: prune(node[key], caller, depth)
                    for key in ("body", "orelse", "finalbody")
                }
                handlers = [
                    {**handler, "body": prune(handler["body"], caller, depth)}
                    for handler in node["handlers"]
                ]
                if any(handler["body"] for handler in handlers):
                    flow.append({"kind": "try", **parts, "handlers": handlers})
                else:  # the handlers call nothing: the try is not a branch here
                    flow += parts["body"] + parts["orelse"] + parts["finalbody"]
            elif kind == "match":
                cases = [
                    {**case, "body": prune(case["body"], caller, depth)}
                    for case in node["cases"]
                ]
                if any(case["body"] for case in cases):
                    flow.append({**node, "cases": cases})
            else:  # `with` only groups statements; plain statements have no children
                flow += prune(ir_children(node), caller, depth)
        return flow

    def reaches_this_file(flow: List[dict]) -> bool:
        """True if the flow contains a call into the file's own code."""
        return any(
            node.get("kind") == "call"
            and node["callee"] != "external"
            or reaches_this_file(ir_children(node))
            for node in flow
        )

    # Module-level code is the entry point only if it calls into the file;
    # logging setup and the like do not make a library module a script.
    entry = prune(structure, "", 0)
    if reaches_this_file(entry):
        return [{"title": "Entry point", "flow": entry}]
    expanded.clear()

    def all_calls(nodes: List[dict]) -> List[Tuple[str, List[str]]]:
        calls: List[Tuple[str, List[str]]] = []
        for node in nodes:
            if node.get("kind") not in ("def", "class"):
                calls += header_calls(node) + all_calls(ir_children(node))
        return calls

    called = set()
    for qualname, definition in definitions.items():
        for target, _ in all_calls(definition["body"]):
            kind, name = resolver.resolve(qualname, target)
            called.add(f"{name}.__init__" if kind == "class" else name)
    sections = []
    for qualname, definition in definitions.items():
        if qualname in called or qualname in expanded:
            continue
        expanded.add(qualname)
        flow = prune(definition["body"], qualname, 1)
        if flow:
            sections.append({"title": qualname, "flow": flow})
    return sections


def get_code_graph(
    file_summary: dict, file_ast: ast.AST, resolver: CallResolver, title: str = ""
) -> Tuple[dict, List[dict], str, str, List[dict]]:
    """Build the call graph, the control-flow IR, the detailed and summary
    PlantUML sources, and the logic flow the summary is drawn from."""
    try:
        entire_code_graph = code_graph(file_summary, resolver)
    except Exception as e:
        logging.warning(f"Failed building code graph for {title}: {e}")
        entire_code_graph = {"nodes": [], "edges": []}

    try:
        structure = reorganize_control_flow(
            entire_code_graph, build_control_flow(file_ast.body)
        )
        logic_flow = build_logic_flow(structure, resolver, externals=True)
        summary_flow = build_logic_flow(structure, resolver, FLOW_DEPTH)
        plant_uml = PlantUMLRenderer(resolver, f"{title} (detailed)").render_document(
            detailed_sections(structure)
        )
        plant_uml_summary = PlantUMLRenderer(
            resolver, f"{title} (summary)"
        ).render_document(
            [(section["title"], section["flow"], "module") for section in summary_flow]
        )
    except Exception as e:
        # A diagram failure must not cost the caller its code graph.
        logging.warning(f"Failed building control flow for {title}: {e}")
        structure = [{"kind": "stmt", "text": f"control flow unavailable: {e}"}]
        logic_flow = []
        plant_uml = PlantUMLRenderer(resolver, title).render_document(
            [("", structure, None)]
        )
        plant_uml_summary = plant_uml

    return entire_code_graph, structure, plant_uml, plant_uml_summary, logic_flow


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
        self.scope = Scope()
        self.constants: List[str] = []
        # scope -> {variable: callee}, for every `variable = callee(...)`.
        # Lets CallResolver follow `g = Gen()` ... `g.run()` to Gen.run. A
        # `self.x = ...` is filed under the class, so all its methods see it.
        self.assigned_calls: Dict[str, Dict[str, str]] = {}

    def _record_assigned_calls(
        self, scope: str, owner: str, nodes: List[ast.AST]
    ) -> None:
        """Note each `name = callee(...)` and `self.x = callee(...)` in `nodes`."""
        for node in nodes:
            if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                continue
            if not isinstance(node.value, ast.Call):
                continue
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, (ast.Name, ast.Attribute)):
                    text = _unparse(target)
                    key = owner if owner and text.startswith("self.") else scope
                    self.assigned_calls.setdefault(key, {})[text] = _unparse(
                        node.value.func
                    )

    def _visit_inside(self, node: ast.AST, scope: "Scope") -> None:
        """Visit the children of `node` with `scope` in effect."""
        outer, self.scope = self.scope, scope
        self.generic_visit(node)
        self.scope = outer

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        """Record a function, or a method when directly inside a class."""
        owner = self.scope.owner
        qualname = self.scope.qualify(node.name)
        details = self.extract_details(node, "method" if owner else "function")
        self._record_assigned_calls(qualname, owner, own_nodes(node))
        if owner:
            self.classes[owner][f"{METHOD_KEY}{node.name}"] = details
        else:
            details["function_name"] = qualname
            self.functions[qualname] = details
        self._visit_inside(node, self.scope.in_function(qualname))

    visit_AsyncFunctionDef = visit_FunctionDef  # a separate AST node type

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        """Record a class; its methods then qualify against it."""
        qualname = self.scope.qualify(node.name, is_class=True)
        self.classes[qualname] = self.extract_details(node, "class")
        self._visit_inside(node, self.scope.in_class(qualname))

    def visit_Assign(self, node: Union[ast.Assign, ast.AnnAssign]) -> None:
        """Record module-level `NAME = value` bindings as file constants."""
        # Only module-level bindings are file constants, not locals.
        value = node.value
        if self.scope == Scope() and value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            value_repr = (
                f"'{value.value}'"
                if isinstance(value, ast.Constant) and isinstance(value.value, str)
                else _unparse(value)
            )
            self.constants.extend(
                f"{target.id}={value_repr}"
                for target in targets
                if isinstance(target, ast.Name)
            )
        self.generic_visit(node)

    visit_AnnAssign = visit_Assign  # `X: int = 1` is a constant too

    # --- detail extraction (split into helpers for readability) ---

    def _base_fields(
        self, node: ast.AST, node_type: str, node_walk: List[ast.AST], call_data: dict
    ) -> dict:
        """Extract fields common to functions, methods, and classes."""
        is_callable = node_type in ("function", "method")
        node_inputs = argument_names(node.args) if is_callable else None
        node_variables = sorted(set((node_inputs or []) + bound_names(node_walk)))

        return {
            f"{node_type}_name": node.name,
            f"{node_type}_code": ast.unparse(node),
            # ast.get_docstring reads this node's own docstring. Scanning the
            # walk for the first string expression handed a function whatever
            # docstring its nested helper happened to declare.
            f"{node_type}_docstring": ast.get_docstring(node),
            f"{node_type}_inputs": node_inputs,
            f"{node_type}_defaults": (
                [
                    ast.unparse(default)
                    # kw_defaults holds None for a keyword-only parameter
                    # that has no default.
                    for default in node.args.defaults + node.args.kw_defaults
                    if default is not None
                ]
                if is_callable
                else None
            ),
            f"{node_type}_returns": return_values(node_walk),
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
            # Names bound directly in the class body, plain or annotated
            # (dataclass and pydantic fields). `self.x` attributes are added
            # by _collect_method_attributes as each method is visited.
            "class_attributes": bound_names(node.body),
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
        self.classes[self.scope.owner]["class_attributes"].extend(attributes)

    def extract_details(self, node: ast.AST, node_type: str) -> dict:
        """Extract all details about a function/method/class node."""
        # Scope-limited: nested definitions are recorded separately, so their
        # returns, variables and calls must not also be attributed here.
        node_walk = own_nodes(node)
        call_data = get_all_calls(node)

        details = self._base_fields(node, node_type, node_walk, call_data)

        if node_type == "method":
            self._collect_method_attributes(node_walk)
        elif node_type == "class":
            details.update(self._class_fields(node))

        return details

    def analyze(self) -> None:
        """Traverse the AST and populate file_info."""
        self.visit(self.tree)
        self._record_assigned_calls("", "", own_nodes(self.tree))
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
                        method_name: {
                            "inputs": details["method_inputs"],
                            "calls": details["method_calls"],
                            "call_inputs": details["method_call_inputs"],
                            "returns": details["method_returns"],
                        }
                        for method_name, details in methods_of(class_details)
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
    entire_code_graph, control_flow_structure, plant_uml, plant_uml_summary, flow = (
        get_code_graph(
            file_summary,
            file_ast,
            CallResolver(visitor.functions, visitor.classes, visitor.assigned_calls),
            title=Path(file_path).name,
        )
    )
    file_details["file_info"]["entire_code_graph"] = entire_code_graph
    file_details["file_info"]["control_flow_structure"] = control_flow_structure
    file_details["file_info"]["plant_uml"] = plant_uml
    file_details["file_info"]["plant_uml_summary"] = plant_uml_summary
    file_details["file_info"]["logic_flow"] = flow
    file_details["file_info"]["file_summary"] = json.dumps(file_summary).replace(
        '"', ""
    )
    del file_details["file_info"]["file_ast"]

    return file_details


# ============================================================
# Path Helpers
# ============================================================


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
        # Copy before popping, so the caller's config keeps its model_path.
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
    """Load the model config YAML and instantiate the model it describes.

    Raises RuntimeError if the config is missing or invalid, or the model
    cannot be instantiated - one actionable message, rather than the same
    failure repeated for every file in the run.
    """
    pathname = Path(model_config_pathname or MODEL_CONFIG_FILE)
    required = (
        "system_prompt",
        "instruction_prompt",
        "prompt_template",
        "inference_model",
    )
    try:
        model_config = yaml.safe_load(pathname.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as e:
        raise RuntimeError(f"Cannot read model config {pathname}: {e}") from e
    if not isinstance(model_config, dict) or not all(
        k in model_config for k in required
    ):
        raise RuntimeError(
            f"Model config {pathname} must define: {', '.join(required)}"
        )
    logging.info(f"Using model config from file: {pathname}")
    resolve_model_path(model_config, pathname.resolve().parent)

    model = instantiate_model(model_config["inference_model"])
    if model is None:
        raise RuntimeError(
            f"Could not instantiate the inference model described by "
            f"{pathname}. Fix the config or drop --use_llm."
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

        generator = DatasetGenerator(
            file_details,
            # Posix form so the question text reads `pkg/mod.py` on every
            # platform, matching code_filename in document_code.json.
            params["relative_path"].as_posix(),
            params["questions"],
            params["model_config"],
            params["detailed"],
        )
        instruct_data = generator.generate()
        if not instruct_data:
            return {"file": pathname, "stage": "generate", "error": "no instruct data"}

        save_python_data(
            file_details,
            instruct_data,
            params["relative_path"],
            params["output_dir"],
            params["instruct"],
        )
        if generator.llm_error:
            # The structural outputs are saved, but the file is not done: it
            # goes in the report and gets no --skip_regen sidecar.
            return {"file": pathname, "stage": "llm", "error": generator.llm_error}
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


def render_diagrams(output_dir: str, fmt: str = "auto") -> None:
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
    logging.info(f"Rendered {stats['ok']} diagrams ({stats['failed']} failed)")


def prune_orphaned_outputs(output_dir: str, start: Path) -> int:
    """Delete per-file outputs whose source no longer exists under `start`.

    The composite datasets are rebuilt from every per-file output in the output
    directory, so the outputs of a deleted or renamed source kept contributing
    rows on every later run. Only this run's subtree (`output_dir/<start name>`)
    is examined, so several --start targets can still share one output
    directory. Returns the number of files removed.
    """
    repo_dir = Path(output_dir) / start.name
    data_dir = repo_dir / DATA_DIR
    removed = 0
    for details in sorted(data_dir.rglob("*.details.yaml")):
        relative = details.relative_to(data_dir)
        source = start / str(relative)[: -len(".details.yaml")]
        if source.is_file():
            continue
        stem = details.name[: -len(".details.yaml")]  # e.g. "module.py"
        page = repo_dir / relative.parent / f"{stem}.html"
        for stale in [page, *details.parent.glob(f"{stem}.*")]:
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
    instruct: bool = False,
    document_code: bool = False,
    sharegpt: bool = True,
) -> Dict[str, List[Dict]]:
    """Generate datasets by processing Python files within a directory.

    Args:
        start: Starting directory or GitHub repo URL. Default: cwd.
        output_dir: Output directory. Default: ./datasets/.
        questions_pathname: Questions JSON path. Default: ./py2dataset_questions.json.
        model_config_pathname: Model config YAML path. Default: ./py2dataset_model_config.yaml.
        use_llm: Use LLM for file-purpose answers. Default: False.
        quiet: Limit logging. Default: False.
        single_process: If True, all files in one process (faster, may leak memory
            on large repos). If False with use_llm, each file gets its own process
            (slower, bounded memory). Default: False.
        detailed: Per-code-object LLM analysis. Default: False.
        html: Also write HTML outputs. Default: False.
        render: Also render the summary diagrams to .png and the detailed
            diagrams to .svg (needs Java). Default: False.
        skip_regen: Skip files whose source and settings are unchanged.
            Default: False.
        instruct: Write <name>.py.instruct.json per file and the combined
            instruct.json. Default: False.
        document_code: Write document_code.json. Default: False.
        sharegpt: Write sharegpt.json. Default: True.

    Returns:
        The combined datasets that were built, keyed by name
        ("instruct", "document_code", "sharegpt").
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
    start_path = Path(start or ".").resolve()
    if not start_path.is_dir():
        raise RuntimeError(f"--start is not a directory: {start_path}")
    resolved_output_dir = get_output_dir(output_dir)
    questions = get_questions(questions_pathname)

    # Everything a file's outputs depend on besides its own source. Hashed
    # into the --skip_regen sidecar, so changing any of it regenerates.
    model_config_file = Path(model_config_pathname or MODEL_CONFIG_FILE)
    settings = json.dumps(
        [
            questions,
            instruct,
            use_llm,
            use_llm and detailed,
            model_config_file.read_text(encoding="utf-8")
            if use_llm and model_config_file.is_file()
            else "",
        ]
    )

    params = {
        "output_dir": resolved_output_dir,
        "model_config_pathname": model_config_pathname,
        "questions": questions,
        "use_llm": use_llm,
        "model_config": model_config,
        "detailed": detailed,
        "instruct": instruct,
    }

    failures: List[Dict] = []
    relative_root = start_path.parent
    processed = 0

    for python_pathname in sorted(start_path.rglob("*.py")):
        # Exclusions apply only below the start directory, so an explicit
        # --start inside site-packages does not exclude itself. rglob matches
        # directories too, and repos do contain ones named like `QuantEcon.py`.
        if (
            any(
                d in python_pathname.relative_to(start_path).parts for d in EXCLUDE_DIRS
            )
            or not python_pathname.is_file()
        ):
            continue
        # An __init__.py is worth a dataset entry only when it holds real code.
        if python_pathname.name == "__init__.py" and not re.search(
            r"^\s*(async\s+def|def|class)\s",
            python_pathname.read_text(encoding="utf-8", errors="ignore"),
            re.MULTILINE,
        ):
            continue

        params["python_pathname"] = str(python_pathname)
        params["relative_path"] = python_pathname.relative_to(relative_root)
        details_pathname = Path(
            resolved_output_dir,
            start_path.name,
            DATA_DIR,
            python_pathname.relative_to(start_path),
        ).with_suffix(".py.details.yaml")
        hash_pathname = Path(str(details_pathname) + ".sha1")
        current_hash = file_hash(python_pathname, settings)

        if (
            skip_regen
            and details_pathname.exists()
            and hash_pathname.exists()
            and hash_pathname.read_text(encoding="utf-8").strip() == current_hash
        ):
            continue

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

        # Only a successful run earns a sidecar; a failed one loses any old one,
        # so the next --skip_regen retries the file.
        if failure is None and details_pathname.exists():
            hash_pathname.write_text(current_hash, encoding="utf-8")
        elif failure:
            hash_pathname.unlink(missing_ok=True)

    logging.info(f"Processed {processed} files ({len(failures)} failed)")

    # --- failure report: written on failure, removed again by a clean run ---
    report_path = Path(resolved_output_dir) / "report.json"
    if failures:
        write_file({"failures": failures, "total": len(failures)}, report_path)
        logging.warning(f"{len(failures)} files failed. See {report_path} for details.")
    else:
        report_path.unlink(missing_ok=True)

    prune_orphaned_outputs(resolved_output_dir, start_path)
    combined = combine_outputs(
        resolved_output_dir, html, instruct, document_code, sharegpt
    )
    if render:
        render_diagrams(resolved_output_dir)
    return combined


# ============================================================
# GitHub & CLI
# ============================================================


def repo_name_from_url(url: str) -> str:
    """Directory name for a clone: the repository name, minus a trailing .git."""
    return url.rstrip("/").rsplit("/", 1)[-1].removesuffix(".git")


def clone_github_repo(url: str) -> str:
    """Clone (or fetch + reset) a GitHub repo and return the local path."""
    try:
        # Imported here: only --start <github url> needs GitPython, and
        # `import git` itself raises when no git executable is installed.
        from git import Repo
    except ImportError as e:
        logging.error(f"Cloning needs GitPython and a git executable: {e}")
        return ""
    try:
        repo_path = Path.cwd() / "githubrepos" / repo_name_from_url(url)
        if repo_path.exists():
            repo = Repo(repo_path)
            remote = repo.remote()
            remote.fetch()
            # Reset to the fetched remote tip, so a re-run sees new commits.
            try:
                upstream = f"{remote.name}/{repo.active_branch.name}"
            except TypeError:  # detached HEAD
                upstream = f"{remote.name}/HEAD"
            repo.git.reset("--hard", upstream)
        else:
            Repo.clone_from(url, repo_path)
        return str(repo_path)
    except Exception as e:  # GitPython raises several unrelated error types
        logging.error(f"Error processing repository {url}: {e}")
        return ""


# (name, default, help). A bool default makes a flag; anything else takes a value.
CLI_OPTIONS = (
    ("start", ".", "Starting directory, or a GitHub repository URL."),
    ("output_dir", "./datasets/", "Directory to write output files."),
    ("questions_pathname", f"./{QUESTIONS_FILE}", "Questions JSON file."),
    ("model_config_pathname", f"./{MODEL_CONFIG_FILE}", "Model config YAML file."),
    ("use_llm", False, "Use a language model to document each file's purpose."),
    ("quiet", False, "Limit logging."),
    (
        "single_process",
        False,
        "Process every file in one process: faster, but the model stays "
        "resident. Otherwise each file gets its own process with --use_llm.",
    ),
    ("detailed", False, "Also document each code object; requires --use_llm."),
    (
        "instruct",
        False,
        "Write the instruction/input/output rows: <name>.py.instruct.json "
        "per file and the combined instruct.json.",
    ),
    ("document_code", False, "Write document_code.json (document/code pairs)."),
    (
        "sharegpt",
        True,
        "Write sharegpt.json (system/human/gpt conversations). On by "
        "default; --sharegpt=false turns it off.",
    ),
    ("html", False, "Also write HTML versions of the JSON datasets."),
    ("skip_regen", False, "Skip files whose source and settings are unchanged."),
    (
        "render",
        False,
        "Also render summary diagrams to .png and detailed diagrams to .svg "
        "via render_puml.py (needs Java and "
        "plantuml.jar; skipped with a warning if either is missing).",
    ),
    ("I", False, "Interactive mode: prompt for each value."),
)


def cli_bool(text: str) -> bool:
    """Parse a yes/no/true/false value."""
    if text.lower() in ("t", "true", "y", "yes", "1"):
        return True
    if text.lower() in ("f", "false", "n", "no", "0"):
        return False
    raise argparse.ArgumentTypeError(f"expected true or false, got {text!r}")


def parse_args(argv: List[str]) -> Dict:
    """Parse CLI arguments into a dict keyed by option name.

    Accepts --flag, --flag=false, --arg value and --arg=value. A value may
    span several words, so an unquoted Windows path with spaces
    (`--start C:\\My Repo`) arrives intact. Unknown options are an error.
    """
    parser = argparse.ArgumentParser(
        description="Generate structured datasets from Python source code.",
        epilog="Requires Python 3.10+.",
        allow_abbrev=False,
    )
    for name, default, help_text in CLI_OPTIONS:
        if isinstance(default, bool):
            parser.add_argument(
                f"--{name}",
                nargs="?",
                const=True,
                default=default,
                type=cli_bool,
                metavar="BOOL",
                help=help_text,
            )
        else:
            parser.add_argument(
                f"--{name}",
                nargs="+",
                default=[default],
                metavar="VALUE",
                help=f"{help_text} Default: {default}",
            )
    parser.add_argument(
        "--version", action="version", version=f"py2dataset {__version__}"
    )
    return {
        name: " ".join(value).strip('"') if isinstance(value, list) else value
        for name, value in vars(parser.parse_args(argv[1:])).items()
    }


def main() -> None:
    """CLI entry point. Running with no arguments prints the help text."""
    params = parse_args(sys.argv if len(sys.argv) > 1 else [sys.argv[0], "--help"])

    if params.pop("I"):
        print("Interactive mode, enter new values or press enter to keep.")
        for arg, value in params.items():
            answer = input(f"{arg} [{value}]: ").strip()
            try:
                if answer:
                    params[arg] = (
                        cli_bool(answer) if isinstance(value, bool) else answer
                    )
            except argparse.ArgumentTypeError:
                pass  # not a yes/no answer: keep the current value
            print(f"{arg}: {params[arg]}")

    if params["start"].startswith("https://github.com/"):
        params["start"] = clone_github_repo(params["start"])
        if not params["start"]:
            sys.exit(1)  # already logged

    try:
        py2dataset(**params)
    except RuntimeError as e:
        logging.error(str(e))
        sys.exit(1)


if __name__ == "__main__":
    main()
