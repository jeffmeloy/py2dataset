"""Behaviour tests for py2dataset.py. Run with: python -m pytest tests"""

import json
from pathlib import Path

import pytest
import yaml

import py2dataset as p
from conftest import FakeLLM, make_model_config

KNOWN_BUG = pytest.mark.xfail(strict=True, reason="known bug, fixed in a later step")


@pytest.fixture
def details(project: Path) -> dict:
    return p.get_python_file_details(str(project / "mod.py"))


def generate(details: dict, questions_path: str, model_config=None, detailed=False):
    """Run the dataset generator; returns (generator, rows)."""
    generator = p.DatasetGenerator(
        details, "proj/mod.py", p.get_questions(questions_path), model_config, detailed
    )
    return generator, generator.generate()


def answer(rows: list, prefix: str) -> str:
    return next(r["output"] for r in rows if r["instruction"].startswith(prefix))


# --- AST analysis -----------------------------------------------------------


def test_inputs_cover_every_parameter_kind(details):
    assert details["functions"]["merge"]["function_inputs"] == [
        "a",
        "b",
        "c",
        "rest",
        "key",
        "extra",
    ]
    method = details["classes"]["C"]["class_method_open"]
    assert method["method_inputs"] == ["self", "path", "mode", "kw"]
    assert method["method_defaults"] == ["'r'"]


def test_class_attributes_include_plain_assignments(details):
    attributes = details["classes"]["C"]["class_attributes"]
    assert {"kind", "typed", "size"} <= set(attributes)


def test_variables_cover_every_binding_form(details):
    variables = details["classes"]["C"]["class_method_open"]["method_variables"]
    assert {"a", "b", "total", "item", "handle", "f"} <= set(variables)


def test_annotated_module_constant_is_recorded(details):
    assert details["file_info"]["file_constants"] == ["X=1", "Y=2"]


def test_functions_and_classes_are_keyed_by_qualified_name(details):
    assert list(details["functions"]) == ["helper", "merge"]
    assert list(details["classes"]) == ["C", "Outer", "Outer.Inner"]


# --- call graph and diagram -------------------------------------------------


def edges(details: dict) -> set:
    graph = details["file_info"]["entire_code_graph"]
    return {(e["source"], e["target"]) for e in graph["edges"]}


def test_call_graph_resolves_functions_and_self_calls(details):
    found = edges(details)
    assert ("merge", "helper") in found
    assert ("C.run", "C.open") in found


def test_self_call_in_nested_class_resolves_to_its_own_method(details):
    assert ("Outer.Inner.a", "Outer.Inner.b") in edges(details)


def test_bare_call_is_not_drawn_as_a_method_call(details):
    # `open(path)` inside C.open is the builtin, not C.open calling itself.
    puml = details["file_info"]["plant_uml"]
    assert "<b>C.open</b>(path)" not in puml
    assert "<b>C.open</b>('x')" in puml  # self.open("x") in C.run still is


def test_diagram_is_a_complete_document(details):
    for key in ("plant_uml", "plant_uml_summary"):
        text = details["file_info"][key]
        assert text.startswith("@startuml\n") and text.endswith("@enduml\n")
    assert 'partition #FFE8CC "Module Body"' in details["file_info"]["plant_uml"]


def test_summary_diagram_is_the_logic_flow(details):
    # Starts at the entry point, follows merge() into helper(), and keeps only
    # what leads to an internal call - never a plain statement.
    (section,) = details["file_info"]["logic_flow"]
    assert section["title"] == "Entry point"
    (branch,) = section["flow"]
    assert branch["kind"] == "if" and branch["branches"][0]["label"].startswith(
        "__name__"
    )
    (merge,) = branch["branches"][0]["body"]
    assert (merge["kind"], merge["callee"], merge["name"]) == (
        "call",
        "function",
        "merge",
    )
    assert [node["name"] for node in merge["body"]] == ["helper"]
    summary = details["file_info"]["plant_uml_summary"]
    assert "<b>merge</b>({}, {}, 1)" in summary and "<b>helper</b>(d)" in summary
    assert "d = {" not in summary


def test_logic_flow_of_a_library_file_starts_at_uncalled_functions(tmp_path):
    source = tmp_path / "lib.py"
    source.write_text(
        "def low(x):\n    return x\n\n"
        "def api(items):\n    for item in items:\n        low(item)\n    return 1\n",
        encoding="utf-8",
    )
    flow = p.get_python_file_details(str(source))["file_info"]["logic_flow"]
    assert [section["title"] for section in flow] == ["api"]
    (loop,) = flow[0]["flow"]
    assert loop["kind"] == "loop" and loop["body"][0]["name"] == "low"


# --- dataset rows -----------------------------------------------------------


def test_answers_keep_backslashes_as_written(details, questions_path):
    _, rows = generate(details, questions_path)
    assert answer(rows, "Returns from `C.open`") == r"'\n'.join([path, ''])"


def test_answers_are_deduplicated_in_order(details, questions_path):
    _, rows = generate(details, questions_path)
    assert answer(rows, "Functions in Python file") == "helper, merge"
    assert answer(rows, "Classes in Python file") == "C, Outer, Outer.Inner"


def test_code_details_is_valid_yaml(details, questions_path):
    generator, _ = generate(details, questions_path)
    loaded = yaml.safe_load(generator.code_qa_response)
    assert list(loaded) == ["proj/mod.py"]


# --- LLM path ---------------------------------------------------------------


def test_llm_answer_becomes_the_file_purpose_row(details, questions_path):
    llm = FakeLLM("This module merges things.")
    generator, rows = generate(details, questions_path, make_model_config(llm))
    assert answer(rows, "I) Describe the Purpose") == "This module merges things."
    assert len(llm.prompts) == 1
    assert not getattr(generator, "llm_error", "")


def test_over_budget_prompt_is_reported_and_output_stays_wrapped(
    details, questions_path
):
    llm = FakeLLM()
    generator, _ = generate(details, questions_path, make_model_config(llm, n_ctx=10))
    assert llm.prompts == []
    assert "n_ctx" in generator.llm_error
    assert list(yaml.safe_load(generator.code_qa_response)) == ["proj/mod.py"]


def test_generation_error_and_empty_answer_are_reported(details, questions_path):
    for reply in (RuntimeError("boom"), "   "):
        fresh = json.loads(json.dumps(details))
        generator, _ = generate(
            fresh, questions_path, make_model_config(FakeLLM(reply))
        )
        assert generator.llm_error


def test_prompt_budget_leaves_room_for_max_tokens(details, questions_path):
    config = make_model_config(FakeLLM(), n_ctx=8192, max_tokens=4096)
    generator = p.DatasetGenerator(details, "f", [], config)
    assert generator._prompt_budget() == 4096  # not 70% of 8192
    config = make_model_config(FakeLLM(), n_ctx=40000, max_tokens=4096)
    generator = p.DatasetGenerator(details, "f", [], config)
    assert generator._prompt_budget() == 28000


# --- end to end -------------------------------------------------------------


def run(project: Path, out: Path, questions_path: str, **kwargs):
    return p.py2dataset(
        start=str(project),
        output_dir=str(out),
        questions_pathname=questions_path,
        quiet=True,
        **kwargs,
    )


def test_run_writes_per_file_and_combined_outputs(project, tmp_path, questions_path):
    out = tmp_path / "out"
    result = run(project, out, questions_path)
    assert result == {"sharegpt": []}  # no model, so nothing to pair with code
    for name in (
        "mod.py.details.yaml",
        "mod.py.code_details.yaml",
        "mod.py.detailed.puml",
        "mod.py.summary.puml",
    ):
        assert (out / "proj" / "data" / name).is_file(), name
    composite = out / "composite"
    assert (composite / "sharegpt.json").is_file()
    assert (composite / "code_details.yaml").is_file()
    # The other JSON datasets are opt-in.
    assert not (composite / "instruct.json").exists()
    assert not (composite / "document_code.json").exists()
    assert not (out / "proj" / "data" / "mod.py.instruct.json").exists()
    assert not (out / "report.json").exists()
    yaml.safe_load((out / "proj" / "data" / "mod.py.details.yaml").read_text(encoding="utf-8"))
    page = (out / "proj" / "mod.py.html").read_text(encoding="utf-8")
    data = json.loads(page.split("const DATA = ", 1)[1].split(";\n", 1)[0])
    assert data["diagrams"]["summary"] == "data/mod.py.summary.png"
    kinds = {node["id"]: node["kind"] for node in data["nodes"]}
    assert kinds["merge"] == "function" and kinds["C.open"] == "method"
    assert kinds["C"] == "class" and kinds["open"] == "external"
    assert {"source": "C.run", "target": "C.open", "args": ["'x'"]} in data["edges"]


def test_skip_regen_skips_an_unchanged_file(project, tmp_path, questions_path):
    out = tmp_path / "out"
    run(project, out, questions_path)
    target = out / "proj" / "data" / "mod.py.details.yaml"
    target.write_text("{}", encoding="utf-8")
    run(project, out, questions_path, skip_regen=True)
    assert target.read_text(encoding="utf-8") == "{}"  # untouched
    (project / "mod.py").write_text("def changed():\n    return 1\n", encoding="utf-8")
    run(project, out, questions_path, skip_regen=True)
    assert "changed" in target.read_text(encoding="utf-8")


def test_skip_regen_regenerates_when_the_questions_change(
    project, tmp_path, questions_path
):
    out = tmp_path / "out"
    run(project, out, questions_path, instruct=True)
    questions = json.loads(Path(questions_path).read_text(encoding="utf-8"))
    for question in questions:
        question["text"] = question["text"].replace("Functions in", "Routines in")
    edited = tmp_path / "questions.json"
    edited.write_text(json.dumps(questions), encoding="utf-8")
    run(project, out, str(edited), skip_regen=True, instruct=True)
    rows = json.loads((out / "proj" / "data" / "mod.py.instruct.json").read_text("utf-8"))
    assert any(row["instruction"].startswith("Routines in") for row in rows)


def test_llm_failure_is_reported_and_not_marked_done(
    project, tmp_path, questions_path, monkeypatch
):
    config = make_model_config(FakeLLM(RuntimeError("boom")))
    monkeypatch.setattr(p, "get_model", lambda pathname: config)
    out = tmp_path / "out"
    run(project, out, questions_path, use_llm=True, single_process=True)
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["failures"][0]["stage"] == "llm"
    assert (out / "proj" / "data" / "mod.py.details.yaml").is_file()  # structure is kept
    assert not (out / "proj" / "data" / "mod.py.details.yaml.sha1").exists()


def test_init_file_with_definitions_is_processed(project, tmp_path, questions_path):
    (project / "__init__.py").write_text("def setup():\n    return 1\n", "utf-8")
    (project / "sub").mkdir()
    (project / "sub" / "__init__.py").write_text("from .x import y\n", "utf-8")
    out = tmp_path / "out"
    run(project, out, questions_path)
    assert (out / "proj" / "data" / "__init__.py.details.yaml").is_file()
    assert not (out / "proj" / "data" / "sub" / "__init__.py.details.yaml").exists()


def test_sub_package_keeps_its_path_under_the_repo_and_its_data(
    project, tmp_path, questions_path
):
    (project / "pkg" / "sub").mkdir(parents=True)
    (project / "pkg" / "sub" / "m.py").write_text("def g():\n    return 1\n", "utf-8")
    out = tmp_path / "out"
    run(project, out, questions_path)
    assert (out / "proj" / "data" / "pkg" / "sub" / "m.py.details.yaml").is_file()
    page = (out / "proj" / "pkg" / "sub" / "m.py.html").read_text(encoding="utf-8")
    assert '"../../data/pkg/sub/m.py.summary.png"' in page


def test_outputs_of_a_deleted_source_are_pruned(project, tmp_path, questions_path):
    (project / "gone.py").write_text("def g():\n    return 1\n", encoding="utf-8")
    out = tmp_path / "out"
    run(project, out, questions_path)
    assert (out / "proj" / "data" / "gone.py.details.yaml").is_file()
    (project / "gone.py").unlink()
    run(project, out, questions_path)
    assert not list((out / "proj").rglob("gone.py.*"))


def test_json_datasets_follow_their_flags(
    project, tmp_path, questions_path, monkeypatch
):
    config = make_model_config(FakeLLM("Docs for the module."))
    monkeypatch.setattr(p, "get_model", lambda pathname: config)
    out = tmp_path / "out"
    result = run(
        project,
        out,
        questions_path,
        use_llm=True,
        single_process=True,
        detailed=True,
        instruct=True,
        document_code=True,
        sharegpt=False,
    )
    assert set(result) == {"instruct", "document_code"}
    assert not (out / "composite" / "sharegpt.json").exists()
    assert (out / "proj" / "data" / "mod.py.instruct.json").is_file()
    assert result["instruct"] == json.loads((out / "composite" / "instruct.json").read_text("utf-8"))
    (pair,) = result["document_code"]
    assert pair["document"] == "Docs for the module."
    assert pair["code_filename"] == "proj/mod.py"
    assert pair["code"].startswith("```python\n") and "def merge(" in pair["code"]
    # --detailed stores each object's purpose on its own entry in details.yaml.
    details = yaml.safe_load((out / "proj" / "data" / "mod.py.details.yaml").read_text("utf-8"))
    # One answer per recorded fact about merge: its inputs, calls, variables, returns.
    assert details["functions"]["merge"]["function_purpose"] == {
        aspect: "Docs for the module."
        for aspect in ("Inputs", "Calls", "Variables", "Returns")
    }
    assert details["classes"]["C"]["class_method_open"]["method_purpose"]


def test_sharegpt_is_built_from_the_details_files(
    project, tmp_path, questions_path, monkeypatch
):
    config = make_model_config(FakeLLM("Docs for the module."))
    monkeypatch.setattr(p, "get_model", lambda pathname: config)
    out = tmp_path / "out"
    result = run(project, out, questions_path, use_llm=True, single_process=True)
    (entry,) = result["sharegpt"]
    assert [turn["from"] for turn in entry["conversations"]] == [
        "system",
        "human",
        "gpt",
    ]
    assert entry["conversations"][1]["value"].endswith("Docs for the module.")
    assert entry["source"] == "proj/mod.py"


# --- CLI --------------------------------------------------------------------


def parse(*args: str) -> dict:
    return p.parse_args(["py2dataset.py", *args])


def test_cli_defaults_and_value_forms():
    assert parse()["start"] == "." and parse()["use_llm"] is False
    assert parse("--start", "repo", "--use_llm")["use_llm"] is True
    assert parse("--start=repo")["start"] == "repo"
    assert parse("--quiet=false")["quiet"] is False
    assert parse()["sharegpt"] is True and parse()["instruct"] is False
    assert parse("--sharegpt=false", "--instruct")["sharegpt"] is False
    assert parse("--sharegpt=false", "--instruct")["instruct"] is True


def test_cli_keeps_an_unquoted_path_with_spaces():
    # What a Windows shell hands over for: --start C:\My Repo --quiet
    params = parse("--start", "C:\\My", "Repo", "--quiet")
    assert params["start"] == "C:\\My Repo" and params["quiet"] is True


def test_cli_rejects_an_unknown_flag():
    with pytest.raises(SystemExit):
        parse("--start", "repo", "--use-llm")


def test_cli_boolean_takes_an_explicit_false():
    assert parse("--use_llm", "false")["use_llm"] is False


def test_cli_value_may_contain_a_flag_lookalike():
    params = parse("--start", "my --quiet dir")
    assert params["start"] == "my --quiet dir" and params["quiet"] is False


def test_clone_directory_keeps_the_full_repository_name():
    name = p.repo_name_from_url
    assert name("https://github.com/QuantEcon/QuantEcon.py") == "QuantEcon.py"
    assert name("https://github.com/socketio/socket.io/") == "socket.io"
    assert name("https://github.com/a/b.git") == "b"


# --- render_puml ------------------------------------------------------------


def test_render_does_not_count_a_stale_output_as_success(tmp_path):
    import sys

    import render_puml

    source = tmp_path / "a.puml"
    source.write_text("@startuml\n@enduml\n", encoding="utf-8")
    (tmp_path / "a.svg").write_text("left by an earlier run", encoding="utf-8")
    # The Python interpreter stands in for a java that fails to render.
    stats = render_puml.render([source], sys.executable, "missing.jar", "svg", 100)
    assert stats == {"ok": 0, "failed": 1}


def test_render_puml_cli_rejects_an_unknown_flag():
    import render_puml

    assert render_puml.parse_args(["x", "--start", "My", "Dir"])["start"] == "My Dir"
    with pytest.raises(SystemExit):
        render_puml.parse_args(["x", "--bogus"])


def test_calls_through_an_instance_variable_are_followed(tmp_path):
    source = tmp_path / "inst.py"
    source.write_text(
        "class Gen:\n"
        "    def __init__(self):\n        self.helper = Helper()\n"
        "    def run(self):\n        return self.helper.work()\n\n"
        "class Helper:\n    def work(self):\n        return 1\n\n"
        "def main():\n    g = Gen()\n    return g.run()\n\n"
        "if __name__ == '__main__':\n    main()\n",
        encoding="utf-8",
    )
    info = p.get_python_file_details(str(source))["file_info"]
    found = {(e["source"], e["target"]) for e in info["entire_code_graph"]["edges"]}
    assert ("main", "Gen.run") in found
    assert ("Gen.run", "Helper.work") in found  # via self.helper, set in __init__
    assert "<b>Helper.work</b>()" in info["plant_uml_summary"]


def test_diagram_labels_escape_creole_markup():
    escape = p.PlantUMLRenderer._escape
    assert escape("d = {**a, **b}") == "d = {~**a, ~**b}"
    assert escape("a // b // c") == "a ~// b ~// c"
    assert escape("__init__") == "~__init~__"
    assert escape("~flags") == "~flags"


def test_full_logic_flow_keeps_external_calls_but_the_summary_does_not(tmp_path):
    source = tmp_path / "ext.py"
    source.write_text(
        "import logging\nlogging.basicConfig()\n\n"
        "def helper(x):\n    if x:\n        print(x)\n    return len(x)\n\n"
        "def main():\n    return helper('a')\n\n"
        "if __name__ == '__main__':\n    main()\n",
        encoding="utf-8",
    )
    info = p.get_python_file_details(str(source))["file_info"]
    (section,) = info["logic_flow"]
    assert section["title"] == "Entry point"

    def calls(nodes):
        for node in nodes:
            if node["kind"] == "call":
                yield node["name"], node["callee"]
            yield from calls(p.ir_children(node))

    found = dict(calls(section["flow"]))
    assert found["helper"] == "function" and found["print"] == "external"
    assert found["logging.basicConfig"] == "external"
    assert "print" not in info["plant_uml_summary"]


def test_module_level_external_calls_do_not_make_an_entry_point(tmp_path):
    source = tmp_path / "lib2.py"
    source.write_text(
        "import logging\nlogging.basicConfig()\n\n"
        "def low(x):\n    return x\n\ndef api(x):\n    return low(x)\n",
        encoding="utf-8",
    )
    flow = p.get_python_file_details(str(source))["file_info"]["logic_flow"]
    assert [section["title"] for section in flow] == ["api"]


def test_chat_template_sends_system_and_user_messages(details, questions_path):
    llm = FakeLLM("<think>\nplanning\n</think>\n\nThe answer.")
    config = make_model_config(llm)
    config["prompt_template"] = "chat"
    _, rows = generate(details, questions_path, config)
    (messages,) = llm.prompts
    assert [message["role"] for message in messages] == ["system", "user"]
    assert "def merge(" in messages[0]["content"]  # the source is the context
    assert "I) Describe the Purpose" in messages[1]["content"]
    assert answer(rows, "I) Describe the Purpose") == "The answer."  # thinking removed
