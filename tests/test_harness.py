"""Edge-case tests for the PLE Pi harness.

Run from the entry directory with:
  python -m unittest discover -s tests -v
"""

from __future__ import annotations

import ast
import asyncio
import codecs
import io
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from unittest import mock

ENTRY = pathlib.Path(__file__).resolve().parents[1]
if str(ENTRY) not in sys.path:
  sys.path.insert(0, str(ENTRY))

import harness  # noqa: E402
import taskbridge  # noqa: E402


def _run_script(script: str, cfg: dict) -> dict:
  source = script.replace("__CFG__", repr(json.dumps(cfg)))
  proc = subprocess.run(
      [sys.executable, "-c", source],
      capture_output=True,
      text=True,
      timeout=30,
  )
  if proc.returncode != 0:
    raise AssertionError(
        f"script exited {proc.returncode}: {proc.stderr[-1000:]}"
    )
  lines = [line for line in proc.stdout.splitlines() if line.strip()]
  if not lines:
    raise AssertionError("script produced no output")
  return json.loads(lines[-1])


def _docx_bytes(corrupt: bool = False) -> bytes:
  buf = io.BytesIO()
  with zipfile.ZipFile(buf, "w") as archive:
    archive.writestr("[Content_Types].xml", "<Types/>")
    archive.writestr("_rels/.rels", "<Relationships/>")
    if not corrupt:
      archive.writestr("word/document.xml", "<document/>")
  return buf.getvalue()


def _xlsx_bytes(corrupt: bool = False) -> bytes:
  buf = io.BytesIO()
  with zipfile.ZipFile(buf, "w") as archive:
    archive.writestr("[Content_Types].xml", "<Types/>")
    archive.writestr("_rels/.rels", "<Relationships/>")
    if not corrupt:
      archive.writestr("xl/workbook.xml", "<workbook/>")
  return buf.getvalue()


def _zip_bytes(members: dict[str, bytes]) -> bytes:
  buf = io.BytesIO()
  with zipfile.ZipFile(buf, "w") as archive:
    for name, data in members.items():
      archive.writestr(name, data)
  return buf.getvalue()


class _FakeSession:
  def __init__(
      self,
      instruction: str = "Save `output/report.json`.",
      workdir: str = "/task",
      mcp_servers: list | None = None,
      time_left_value: float | None = 3600.0,
  ):
    self.instruction = instruction
    self.workdir = workdir
    self.mcp_servers = mcp_servers or []
    self.time_left_value = time_left_value
    self.final_message = ""
    self.cancelled = asyncio.Event()
    self.logs: list[str] = []
    self.usages: list[tuple] = []

  def time_left(self):
    if isinstance(self.time_left_value, Exception):
      raise self.time_left_value
    return self.time_left_value

  async def log(self, text: str) -> None:
    self.logs.append(text)

  async def usage(self, *args, **kwargs) -> None:
    self.usages.append((args, kwargs))


class ParserTests(unittest.TestCase):
  def test_explicit_and_relative_outputs(self):
    text = (
        "You are working in `/filesystem/job-12`. Read `task.md` first.\n"
        "Write `/filesystem/job-12/Report.docx` and save the data to "
        "`output/data.csv`. Optionally write `output/debug.json`. "
        "The script at `output/solution.py` accepts `sys.argv[1]` "
        "(default `output/model.ifc`).\n"
        "Download https://example.com/manual.pdf for reference.\n"
    )
    files, dirs, base = harness.expected_deliverables(text)
    self.assertEqual(
        files,
        [
            "/filesystem/job-12/Report.docx",
            "output/data.csv",
            "output/solution.py",
        ],
    )
    self.assertEqual(dirs, [])
    self.assertEqual(base, "/filesystem/job-12")

  def test_optional_predicate_and_mixed_clause(self):
    text = (
        "The reconciliation log `output/reconciliation.json` is optional. "
        "You must save `output/result.xlsx`. "
        "Save `output/answer.csv` as required and optionally write "
        "`output/extra.json`.\n"
    )
    files, dirs, _ = harness.expected_deliverables(text)
    self.assertEqual(files, ["output/answer.csv", "output/result.xlsx"])
    self.assertEqual(dirs, [])

  def test_named_prose_and_template_exclusion(self):
    text = (
        "A template named `memo_template.docx` is provided. "
        "Save your memo as `Client_Memo.docx`. "
        "Write a blank example called `example.xlsx` and the real file "
        "named `Final_Calc.xlsx`.\n"
    )
    files, dirs, _ = harness.expected_deliverables(text)
    self.assertEqual(files, ["Client_Memo.docx", "Final_Calc.xlsx"])
    self.assertEqual(dirs, [])

  def test_optional_only_is_ignored(self):
    text = (
        "You may write a small JSON file (`output/reconciliation.json`). "
        "Its absence is not a gate failure.\n"
    )
    self.assertEqual(harness.expected_deliverables(text), ([], [], None))

  def test_output_directory_deliverable(self):
    text = (
        "## Where to put your answer\n"
        "Save the files that make up your answer under `output/` in this "
        "workspace, creating that directory if it does not exist.\n"
    )
    files, dirs, _ = harness.expected_deliverables(text)
    self.assertEqual(files, [])
    self.assertEqual(dirs, ["output"])

  def test_zip_task_extraction(self):
    text = (
        "You are working in `/filesystem/job-z`. Write your deliverable to "
        "`/filesystem/job-z/output/submission.zip`.\n\n"
        "Write `output/submission.zip` containing at its root:\n\n"
        "### 1. `design.xlsx`\n### 2. `plan.dxf`\n"
        "Write one of `report.docx`, `report.pdf` or `report.md`.\n"
        "Also write `output/loose.txt`.\n"
    )
    files, dirs, _ = harness.expected_deliverables(text)
    self.assertEqual(files, [
        "/filesystem/job-z/output/submission.zip",
        "output/loose.txt",
    ])
    self.assertEqual(dirs, [])
    req = harness.expected_zip_requirements(text)
    self.assertEqual(req["members"], ["design.xlsx", "plan.dxf"])
    self.assertEqual(
        req["choices"], [["report.docx", "report.md", "report.pdf"]]
    )
    self.assertTrue(req["strict_flat"])
    self.assertFalse(req["allow_output_prefix"])

  def test_zip_wrapper_dir_placeholder_and_limits(self):
    text = (
        "Write `output/submission.zip` containing exactly these files "
        "(no enclosing folder).\n"
        "B = {north, south}\n"
        "- `drawing_B.dxf`\n"
        "- `specs/` one `.docx` per specification\n"
        "The archive must hold at most 2.5 MB and 12 files. "
        "A leading `output/` directory inside the archive is tolerated.\n"
    )
    req = harness.expected_zip_requirements(text)
    self.assertEqual(
        req["members"], ["drawing_north.dxf", "drawing_south.dxf"]
    )
    self.assertEqual(req["dirs"], [{"prefix": "specs/", "ext": ".docx"}])
    self.assertTrue(req["strict_flat"])
    self.assertTrue(req["allow_output_prefix"])
    self.assertEqual(req["max_bytes"], int(2.5 * 1024 * 1024))
    self.assertEqual(req["max_files"], 12)

  def test_bad_inputs_are_safe(self):
    self.assertEqual(harness.expected_deliverables(None), ([], [], None))
    self.assertEqual(harness.expected_zip_requirements(None), {})
    self.assertEqual(harness.expected_deliverables(""), ([], [], None))

  def test_workbase_alternatives(self):
    self.assertEqual(
        harness.expected_deliverables(
            "The project documents are under `/app/project/`."
        )[2],
        "/app/project",
    )
    self.assertEqual(
        harness.expected_deliverables(
            "The project documents are in `/filesystem/x`."
        )[2],
        "/filesystem/x",
    )


class ModelTests(unittest.TestCase):
  def test_all_sponsored_models_have_meta(self):
    self.assertEqual(len(harness.MODEL_META), 12)
    for model, meta in harness.MODEL_META.items():
      self.assertTrue(meta["input"])
      self.assertGreater(meta["context"], 0)
      self.assertGreater(meta["max_tokens"], 0)
      if meta["reasoning"]:
        self.assertIn(meta["thinking"], meta["thinking_map"])
        thinking_map = meta["thinking_map"]
        if model in (
            "gemini-4-neon",
            "gemini-4-hydrogen",
            "gemini-helium",
        ):
          self.assertEqual(thinking_map["max"], "xhigh")
        elif model in ("claude-opus-5-5", "glm-5.2"):
          self.assertEqual(thinking_map["max"], "max")
        else:
          self.assertEqual(thinking_map["max"], "high")
      else:
        self.assertEqual(meta["thinking"], "off")

  def test_unknown_model_and_env_overrides(self):
    with mock.patch.dict(os.environ, {}, clear=True):
      meta = harness.model_meta("local-test-model")
      self.assertEqual(meta["context"], harness.UNKNOWN_MODEL["context"])
      self.assertFalse(meta["reasoning"])
    env = {
        "PLE_CONTEXT_WINDOW": "20000",
        "PLE_MAX_TOKENS": "4096",
        "PLE_IMAGE_INPUT": "yes",
        "PLE_REASONING": "true",
        "PLE_THINKING": "low",
    }
    with mock.patch.dict(os.environ, env, clear=True):
      meta = harness.model_meta("local-test-model")
      self.assertEqual(meta["context"], 20000)
      self.assertEqual(meta["max_tokens"], 4096)
      self.assertEqual(meta["input"], ["text", "image"])
      self.assertTrue(meta["reasoning"])
      self.assertEqual(meta["thinking"], "low")
      self.assertEqual(meta["thinking_map"]["max"], "high")

  def test_provider_config(self):
    with mock.patch.dict(
        os.environ,
        {"MODEL_BASE_URL": "http://localhost:4000/v1", "MODEL_API_KEY": "k"},
        clear=True,
    ):
      config, thinking = harness.provider_config("gemini-4-neon")
    self.assertEqual(thinking, "max")
    self.assertEqual(config["baseUrl"], "http://localhost:4000/v1")
    self.assertEqual(config["api"], "openai-completions")
    self.assertEqual(config["apiKey"], "$MODEL_API_KEY")
    entry = config["models"][0]
    self.assertEqual(entry["id"], "gemini-4-neon")
    self.assertTrue(entry["reasoning"])
    self.assertEqual(entry["compat"], {
        **harness.BASE_COMPAT,
        "supportsReasoningEffort": True,
    })
    self.assertEqual(
        entry["thinkingLevelMap"], {"max": "xhigh", "xhigh": "xhigh"}
    )
    with mock.patch.dict(
        os.environ, {"MODEL_BASE_URL": "http://localhost:4000/v1"}, clear=True
    ):
      config, thinking = harness.provider_config("gemma-4-26b")
    self.assertEqual(config["apiKey"], "none")
    self.assertEqual(thinking, "off")
    self.assertFalse(config["models"][0]["reasoning"])
    self.assertNotIn("thinkingLevelMap", config["models"][0])
    self.assertFalse(
        config["models"][0]["compat"]["supportsReasoningEffort"]
    )
    with mock.patch.dict(os.environ, {}, clear=True):
      with self.assertRaises(RuntimeError):
        harness.provider_config("gemini-4-neon")
    with mock.patch.dict(
        os.environ, {"MODEL_BASE_URL": ""}, clear=True
    ):
      with self.assertRaises(RuntimeError):
        harness.provider_config("gemini-4-neon")

  def test_note_time_formats(self):
    session = _FakeSession(workdir="/task", time_left_value=3600)
    text = harness.note(session)
    self.assertIn("/task", text)
    self.assertIn("58 minutes", text)
    session.time_left_value = 30
    self.assertIn("0 minutes", harness.note(session))
    session.time_left_value = None
    self.assertNotIn("minutes left", harness.note(session))
    for bad in (ValueError("x"), float("nan"), float("inf"), True, "x"):
      session.time_left_value = bad
      self.assertNotIn("minutes left", harness.note(session))

  def test_configure_writes_files(self):
    session = _FakeSession(
        instruction="Save output/report.json",
        workdir="/task",
        mcp_servers=[
            {"name": "apps", "url": "http://127.0.0.1:8000/mcp/"}
        ],
    )
    relay = mock.Mock()
    relay.mcp_url.return_value = "http://127.0.0.1:9999/mcp/apps/"
    with tempfile.TemporaryDirectory() as temp:
      agent = pathlib.Path(temp)
      env = {
          "MODEL_NAME": "gemini-4-neon",
          "MODEL_BASE_URL": "http://localhost:4000/v1",
          "MODEL_API_KEY": "secret",
      }
      with mock.patch.dict(os.environ, env, clear=True):
        provider, model, thinking = harness.configure(agent, relay, session)
      self.assertEqual((provider, model, thinking), (
          "model", "gemini-4-neon", "max"
      ))
      models = json.loads((agent / "models.json").read_text())
      self.assertEqual(
          models["providers"]["model"]["apiKey"], "$MODEL_API_KEY"
      )
      self.assertNotIn("secret", (agent / "models.json").read_text())
      settings = json.loads((agent / "settings.json").read_text())
      self.assertEqual(settings, harness.SETTINGS)
      mcp = json.loads((agent / "mcp.json").read_text())
      self.assertEqual(
          mcp,
          {"mcpServers": {
              "apps": {"url": "http://127.0.0.1:9999/mcp/apps/",
                       "timeout": 300}
          }},
      )


class RunEventTests(unittest.IsolatedAsyncioTestCase):
  async def test_edge_payloads_do_not_crash(self):
    session = _FakeSession()
    run = harness.Run(session, "m")
    for event in (None, 3, "x", [], {}, {"message": None}):
      await run.on_event(event)  # type: ignore[arg-type]
    await run.on_event({
        "type": "message_end",
        "message": {
            "role": "assistant",
            "content": "not-a-list",
            "usage": {
                "input": "10",
                "cacheRead": True,
                "cacheWrite": None,
                "output": "not-a-number",
            },
        },
    })
    self.assertEqual(run.replies, 1)
    self.assertEqual(run.good_replies, 1)
    self.assertEqual(run.last_text, "")
    self.assertEqual(session.final_message, "")
    self.assertEqual(session.usages[0][1], {
        "input_tokens": 10,
        "output_tokens": 0,
        "cache_read_tokens": 0,
    })

  async def test_good_and_error_replies(self):
    session = _FakeSession()
    run = harness.Run(session, "m")
    await run.on_event({
        "type": "message_end",
        "message": {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "first"},
                5,
                {"type": "tool_use", "name": "read"},
            ],
            "stopReason": "stop",
            "usage": {"input": 100, "cacheRead": 20, "cacheWrite": 5,
                      "output": 7},
        },
    })
    self.assertEqual(run.last_text, "first")
    self.assertEqual(session.final_message, "first")
    self.assertEqual(session.usages[-1][1], {
        "input_tokens": 125,
        "output_tokens": 7,
        "cache_read_tokens": 20,
    })
    await run.on_event({
        "type": "message_end",
        "message": {
            "role": "assistant",
            "content": [{"type": "text", "text": "  "}],
            "stopReason": "error",
            "errorMessage": "bad request",
            "usage": {"input": -5, "output": 1.5},
        },
    })
    self.assertEqual(run.replies, 2)
    self.assertEqual(run.good_replies, 1)
    self.assertEqual(run.last_stop_reason, "error")
    self.assertEqual(run.last_error, "bad request")
    self.assertEqual(run.last_text, "first")
    self.assertTrue(any("model error: bad request" in x for x in session.logs))
    self.assertEqual(session.usages[-1][1]["input_tokens"], 0)
    await run.on_event({
        "type": "message_end",
        "message": {
            "role": "assistant",
            "content": [{"type": "text", "text": "recovered"}],
            "stopReason": "length",
        },
    })
    self.assertEqual(run.good_replies, 2)
    self.assertEqual(run.last_error, "")
    self.assertEqual(run.last_text, "recovered")
    self.assertTrue(any("output token limit" in x for x in session.logs))

  async def test_tool_and_retry_events(self):
    session = _FakeSession()
    run = harness.Run(session, "m")
    circular: dict = {}
    circular["self"] = circular
    await run.on_event({
        "type": "tool_execution_start",
        "toolName": "mcp__apps__write",
        "args": circular,
    })
    await run.on_event({
        "type": "tool_execution_start",
        "toolName": "bash",
        "args": {"command": "ls"},
    })
    await run.on_event({"type": "auto_retry_start", "attempt": 1})
    await run.on_event({"type": "compaction_start"})
    self.assertEqual(run.tool_calls, 2)
    self.assertEqual(run.mcp_calls, 1)
    self.assertTrue(any("mcp__apps__write" in x for x in session.logs))
    self.assertTrue(any("auto_retry_start" in x for x in session.logs))
    self.assertTrue(any("compaction_start" in x for x in session.logs))

  async def test_on_line(self):
    session = _FakeSession()
    run = harness.Run(session, "m")
    await run.on_line(b"not json")
    await run.on_line(b"[1, 2]")
    await run.on_line(b"\xff\xfe")
    payload = json.dumps({
        "type": "message_end",
        "message": {
            "role": "assistant",
            "content": [{"type": "text", "text": "ok"}],
            "stopReason": "stop",
        },
    }).encode()
    await run.on_line(payload)
    self.assertEqual(run.good_replies, 1)
    self.assertEqual(session.final_message, "ok")


class GateScriptTests(unittest.TestCase):
  def setUp(self):
    self.root = pathlib.Path(tempfile.mkdtemp(prefix="gate-test-"))
    self.addCleanup(shutil.rmtree, self.root, True)
    self.marker = self.root / ".marker.json"

  def baseline(self):
    result = _run_script(
        harness._BASELINE_SCRIPT,
        {"roots": [str(self.root)], "marker": str(self.marker)},
    )
    self.assertTrue(result["ok"])

  def gate(self, instruction: str, **overrides):
    files, dirs, workbase = harness.expected_deliverables(instruction)
    cfg = {
        "roots": [str(self.root)],
        "marker": str(self.marker),
        "expected_files": files,
        "expected_dirs": dirs,
        "bases": [str(self.root)] + ([workbase] if workbase else []),
        "max_changed": harness.MAX_CHANGED_LIST,
        "flat_zip": bool(harness._ZIP_ROOT_RE.search(instruction)),
        "zip": harness.expected_zip_requirements(instruction),
        "mcp": False,
    }
    cfg.update(overrides)
    return _run_script(harness._GATE_SCRIPT, cfg)

  def write(self, relative: str, data: bytes | str):
    path = self.root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, str):
      data = data.encode()
    path.write_bytes(data)
    return path

  def test_valid_relative_and_absolute_deliverables(self):
    self.write("input.txt", "original")
    self.baseline()
    self.write("output/data.csv", "a,b\n1,2\n")
    self.write("output/report.docx", _docx_bytes())
    text = (
        "Save `output/data.csv`, `output/report.docx` and "
        "`/filesystem/absent/report.docx`.\n"
    )
    result = self.gate(text)
    self.assertFalse(result["ok"])
    self.assertTrue(
        any("absent/report.docx" in issue for issue in result["issues"])
    )
    result = self.gate("Save `output/data.csv` and `output/report.docx`.")
    self.assertTrue(result["ok"], result)
    self.assertEqual(result["changed_count"], 2)
    self.assertEqual(
        harness.expected_deliverables(
            "Save `output/data.csv` and `output/report.docx`."
        )[0],
        ["output/data.csv", "output/report.docx"],
    )

  def test_missing_and_unchanged_deliverables(self):
    path = self.write("output/report.json", '{"old": 1}')
    self.baseline()
    result = self.gate("Save `output/report.json`.")
    self.assertFalse(result["ok"])
    self.assertTrue(any("not modified" in x for x in result["issues"]))
    os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 1))
    # A same-size rewrite with a changed mtime is detected.
    result = self.gate("Save `output/report.json`.")
    self.assertTrue(result["ok"], result)
    result = self.gate("Save `output/missing.json`.")
    self.assertFalse(result["ok"])
    self.assertTrue(any("missing" in x for x in result["issues"]))

  def test_format_validation(self):
    self.baseline()
    ifc = (
        b"ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\nENDSEC;\n"
        b"END-ISO-10303-21;\n"
    )
    cases = [
        ("output/a.json", _docx_bytes(), False),
        ("output/a.csv", b'a,b\n"unterminated\n', False),
        ("output/a.csv", b"a,b\n1,2\n", True),
        ("output/a.json", codecs.BOM_UTF8 + b'{"a": 1}', True),
        ("output/a.docx", _docx_bytes(), True),
        ("output/a.docx", _docx_bytes(corrupt=True), False),
        ("output/a.docx", b"not a zip", False),
        ("output/a.xlsx", _xlsx_bytes(), True),
        ("output/a.xlsx", _xlsx_bytes(corrupt=True), False),
        ("output/a.ifc", ifc, True),
        ("output/a.ifc", b"ISO-10303-21;\nHEADER;\n", False),
        ("output/a.pdf", b"%PDF-1.7\nbody\n%%EOF\n", True),
        ("output/a.pdf", b"not a pdf", False),
        ("output/a.py", b"def ok():\n  return 1\n", True),
        ("output/a.py", b"def broken(:\n", False),
        ("output/a.dxf", b"0\nSECTION\n2\nHEADER\n0\nENDSEC\n0\nEOF\n",
         True),
        ("output/a.dxf", b"0\nSECTION\n", False),
        ("output/a.md", b"hello\n", True),
        ("output/a.md", b"\x00\x01binary", False),
        ("output/a.xml", b"<root/>", True),
        ("output/a.xml", b"<root>", False),
        ("output/a.svg", b"<svg/>", True),
        ("output/a.doc", b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1rest", True),
        ("output/a.doc", b"not ole", False),
    ]
    for index, (relative, data, expected_ok) in enumerate(cases):
      path = self.write(relative, data)
      stamp = path.stat()
      os.utime(
          path,
          ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 1_000_000 + index),
      )
      result = self.gate(f"Save `{relative}`.")
      self.assertEqual(
          result["ok"], expected_ok, (relative, data[:40], result)
      )

  def test_empty_file_fails(self):
    self.baseline()
    self.write("output/empty.txt", b"")
    result = self.gate("Save `output/empty.txt`.")
    self.assertFalse(result["ok"])
    self.assertTrue(any("empty" in x for x in result["issues"]))

  def test_directory_deliverable_and_scratch_filter(self):
    self.baseline()
    self.write("tmp/scratch.txt", "ignored")
    self.write(".hidden/secret.txt", "ignored")
    result = self.gate("Save the files under `output/`.")
    self.assertFalse(result["ok"])
    self.write("output/memo.docx", _docx_bytes())
    result = self.gate("Save the files under `output/`.")
    self.assertTrue(result["ok"], result)
    self.assertEqual(
        harness.expected_deliverables("Save the files under `output/`.")[1],
        ["output"],
    )

  def test_no_expected_files_requires_relevant_change(self):
    self.baseline()
    self.write("tmp/work.txt", "scratch")
    result = self.gate("Do the task.")
    self.assertFalse(result["ok"])
    self.assertTrue(any("no deliverable" in x for x in result["issues"]))
    result = self.gate("Do the task.", mcp=True)
    self.assertTrue(result["ok"], result)
    self.write("answer.csv", "x,y\n1,2\n")
    result = self.gate("Do the task.")
    self.assertTrue(result["ok"], result)
    self.write("bad.json", "{oops")
    result = self.gate("Do the task.")
    self.assertFalse(result["ok"])
    self.assertTrue(any("bad.json" in x for x in result["issues"]))

  def test_gate_baseline_marker_missing_is_nonblocking(self):
    self.marker.unlink(missing_ok=True)
    result = self.gate("Save `output/report.json`.", roots=[str(self.root)])
    self.assertTrue(result["ok"])
    self.assertFalse(result["baseline"])

  def test_zip_members_layout_and_choices(self):
    self.baseline()
    instruction = (
        "Write `output/submission.zip` containing at its root:\n"
        "- `report.json`\n"
        "- `calc.xlsx`\n"
        "- `diagram.pdf`\n"
        "Use one of `notes.docx`, `notes.md` or `notes.pdf`.\n"
    )
    good = {
        "report.json": b'{"a": 1}',
        "calc.xlsx": _xlsx_bytes(),
        "diagram.pdf": b"%PDF-1.4\n%%EOF",
    }
    self.write("output/submission.zip", _zip_bytes({
        **good,
        "notes.md": b"notes",
    }))
    result = self.gate(instruction)
    self.assertTrue(result["ok"], result)
    self.assertIn("zip (", result["checked"][0]["detail"])

    # A corrupt extra alternative must not fail a valid choice.
    self.write("output/submission.zip", _zip_bytes({
        **good,
        "notes.docx": b"corrupt",
        "notes.md": b"notes",
    }))
    result = self.gate(instruction)
    self.assertTrue(result["ok"], result)

    # Missing member.
    self.write("output/submission.zip", _zip_bytes({
        "report.json": b'{"a": 1}',
        "calc.xlsx": _xlsx_bytes(),
        "notes.md": b"notes",
    }))
    result = self.gate(instruction)
    self.assertFalse(result["ok"])
    self.assertTrue(any("diagram.pdf" in x for x in result["issues"]))

    # Corrupt required member.
    self.write("output/submission.zip", _zip_bytes({
        **good,
        "calc.xlsx": _xlsx_bytes(corrupt=True),
        "notes.md": b"notes",
    }))
    result = self.gate(instruction)
    self.assertFalse(result["ok"])
    self.assertTrue(any("calc.xlsx" in x for x in result["issues"]))

    # All choice alternatives corrupt.
    self.write("output/submission.zip", _zip_bytes({
        **good,
        "notes.docx": _docx_bytes(corrupt=True),
        "notes.pdf": b"bad",
    }))
    result = self.gate(instruction)
    self.assertFalse(result["ok"])
    self.assertTrue(any("alternatives" in x for x in result["issues"]))

  def test_zip_strict_flat_wrapper_dir_and_limits(self):
    self.baseline()
    base = {
        "report.json": b'{"a": 1}',
        "calc.xlsx": _xlsx_bytes(),
    }
    flat = (
        "Write `output/submission.zip` containing at the zip root "
        "`report.json`, `calc.xlsx`.\n"
    )
    self.write("output/submission.zip", _zip_bytes({
        "output/report.json": b'{"a": 1}',
        "output/calc.xlsx": _xlsx_bytes(),
    }))
    result = self.gate(flat)
    self.assertFalse(result["ok"])
    self.assertTrue(any("encloses every file" in x for x in result["issues"]))

    wrapped = (
        "Write `output/submission.zip` containing `report.json` and "
        "`calc.xlsx`. A leading `output/` directory inside the archive is "
        "tolerated.\n"
    )
    self.write("output/submission.zip", _zip_bytes({
        "output/report.json": b'{"a": 1}',
        "output/calc.xlsx": _xlsx_bytes(),
    }))
    result = self.gate(wrapped)
    self.assertTrue(result["ok"], result)
    self.assertEqual(
        harness.expected_deliverables(wrapped)[0],
        ["output/submission.zip"],
    )

    limited = (
        "Write `output/submission.zip` containing `report.json` and "
        "`calc.xlsx`, at most 2 files and 10 KB.\n"
    )
    self.write("output/submission.zip", _zip_bytes({
        **base,
        "extra.txt": b"x",
    }))
    result = self.gate(limited)
    self.assertFalse(result["ok"])
    self.assertTrue(any("file limit" in x for x in result["issues"]))
    self.assertEqual(
        harness.expected_zip_requirements(limited)["max_files"], 2
    )

    byte_limited = (
        "Write `output/submission.zip` containing `report.json` and "
        "`calc.xlsx`, at most 2 files and 0.1 KB.\n"
    )
    self.write("output/submission.zip", _zip_bytes(base))
    result = self.gate(byte_limited)
    self.assertFalse(result["ok"])
    self.assertTrue(any("byte limit" in x for x in result["issues"]))
    self.assertEqual(
        harness.expected_zip_requirements(byte_limited)["max_bytes"], 102
    )

  def test_zip_directory_and_unsafe_paths(self):
    self.baseline()
    instruction = (
        "Write `output/submission.zip` containing exactly these files "
        "(no enclosing folder):\n"
        "- `design.xlsx`\n"
        "- `specs/` one `.docx` per specification\n"
    )
    self.write("output/submission.zip", _zip_bytes({
        "design.xlsx": _xlsx_bytes(),
    }))
    result = self.gate(instruction)
    self.assertFalse(result["ok"])
    self.assertTrue(any("specs/" in x for x in result["issues"]))
    self.write("output/submission.zip", _zip_bytes({
        "design.xlsx": _xlsx_bytes(),
        "specs/a.docx": _docx_bytes(),
        "specs/b.docx": _docx_bytes(corrupt=True),
    }))
    result = self.gate(instruction)
    self.assertFalse(result["ok"])
    self.assertTrue(any("specs/b.docx" in x for x in result["issues"]))
    self.write("output/submission.zip", _zip_bytes({
        "design.xlsx": _xlsx_bytes(),
        "specs/a.docx": _docx_bytes(),
    }))
    result = self.gate(instruction)
    self.assertTrue(result["ok"], result)

    self.write("output/submission.zip", _zip_bytes({
        "design.xlsx": _xlsx_bytes(),
        "../escape.txt": b"x",
    }))
    result = self.gate(instruction)
    self.assertFalse(result["ok"])
    self.assertTrue(any("unsafe" in x for x in result["issues"]))

  def test_nested_zip_member_validated(self):
    self.baseline()
    inner = _zip_bytes({"inner.txt": b"hello"})
    self.write("output/bundle.zip", _zip_bytes({
        "inner.zip": inner,
    }))
    result = self.gate("Save `output/bundle.zip`.")
    # No instruction-contained member requirements, so only the archive and
    # nested zip validity are checked.
    self.assertTrue(result["ok"], result)
    self.write("output/bundle.zip", _zip_bytes({
        "inner.zip": b"not a zip",
    }))
    result = self.gate("Save `output/bundle.zip`.")
    self.assertFalse(result["ok"])


class GateRuntimeTests(unittest.IsolatedAsyncioTestCase):
  async def test_exec_json_edge_cases(self):
    session = _FakeSession(time_left_value=3600)
    session.exec = mock.AsyncMock()
    session.exec.return_value = ["not", "a", "dict"]
    ok, error, data = await harness._exec_json(session, "script")
    self.assertFalse(ok)
    self.assertIn("non-object", error)
    self.assertIsNone(data)

    session.exec.return_value = {"exit_code": 2, "output": "boom"}
    ok, error, _ = await harness._exec_json(session, "script")
    self.assertFalse(ok)
    self.assertIn("exit 2", error)

    session.exec.return_value = {"exit_code": 0, "output": "  \n"}
    ok, error, _ = await harness._exec_json(session, "script")
    self.assertFalse(ok)
    self.assertIn("no output", error)

    session.exec.return_value = {"exit_code": 0, "output": "noise\n{bad}\n"}
    ok, error, _ = await harness._exec_json(session, "script")
    self.assertFalse(ok)
    self.assertIn("JSON parse failed", error)

    session.exec.return_value = {
        "exit_code": 0,
        "output": "noise\n{\"ok\": true}\n",
    }
    ok, error, data = await harness._exec_json(session, "script")
    self.assertTrue(ok)
    self.assertEqual(data, {"ok": True})

    session.exec.side_effect = taskbridge.Cancelled("stopped")
    ok, error, data = await harness._exec_json(session, "script")
    self.assertFalse(ok)
    self.assertIn("Cancelled", error)
    session.exec.side_effect = asyncio.CancelledError()
    with self.assertRaises(asyncio.CancelledError):
      await harness._exec_json(session, "script")

    session.exec.side_effect = None
    session.exec.return_value = {"exit_code": 0, "output": "{}"}
    session.time_left_value = 50
    await harness._exec_json(session, "script", timeout_sec=120)
    self.assertEqual(session.exec.await_args.kwargs["timeout_sec"], 45)
    session.time_left_value = None
    await harness._exec_json(session, "script", timeout_sec=120)
    self.assertEqual(session.exec.await_args.kwargs["timeout_sec"], 120)

  async def test_clamp_timeout(self):
    self.assertEqual(
        harness._clamp_timeout(_FakeSession(time_left_value=None), 100), 100
    )
    self.assertEqual(
        harness._clamp_timeout(_FakeSession(time_left_value=3600), 100), 100
    )
    self.assertEqual(
        harness._clamp_timeout(_FakeSession(time_left_value=50), 100), 45
    )
    self.assertEqual(
        harness._clamp_timeout(_FakeSession(time_left_value=2), 100), 1
    )
    self.assertEqual(
        harness._clamp_timeout(
            _FakeSession(time_left_value=ValueError("x")), 100
        ),
        100,
    )
    self.assertEqual(
        harness._clamp_timeout(
            _FakeSession(time_left_value=float("nan")), 100
        ),
        100,
    )

  async def test_start_baseline(self):
    session = _FakeSession()
    with mock.patch.object(
        harness, "_exec_json", new=mock.AsyncMock(return_value=(
            True, "", {"ok": True, "count": 7}
        ))
    ) as exec_mock:
      ok = await harness.start_baseline(session, "/tmp/m", "/task")
    self.assertTrue(ok)
    self.assertTrue(any("7 files" in x for x in session.logs))
    script = exec_mock.await_args.args[1]
    self.assertIn("/task", script)
    with mock.patch.object(
        harness, "_exec_json", new=mock.AsyncMock(return_value=(
            False, "boom", None
        ))
    ):
      ok = await harness.start_baseline(session, "/tmp/m", "/task")
    self.assertFalse(ok)
    self.assertTrue(any("unavailable: boom" in x for x in session.logs))

  async def test_check_gate_nonblocking_without_baseline(self):
    session = _FakeSession(instruction="Save `output/a.json`.")
    with mock.patch.object(harness, "_exec_json") as exec_mock:
      gate = await harness.check_gate(session, "/tmp/m", "/task", False)
    self.assertTrue(gate["ok"])
    self.assertFalse(gate["baseline"])
    exec_mock.assert_not_called()

  async def test_check_gate_passes_zip_and_mcp_config(self):
    session = _FakeSession(
        instruction=(
            "Write `output/submission.zip` containing at the zip root "
            "`a.json` and `b.csv`.\n"
        ),
        workdir="/app",
        mcp_servers=[{"name": "apps"}],
    )
    with mock.patch.object(
        harness, "_exec_json", new=mock.AsyncMock(return_value=(
            True, "", {"ok": True, "issues": [], "changed_count": 1}
        ))
    ) as exec_mock:
      gate = await harness.check_gate(session, "/tmp/m", None, True)
    self.assertTrue(gate["baseline"])
    script = exec_mock.await_args.args[1]
    marker_line = next(
        line for line in script.splitlines()
        if line.startswith("cfg = json.loads(")
    )
    raw = marker_line[len("cfg = json.loads("):-1]
    cfg = json.loads(ast.literal_eval(raw))
    self.assertTrue(cfg["mcp"])
    self.assertEqual(cfg["zip"]["members"], ["a.json", "b.csv"])
    self.assertTrue(cfg["zip"]["strict_flat"])
    self.assertIn("/app", cfg["bases"])
    self.assertIn("/app/files", cfg["bases"])

  async def test_check_gate_script_failure_is_nonblocking(self):
    session = _FakeSession()
    with mock.patch.object(
        harness, "_exec_json", new=mock.AsyncMock(return_value=(
            False, "timeout", None
        ))
    ):
      gate = await harness.check_gate(session, "/tmp/m", None, True)
    self.assertTrue(gate["ok"])
    self.assertIn("timeout", gate["error"])


class SummarizeTests(unittest.TestCase):
  def test_question_detection(self):
    self.assertTrue(harness._looks_like_question("Would you like me to go on?"))
    self.assertTrue(harness._looks_like_question("All done?"))
    self.assertTrue(harness._looks_like_question("Please confirm the value."))
    self.assertFalse(harness._looks_like_question("All done."))
    self.assertFalse(harness._looks_like_question(""))
    self.assertFalse(harness._looks_like_question(None))

  def test_summarize_gate_edge_cases(self):
    session = _FakeSession()
    self.assertEqual(harness._summarize_gate(None, None, session), [])  # type: ignore[arg-type]
    run = harness.Run(session, "m")
    run.last_text = "Done."
    run.last_stop_reason = "stop"
    gate = {"issues": "not-a-list", "changed_count": "bad"}
    self.assertEqual(
        harness._summarize_gate(gate, run, session),
        ["no deliverable file was created or modified"],
    )
    gate = {"issues": ["real"], "changed_count": 0}
    self.assertEqual(harness._summarize_gate(gate, run, session), ["real"])
    session.mcp_servers = [{"name": "apps"}]
    self.assertEqual(harness._summarize_gate({}, run, session), [])

    run.last_stop_reason = "toolUse"
    done = taskbridge.Finished(0, "", False)
    issues = harness._summarize_gate({}, run, session, done)
    self.assertTrue(any("cut off" in x for x in issues))

    run.last_stop_reason = "error"
    run.last_error = "nope"
    issues = harness._summarize_gate({}, run, session)
    self.assertTrue(any("nope" in x for x in issues))

    run.last_stop_reason = "length"
    issues = harness._summarize_gate({}, run, session)
    self.assertTrue(any("token limit" in x for x in issues))

    run.last_stop_reason = "stop"
    run.last_text = "Would you like me to continue?"
    issues = harness._summarize_gate({}, run, session)
    self.assertTrue(any("asks the user" in x for x in issues))

    run.last_text = ""
    issues = harness._summarize_gate({}, run, session)
    self.assertTrue(any("no substantive" in x for x in issues))

    run.last_text = "Done."
    done = taskbridge.Finished(0, "", False)
    self.assertEqual(harness._summarize_gate({}, run, session, done), [])
    done = taskbridge.Finished(-1, "stderr", True)
    self.assertTrue(
        any("cut off" in x for x in
            harness._summarize_gate({}, run, session, done))
    )


class _FakeRelay:
  def __init__(self, session):
    self.session = session

  async def __aenter__(self):
    return self

  async def __aexit__(self, *exc):
    return False

  def env(self):
    return {"BASE_ENV": "1"}

  def mcp_url(self, name):
    return f"http://127.0.0.1:9/mcp/{name}/"


class SolveTests(unittest.IsolatedAsyncioTestCase):
  def make_run(self, session, *, text="Done.", good=1, stop="stop", error=""):
    run = harness.Run(session, "m")
    run.last_text = text
    run.last_stop_reason = stop
    run.last_error = error
    run.replies = 1
    run.good_replies = good
    return run

  async def run_solve(
      self,
      session,
      side_effect,
      gate_side_effect=None,
      baseline_ok=True,
  ):
    run_pi = mock.AsyncMock(side_effect=side_effect)
    if gate_side_effect is None:
      check_gate = mock.AsyncMock(return_value={
          "ok": True, "issues": [], "changed_count": 1,
      })
    else:
      check_gate = mock.AsyncMock(side_effect=gate_side_effect)
    with (
        mock.patch.object(harness.taskbridge, "Relay", _FakeRelay),
        mock.patch.object(
            harness, "configure", return_value=("model", "m", "max")
        ),
        mock.patch.object(
            harness, "start_baseline",
            new=mock.AsyncMock(return_value=baseline_ok),
        ),
        mock.patch.object(harness, "_run_pi", run_pi),
        mock.patch.object(harness, "check_gate", check_gate),
        mock.patch.dict(os.environ, {"HOME": tempfile.gettempdir()}),
    ):
      answer = await harness.solve(session)
    return answer, run_pi, check_gate

  async def test_valid_first_try(self):
    session = _FakeSession()

    async def fake_pi(*args):
      session.final_message = "Done."
      return self.make_run(session), taskbridge.Finished(0, "", False)

    answer, run_pi, check_gate = await self.run_solve(
        session, fake_pi, [{"ok": True, "issues": [], "changed_count": 1}]
    )
    self.assertEqual(answer, "Done.")
    self.assertEqual(run_pi.await_count, 1)
    self.assertEqual(check_gate.await_count, 1)
    first_call = run_pi.await_args_list[0]
    self.assertEqual(first_call.args[7], session.instruction)
    self.assertFalse(first_call.args[8])  # resume

  async def test_continuation_resume_and_recovery(self):
    session = _FakeSession()
    calls: list[tuple[str, bool]] = []

    async def fake_pi(*args):
      prompt, resume = args[7], args[8]
      sessions = args[3]
      calls.append((prompt, resume))
      if len(calls) == 1:
        (sessions / "session.jsonl").write_text("{}\n")
        session.final_message = "First attempt."
        return self.make_run(session), taskbridge.Finished(0, "", False)
      (sessions / "session.jsonl").write_text("{}\n")
      session.final_message = "Fixed."
      return (
          self.make_run(session, text="Fixed."),
          taskbridge.Finished(0, "", False),
      )

    gates = [
        {"ok": False, "issues": ["required deliverable is missing: x"],
         "changed_count": 0},
        {"ok": True, "issues": [], "changed_count": 1},
    ]
    answer, run_pi, check_gate = await self.run_solve(
        session, fake_pi, gates
    )
    self.assertEqual(answer, "Fixed.")
    self.assertEqual(run_pi.await_count, 2)
    self.assertEqual(check_gate.await_count, 2)
    self.assertFalse(calls[0][1])
    self.assertTrue(calls[1][1])
    self.assertIn("required deliverable is missing: x", calls[1][0])
    self.assertNotIn("[Harness continuation]", calls[1][0])

  async def test_resume_failure_clears_session_and_uses_full_prompt(self):
    session = _FakeSession()
    calls: list[tuple[str, bool, list[str]]] = []

    async def fake_pi(*args):
      prompt, resume, sessions = args[7], args[8], args[3]
      files = sorted(p.name for p in sessions.iterdir())
      calls.append((prompt, resume, files))
      if len(calls) == 1:
        (sessions / "old.jsonl").write_text("{}\n")
        session.final_message = "First."
        return self.make_run(session), taskbridge.Finished(0, "", False)
      if len(calls) == 2:
        # Failed resume leaves the old session file present until the harness
        # removes it.
        return (
            self.make_run(session, text="", good=0, stop="error",
                          error="dangling tool call"),
            taskbridge.Finished(0, "", False),
        )
      (sessions / "new.jsonl").write_text("{}\n")
      session.final_message = "Recovered."
      return (
          self.make_run(session, text="Recovered."),
          taskbridge.Finished(0, "", False),
      )

    gates = [
        {"ok": False, "issues": ["missing x"], "changed_count": 0},
        {"ok": False, "issues": ["missing x"], "changed_count": 0},
        {"ok": True, "issues": [], "changed_count": 1},
    ]
    answer, run_pi, _ = await self.run_solve(session, fake_pi, gates)
    self.assertEqual(answer, "Recovered.")
    self.assertEqual(run_pi.await_count, 3)
    self.assertTrue(calls[1][1])
    self.assertIn("old.jsonl", calls[1][2])
    self.assertFalse(calls[2][1])
    self.assertIn("[Harness continuation]", calls[2][0])
    self.assertTrue(calls[2][0].startswith(session.instruction))
    self.assertIn("dangling tool call", calls[2][0])
    self.assertTrue(
        any("clearing it for a fresh prompt" in x for x in session.logs)
    )

  async def test_max_continuations(self):
    session = _FakeSession()

    async def fake_pi(*args):
      (args[3] / "s.jsonl").write_text("{}\n")
      session.final_message = "Attempt."
      return self.make_run(session), taskbridge.Finished(0, "", False)

    gates = [
        {"ok": False, "issues": ["missing"], "changed_count": 0},
        {"ok": False, "issues": ["missing"], "changed_count": 0},
        {"ok": False, "issues": ["missing"], "changed_count": 0},
    ]
    answer, run_pi, check_gate = await self.run_solve(
        session, fake_pi, gates
    )
    self.assertEqual(answer, "Attempt.")
    self.assertEqual(run_pi.await_count, harness.MAX_CONTINUATIONS + 1)
    self.assertEqual(check_gate.await_count, harness.MAX_CONTINUATIONS + 1)

  async def test_short_time_skips_continuation(self):
    session = _FakeSession(time_left_value=harness.MIN_CONTINUE_SEC - 1)

    async def fake_pi(*args):
      session.final_message = "Attempt."
      return self.make_run(session, text="Attempt."), taskbridge.Finished(
          0, "", False
      )

    answer, run_pi, _ = await self.run_solve(
        session, fake_pi,
        [{"ok": False, "issues": ["missing"], "changed_count": 0}],
    )
    self.assertEqual(answer, "Attempt.")
    self.assertEqual(run_pi.await_count, 1)
    self.assertTrue(
        any("skipping continuation" in x for x in session.logs)
    )

  async def test_cancel_before_run(self):
    session = _FakeSession()
    session.cancelled.set()

    async def fake_pi(*args):
      raise AssertionError("must not run")

    answer, run_pi, check_gate = await self.run_solve(session, fake_pi)
    self.assertEqual(answer, "(stopped: time is up)")
    self.assertEqual(run_pi.await_count, 0)
    self.assertEqual(check_gate.await_count, 0)

  async def test_cancel_during_run_skips_gate(self):
    session = _FakeSession()

    async def fake_pi(*args):
      session.final_message = "Partial."
      session.cancelled.set()
      return self.make_run(session), taskbridge.Finished(-1, "", True)

    answer, run_pi, check_gate = await self.run_solve(session, fake_pi)
    self.assertEqual(answer, "Partial.")
    self.assertEqual(run_pi.await_count, 1)
    self.assertEqual(check_gate.await_count, 0)

  async def test_no_good_reply_raises_unless_cancelled(self):
    session = _FakeSession()

    async def fake_pi(*args):
      return (
          self.make_run(session, text="", good=0, stop="error",
                        error="bad"),
          taskbridge.Finished(1, "stderr tail", False),
      )

    empty_gate = {"ok": True, "issues": [], "changed_count": 0}
    with self.assertRaises(RuntimeError) as context:
      await self.run_solve(
          session, fake_pi, [empty_gate] * (harness.MAX_CONTINUATIONS + 1)
      )
    self.assertIn("stderr tail", str(context.exception))

    # With cancellation, the error-only run returns cleanly.
    session2 = _FakeSession()

    async def fake_pi_cancel(*args):
      session2.cancelled.set()
      return (
          self.make_run(session2, text="", good=0, stop="error",
                        error="bad"),
          taskbridge.Finished(1, "stderr tail", False),
      )

    answer, _, _ = await self.run_solve(session2, fake_pi_cancel)
    self.assertEqual(answer, "(stopped: time is up)")

  async def test_baseline_failure_is_nonblocking(self):
    session = _FakeSession()

    async def fake_pi(*args):
      session.final_message = "Done."
      return self.make_run(session), taskbridge.Finished(0, "", False)

    answer, run_pi, check_gate = await self.run_solve(
        session, fake_pi,
        [{"ok": True, "issues": [], "changed_count": 0, "baseline": False}],
        baseline_ok=False,
    )
    self.assertEqual(answer, "Done.")
    self.assertEqual(check_gate.await_count, 1)
    self.assertEqual(run_pi.await_count, 1)

  async def test_gate_error_is_logged(self):
    session = _FakeSession()

    async def fake_pi(*args):
      session.final_message = "Done."
      return self.make_run(session), taskbridge.Finished(0, "", False)

    answer, _, _ = await self.run_solve(
        session, fake_pi,
        [{"ok": True, "issues": [], "changed_count": 0,
          "error": "timeout"}],
    )
    self.assertEqual(answer, "Done.")
    self.assertTrue(any('"error": "timeout"' in x for x in session.logs))


class RunPiArgvTests(unittest.IsolatedAsyncioTestCase):
  async def test_argv_initial_and_resume(self):
    session = _FakeSession(time_left_value=600)
    env = {"MODEL_API_KEY": "k"}
    work = pathlib.Path("/tmp/work")
    sessions = pathlib.Path("/tmp/sessions")
    finished = taskbridge.Finished(0, "", False)
    fake_run_process = mock.AsyncMock(return_value=finished)
    with mock.patch.object(harness, "PI", "/opt/pi"), mock.patch.object(
        harness.taskbridge, "run_process", fake_run_process
    ):
      run, done = await harness._run_pi(
          session, env, work, sessions, "model", "gemini-4-neon", "max",
          "hello", False, "pi: ",
      )
      self.assertIsInstance(run, harness.Run)
      self.assertIs(done, finished)
      argv = fake_run_process.await_args.args[0]
      self.assertEqual(argv[0], "/opt/pi")
      self.assertEqual(argv[1], "--print")
      self.assertNotIn("--continue", argv)
      self.assertEqual(
          argv[argv.index("--append-system-prompt") + 1],
          harness.note(session),
      )
      self.assertEqual(argv[argv.index("--session-dir") + 1], str(sessions))
      self.assertEqual(argv[argv.index("--provider") + 1], "model")
      self.assertEqual(argv[argv.index("--model") + 1], "gemini-4-neon")
      self.assertEqual(argv[argv.index("--thinking") + 1], "max")
      self.assertIn("-e", argv)
      self.assertTrue(
          argv[argv.index("-e") + 1].endswith("task-tools.ts")
      )
      kwargs = fake_run_process.await_args.kwargs
      self.assertEqual(kwargs["env"], env)
      self.assertEqual(kwargs["cwd"], str(work))
      self.assertEqual(kwargs["stdin"], b"hello")
      self.assertEqual(kwargs["stop_before_sec"], harness.STOP_BEFORE_SEC)
      self.assertEqual(kwargs["log_prefix"], "pi: ")

      await harness._run_pi(
          session, env, work, sessions, "model", "gemini-4-neon", "max",
          "fix it", True, "pi r2: ",
      )
      argv2 = fake_run_process.await_args.args[0]
      self.assertEqual(argv2[1], "--continue")
      self.assertEqual(argv2[2], "--print")
      self.assertEqual(
          fake_run_process.await_args.kwargs["stdin"], b"fix it"
      )


if __name__ == "__main__":
  unittest.main()
