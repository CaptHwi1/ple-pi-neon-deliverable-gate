# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Pi coding agent harness (`@earendil-works/pi-coding-agent`).

Runs a headless Pi session per task inside the serve container while the task's
files live in the task container. `task-tools.ts` replaces Pi's built-in
`read`, `write`, `edit`, and `bash` tools with versions that operate on the task
container through `taskbridge.Relay`, and the task's MCP servers are proxied
through the same relay. Pi handles the agent loop, tool execution, retries, and
compaction.

The model is always reached through the OpenAI-compatible `MODEL_BASE_URL` and
`MODEL_API_KEY` that the evaluator injects for every provider, using Pi's custom
`model` provider (`api: openai-completions`). Native Anthropic/Gemini routes are
deliberately ignored: this keeps one request path for all twelve sponsored
models, works with an OpenAI-compatible local proxy, and lets us provide
accurate context, output, reasoning, and image-input metadata for models that
Pi 1.1.0's built-in catalog does not know (including Gemini 4 Neon/Helium).

After each Pi turn, a deterministic gate inspects the task container for the
requested deliverables, checks basic file/format integrity, and gives Pi a
bounded number of same-session corrective continuations if the task stopped
early, left a missing/corrupt deliverable, or ended by asking the user a
question.
"""

from __future__ import annotations

import asyncio
import json
import os
import pathlib
import re
import secrets
import shutil
import subprocess
import tempfile
from typing import Any

import taskbridge

HERE = pathlib.Path(__file__).resolve().parent
# npm ci, from package-lock.json
PI = shutil.which("pi") or str(HERE / "node_modules" / ".bin" / "pi")
# Keep a final reserve for writing/validating the answer and sending done.
STOP_BEFORE_SEC = 90
# Maximum corrective continuations after the first Pi turn.
MAX_CONTINUATIONS = 2
# Minimum remaining time needed before starting a corrective continuation.
MIN_CONTINUE_SEC = 180
# Cap host logs/JSON details; the container gate caps its own changed-file list.
MAX_CHANGED_LIST = 800
MAX_VALIDATE_FILES = 40

# Pi settings: retry failed requests up to 8 times with exponential backoff
# (2 s to 60 s), allow up to an hour between streamed bytes for long reasoning,
# and keep `streaming` cache warming available (it activates only for models
# whose metadata declares a prompt-cache lifetime).
SETTINGS = {
    "defaultProjectTrust": "never",
    "quietStartup": True,
    "cacheWarming": "streaming",
    "retry": {"maxRetries": 8, "baseDelayMs": 2000, "maxAgentDelayMs": 60000},
    "httpIdleTimeoutMs": 3_600_000,
}

# Shared OpenAI-compatible compatibility flags. We never send `store`, use the
# `system` role rather than `developer`, ask for streaming usage, and use the
# non-deprecated max token field used by Google's own OpenAI-compatible samples.
BASE_COMPAT: dict[str, Any] = {
    "supportsStore": False,
    "supportsDeveloperRole": False,
    "supportsUsageInStreaming": True,
    "maxTokensField": "max_completion_tokens",
    "supportsStrictTools": False,
    "supportsMidConvoEffort": False,
    "supportsMidConvoSystemMessages": False,
    "supportsMidConvoToolChanges": False,
}

# Metadata for the sponsored models. Limits and reasoning levels come from
# `docs/models.md` and the providers' catalogs. `max` in thinking_map is the Pi
# level passed via `--thinking max`; a model that accepts lower effort levels
# only maps `max` down to its highest supported one. Models without effort
# levels (Llama, Gemma) do not advertise reasoning and never send
# `reasoning_effort`.
MODEL_META: dict[str, dict[str, Any]] = {
    "gemini-4-neon": {
        "context": 1_048_576,
        "max_tokens": 65_536,
        "input": ["text", "image"],
        "reasoning": True,
        "thinking": "max",
        "thinking_map": {"max": "xhigh", "xhigh": "xhigh"},
    },
    "gemini-4-hydrogen": {
        "context": 1_048_576,
        "max_tokens": 65_536,
        "input": ["text", "image"],
        "reasoning": True,
        "thinking": "max",
        "thinking_map": {"max": "xhigh", "xhigh": "xhigh"},
    },
    "gemini-helium": {
        "context": 1_048_576,
        "max_tokens": 65_536,
        "input": ["text", "image"],
        "reasoning": True,
        "thinking": "max",
        "thinking_map": {"max": "xhigh", "xhigh": "xhigh"},
    },
    "gemini-4-argon": {
        "context": 1_048_576,
        "max_tokens": 65_536,
        "input": ["text", "image"],
        "reasoning": True,
        "thinking": "max",
        "thinking_map": {"max": "high", "xhigh": "high"},
    },
    "gemini-4-carbon": {
        "context": 1_048_576,
        "max_tokens": 65_536,
        "input": ["text", "image"],
        "reasoning": True,
        "thinking": "max",
        "thinking_map": {"max": "high", "xhigh": "high"},
    },
    "gemini-3.8-flash": {
        "context": 1_048_576,
        "max_tokens": 65_536,
        "input": ["text", "image"],
        "reasoning": True,
        "thinking": "max",
        "thinking_map": {"max": "high", "xhigh": "high"},
    },
    "gemini-3.1-pro-preview": {
        "context": 1_048_576,
        "max_tokens": 65_536,
        "input": ["text", "image"],
        "reasoning": True,
        "thinking": "max",
        "thinking_map": {"max": "high", "xhigh": "high"},
    },
    "claude-opus-5-5": {
        "context": 1_000_000,
        "max_tokens": 128_000,
        "input": ["text", "image"],
        "reasoning": True,
        "thinking": "max",
        "thinking_map": {"max": "max", "xhigh": "xhigh"},
    },
    "gpt-oss-120b": {
        "context": 131_072,
        "max_tokens": 32_768,
        "input": ["text"],
        "reasoning": True,
        "thinking": "max",
        "thinking_map": {"max": "high", "xhigh": "high"},
    },
    "glm-5.2": {
        "context": 1_000_000,
        "max_tokens": 131_072,
        "input": ["text"],
        "reasoning": True,
        "thinking": "max",
        "thinking_map": {"max": "max", "xhigh": "max"},
    },
    "gemma-4-26b": {
        "context": 262_144,
        "max_tokens": 32_768,
        "input": ["text", "image"],
        "reasoning": False,
        "thinking": "off",
    },
    "llama-4-maverick": {
        "context": 128_000,
        "max_tokens": 16_384,
        "input": ["text", "image"],
        "reasoning": False,
        "thinking": "off",
    },
}

# Conservative fallback when a model is not in MODEL_META. PLE_* environment
# variables can override it for local experiments without editing the harness.
UNKNOWN_MODEL: dict[str, Any] = {
    "context": 131_072,
    "max_tokens": 16_384,
    "input": ["text"],
    "reasoning": False,
    "thinking": "off",
}

NOTE = (
    "You are working autonomously on an engineering task. Your tools act inside"
    " the task's Linux container, whose working directory is {workdir}; the"
    " container has no internet access. No human is available to answer"
    " questions: never ask for confirmation or wait for input. If something is"
    " ambiguous, make a defensible engineering assumption and document it.\n\n"
    "Method:\n"
    "1. Read the entire instruction and `task.md` first, list every input and"
    " every required deliverable path/format, and inspect images by reading"
    " them.\n"
    "2. Write a complete valid first version of each deliverable to the exact"
    " requested location early (aim within your first ~100 steps or first 20%"
    " of the time), then iterate and overwrite it in place. An imperfect file"
    " on disk earns partial credit; an empty or late one scores zero. Never"
    " leave the answer only in scratch files, a plan, or prose.\n"
    "3. Use the task's configured MCP/document-store tools to inspect existing"
    " records and to file or update anything the instruction asks for.\n"
    "4. Compute with code, not by hand. Parse the actual source documents"
    " (PDF, spreadsheet, drawing, model, schedule, standard) rather than"
    " relying on memory. Check units, coordinate systems, elevations, signs,"
    " limits, schemas, required member files, counts, and cross-document"
    " consistency. Run your own validator against the task specification.\n"
    "5. If the task gives a design, sizing, routing, or optimization objective"
    " (for example cost, mass, energy, length, or demand/capacity), establish"
    " a compliant baseline first and then iterate deliberately to improve the"
    " stated objective while rechecking every hard constraint. Report the"
    " achieved objective and why further iteration has little headroom.\n"
    "6. If the task asks for a constraint or requirement register, cite the"
    " governing document and clause for every requirement you applied, keep"
    " each row focused (one document, few clauses), and omit superseded or"
    " non-governing sources.\n"
    "7. Prioritize a complete, consistent package over perfection on one"
    " sub-item. Before finishing, re-open every deliverable and verify it"
    " exists, is non-empty, parses/opens, and meets the required layout."
    " Reply with a concise summary of each deliverable path and the key"
    " results; that reply may be graded with the files."
)

TIME_NOTE = (
    " You have about {minutes} minutes left before the deadline; reserve time"
    " to save and validate your final deliverables."
)

CORRECTION = (
    "Your previous turn ended before the task was complete. The harness"
    " inspected the task container and found these issues:\n{issues}\n\n"
    "Do not ask questions; no human is available. Continue now from your"
    " existing work and finish the task:\n"
    "- If any deliverable is missing, create a complete minimal valid version"
    " first, then improve it in place. Do not spend this continuation only on"
    " planning.\n"
    "- Create or repair every required deliverable at the exact path and in the"
    " exact format requested by the instruction.\n"
    "- For an archive, verify its root layout and every required member; for a"
    " workbook/document, verify it is a valid Office file with the requested"
    " sheets/sections.\n"
    "- Validate what you wrote, then reply with a short final summary of the"
    " deliverable paths and key results."
)

# Deliverable path extraction and gate scripts.
import re

_EXT_LIST = (
    r"zip|docx|doc|xlsx|xls|pptx|ppt|odt|ods|odp|pdf|ifc|py|csv|md|json|"
    r"txt|yaml|yml|dxf|dwg|stl|obj|glb|gltf|step|stp|igs|iges|svg|ipynb|"
    r"xml|html|sh|tex|bib|inp|dat|eml|msg"
)
_EXT_RE = re.compile(r"\.(?:" + _EXT_LIST + r")$", re.IGNORECASE)
_PATH_TOKEN_RE = re.compile(
    r"`([^`\n]{1,240})`|"
    r"(/(?:filesystem|app|workspace|work|data)/[^\s`\"'\\)\]\},;:]+|"
    r"(?<![\w/])(?:output|submission)/[^\s`\"'\\)\]\},;:]+)"
)
_KNOWN_ABS = ("/filesystem/", "/app/", "/workspace/", "/work/", "/data/")
_DELIVERY_CUE_RE = re.compile(
    r"\b(?:deliverable|deliver|delivers|delivered|delivering|write|writes|"
    r"written|writing|save|saves|saved|saving|submit|submits|submitted|"
    r"submitting|produce|produces|produced|producing|create|creates|created|"
    r"creating|return|returns|returned|put|place|copy|upload|output|outputs|"
    r"hand back|hand in|package|packaged|named|called|titled|file|filed|"
    r"issue|issued|required|must|mandatory|essential|primary)\b",
    re.IGNORECASE,
)
_INPUT_CUE_RE = re.compile(
    r"\b(?:using|from|per|against|based on|according to|read|review|"
    r"inspect|open|attached|see|refer to|copy of|existing|provided|"
    r"supplied|starter)\b",
    re.IGNORECASE,
)
_BAD_PATH_RE = re.compile(
    r"(?:template|example|input/|docs/|templates/|read `task\.md|"
    r"checklist|review |against |/input/|/docs/|/templates/|/reference/|"
    r"/samples?/)",
    re.IGNORECASE,
)
_WORKDIR_RE = re.compile(r"You are working in [`'](/[^`'\n]+)[`']")
_DOCS_BASE_RE = re.compile(
    r"(?:project documents are under|The project documents are in|"
    r"documents are under|task folder is|working directory is)\s+[`']"
    r"(/[^`'\n]+)[`']",
    re.IGNORECASE,
)
_OPTIONAL_RE = re.compile(
    r"\boptional(?:ly)?\b|\b(?:you\s+)?(?:may|can)(?:\s+also)?\s+"
    r"(?:write|include|add|create|produce|save|submit|provide)\b|"
    r"\babsence\s+(?:of\s+\w+\s+)?is\s+not\b|\bnot\s+required\b|"
    r"\bif\s+you\s+(?:want|choose|prefer|wish|need)\b|"
    r"\bif\s+(?:wanted|desired|needed)\b",
    re.IGNORECASE,
)
_IS_OPTIONAL_RE = re.compile(
    r"\b(?:is|are|be|becomes?|remains?)\s+optional\b|"
    r"\bnot\s+required\b|\babsence\s+(?:of\s+\w+\s+)?is\s+not\b|"
    r"\bif\s+you\s+(?:want|choose|prefer|wish|need)\b|"
    r"\bif\s+(?:wanted|desired|needed)\b",
    re.IGNORECASE,
)
_STRONG_REQUIRED_RE = re.compile(
    r"\b(?:required|must|mandatory|essential)\b|"
    r"\b(?:primary|main|final)\s+"
    r"(?:deliverable|file|output|answer|submission|package)\b",
    re.IGNORECASE,
)
_QUESTION_RE = re.compile(
    r"(?:would you like|do you want|please confirm|let me know|shall i|"
    r"should i|waiting for (?:your|you)|need you to|can you confirm|"
    r"if you(?:'d| would) like)",
    re.IGNORECASE,
)
_ZIP_ROOT_RE = re.compile(
    r"no enclosing folder|at (?:the )?(?:zip |archive )?root|at its root|"
    r"zip root|archive root",
    re.IGNORECASE,
)
_ZIP_PATH_RE = re.compile(
    r"(?<![\w/])(?:output|submission)/[^\s`\"'\)\]\},;:]+\.zip\b|"
    r"/(?:filesystem|app|workspace|work|data)/[^\s`\"'\)\]\},;:]+\\.zip\b|"
    r"(?<![\w/])submission\.zip\b",
    re.IGNORECASE,
)
_ZIP_ANY_RE = re.compile(
    r"(?<![\w/])(?:[A-Za-z0-9_./-]*/)?[A-Za-z0-9_. -]+\.zip\b", re.IGNORECASE
)
_STRUCTURED_LINE_RE = re.compile(
    r"^\s*(?:#{1,6}\s+|(?:\*\*)?(?:\d+[.)]|[-*+])\s+|\|)"
)
_PACKAGING_LINE_RE = re.compile(
    r"\b(?:containing|contains|archive|zip|at its root|at the zip root|"
    r"files below|seven files|six files|five files|four files|three files|"
    r"two files|deliverable|package them|packaged)\b",
    re.IGNORECASE,
)
_ALT_EXT_RE = re.compile(
    r"`?([A-Za-z][A-Za-z0-9_.-]{0,80}?)\.([A-Za-z]{2,5})`?"
    r"((?:\s*(?:,\s*|\s+or\s+|\s+and\s+|/)\s*`?"
    r"(?:\.[A-Za-z]{2,5}|\1\.[A-Za-z]{2,5})`?)+)",
    re.IGNORECASE,
)
_NAMED_RE = re.compile(
    r"(?:"
    r"saved\s+as|saved\s+to|save\s+it\s+as|save\s+it\s+to|save\s+as|save\s+to|"
    r"write\s+it\s+as|write\s+it\s+to|write\s+as|write\s+to|written\s+as|"
    r"(?:save|write|return|deliver|put|place|store|file|output|produce|"
    r"issue|upload)\s+"
    r"(?:it|your\s+[A-Za-z ]{1,30}?|the\s+[A-Za-z ]{1,40}?|"
    r"a\s+[A-Za-z ]{1,40}?)\s+(?:as|to|at|in|into)\s+|"
    r"return\s+your\s+work\s+as|deliver\s+it\s+as|deliver\s+as|"
    r"deliverable\s+(?:to|at|is|:)\s*|"
    r"named|called|titled)\s*[`'\"*]*"
    r"([A-Za-z0-9_./ `-]{1,200}?\.(?:" + _EXT_LIST + r"))(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
_ABBREV_RE = re.compile(
    r"\b(?:e\.g|i\.e|vs|etc|No|Fig|Sec|Mr|Ms|Mrs|Dr|Prof|St|Ave)\.", re.IGNORECASE
)


def _normalize(text: str) -> str:
  return text.replace("\r\n", "\n").replace("\r", "\n")


def _clean_token(raw: str) -> str:
  token = raw.strip().strip("`'\"*").strip()
  token = token.strip(".,;:!?()[]{}").strip()
  token = token.replace("`", "").strip()
  if token.startswith("./"):
    token = token[2:]
  return token


def _split_clauses(unit: str) -> list[str]:
  protected = _ABBREV_RE.sub(
      lambda m: m.group(0)[:-1] + "\u2024", unit
  )
  parts = re.split(r"(?<=[.!?])\s+|\s*;\s*", protected)
  return [part.replace("\u2024", ".").strip() for part in parts if part.strip()]


def _iter_instruction_units(instruction: str):
  """Yields paragraphs, list items, headings, and table rows separately."""
  lines = _normalize(instruction).splitlines()
  current: list[str] = []

  def flush():
    if current:
      text = " ".join(part.strip() for part in current if part.strip())
      current.clear()
      return text
    return ""

  for line in lines:
    stripped = line.strip()
    if not stripped:
      unit = flush()
      if unit:
        yield unit
      continue
    if stripped.startswith("|") and stripped.endswith("|"):
      unit = flush()
      if unit:
        yield unit
      yield stripped
      continue
    if re.match(r"^\s*#{1,6}\s+", line):
      unit = flush()
      if unit:
        yield unit
      current.append(line)
      continue
    if re.match(r"^\s*(?:\*\*)?(?:\d+[.)]|[-*+])\s+", line):
      unit = flush()
      if unit:
        yield unit
      current.append(line)
      continue
    current.append(line)
  unit = flush()
  if unit:
    yield unit


def _optional_spans(clause: str) -> list[str]:
  """Returns required portions of a clause, dropping optional ones."""
  opt = _OPTIONAL_RE.search(clause)
  if not opt:
    return [clause]
  strongs = list(_STRONG_REQUIRED_RE.finditer(clause))
  before = [m for m in strongs if m.start() < opt.start()]
  after = [m for m in strongs if m.start() > opt.start()]
  spans: list[str] = []
  if before:
    spans.append(clause[: opt.start()])
  if after:
    spans.append(clause[after[0].start() :])
    return [s for s in spans if s.strip()]
  if before:
    return [s for s in spans if s.strip()]
  if _IS_OPTIONAL_RE.search(clause):
    return []
  prefix, tail = clause[: opt.start()], clause[opt.end() :]
  tail_has_file = bool(
      re.search(r"\.(?:" + _EXT_LIST + r")\b", tail, re.IGNORECASE)
      or re.search(r"(?:output|submission)/", tail, re.IGNORECASE)
  )
  prefix_has_file = bool(
      re.search(r"\.(?:" + _EXT_LIST + r")\b", prefix, re.IGNORECASE)
      or re.search(r"(?:output|submission)/", prefix, re.IGNORECASE)
  )
  if tail_has_file and prefix_has_file:
    return [prefix]
  return []


def _delivery_context(text: str) -> bool:
  cues = list(_DELIVERY_CUE_RE.finditer(text))
  if not cues:
    return False
  last = cues[-1]
  between = text[last.end() :]
  if _INPUT_CUE_RE.search(between):
    return False
  if re.search(r"\b(?:not|never|don't|do not)\s+(?:write|save|submit|create)\b", between, re.IGNORECASE):
    return False
  return True


def _valid_file_token(token: str) -> bool:
  if not token or len(token) > 240 or "\n" in token or "://" in token:
    return False
  if "*" in token or "?" in token or token.startswith("../") or "/../" in token:
    return False
  if _BAD_PATH_RE.search(token):
    return False
  if token.startswith("/") and not token.startswith(_KNOWN_ABS):
    return False
  return True


def _is_default_token(prefix: str) -> bool:
  return bool(
      re.search(r"(?:\(?\s*default\s*[=:]?\s*|\bdefault\s+)$", prefix, re.IGNORECASE)
  )


def _detect_zip_deliverable(instruction: str) -> bool:
  text = _normalize(instruction)
  for unit in _iter_instruction_units(text):
    for clause in _split_clauses(unit):
      for m in _ZIP_ANY_RE.finditer(clause):
        token = _clean_token(m.group(0))
        if not token.lower().endswith(".zip"):
          continue
        prefix = clause[: m.start()]
        low = token.replace("\\", "/")
        if _is_default_token(prefix) or _BAD_PATH_RE.search(low):
          continue
        if low.startswith(("output/", "submission/")) and _EXT_RE.search(low):
          return True
        if low.startswith("/"):
          if not low.startswith(_KNOWN_ABS):
            continue
          if (
              "/output/" in low
              or "/submission/" in low
              or _delivery_context(prefix)
          ):
            return True
        elif _delivery_context(prefix):
          return True
  return False


def _extract_tokens(
    span: str,
    files: set[str],
    dirs: set[str],
    is_zip: bool,
    full_clause: str,
    span_offset: int,
) -> None:
  # Explicit named outputs, including prose such as "Save the memo as X.docx".
  for match in _NAMED_RE.finditer(span):
    raw = match.group(1)
    token = _clean_token(raw)
    lower = token.lower()
    for cue in ("named ", "called ", "titled "):
      index = lower.rfind(cue)
      if index >= 0:
        token = token[index + len(cue) :].strip()
        lower = token.lower()
    for cue in (" saved as ", " saved to ", " written as ", " written to "):
      idx = token.lower().rfind(cue)
      if idx >= 0:
        token = token[idx + len(cue) :].strip()
        break
    if not _EXT_RE.search(token) or not _valid_file_token(token):
      continue
    lead = match.group(0)
    if re.match(r"(?:named|called|titled)\b", lead, re.IGNORECASE):
      # "template named X" / "input called X" refer to existing files.
      before = span[: match.start()]
      if "`" in before:
        before = before[before.rfind("`") + 1 :]
      before = before[-40:]
      if re.search(
          r"\b(?:template|input|example|sample|provided|supplied|attached|"
          r"existing|original|source|using|use|read|from)\b",
          before,
          re.IGNORECASE,
      ):
        continue
    absolute = token.startswith("/")
    if absolute and not token.startswith(_KNOWN_ABS):
      continue
    if is_zip and not absolute and not token.startswith(
        ("output/", "submission/")
    ):
      continue
    if token.lower() in ("task.md", "instruction.md"):
      continue
    files.add(token)

  for match in _PATH_TOKEN_RE.finditer(span):
    backtick = match.group(1)
    raw = backtick if backtick is not None else (match.group(2) or "")
    token = _clean_token(raw)
    if not token or "://" in token or "\n" in token:
      continue
    prefix = span[: match.start()]
    if _is_default_token(prefix):
      continue

    if token in ("output/", "output", "./output/"):
      dirs.add("output")
      continue
    low = token.replace("\\", "/")
    if (
        low.startswith(("output/", "submission/"))
        and _EXT_RE.search(low)
    ):
      if not _BAD_PATH_RE.search(low):
        files.add(token)
      continue
    if low.startswith("/"):
      if not low.startswith(_KNOWN_ABS) or not _EXT_RE.search(low):
        continue
      if _BAD_PATH_RE.search(low):
        continue
      if (
          "/output/" in low
          or "/submission/" in low
          or _delivery_context(prefix)
      ):
        files.add(token)
      continue
    if not _EXT_RE.search(low):
      continue
    if "/" in low:
      if _BAD_PATH_RE.search(low):
        continue
      if is_zip and not low.startswith(("output/", "submission/")):
        continue
      if _delivery_context(prefix):
        files.add(token)
      continue
    # Bare filename tokens: accept only from explicit delivery context, and in
    # archive tasks they are members of the archive rather than workspace files.
    if is_zip:
      if low.endswith(".zip") and _delivery_context(prefix):
        files.add(token)
      continue

  if re.search(r"\boutput directory\b", span, re.IGNORECASE):
    dirs.add("output")


def _workbase(instruction: str) -> str | None:
  for pattern in (_WORKDIR_RE, _DOCS_BASE_RE):
    match = pattern.search(instruction)
    if match:
      return match.group(1).rstrip("/")
  return None


def expected_deliverables(
    instruction: str,
) -> tuple[list[str], list[str], str | None]:
  """Heuristically extracts requested deliverable paths from an instruction."""
  if not isinstance(instruction, str):
    return [], [], None
  text = _normalize(instruction)
  files: set[str] = set()
  dirs: set[str] = set()
  workbase = _workbase(text)
  is_zip = _detect_zip_deliverable(text)

  for unit in _iter_instruction_units(text):
    for clause in _split_clauses(unit):
      for span in _optional_spans(clause):
        _extract_tokens(span, files, dirs, is_zip, clause, 0)

  for rel in [path for path in files if not path.startswith("/")]:
    if any(path.startswith("/") and path.endswith("/" + rel) for path in files):
      files.discard(rel)
  has_output_file = any(
      path.startswith("output/") or "/output/" in path.replace("\\", "/")
      for path in files
  )
  if has_output_file:
    dirs.discard("output")
  return sorted(files), sorted(dirs), workbase


def expected_zip_requirements(instruction: str) -> dict:
  """Extracts archive-root member and layout requirements."""
  if not isinstance(instruction, str):
    return {}
  text = _normalize(instruction)
  if not _detect_zip_deliverable(text):
    return {}
  placeholders: dict[str, list[str]] = {}
  for decl in re.finditer(
      r"\b([A-Z])\s*(?:in|∈|=)\s*\{([A-Za-z0-9_, ]+)\}", text
  ):
    values = [v.strip() for v in decl.group(2).split(",") if v.strip()]
    if values:
      placeholders[decl.group(1)] = values

  alternatives: dict[str, list[str]] = {}
  for match in _ALT_EXT_RE.finditer(text):
    stem = match.group(1).strip()
    if not stem or "/" in stem or "\\" in stem:
      continue
    exts = [match.group(2)] + re.findall(r"\.([A-Za-z]{2,5})", match.group(3))
    exts = [ext.lower() for ext in exts if ext]
    if len(set(exts)) >= 2:
      names = [f"{stem}.{ext}" for ext in dict.fromkeys(exts)]
      alternatives[names[0].lower()] = names

  members: list[str] = []
  choices: list[list[str]] = []
  for group in alternatives.values():
    if group not in choices:
      choices.append(group)
  zip_dirs: list[dict[str, str]] = []
  for line in text.splitlines():
    selected = bool(
        _STRUCTURED_LINE_RE.search(line) or _PACKAGING_LINE_RE.search(line)
    )
    if not selected:
      continue
    for match in re.finditer(r"`([^`\n]{1,160})`", line):
      raw_token = match.group(1)
      if any(ch in raw_token for ch in "[]") or raw_token.strip().endswith(".rels"):
        continue
      token = _clean_token(raw_token)
      if not token:
        continue
      if token.endswith("/"):
        name = token.strip("/")
        packaging_dir = bool(
            re.search(r"\bone\s+`?\.[A-Za-z0-9]{2,5}`?", line, re.IGNORECASE)
            or re.search(
                r"\b(?:containing|contains|inside the archive|zip root|"
                r"archive root|in the archive|in the zip)\b",
                line,
                re.IGNORECASE,
            )
        )
        if (
            name
            and "/" not in name
            and packaging_dir
            and name not in ("output", "submission", "templates", "project",
                             "library", "input", "docs", "reference", "criteria",
                             "references", "geotech", "structural", "civil",
                             "cost", "owner")
        ):
          ext_match = re.search(r"`?\.([A-Za-z0-9]{2,5})`?", line)
          ext = "." + ext_match.group(1).lower() if ext_match and re.search(
              r"\bone\s+`?\.[A-Za-z0-9]{2,5}`?", line, re.IGNORECASE
          ) else ""
          entry = {"prefix": name + "/", "ext": ext}
          if entry not in zip_dirs:
            zip_dirs.append(entry)
        continue
      if "/" in token or "\\" in token or not _EXT_RE.search(token):
        continue
      if token.lower() in ("task.md", "instruction.md", "submission.zip"):
        continue
      if token.lower().endswith(".zip") or _BAD_PATH_RE.search(token):
        continue
      expanded: list[str]
      placeholder = re.search(r"_([A-Z])(?=\.[A-Za-z0-9])", token)
      if placeholder:
        values = placeholders.get(placeholder.group(1))
        if not values:
          continue
        expanded = [
            token[: placeholder.start()] + "_" + value + token[placeholder.end() :]
            for value in values
        ]
      else:
        expanded = [token]
      for name in expanded:
        if name.lower() in alternatives:
          group = alternatives[name.lower()]
          if group not in choices:
            choices.append(group)
        elif name not in members:
          members.append(name)

  tolerate_output = bool(
      re.search(
          r"leading\s+`?output/`?\s+directory\s+inside\s+the\s+archive\s+is\s+"
          r"tolerated",
          text,
          re.IGNORECASE,
      )
  )
  max_bytes = None
  max_files = None

  def to_bytes(number: str, unit: str) -> int:
    factor = {"KB": 1024, "MB": 1024 * 1024, "GB": 1024 * 1024 * 1024}
    return int(float(number) * factor[unit.upper()])

  limit = re.search(
      r"at\s+most\s+(\d+(?:\.\d+)?)\s*(KB|MB|GB)\s+and\s+(\d+)\s*files",
      text,
      re.IGNORECASE,
  )
  if limit:
    max_bytes = to_bytes(limit.group(1), limit.group(2))
    max_files = int(limit.group(3))
  else:
    limit = re.search(
        r"at\s+most\s+(\d+)\s*files\s+and\s+(?:at\s+most\s+)?"
        r"(\d+(?:\.\d+)?)\s*(KB|MB|GB)",
        text,
        re.IGNORECASE,
    )
    if limit:
      max_files = int(limit.group(1))
      max_bytes = to_bytes(limit.group(2), limit.group(3))
  # Do not treat a member both as a fixed requirement and an alternative.
  alternative_names = {name for group in choices for name in group}
  members = [m for m in members if m not in alternative_names]
  return {
      "members": sorted(members),
      "choices": [sorted(group) for group in choices],
      "dirs": zip_dirs,
      "allow_output_prefix": tolerate_output,
      "strict_flat": bool(_ZIP_ROOT_RE.search(text)),
      "max_bytes": max_bytes,
      "max_files": max_files,
  }


def model_meta(model: str) -> dict[str, Any]:
  """Returns effective metadata plus thinking level for `model`."""
  meta = dict(MODEL_META.get(model, UNKNOWN_MODEL))
  if model not in MODEL_META:
    if os.environ.get("PLE_CONTEXT_WINDOW"):
      meta["context"] = int(os.environ["PLE_CONTEXT_WINDOW"])
    if os.environ.get("PLE_MAX_TOKENS"):
      meta["max_tokens"] = int(os.environ["PLE_MAX_TOKENS"])
    if os.environ.get("PLE_IMAGE_INPUT", "").lower() in ("1", "true", "yes"):
      meta["input"] = ["text", "image"]
    if os.environ.get("PLE_REASONING", "").lower() in ("1", "true", "yes"):
      meta["reasoning"] = True
      meta["thinking"] = "max"
      meta["thinking_map"] = {"max": "high", "xhigh": "high"}
  if os.environ.get("PLE_THINKING"):
    meta["thinking"] = os.environ["PLE_THINKING"]
  return meta


def _time_left(session: taskbridge.Session) -> float | None:
  """Returns remaining seconds as a finite float, or None when unknown."""
  try:
    left = session.time_left()
  except Exception:
    return None
  if isinstance(left, bool) or not isinstance(left, (int, float)):
    return None
  value = float(left)
  if value != value or value in (float("inf"), float("-inf")):
    return None
  return value


def note(session: taskbridge.Session) -> str:
  """Returns the appended system prompt, including remaining time."""
  left = _time_left(session)
  text = NOTE.format(workdir=session.workdir)
  if left is None:
    return text
  available = max(0, int((left - STOP_BEFORE_SEC) // 60))
  return text + TIME_NOTE.format(minutes=available)


def provider_config(model: str) -> tuple[dict[str, Any], str]:
  """Builds the Pi `models.json` provider entry and thinking level."""
  base_url = os.environ.get("MODEL_BASE_URL", "")
  if not base_url:
    raise RuntimeError("MODEL_BASE_URL is empty")
  api_key = os.environ.get("MODEL_API_KEY")
  meta = model_meta(model)
  compat = dict(BASE_COMPAT)
  compat["supportsReasoningEffort"] = bool(meta.get("reasoning"))
  entry: dict[str, Any] = {
      "id": model,
      "name": model,
      "reasoning": bool(meta.get("reasoning")),
      "input": list(meta.get("input") or ["text"]),
      "contextWindow": int(meta["context"]),
      "maxTokens": int(meta["max_tokens"]),
      "compat": compat,
  }
  if meta.get("reasoning") and meta.get("thinking_map"):
    entry["thinkingLevelMap"] = dict(meta["thinking_map"])
  config = {
      "baseUrl": base_url,
      "api": "openai-completions",
      # Pi expands `$MODEL_API_KEY` from the subprocess environment, so the
      # secret never gets written into the scratch models.json file.
      "apiKey": "$MODEL_API_KEY" if api_key else "none",
      "models": [entry],
  }
  return config, str(meta.get("thinking") or "max")


def configure(
    agent_dir: pathlib.Path,
    relay: taskbridge.Relay,
    session: taskbridge.Session,
) -> tuple[str, str, str]:
  """Writes Pi's model, settings, and MCP configuration files for a task."""
  model = os.environ["MODEL_NAME"]
  config, thinking = provider_config(model)
  provider_name = "model"
  (agent_dir / "models.json").write_text(
      json.dumps({"providers": {provider_name: config}})
  )
  (agent_dir / "settings.json").write_text(json.dumps(SETTINGS))
  servers = {
      server["name"]: {"url": relay.mcp_url(server["name"]), "timeout": 300}
      for server in session.mcp_servers
  }
  (agent_dir / "mcp.json").write_text(json.dumps({"mcpServers": servers}))
  return provider_name, model, thinking


class Run:
  """Tracks JSON stream events from one Pi subprocess run."""

  def __init__(self, session: taskbridge.Session, model: str):
    self.session = session
    self.model = model
    self.replies = 0
    self.good_replies = 0
    self.last_text = ""
    self.last_stop_reason = ""
    self.last_error = ""
    self.tool_calls = 0
    self.mcp_calls = 0

  async def on_event(self, event: dict[str, Any]) -> None:
    """Processes a parsed JSON event from Pi's stdout stream."""
    if not isinstance(event, dict):
      return
    kind = event.get("type")
    message = event.get("message")
    if not isinstance(message, dict):
      message = {}
    if kind == "message_end" and message.get("role") == "assistant":
      self.replies += 1
      content = message.get("content")
      blocks = content if isinstance(content, list) else []
      texts = []
      for block in blocks:
        if not isinstance(block, dict) or block.get("type") != "text":
          continue
        text = block.get("text")
        if isinstance(text, str):
          texts.append(text)
      text = "\n".join(texts)
      raw_reason = message.get("stopReason")
      stop_reason = (
          raw_reason
          if isinstance(raw_reason, str)
          else ("" if raw_reason is None else str(raw_reason))
      )
      self.last_stop_reason = stop_reason
      if stop_reason == "error":
        error_message = message.get("errorMessage")
        self.last_error = (
            str(error_message) if error_message not in (None, "") else "unknown error"
        )
        await self.session.log(f"pi: model error: {self.last_error}")
      else:
        self.good_replies += 1
        self.last_error = ""
        if text.strip():
          self.last_text = text.strip()
          self.session.final_message = text.strip()
      if stop_reason == "length":
        await self.session.log("pi: model reply reached its output token limit")

      # input_tokens counts cached prompt tokens too; tolerate missing or
      # non-numeric usage fields from a provider or a partial error event.
      usage = message.get("usage")
      if not isinstance(usage, dict):
        usage = {}

      def amount(key: str) -> int:
        value = usage.get(key)
        if isinstance(value, bool):
          return 0
        try:
          return max(0, int(value or 0))
        except (TypeError, ValueError, OverflowError):
          return 0

      await self.session.usage(
          self.model,
          input_tokens=amount("input") + amount("cacheRead") + amount("cacheWrite"),
          output_tokens=amount("output"),
          cache_read_tokens=amount("cacheRead"),
      )
    elif kind == "tool_execution_start":
      self.tool_calls += 1
      tool_name = event.get("toolName")
      tool_text = str(tool_name) if tool_name is not None else ""
      if tool_text.startswith("mcp") or "__" in tool_text:
        self.mcp_calls += 1
      try:
        args_text = json.dumps(event.get("args"), default=str)
      except Exception:
        args_text = str(event.get("args"))
      await self.session.log(f"pi: {tool_text} {args_text[:300]}")
    elif kind in ("auto_retry_start", "compaction_start"):
      try:
        event_text = json.dumps(event, default=str)
      except Exception:
        event_text = str(event)
      await self.session.log(f"pi: {kind} {event_text[:300]}")

  async def on_line(self, line: bytes) -> None:
    """Parses a raw stdout line from Pi as JSON and forwards it."""
    try:
      event = json.loads(line)
    except (TypeError, ValueError, UnicodeDecodeError):
      return
    if isinstance(event, dict):
      await self.on_event(event)


def _b64_script(script: str) -> str:
  """Wraps a Python script so it can be fed through a bash heredoc."""
  return "python3 - <<'PLE_HARNESS_GATE'\n" + script + "\nPLE_HARNESS_GATE"


_BASELINE_SCRIPT = r"""
import json, os, stat
cfg = json.loads(__CFG__)

def canonical_roots(raw_roots):
  selected = []
  seen = set()
  for root in raw_roots:
    if not root or root == "/" or not os.path.isdir(root):
      continue
    real = os.path.realpath(root)
    if not real or real == "/" or not os.path.isdir(real) or real in seen:
      continue
    seen.add(real)
    selected.append(real)
  kept = []
  for root in selected:
    if any(
        other != root and root.startswith(other.rstrip("/") + "/")
        for other in selected
    ):
      continue
    kept.append(root)
  return kept

files = {}
skip = {".git", "node_modules", "__pycache__", ".venv", "venv", ".cache",
        ".mypy_cache", ".pytest_cache"}
for root in canonical_roots(cfg["roots"]):
  for dirpath, dirnames, filenames in os.walk(root):
    dirnames[:] = [d for d in dirnames if d not in skip]
    for name in filenames:
      path = os.path.join(dirpath, name)
      try:
        info = os.lstat(path)
        if stat.S_ISREG(info.st_mode):
          files[path] = [info.st_size, info.st_mtime_ns]
      except OSError:
        pass
with open(cfg["marker"], "w") as handle:
  json.dump(files, handle)
print(json.dumps({"ok": True, "count": len(files)}))
"""

_GATE_SCRIPT = r"""
import csv, io, json, os, stat, zipfile
import xml.etree.ElementTree as ET
cfg = json.loads(__CFG__)

def canonical_roots(raw_roots):
  selected = []
  seen = set()
  for root in raw_roots:
    if not root or root == "/" or not os.path.isdir(root):
      continue
    real = os.path.realpath(root)
    if not real or real == "/" or not os.path.isdir(real) or real in seen:
      continue
    seen.add(real)
    selected.append(real)
  kept = []
  for root in selected:
    if any(
        other != root and root.startswith(other.rstrip("/") + "/")
        for other in selected
    ):
      continue
    kept.append(root)
  return kept

roots = canonical_roots(cfg["roots"])
baseline = None
try:
  with open(cfg["marker"]) as handle:
    loaded = json.load(handle)
  if isinstance(loaded, dict):
    baseline = loaded
except Exception:
  baseline = None
if baseline is None:
  print(json.dumps({
      "ok": True,
      "issues": [],
      "changed_count": 0,
      "deleted_count": 0,
      "changed": [],
      "checked": [],
      "baseline": False,
      "error": "baseline marker unavailable",
  }))
  raise SystemExit(0)

skip = {".git", "node_modules", "__pycache__", ".venv", "venv", ".cache",
        ".mypy_cache", ".pytest_cache", ".helpers_cache"}
current = {}
for root in roots:
  for dirpath, dirnames, filenames in os.walk(root):
    dirnames[:] = [d for d in dirnames if d not in skip]
    for name in filenames:
      path = os.path.join(dirpath, name)
      if path == os.path.normpath(cfg["marker"]):
        continue
      try:
        info = os.lstat(path)
        if stat.S_ISREG(info.st_mode):
          current[path] = [info.st_size, info.st_mtime_ns]
      except OSError:
        pass
changed = []
for path, info in current.items():
  old = baseline.get(path)
  if old is None or list(old) != list(info):
    changed.append({"path": path, "size": info[0], "new": old is None})
changed.sort(key=lambda item: item["path"])
deleted = [path for path in baseline if path not in current]

def norm(path):
  return os.path.normpath(path)

ZIP_CFG = cfg.get("zip") if isinstance(cfg.get("zip"), dict) else {}
MAIN_PARTS = {
    ".docx": "word/document.xml",
    ".xlsx": "xl/workbook.xml",
    ".pptx": "ppt/presentation.xml",
    ".odt": "content.xml",
    ".ods": "content.xml",
    ".odp": "content.xml",
}
ODF_EXTENSIONS = (".odt", ".ods", ".odp")
MAX_READ = 64 * 1024 * 1024
MAX_XML_PARSE = 32 * 1024 * 1024

def validate_office_bytes(name, data):
  ext = os.path.splitext(name)[1].lower()
  main = MAIN_PARTS.get(ext, "")
  if not main:
    return False, "unknown office format"
  if len(data) > MAX_XML_PARSE * 2:
    return True, f"{ext} package (large)"
  try:
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
      bad = archive.testzip()
      if bad is not None:
        return False, f"corrupt {ext} member: {bad}"
      infos = {}
      for info in archive.infolist():
        if not info.is_dir():
          infos[info.filename.replace("\\", "/")] = info
      required = [main] if ext in ODF_EXTENSIONS else [
          "[Content_Types].xml", "_rels/.rels", main
      ]
      for part in required:
        if part not in infos:
          return False, f"invalid {ext} package: missing {part}"
        if infos[part].file_size <= 0:
          return False, f"{ext} package has an empty required part: {part}"
      parse_parts = [main]
      if ext not in ODF_EXTENSIONS:
        parse_parts.append("[Content_Types].xml")
        if "_rels/.rels" in infos:
          parse_parts.append("_rels/.rels")
      for part in parse_parts:
        info = infos.get(part)
        if info is None or info.file_size > MAX_XML_PARSE:
          continue
        try:
          ET.fromstring(archive.read(info))
        except Exception as exc:
          return False, f"malformed {ext} XML part {part}: {exc}"
  except Exception as exc:
    return False, f"{type(exc).__name__}: {exc}"
  return True, f"{ext} package"

def validate_bytes(name, data, inside_archive=False):
  if not data:
    return False, "empty file"
  ext = os.path.splitext(name)[1].lower()
  try:
    if ext == ".zip":
      if inside_archive:
        try:
          with zipfile.ZipFile(io.BytesIO(data)) as nested:
            if len(data) <= MAX_READ:
              bad_nested = nested.testzip()
              if bad_nested is not None:
                return False, f"corrupt nested zip member: {bad_nested}"
            if not any(not info.is_dir() for info in nested.infolist()):
              return False, "nested zip has no files"
        except Exception as exc:
          return False, f"invalid nested zip: {type(exc).__name__}: {exc}"
        return True, "nested zip"
      return validate_zip_bytes(name, data)
    if ext in MAIN_PARTS:
      return validate_office_bytes(name, data)
    if ext == ".pdf":
      if b"%PDF-" not in data[:1024]:
        return False, "missing %PDF header"
      if b"%%EOF" not in data[-65536:]:
        return False, "missing %%EOF PDF trailer"
      return True, "pdf header/trailer"
    if ext == ".ifc":
      head = data[:1024 * 1024]
      if b"ISO-10303-21" not in head:
        return False, "missing ISO-10303-21 IFC header"
      if b"HEADER;" not in head or b"DATA;" not in head:
        return False, "IFC file is missing HEADER;/DATA; sections"
      if b"END-ISO-10303-21" not in data[-65536:]:
        return False, "missing END-ISO-10303-21 IFC trailer"
      return True, "IFC STEP header/trailer"
    if ext == ".py":
      if len(data) <= 16 * 1024 * 1024:
        compile(data, name, "exec")
        return True, "python syntax"
      if b"\x00" in data[:65536]:
        return False, "binary data in python file"
      return True, "large python file"
    if ext in (".json", ".ipynb"):
      if len(data) <= 128 * 1024 * 1024:
        json.loads(data.decode("utf-8-sig"))
      else:
        start = data[:4096].lstrip(b"\xef\xbb\xbf \t\r\n")[:1]
        end = data[-4096:].rstrip()[-1:]
        if start not in (b"{", b"[") or end not in (b"}", b"]"):
          return False, "large json has no object/array delimiters"
      return True, "json"
    if ext == ".csv":
      if b"\x00" in data[:65536]:
        return False, "binary data in csv file"
      try:
        text = data.decode("utf-8-sig")
      except UnicodeDecodeError:
        text = data.decode("latin-1")
      rows = csv.reader(io.StringIO(text, newline=""), strict=True)
      try:
        header = next(rows)
      except StopIteration:
        return False, "empty csv"
      except csv.Error as exc:
        return False, f"malformed csv: {exc}"
      if not any(cell.strip() for cell in header):
        return False, "empty csv header"
      if len(text) <= 16 * 1024 * 1024:
        try:
          for _ in rows:
            pass
        except csv.Error as exc:
          return False, f"malformed csv: {exc}"
      return True, "csv"
    if ext in (".md", ".txt", ".yaml", ".yml", ".tex", ".bib"):
      if b"\x00" in data[:65536]:
        return False, "binary data in text file"
      try:
        sample = data[:65536].decode("utf-8-sig")
      except UnicodeDecodeError:
        sample = data[:65536].decode("latin-1")
      if not sample.strip():
        return False, "whitespace-only text file"
      return True, f"{ext} text"
    if ext == ".dxf":
      if data.startswith(b"AutoCAD Binary DXF"):
        return True, "binary dxf"
      sample = data[:1024 * 1024]
      tail = data[-65536:]
      if b"SECTION" not in sample or (b"EOF" not in tail and b"EOF" not in sample):
        return False, "dxf has no SECTION/EOF records"
      return True, "ascii dxf"
    if ext in (".doc", ".xls"):
      if not data.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):
        return False, f"invalid {ext} OLE header"
      return True, f"{ext} OLE header"
    if ext in (".xml", ".svg"):
      if b"\x00" in data[:65536]:
        return False, "binary data in xml file"
      if len(data) <= MAX_XML_PARSE:
        ET.fromstring(data)
      return True, f"{ext} text"
  except Exception as exc:
    return False, f"{type(exc).__name__}: {exc}"
  return True, f"{len(data)} bytes"

def validate_zip_bytes(name, data):
  size = len(data)
  zc = ZIP_CFG
  if zc.get("max_bytes") and size > zc["max_bytes"]:
    return False, f"zip is {size} bytes, over the {zc['max_bytes']} byte limit"
  try:
    archive = zipfile.ZipFile(io.BytesIO(data))
  except Exception as exc:
    return False, f"invalid zip: {type(exc).__name__}: {exc}"
  with archive:
    return validate_zip_open(archive, name, size)

def validate_zip_open(archive, name, size):
  zc = ZIP_CFG
  if zc.get("max_bytes") and size > zc["max_bytes"]:
    return False, f"zip is {size} bytes, over the {zc['max_bytes']} byte limit"
  try:
    if size <= MAX_READ:
      bad = archive.testzip()
      if bad is not None:
        return False, f"corrupt zip member: {bad}"
    infos = archive.infolist()
  except Exception as exc:
    return False, f"invalid zip: {type(exc).__name__}: {exc}"
  files = [info for info in infos if not info.is_dir()]
  if not files:
    return False, "zip has no files"
  if zc.get("max_files") and len(files) > zc["max_files"]:
    return False, f"zip has {len(files)} files, over the {zc['max_files']} file limit"
  names = []
  info_map = {}
  for info in files:
    member = info.filename.replace("\\", "/")
    if member.startswith("/") or any(part == ".." for part in member.split("/")):
      return False, f"unsafe zip member path: {member}"
    if member not in info_map:
      info_map[member] = info
      names.append(member)
  allow = bool(zc.get("allow_output_prefix"))
  if (zc.get("strict_flat") or cfg.get("flat_zip")) and not allow:
    root_files = [n for n in names if "/" not in n]
    top_dirs = {n.split("/", 1)[0] for n in names if "/" in n}
    required_dirs = {
        str(entry.get("prefix", "")).strip("/")
        for entry in zc.get("dirs", [])
        if isinstance(entry, dict)
    }
    if not root_files and len(top_dirs) == 1:
      folder = next(iter(top_dirs))
      if folder not in required_dirs:
        return False, (
            f"zip encloses every file in one folder ('{folder}/'); "
            "members must be at the archive root"
        )

  def candidates_for(member):
    found = [n for n in names if n == member]
    if allow:
      found += [n for n in names if n == "output/" + member]
    return found

  def validate_member(member):
    info = info_map[member]
    if info.file_size <= 0:
      return False, "empty file"
    if info.file_size > MAX_READ:
      return True, f"{info.file_size} bytes"
    try:
      with archive.open(info) as handle:
        payload = handle.read()
    except Exception as exc:
      return False, f"{type(exc).__name__}: {exc}"
    return validate_bytes(member, payload, inside_archive=True)

  issues = []
  checked = []
  for member in zc.get("members", []):
    found = candidates_for(member)
    if not found:
      issues.append(f"zip is missing required root member: {member}")
      checked.append({"kind": "zip_member", "raw": member, "ok": False,
                      "detail": "missing"})
      continue
    valid_path = None
    failures = []
    for candidate in found:
      ok, detail = validate_member(candidate)
      if ok:
        valid_path = candidate
        break
      failures.append(f"{candidate}: {detail}")
    checked.append({"kind": "zip_member", "raw": member,
                    "path": valid_path or found[0],
                    "ok": valid_path is not None,
                    "detail": "valid" if valid_path else "; ".join(failures)})
    if valid_path is None:
      issues.append(
          f"zip member {member} failed format check ({'; '.join(failures)})"
      )
  for group in zc.get("choices", []):
    present = []
    for member in group:
      for found in candidates_for(member):
        if found not in present:
          present.append(found)
    if not present:
      issues.append("zip needs one of these root members: " + ", ".join(group))
      checked.append({"kind": "zip_choice", "raw": "/".join(group), "ok": False,
                      "detail": "missing"})
      continue
    valid_path = None
    failures = []
    for member in present:
      ok, detail = validate_member(member)
      if ok:
        valid_path = member
        break
      failures.append(f"{member}: {detail}")
    checked.append({"kind": "zip_choice", "raw": "/".join(group),
                    "path": valid_path or present[0],
                    "ok": valid_path is not None,
                    "detail": "valid" if valid_path else "; ".join(failures)})
    if valid_path is None:
      issues.append(
          "zip alternatives failed format check: " + "; ".join(failures)
      )
  for entry in zc.get("dirs", []):
    prefix = entry.get("prefix", "").strip("/") + "/"
    ext = (entry.get("ext") or "").lower()
    found = [
        n for n in names
        if n.startswith(prefix) and (not ext or n.lower().endswith(ext))
    ]
    if allow and not found:
      alt = "output/" + prefix
      found = [
          n for n in names
          if n.startswith(alt) and (not ext or n.lower().endswith(ext))
      ]
    if not found:
      issue = f"zip has no {ext or ''} files under {prefix}"
      issues.append(issue)
      checked.append({"kind": "zip_dir", "raw": prefix, "ok": False,
                      "detail": "missing"})
      continue
    bad = 0
    for member in found[:20]:
      ok, detail = validate_member(member)
      if not ok:
        bad += 1
        issues.append(
            f"zip member {member} failed format check ({detail})"
        )
    checked.append({"kind": "zip_dir", "raw": prefix,
                    "ok": bad == 0 and len(found) > 0,
                    "detail": f"{len(found)} members"})
  count = (
      len(zc.get("members", []))
      + len(zc.get("choices", []))
      + len(zc.get("dirs", []))
  )
  if count == 0 and not issues:
    # Generic archive deliverable: validate the members we can inspect.
    for member in names[:40]:
      ok, detail = validate_member(member)
      checked.append({"kind": "zip_member", "raw": member,
                      "path": member, "ok": ok, "detail": detail})
      if not ok:
        issues.append(
            f"zip member {member} failed format check ({detail})"
        )
  if issues:
    return False, "; ".join(issues[:3])
  return True, f"zip ({len(names)} files; {count} requirements checked)"

def validate_file(path):
  if not os.path.exists(path):
    return False, "missing"
  if not os.path.isfile(path):
    return False, "not a regular file"
  try:
    size = os.path.getsize(path)
  except OSError as exc:
    return False, f"stat failed: {exc}"
  if size <= 0:
    return False, "empty file"
  ext = os.path.splitext(path)[1].lower()
  try:
    if ext == ".zip" and size > MAX_READ:
      with zipfile.ZipFile(path) as archive:
        return validate_zip_open(archive, path, size)
    if size > MAX_READ:
      if ext == ".pdf":
        with open(path, "rb") as handle:
          head = handle.read(1024)
          handle.seek(max(0, size - 65536))
          tail = handle.read(65536)
        if b"%PDF-" not in head or b"%%EOF" not in tail:
          return False, "invalid pdf header/trailer"
        return True, "pdf header/trailer"
      if ext == ".json":
        with open(path, "rb") as handle:
          head = handle.read(4096)
          handle.seek(max(0, size - 4096))
          tail = handle.read(4096)
        start = head.lstrip(b"\xef\xbb\xbf \t\r\n")[:1]
        end = tail.rstrip()[-1:]
        if start not in (b"{", b"[") or end not in (b"}", b"]"):
          return False, "large json has no object/array delimiters"
        return True, "large json"
      if ext == ".ifc":
        with open(path, "rb") as handle:
          head = handle.read(1024 * 1024)
          handle.seek(max(0, size - 65536))
          tail = handle.read(65536)
        if (
            b"ISO-10303-21" not in head
            or b"HEADER;" not in head
            or b"DATA;" not in head
            or b"END-ISO-10303-21" not in tail
        ):
          return False, "invalid IFC STEP structure"
        return True, "IFC STEP header/trailer"
      return True, f"large {ext or 'file'} ({size} bytes)"
    with open(path, "rb") as handle:
      data = handle.read()
    return validate_bytes(path, data)
  except Exception as exc:
    return False, f"{type(exc).__name__}: {exc}"

bases = []
for base in cfg.get("bases", []):
  if not base or base == "/":
    continue
  real = os.path.realpath(base) if os.path.isdir(base) else norm(base)
  if not real or real == "/" or real in bases:
    continue
  bases.append(real)

def resolve_relative(raw, records):
  clean = raw[2:] if raw.startswith("./") else raw
  for base in bases:
    candidate = norm(base + "/" + clean)
    for record in records:
      if record["path"] == candidate:
        return record
  for base in bases:
    candidate = norm(base + "/" + clean)
    if os.path.exists(candidate):
      return {"path": candidate, "exists_unchanged": True}
  return None

checked = []
issues = []
resolved_paths = set()

for raw in cfg.get("expected_files", []):
  if raw.startswith("/"):
    display = norm(raw)
    path = os.path.realpath(display)
    record = next((r for r in changed if r["path"] == path), None)
    if record is None:
      if os.path.exists(display) or os.path.exists(path):
        issues.append(f"required deliverable was not created or modified: {raw}")
      else:
        issues.append(f"required deliverable is missing: {raw}")
      checked.append({"kind": "file", "raw": raw, "path": display, "ok": False,
                      "detail": "missing or unchanged"})
      continue
  else:
    record = resolve_relative(raw, changed)
  if record is None:
    issues.append(f"required deliverable is missing: {raw}")
    checked.append({"kind": "file", "raw": raw, "path": raw, "ok": False,
                    "detail": "missing"})
    continue
  path = record.get("path", raw)
  if record.get("exists_unchanged"):
    issues.append(f"required deliverable was not modified: {raw}")
    checked.append({"kind": "file", "raw": raw, "path": path, "ok": False,
                    "detail": "unchanged"})
    continue
  ok, detail = validate_file(path)
  checked.append({"kind": "file", "raw": raw, "path": path, "ok": ok,
                  "detail": detail})
  resolved_paths.add(path)
  if not ok:
    issues.append(f"deliverable failed format check ({detail}): {path}")

max_dir_files = int(cfg.get("max_validate_files", 40))
for raw in cfg.get("expected_dirs", []):
  clean = raw.strip("/")
  candidates = []
  if raw.startswith("/"):
    prefix = norm(os.path.realpath(raw)) + "/"
    candidates = [r for r in changed if r["path"].startswith(prefix)]
  else:
    seen_candidates = set()
    for base in bases:
      prefix = norm(base + "/" + clean) + "/"
      for record in changed:
        if record["path"].startswith(prefix) and record["path"] not in seen_candidates:
          seen_candidates.add(record["path"])
          candidates.append(record)
  if not candidates:
    issues.append(f"no deliverable files were created under {raw}/")
    checked.append({"kind": "dir", "raw": raw, "ok": False,
                    "detail": "no changed files"})
    continue
  good = 0
  bad = 0
  for record in candidates[:max_dir_files]:
    ok, detail = validate_file(record["path"])
    resolved_paths.add(record["path"])
    if ok:
      good += 1
    else:
      bad += 1
      issues.append(f"file in {raw}/ failed format check ({detail}): {record['path']}")
  checked.append({"kind": "dir", "raw": raw, "ok": bad == 0 and good > 0,
                  "detail": f"{good} valid, {bad} invalid of {len(candidates)} files"})

SCRATCH_DIRS = {"tmp", "temp", "scratch", "scratchpad", ".tmp"}
def is_scratch(path):
  if path.startswith("/app/tools/"):
    return True
  rel_parts = None
  for root in roots:
    prefix = root.rstrip("/") + "/"
    if path.startswith(prefix):
      rel = path[len(prefix):]
      candidate = rel.split("/")[:-1]
      if rel_parts is None or len(candidate) < len(rel_parts):
        rel_parts = candidate
  if rel_parts is None:
    rel_parts = [p for p in path.split("/") if p][:-1]
  if any(p.startswith(".") or p in skip for p in rel_parts):
    return True
  if any(p in SCRATCH_DIRS for p in rel_parts):
    return True
  return False

if not cfg.get("expected_files") and not cfg.get("expected_dirs"):
  relevant = [record for record in changed if not is_scratch(record["path"])]
  if not relevant:
    if not cfg.get("mcp"):
      issues.append("no deliverable file was created or modified in the task container")
  else:
    for record in relevant[:max_dir_files]:
      ok, detail = validate_file(record["path"])
      resolved_paths.add(record["path"])
      if not ok:
        issues.append(f"changed file failed format check ({detail}): {record['path']}")

result = {
    "ok": not issues,
    "issues": issues[:30],
    "changed_count": len(changed),
    "deleted_count": len(deleted),
    "changed": changed[:int(cfg.get("max_changed", 800))],
    "checked": checked[:40],
    "baseline": True,
}
print(json.dumps(result))
"""


def _scan_roots(session: taskbridge.Session, instruction_base: str | None) -> list[str]:
  roots: list[str] = []
  for root in [
      session.workdir,
      instruction_base,
      "/filesystem",
      "/app",
      "/workspace",
      "/work",
      "/data",
  ]:
    if root and root != "/" and root not in roots:
      roots.append(root)
  return roots


def _gate_bases(
    session: taskbridge.Session, instruction_base: str | None
) -> list[str]:
  bases: list[str] = []
  for base in [
      session.workdir,
      instruction_base,
      "/filesystem",
      "/app",
      "/app/files",
  ]:
    if base and base != "/" and base not in bases:
      bases.append(base.rstrip("/"))
  return bases


def _clamp_timeout(session: taskbridge.Session, desired: int) -> int:
  """Clamps a gate exec timeout to the task deadline, if one exists."""
  left = _time_left(session)
  if left is None:
    return desired
  return max(1, min(desired, int(left) - 5))


async def _exec_json(
    session: taskbridge.Session, script: str, timeout_sec: int = 120
) -> tuple[bool, str, Any]:
  """Runs a Python script in the task container and parses its JSON output."""
  try:
    result = await session.exec(
        _b64_script(script),
        timeout_sec=_clamp_timeout(session, timeout_sec),
    )
  except Exception as exc:  # Cancelled/TaskError/transport errors
    return False, f"{type(exc).__name__}: {exc}", None
  if not isinstance(result, dict):
    return False, "gate script returned a non-object result", None
  exit_code = result.get("exit_code")
  output = result.get("output")
  if exit_code != 0:
    return False, f"exit {exit_code}: {str(output)[-500:]}", None
  lines = [line for line in str(output or "").splitlines() if line.strip()]
  if not lines:
    return False, "gate script produced no output", None
  try:
    return True, "", json.loads(lines[-1])
  except (TypeError, ValueError) as exc:
    return False, f"gate JSON parse failed: {exc}: {lines[-1][:300]}", None


async def start_baseline(
    session: taskbridge.Session,
    marker: str,
    instruction_base: str | None,
) -> bool:
  """Snapshots the task container's files before the first Pi turn."""
  cfg = {
      "roots": _scan_roots(session, instruction_base),
      "marker": marker,
      "max_changed": MAX_CHANGED_LIST,
  }
  script = _BASELINE_SCRIPT.replace("__CFG__", repr(json.dumps(cfg)))
  ok, error, data = await _exec_json(session, script, timeout_sec=120)
  if not ok or not isinstance(data, dict) or not data.get("ok"):
    await session.log(f"harness: baseline snapshot unavailable: {error or data}")
    return False
  await session.log(f"harness: baseline snapshot has {data.get('count', 0)} files")
  return True


async def check_gate(
    session: taskbridge.Session,
    marker: str,
    instruction_base: str | None,
    baseline_ok: bool,
) -> dict[str, Any]:
  """Runs the deterministic deliverable gate inside the task container."""
  files, dirs, _ = expected_deliverables(session.instruction)
  zip_req = expected_zip_requirements(session.instruction)
  if not baseline_ok:
    # Without a baseline we cannot distinguish new deliverables from starter
    # files; rely on the final-message checks and report the limitation.
    return {
        "ok": True,
        "issues": [],
        "changed_count": 0,
        "changed": [],
        "checked": [],
        "baseline": False,
    }
  cfg = {
      "roots": _scan_roots(session, instruction_base),
      "marker": marker,
      "expected_files": files,
      "expected_dirs": dirs,
      "bases": _gate_bases(session, instruction_base),
      "max_changed": MAX_CHANGED_LIST,
      "flat_zip": bool(_ZIP_ROOT_RE.search(session.instruction)),
      "zip": zip_req,
      "mcp": bool(session.mcp_servers),
  }
  script = _GATE_SCRIPT.replace("__CFG__", repr(json.dumps(cfg)))
  ok, error, data = await _exec_json(session, script, timeout_sec=180)
  if not ok or not isinstance(data, dict):
    return {
        "ok": True,
        "issues": [],
        "changed_count": 0,
        "changed": [],
        "checked": [],
        "error": error or "invalid gate output",
    }
  data["baseline"] = True
  data["expected_files"] = files
  data["expected_dirs"] = dirs
  return data


def _looks_like_question(text: str) -> bool:
  tail = (text or "").strip()[-800:]
  if not tail:
    return False
  if _QUESTION_RE.search(tail):
    return True
  return tail.endswith("?") or tail.endswith("?" + "\n")


def _summarize_gate(
    gate: dict[str, Any],
    run: Run | None,
    session: taskbridge.Session,
    done: taskbridge.Finished | None = None,
) -> list[str]:
  """Converts gate data and final-message checks into issue strings."""
  if not isinstance(gate, dict):
    gate = {}
  raw_issues = gate.get("issues")
  issues = (
      [str(item) for item in raw_issues]
      if isinstance(raw_issues, list)
      else []
  )
  try:
    changed_count = max(0, int(gate.get("changed_count") or 0))
  except (TypeError, ValueError, OverflowError):
    changed_count = 0

  if run is None:
    return issues

  if done is not None and (done.stopped or run.last_stop_reason == "toolUse"):
    issues.append("the previous turn was cut off before finishing")
  if run.last_stop_reason == "error":
    error_text = str(run.last_error or "unknown error")[:300]
    issues.append(f"model request ended with an error: {error_text}")
  elif run.last_stop_reason == "length":
    issues.append("model reply reached its output token limit before finishing")

  last_text = run.last_text if isinstance(run.last_text, str) else ""
  if last_text and _looks_like_question(last_text):
    issues.append("the final message asks the user a question instead of finishing")

  if not last_text:
    issues.append("no substantive final message was produced")

  if (
      not issues
      and changed_count == 0
      and not session.mcp_servers
      and gate.get("baseline", True) is not False
      and not gate.get("error")
  ):
    issues.append("no deliverable file was created or modified")
  return issues


async def _run_pi(
    session: taskbridge.Session,
    env: dict[str, str],
    work: pathlib.Path,
    sessions: pathlib.Path,
    provider_name: str,
    model: str,
    thinking: str,
    prompt: str,
    resume: bool,
    log_prefix: str,
) -> tuple[Run, taskbridge.Finished]:
  """Runs one Pi subprocess, optionally continuing the persisted session."""
  argv = [
      PI,
      "--print",
      "--mode",
      "json",
      "--session-dir",
      str(sessions),
      "-nc",
      "-ns",
      "-np",
      "-na",
      "-e",
      str(HERE / "task-tools.ts"),
      "--provider",
      provider_name,
      "--model",
      model,
      "--thinking",
      thinking,
      "--append-system-prompt",
      note(session),
  ]
  if resume:
    argv.insert(1, "--continue")
  run = Run(session, model)
  done = await taskbridge.run_process(
      argv,
      session,
      env=env,
      cwd=str(work),
      on_line=run.on_line,
      stdin=prompt.encode(),
      stop_before_sec=STOP_BEFORE_SEC,
      log_prefix=log_prefix,
  )
  return run, done


async def solve(session: taskbridge.Session) -> str:
  """Runs Pi on one task with a deliverable gate and bounded continuations.

  Args:
    session: Active task session.

  Returns:
    The final message produced by Pi.

  Raises:
    RuntimeError: If Pi exits before the model produces any assistant reply.
  """
  files, dirs, instruction_base = expected_deliverables(session.instruction)
  gate_marker = f"/tmp/.ple_harness_baseline_{secrets.token_hex(12)}.json"
  with tempfile.TemporaryDirectory(
      prefix="pi-",
      dir=os.environ.get("HOME") or None,
      ignore_cleanup_errors=True,
  ) as scratch:
    agent_dir = pathlib.Path(scratch) / "agent"
    work = pathlib.Path(scratch) / "work"
    sessions = pathlib.Path(scratch) / "sessions"
    agent_dir.mkdir()
    work.mkdir()
    sessions.mkdir()
    async with taskbridge.Relay(session) as relay:
      env = relay.env()
      env.update(
          PI_CODING_AGENT_DIR=str(agent_dir),
          PI_OFFLINE="1",
          PI_SKIP_VERSION_CHECK="1",
          PI_TELEMETRY="0",
          NODE_NO_WARNINGS="1",
          TASK_WORKDIR=session.workdir,
      )
      provider_name, model, thinking = await asyncio.to_thread(
          configure, agent_dir, relay, session
      )
      await session.log(
          f"harness: model={model} provider={provider_name} thinking={thinking}"
          f" expected_files={files} expected_dirs={dirs}"
      )
      baseline_ok = await start_baseline(session, gate_marker, instruction_base)

      any_reply = False
      last_run: Run | None = None
      last_done: taskbridge.Finished | None = None
      prompt = session.instruction
      resume = False
      for round_index in range(MAX_CONTINUATIONS + 1):
        if session.cancelled.is_set():
          break
        run, done = await _run_pi(
            session,
            env,
            work,
            sessions,
            provider_name,
            model,
            thinking,
            prompt,
            resume,
            "pi: " if round_index == 0 else f"pi r{round_index + 1}: ",
        )
        last_run, last_done = run, done
        any_reply = any_reply or run.good_replies > 0
        await session.log(
            f"harness: round={round_index + 1} replies={run.replies}"
            f" good={run.good_replies}"
            f" tools={run.tool_calls} mcp_tools={run.mcp_calls}"
            f" stop={run.last_stop_reason or 'none'} exit={done.code}"
            f" stopped={done.stopped}"
        )
        if session.cancelled.is_set():
          break
        gate = await check_gate(
            session, gate_marker, instruction_base, baseline_ok
        )
        issues = _summarize_gate(gate, run, session, done)
        gate_log: dict[str, Any] = {
            "ok": not issues,
            "issues": issues[:10],
            "changed_count": gate.get("changed_count", 0),
            "checked": gate.get("checked", [])[:8],
        }
        if gate.get("error"):
          gate_log["error"] = str(gate.get("error"))[:500]
        await session.log(
            "harness: gate " + json.dumps(gate_log, default=str)[:4000]
        )
        if not issues:
          break
        if session.cancelled.is_set():
          break
        if round_index >= MAX_CONTINUATIONS:
          break
        left = _time_left(session)
        if left is not None and left < MIN_CONTINUE_SEC:
          await session.log(
              f"harness: skipping continuation; only {max(left, 0):.0f}s left"
          )
          break
        # Use a fresh prompt when the session file is absent, when resuming
        # failed outright (for example a dangling tool call after a cutoff), or
        # on the final fallback; otherwise resume the same conversation so the
        # model keeps its investigation and reasoning context.
        resume_failed = resume and run.good_replies == 0
        if resume_failed:
          shutil.rmtree(sessions, ignore_errors=True)
          sessions.mkdir(parents=True, exist_ok=True)
          await session.log(
              "harness: resumed session failed; clearing it for a fresh prompt"
          )
        has_session = (
            not resume_failed
            and any(path.is_file() for path in sessions.rglob("*"))
        )
        issue_text = "\n".join(f"- {item}" for item in issues[:8])
        if has_session:
          resume = True
          prompt = CORRECTION.format(issues=issue_text)
        else:
          resume = False
          prompt = (
              session.instruction
              + "\n\n[Harness continuation]\n"
              + CORRECTION.format(issues=issue_text)
          )
        await session.log(
            f"harness: continuing (resume={resume}"
            f"{', resume_failed_fallback' if resume_failed else ''})"
            f" with issues: {issues[:3]}"
        )

      if not any_reply:
        if session.cancelled.is_set():
          return session.final_message or "(stopped: time is up)"
        stderr = (
            str(last_done.stderr)[-2000:] if last_done is not None else ""
        )
        raise RuntimeError(
            f"pi exited before the model answered: {stderr}"
        )
  return session.final_message or "(pi stopped without a final message)"
