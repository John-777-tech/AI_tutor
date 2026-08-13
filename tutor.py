"""Shared Gemini and tick-material utilities."""

import json
import os
import shutil
import subprocess
from pathlib import Path

from google import genai
from google.genai import types

from prompts import build_system_prompt


DEFAULT_MODEL = "gemini-3-flash-preview"
DEFAULT_LOCATION = "global"


def load_tick_catalog(path):
    catalog_path = Path(path)
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    for tick_id, value in catalog.items():
        if not isinstance(value, list) or len(value) != 2:
            raise ValueError(f"Tick {tick_id} must contain [title, filename].")
    return catalog


def extract_pdf_text(pdf_path):
    executable = shutil.which("pdftotext")
    if executable is None:
        raise RuntimeError("pdftotext is required; install Poppler first.")
    result = subprocess.run(
        [executable, "-layout", str(pdf_path), "-"],
        check=True,
        capture_output=True,
        text=True,
    )
    text = result.stdout.strip()
    if not text:
        raise RuntimeError(f"No text could be extracted from {pdf_path.name}.")
    return text


class GeminiTutor:
    def __init__(
        self,
        ticks_dir,
        catalog_path,
        prompt_version="v3",
        model=None,
        project=None,
        location=None,
        max_output_tokens=2048,
    ):
        self.ticks_dir = Path(ticks_dir)
        self.catalog = load_tick_catalog(catalog_path)
        self.prompt_version = prompt_version
        self.model = model or os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)
        self.project = project or os.environ.get("GOOGLE_CLOUD_PROJECT")
        self.location = location or os.environ.get(
            "GOOGLE_CLOUD_LOCATION", DEFAULT_LOCATION
        )
        self.max_output_tokens = max_output_tokens
        if not self.project:
            raise RuntimeError("Set GOOGLE_CLOUD_PROJECT before starting the tutor.")
        self.client = genai.Client(
            vertexai=True,
            project=self.project,
            location=self.location,
        )

    def create_chat(self, tick_id):
        tick_id = str(tick_id)
        if tick_id not in self.catalog:
            raise ValueError(f"Unknown tick ID: {tick_id}")
        title, filename = self.catalog[tick_id]
        pdf_path = self.ticks_dir / filename
        if not pdf_path.is_file():
            raise FileNotFoundError(f"Tick file not found: {pdf_path}")
        system_instruction = build_system_prompt(
            self.prompt_version,
            tick_id,
            title,
            filename,
            extract_pdf_text(pdf_path),
        )
        chat = self.client.chats.create(
            model=self.model,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0,
                max_output_tokens=self.max_output_tokens,
            ),
        )
        return chat, title

