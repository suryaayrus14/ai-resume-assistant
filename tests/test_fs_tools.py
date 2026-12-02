"""Offline tests for fs_tools.py (no API key or internet needed). Run: pytest -q"""

import sys
from pathlib import Path

import pymupdf
import pytest
from docx import Document

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fs_tools  # noqa: E402


@pytest.fixture()
def project(tmp_path, monkeypatch):
    """A throw-away project folder with one TXT, one PDF and one DOCX resume."""
    root = tmp_path.resolve()
    (root / "resumes").mkdir()
    (root / "summaries").mkdir()
    (root / "resumes" / "a.txt").write_text("Ann\nPython and C++ developer\nPYTHON again", encoding="utf-8")

    pdf = pymupdf.open()
    pdf.new_page().insert_text((72, 72), "Bob - Java and Docker engineer")
    pdf.save(str(root / "resumes" / "b.pdf"))
    pdf.close()

    docx = Document()
    docx.add_paragraph("Cara - React and Python developer")
    docx.save(str(root / "resumes" / "c.docx"))

    monkeypatch.setattr(fs_tools, "PROJECT_ROOT", root)
    return root


def test_read_all_three_formats(project):
    for name, expected in [("a.txt", "Ann"), ("b.pdf", "Bob"), ("c.docx", "Cara")]:
        result = fs_tools.read_file(f"resumes/{name}")
        assert result["success"] is True
        assert expected in result["content"]
        assert result["size_bytes"] > 0 and result["filename"] == name


def test_read_errors_are_returned_not_raised(project):
    assert fs_tools.read_file("resumes/missing.pdf")["success"] is False
    (project / "resumes" / "x.csv").write_text("a,b", encoding="utf-8")
    assert "Unsupported" in fs_tools.read_file("resumes/x.csv")["error"]


def test_list_files_and_extension_filter(project):
    assert [f["filename"] for f in fs_tools.list_files("resumes")] == ["a.txt", "b.pdf", "c.docx"]
    assert [f["filename"] for f in fs_tools.list_files("resumes", ".pdf")] == ["b.pdf"]
    assert [f["filename"] for f in fs_tools.list_files("resumes", "TXT")] == ["a.txt"]
    assert fs_tools.list_files("nope")[0]["success"] is False


def test_search_is_case_insensitive_and_literal(project):
    assert fs_tools.search_in_file("resumes/a.txt", "python")["match_count"] == 2
    assert fs_tools.search_in_file("resumes/a.txt", "PYTHON")["match_count"] == 2
    assert fs_tools.search_in_file("resumes/a.txt", "C++")["match_count"] == 1   # not a regex
    miss = fs_tools.search_in_file("resumes/a.txt", "COBOL")
    assert miss["success"] is True and miss["found"] is False
    assert fs_tools.search_in_file("resumes/a.txt", "  ")["success"] is False


def test_write_creates_folders_inside_summaries(project):
    result = fs_tools.write_file("summaries/team/deep/note.txt", "hello")
    assert result["success"] is True
    assert (project / "summaries" / "team" / "deep" / "note.txt").read_text() == "hello"


@pytest.mark.parametrize("target", ["README.md", "requirements.txt", "resumes/a.txt", "evil.py", "summaries/evil.py"])
def test_write_refuses_dangerous_targets(project, target):
    assert fs_tools.write_file(target, "x")["success"] is False


@pytest.mark.parametrize("target", ["../outside.txt", "/etc/passwd", "summaries/../../outside.txt"])
def test_paths_cannot_escape_project(project, target):
    assert "Access denied" in fs_tools.read_file(target)["error"] or fs_tools.write_file(target, "x")["success"] is False
