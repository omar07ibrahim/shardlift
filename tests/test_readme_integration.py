from __future__ import annotations

import re
from pathlib import Path

from tools import render_readme_visuals as visuals

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
README_PATH = REPOSITORY_ROOT / "README.md"


def _readme() -> str:
    return README_PATH.read_text(encoding="utf-8")


def test_readme_embeds_and_links_every_generated_visual() -> None:
    readme = _readme()

    for name in visuals.SVG_FILENAMES:
        relative = f"docs/visuals/generated/{name}"
        assert readme.count(relative) == 3
        assert re.search(
            rf"!\[[^\]\n]{{12,}}\]\({re.escape(relative)}\)",
            readme,
        )
        assert f"[Open the full-size SVG]({relative})" in readme
        assert (REPOSITORY_ROOT / relative).is_file()


def test_readme_links_the_complete_reader_evidence_inventory() -> None:
    readme = _readme()
    expected = (
        *(f"docs/visuals/evidence/{name}" for name in visuals.EXPECTED_EVIDENCE_FILES),
        *(f"docs/visuals/generated/{name}" for name in visuals.TEXT_FILENAMES),
        f"docs/visuals/generated/{visuals.MANIFEST_FILENAME}",
    )

    for relative in expected:
        assert f"]({relative})" in readme
        assert (REPOSITORY_ROOT / relative).is_file()


def test_readme_keeps_evidence_scope_and_reader_order_explicit() -> None:
    readme = _readme()
    sections = (
        "## Evidence status",
        "## Run and inspect",
        "## Recorded local outcomes",
        "## State continuity",
        "## Implemented architecture",
        "## Evidence bundle",
        "## What a successful killer-demo run is configured to verify",
        "## Prerequisites and setup",
        "## Tests and reproducibility",
        "## Limitations and nonclaims",
        "## Status and roadmap",
        "## License",
    )
    positions = tuple(readme.index(section) for section in sections)

    assert positions == tuple(sorted(positions))
    assert "shardlift verify-bundle --bundle-directory" in readme
    assert "authenticity, freshness,\nrollback resistance" in readme
    assert "installed-package provenance" in readme
    assert "independently recompute the ML" in readme
    assert "*Source-derived protocol:" in readme
    assert "*Mixed workflow view:" in readme
    assert "*Mixed topology view:" in readme
    assert "*Mixed bundle view:" in readme
    assert readme.count("*Captured") >= 6
    assert "## What the killer demo proves" not in readme
    assert "canonical_release_evidence=false" in (
        REPOSITORY_ROOT / "docs/visuals/generated/evidence-summary.txt"
    ).read_text(encoding="utf-8")
