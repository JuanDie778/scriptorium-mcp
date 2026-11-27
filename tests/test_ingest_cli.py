"""Integration tests for the CLI `ingest` command and disk persistence layout."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import yaml
from typer.testing import CliRunner

from scriptorium.cli import app
from scriptorium.ingest.html_to_md import parse_markdown_file

runner = CliRunner()

RU_STORY = (
    "Говорили, что на набережной появилось новое лицо: дама с собачкой. "
    "Дмитрий Дмитрич Гуров, проживший в Ялте уже две недели и привыкший тут, "
    "тоже стал интересоваться новыми лицами. Сидя в павильоне у Верне, он видел, "
    "как по набережной прошла молодая дама, невысокого роста блондинка, в берете; "
    "за нею бежал белый шпиц. И потом он встречал ее в городском саду и на сквере "
    "по нескольку раз в день. Она гуляла одна, все в том же берете, с белым шпицем; "
    "никто не знал, кто она, и называли ее просто так: дама с собачкой."
)

EN_STORY = (
    "It was said that a new person had appeared on the sea-front: a lady with a little dog. "
    "Dmitri Dmitritch Gurov, who had by then been a fortnight at Yalta, and so was fairly at "
    "home there, had begun to take an interest in new arrivals. Sitting in Verney's pavilion, "
    "he saw, walking on the sea-front, a fair-haired young lady of medium height, wearing a "
    "beret; a white Pomeranian dog was running behind her. And afterwards he met her in the "
    "public gardens and in the square several times a day walking alone with the white dog."
)


def test_cli_ingest_end_to_end_local_fixtures(tmp_path: Path) -> None:
    fixtures_dir = tmp_path / "inputs"
    fixtures_dir.mkdir()

    # 1. Clean cp1251 mislabeled HTML
    html_ru = (
        '<html><head><meta charset="utf-8"><title>Дама с собачкой</title></head>'
        f"<body><h1>Дама с собачкой</h1><p>{RU_STORY}</p></body></html>"
    )
    (fixtures_dir / "ru_story.html").write_bytes(html_ru.encode("cp1251"))

    # 2. Clean EN markdown
    (fixtures_dir / "en_story.md").write_text(
        f"# The Lady with the Dog\n\n{EN_STORY}\n",
        encoding="utf-8",
    )

    # 3. Exact duplicate content_hash under different filename
    (fixtures_dir / "en_story_copy.md").write_text(
        f"# The Lady with the Dog\n\n{EN_STORY}\n",
        encoding="utf-8",
    )

    # 4. Stub document (<50 words)
    (fixtures_dir / "stub.txt").write_text("Too short stub note.", encoding="utf-8")

    # 5. Double-mojibake corrupted .fb2.zip (quarantined)
    bad_str = RU_STORY.encode("cp1251").decode("utf-8", errors="replace").encode("utf-8").decode(
        "cp1251"
    )
    bad_fb2 = (
        '<?xml version="1.0" encoding="utf-8"?>'
        f"<FictionBook><body><section><p>{bad_str}</p></section></body></FictionBook>"
    ).encode()
    with zipfile.ZipFile(fixtures_dir / "corrupt.fb2.zip", "w") as zf:
        zf.writestr("corrupt.fb2", bad_fb2)

    cfg_path = tmp_path / "corpus.yaml"
    cfg_data = {
        "project": {"name": "offline-test", "version": "0.1.0", "corpus_id": "offline_v1"},
        "targets": [
            {
                "name": "local_files",
                "uri": str(fixtures_dir),
                "type": "files",
                "lang": "auto",
                "encoding_hint": "auto",
            }
        ],
    }
    cfg_path.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")

    out_dir = tmp_path / "corpora" / "offline_v1"
    result = runner.invoke(
        app,
        ["ingest", str(cfg_path), "--output-dir", str(out_dir), "--min-words", "30"],
    )
    assert result.exit_code == 0, result.stdout
    assert "Ingested corpus 'offline_v1'" in result.stdout

    report_path = out_dir / "ingest_report.json"
    manifest_path = out_dir / "manifest.jsonl"
    norm_dir = out_dir / "normalized"
    assert report_path.exists()
    assert manifest_path.exists()
    assert norm_dir.is_dir()

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["docs_clean"] == 2
    assert report["docs_stubs"] == 1
    assert report["docs_duplicate_hash"] == 1
    assert report["docs_quarantined"] == 1
    assert report["peak_rss_mb"] > 0.0
    assert report["languages"] == {"en": 1, "ru": 1}

    manifest_lines = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(manifest_lines) == 2

    # Verify deterministic SHA-256 contract for every persisted normalized .md file!
    for rec in manifest_lines:
        md_file = out_dir / rec["file_path"]
        assert md_file.exists()
        meta, body = parse_markdown_file(md_file.read_text(encoding="utf-8"))
        assert hashlib.sha256(body.encode("utf-8")).hexdigest() == rec["content_hash"]
        assert meta["content_hash"] == rec["content_hash"]
