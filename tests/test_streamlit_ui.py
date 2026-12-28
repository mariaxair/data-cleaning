"""Behavioral tests for the Streamlit interface (offline, AppTest + fakes).

The UI is exercised through `streamlit.testing.v1.AppTest`: no provider, no
model, no network. The autouse `no_network` fixture from conftest applies.
"""

import json
import shutil
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]

NAV_PAGES = [
    "Vue d'ensemble", "Importer / OCR", "Nettoyer", "Préparer les contenus",
    "Contrôler", "Exporter", "Qualité & paramètres avancés",
]


def _app() -> AppTest:
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)


def _run(at: AppTest) -> AppTest:
    at.run()
    assert not at.exception, f"AppTest exception: {[str(e.value) for e in at.exception]}"
    return at


def _goto(at: AppTest, page: str) -> AppTest:
    at.session_state["nav"] = page
    return _run(at)


def _button(at: AppTest, label: str):
    return next(b for b in at.button if b.label == label)


def _markdown(at: AppTest) -> str:
    return "\n".join(block.value for block in at.markdown)


def _governed_record() -> dict:
    return {
        "id": "r1",
        "question": "What is the first rule?",
        "answer": "The first rule applies.",
        "reasoning_chain": "The source states the first rule.",
        "language": "en",
        "source_text": "This article describes the first rule and its conditions.",
        "provenance": {"source_document": "law.txt", "pages": [1]},
        "evidence": {},
    }


def test_navigation_lists_seven_french_pages() -> None:
    at = _run(_app())

    nav = next(radio for radio in at.radio if radio.key == "nav")
    assert nav.options == NAV_PAGES
    assert nav.value == "Vue d'ensemble"


def test_overview_empty_root_never_claims_completion() -> None:
    at = _app()
    at.session_state["stage_root"] = str(ROOT / "data" / "pytest-ui-empty")
    _run(at)

    text = _markdown(at)
    assert "Aucun artefact" in text
    assert "Importer / OCR" in text
    assert "terminé" not in text.lower()


def test_overview_detects_artifacts_and_real_counts() -> None:
    root = ROOT / "data" / "pytest-ui-artifacts"
    shutil.rmtree(root, ignore_errors=True)
    (root / "ocr").mkdir(parents=True)
    (root / "ocr" / "law.txt").write_text("word", encoding="utf-8")
    (root / "cleaning").mkdir()
    (root / "cleaning" / "summary.json").write_text(
        json.dumps({"files_processed": 2, "files_skipped": 1, "files_failed": 0}),
        encoding="utf-8")
    try:
        at = _app()
        at.session_state["stage_root"] = str(root)
        _run(at)

        text = _markdown(at)
        assert "2 traités" in text
        assert "1 ignoré" in text
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_opening_a_page_launches_nothing() -> None:
    at = _app()
    at.session_state["nav"] = "Vue d'ensemble"
    _run(at)
    for page in NAV_PAGES[1:]:
        at.session_state["nav"] = page
        _run(at)
    # Nothing ran: no run button was clicked, so no result was stored.
    assert not [key for key in at.session_state if key.startswith("result:")]
    assert any(t.key == "stage_root" and t.value == "data" for t in at.text_input)


def test_stage_root_change_updates_suggested_inputs() -> None:
    at = _app()
    at.session_state["stage_root"] = str(ROOT / "data" / "pytest-ui-root")
    _run(at)

    values = {t.key: t.value for t in at.text_input}
    expected = ROOT / "data" / "pytest-ui-root"
    assert values["clean_folder"] == str(expected / "ocr")
    assert values["gov_path"] == str(expected / "synthesis" / "qa.jsonl")
    assert values["rev_path"] == str(expected / "governance" / "pass.jsonl")
    assert values["corpus_path"] == str(expected / "review" / "accepted.jsonl")
    assert values["chunk_eval_path"] == str(expected / "synthesis" / "chunking" / "chunks.jsonl")
    assert values["meta_quality_path"] == str(expected / "synthesis" / "metadata" / "documents.jsonl")
    assert values["qa_quality_path"] == str(expected / "synthesis" / "qa.jsonl")
    assert values["review_quality_path"] == str(expected / "review" / "audit.jsonl")
    assert values["prep_path"] == str(expected / "synthesis" / "chunking" / "chunks.jsonl")


def test_uploads_take_precedence_over_prefilled_paths() -> None:
    root = ROOT / "data" / "pytest-ui-upload"
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    uploaded = root / "samples.jsonl"
    uploaded.write_text(json.dumps(_governed_record()) + "\n", encoding="utf-8")
    missing = root / "missing.jsonl"

    import services
    original = services._materialize_uploads
    services._materialize_uploads = lambda uploads: [str(uploaded)]
    try:
        at = _app()
        at.session_state["stage_root"] = str(root)
        at.session_state["nav"] = "Contrôler"
        _run(at)
        at.session_state["gov_path"] = str(missing)
        at.session_state["gov_uploads"] = [str(uploaded)]
        _run(at)
        _button(at, "Lancer la gouvernance").click().run()
        text = _markdown(at)
        assert "1 records" in text and "1 pass" in text
    finally:
        services._materialize_uploads = original
        shutil.rmtree(root, ignore_errors=True)


def test_governance_error_is_displayed_not_crashed() -> None:
    root = ROOT / "data" / "pytest-ui-error"
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    try:
        at = _app()
        at.session_state["stage_root"] = str(root)
        at.session_state["nav"] = "Contrôler"
        _run(at)
        at.session_state["gov_path"] = str(root / "missing.jsonl")
        _run(at)
        _button(at, "Lancer la gouvernance").click().run()

        errors = [e.value for e in at.error]
        assert errors and any("Governance failed" in value for value in errors)
        assert not at.exception
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_rerun_does_not_execute_twice() -> None:
    import corpus_pipeline.governance.runner as governance_runner
    root = ROOT / "data" / "pytest-ui-rerun"
    shutil.rmtree(root, ignore_errors=True)
    (root / "synthesis").mkdir(parents=True)
    (root / "synthesis" / "qa.jsonl").write_text(json.dumps(_governed_record()) + "\n", encoding="utf-8")

    calls = []

    def fake(records, config):
        calls.append(records)
        return {"pass": 1, "manual": 0, "intercept": 0, "duplicates": 0}

    original = governance_runner.process_corpus
    governance_runner.process_corpus = fake
    try:
        at = _app()
        at.session_state["stage_root"] = str(root)
        at.session_state["nav"] = "Contrôler"
        _run(at)
        _button(at, "Lancer la gouvernance").click().run()
        assert len(calls) == 1
        _run(at)  # A plain rerun must not relaunch the stage.
        assert len(calls) == 1
        _button(at, "Lancer la gouvernance").click().run()
        assert len(calls) == 2
    finally:
        governance_runner.process_corpus = original
        shutil.rmtree(root, ignore_errors=True)


def test_governance_summary_and_downloads_are_rendered() -> None:
    root = ROOT / "data" / "pytest-ui-downloads"
    shutil.rmtree(root, ignore_errors=True)
    (root / "synthesis").mkdir(parents=True)
    (root / "synthesis" / "qa.jsonl").write_text(json.dumps(_governed_record()) + "\n", encoding="utf-8")
    try:
        at = _app()
        at.session_state["stage_root"] = str(root)
        at.session_state["nav"] = "Contrôler"
        _run(at)
        _button(at, "Lancer la gouvernance").click().run()

        text = _markdown(at)
        assert "1 records" in text and "1 pass" in text
        downloads = [d.label for d in at.download_button]
        assert any("pass.jsonl" in name for name in downloads)
        assert any(name.endswith(".json") for name in downloads)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_questions_button_runs_live_with_no_dry_run_toggle() -> None:
    """The dry-run toggle is gone: the button always runs the live agents."""
    import corpus_pipeline.synthesis.runner as synth_runner
    root = ROOT / "data" / "pytest-ui-live"
    shutil.rmtree(root, ignore_errors=True)
    (root / "synthesis" / "chunking").mkdir(parents=True)
    chunks = root / "synthesis" / "chunking" / "chunks.jsonl"
    chunks.write_text(json.dumps({"text": "substantive text " * 5, "source": "example.txt"}) + "\n",
                      encoding="utf-8")
    captured = {}

    def fake_synth(records, config, *, questions_only=False, dry_run=False,
                   adapter=None, max_samples=None, progress=None):
        captured.update(records=len(records), questions_only=questions_only, dry_run=dry_run)
        return {"selected_units": len(records), "generated": len(records), "failed": 0}

    original = synth_runner.synthesize_chunks
    synth_runner.synthesize_chunks = fake_synth
    try:
        at = _app()
        at.session_state["stage_root"] = str(root)
        at.session_state["nav"] = "Préparer les contenus"
        _run(at)
        _button(at, "Générer les questions").click().run()

        assert captured == {"records": 1, "questions_only": True, "dry_run": False}
        assert "Generated 1 questions" in _markdown(at)
    finally:
        synth_runner.synthesize_chunks = original
        shutil.rmtree(root, ignore_errors=True)


def test_prepare_page_has_three_rubriques_and_no_dry_run_toggle() -> None:
    at = _app()
    at.session_state["nav"] = "Préparer les contenus"
    _run(at)

    # No dry-run checkbox or state key remains anywhere on the page.
    assert not any(c.key in ("prep_dry_run", "prep_qa_dry_run") for c in at.checkbox)
    assert "prep_dry_run" not in at.session_state
    assert "prep_qa_dry_run" not in at.session_state
    # Three rubriques, in pipeline order.
    assert [s.value for s in at.subheader] == [
        "Chunking", "Création des métadonnées", "Génération des paires QA"]
    # Each rubrique keeps its own fields; the text provider (SYNTHESIS_MODEL)
    # is rendered exactly once, inside Génération des paires QA.
    widget_keys = {widget.key for widget in
                   list(at.text_input) + list(at.checkbox) + list(at.number_input)
                   + list(at.selectbox)}
    assert {"prep_chunker", "prep_chunk_legal", "chunk7_contextualize"} <= widget_keys
    assert {"prep_meta_model", "prep_live_metadata", "prep_max_calls"} <= widget_keys
    assert {"prep_artifact", "prep_max_samples"} <= widget_keys
    assert len([t for t in at.text_input if t.key == "gen_model"]) == 1


def test_agent_input_choice_drives_chunk_path() -> None:
    at = _app()
    at.session_state["stage_root"] = str(ROOT / "data" / "pytest-ui-choice")
    at.session_state["nav"] = "Préparer les contenus"
    at.session_state["prep_artifact"] = "Chunks réparés"
    _run(at)

    values = {t.key: t.value for t in at.text_input}
    assert values["prep_path"].endswith("chunks-repaired.jsonl")
    at.session_state["prep_artifact"] = "Chunks originaux"
    _run(at)
    values = {t.key: t.value for t in at.text_input}
    assert values["prep_path"].endswith("chunks.jsonl")


def test_agent_input_choice_never_prefills_repaired_chunks() -> None:
    at = _app()
    at.session_state["nav"] = "Préparer les contenus"
    _run(at)
    prefilled = [t.value for t in at.text_input if "chunks-repaired" in str(t.value)]
    assert not prefilled


def test_chunk_judge_mode_default_matches_config() -> None:
    from services import _DEFAULTS
    at = _app()
    at.session_state["nav"] = "Préparer les contenus"
    _run(at)

    assert at.session_state["chunk_judge_mode"] == _DEFAULTS.chunk_judge_mode
    selectboxes = [s for s in at.selectbox if s.key == "chunk_judge_mode"]
    assert len(selectboxes) == 1
    assert {"heuristic", "llm"} <= set(selectboxes[0].options)


def test_quality_evaluation_buttons_exist_with_french_labels() -> None:
    at = _app()
    at.session_state["nav"] = "Qualité & paramètres avancés"
    _run(at)

    labels = {b.label for b in at.button}
    assert {"Évaluer la qualité des métadonnées",
            "Évaluer la qualité des questions-réponses", "Évaluer la qualité de la review"} <= labels
    # The chunk judge lives under the Chunking rubrique of the prepare page.
    at.session_state["nav"] = "Préparer les contenus"
    _run(at)
    assert "Juger les chunks" in {b.label for b in at.button}


def test_benchmark_folders_are_shared_between_ocr_and_quality_pages() -> None:
    at = _app()
    at.session_state["nav"] = "Importer / OCR"
    _run(at)
    keys = {t.key for t in at.text_input}
    assert {"benchmarks::benchmark_dir", "benchmarks::benchmark_reference_dir"} <= keys

    at.session_state["nav"] = "Qualité & paramètres avancés"
    _run(at)
    keys = {t.key for t in at.text_input}
    assert {"benchmarks::benchmark_dir", "benchmarks::benchmark_reference_dir"} <= keys


def test_provider_defaults_load_on_selection() -> None:
    at = _app()
    at.session_state["nav"] = "Importer / OCR"
    _run(at)

    # Basalt (default) fills base URL and model from its profile.
    assert at.session_state["ocr_base_url"] == "http://127.0.0.1:8080/v1"
    assert at.session_state["ocr_model"] == "qwen4"
    # Switching provider reloads the profile defaults.
    at.session_state["ocr_provider"] = "openai_compatible"
    _run(at)
    assert at.session_state["ocr_base_url"] == ""
    assert at.session_state["ocr_model"] == ""


def test_prep_panel_keys_match_the_metadata_schemas() -> None:
    from services import STAGE_SETTINGS
    at = _app()
    at.session_state["nav"] = "Préparer les contenus"
    _run(at)

    keys = set(at.session_state)
    chunking = [name for name, _, _ in STAGE_SETTINGS["metadata_chunking"]]
    extraction = [name for name, _, _ in STAGE_SETTINGS["metadata_extraction"]]
    assert {f"mc::{name}" for name in chunking} <= keys
    assert {f"me::{name}" for name in extraction} <= keys
    # Evaluation thresholds live on the quality page, not in the metadata panels.
    assert not any(key.startswith(("mc::metadata_eval", "me::metadata_eval")) for key in keys)


def test_prep_defaults_match_pipeline_config() -> None:
    from services import _DEFAULTS
    at = _app()
    at.session_state["nav"] = "Préparer les contenus"
    _run(at)

    assert at.session_state["prep_chunker"] == _DEFAULTS.metadata_chunker
    assert at.session_state["prep_embedding"] == _DEFAULTS.metadata_embedding_model
    assert at.session_state["prep_chunk_legal"] == _DEFAULTS.metadata_chunk_legal_documents


def test_prepare_page_offers_chunk_followup_and_judge_actions() -> None:
    from services import _DEFAULTS
    at = _app()
    at.session_state["nav"] = "Préparer les contenus"
    _run(at)

    # One creation button; the follow-up and the judge are separate actions.
    labels = {b.label for b in at.button}
    assert "Créer / rafraîchir les chunks" in labels
    assert "Enrichir et exporter les chunks" in labels
    assert "Juger les chunks" in labels
    assert at.session_state["chunk7_contextualize"] == bool(_DEFAULTS.chunk_contextualize)


def test_chunk_followup_button_forwards_the_contextualize_flag() -> None:
    import services
    captured = {}

    def fake(stage_output, provider, key, base_url, model, contextualize):
        captured.update(stage_output=stage_output, contextualize=contextualize)
        return ({"chunks": 2}, "2 chunks enriched", [])

    original = services._run_chunk_followup
    services._run_chunk_followup = fake
    try:
        at = _app()
        at.session_state["nav"] = "Préparer les contenus"
        at.session_state["chunk7_contextualize"] = True
        _run(at)
        _button(at, "Enrichir et exporter les chunks").click().run()
        assert captured == {"stage_output": "data", "contextualize": True}
        assert "2 chunks enriched" in _markdown(at)
    finally:
        services._run_chunk_followup = original


def test_ocr_page_streams_a_run_with_a_fake_provider(monkeypatch) -> None:
    import time
    import services
    root = ROOT / "data" / "pytest-ui-ocr"
    shutil.rmtree(root, ignore_errors=True)
    source = root / "sample.txt"
    source.parent.mkdir(parents=True)
    source.write_text("hello", encoding="utf-8")

    def fake_process_batch(paths, config, progress=None, **kwargs):
        if progress:
            progress("Lecture de sample.txt")
        output = root / "extracted" / "sample.txt"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text("hello", encoding="utf-8")
        return {
            "results": [{
                "source": str(source), "status": "complete", "detected_type": "digital",
                "route_summary": "1 digital / 0 OCR / 0 suspect", "warnings": [],
                "output_path": str(output), "original_text": "hello",
                "cleaned_text": "hello", "pages": [],
            }],
            "files_processed": 1, "files_skipped": 0, "files_failed": 0,
            "pages_routed_to_ocr": 0, "total_characters": 5, "provider": "openai_compatible",
        }

    monkeypatch.setattr("services.process_batch", fake_process_batch)
    try:
        at = _app()
        at.session_state["stage_root"] = str(root)
        at.session_state["nav"] = "Importer / OCR"
        _run(at)
        at.session_state["ocr_folder"] = str(root)
        _run(at)
        _button(at, "Lancer l'extraction").click().run()

        assert not at.exception
        text = _markdown(at)
        assert "1 traité" in text
        assert any("sample.txt" in str(d.label) for d in at.download_button)
    finally:
        shutil.rmtree(root, ignore_errors=True)