"""Interface Streamlit du pipeline de corpus (français).

UI mince au-dessus de ``services.py`` : aucune logique métier ici. Navigation
par radio dans la barre latérale ; chaque rubrique a une action primaire, sépare
entrée / exécution / sorties, et stocke son résultat sous une clé stable
``result:*`` dans ``session_state`` : un simple rerun (réactivation d'un widget,
changement de page) ne relance jamais une étape.

Les dix chemins d'entrée suggérés vivent dans la barre latérale ( widgets
globaux, pré-remplis depuis la racine de sortie) ; les pages les lisent sans
les ré-enregistrer, donc une clé de widget n'apparaît jamais deux fois.

Lancement : ``streamlit run app.py``.
"""

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

import services
from services import (
    EMBEDDING_PRESETS,
    GENERATION_DEFAULT,
    GENERATION_PROVIDERS,
    MANUAL_OVERRIDES_DEFAULT,
    STAGE_OUTPUT_DEFAULT,
    STAGE_SETTINGS,
    _DEFAULTS,
    _generation_defaults,
    _provider_defaults,
    _setting_default,
    _test_connection,
)
from config import DEFAULT_PROVIDER, provider_choices
from corpus_pipeline.metadata.chunking import NEURAL_SUPPORTED_MODELS

NAV_PAGES = [
    "Vue d'ensemble",
    "Importer / OCR",
    "Nettoyer",
    "Préparer les contenus",
    "Contrôler",
    "Exporter",
    "Qualité & paramètres avancés",
]

BENCHMARK_HEADERS = [
    "Provider", "Modèle", "Documents", "Avec référence", "Pages OCR", "Tentatives OCR",
    "Taux d'échec", "Pages/min", "Durée moyenne (s)", "Ratio valide",
    "CER", "Précision CER", "Rappel CER", "F1 CER", "WER",
    "CER brut", "Gain CER",
]

ARTIFACT_FILES = {
    "Chunks originaux": "chunks.jsonl",
    "Chunks avec renvois": "chunks-referred.jsonl",
    "Chunks réparés": "chunks-repaired.jsonl",
}

CHUNKER_LABELS = {
    "recursive": "Découpage récursif déterministe",
    "semantic": "Chonkie SemanticChunker",
    "neural": "Chonkie NeuralChunker",
}

LANGUAGE_LABELS = {"ar": "Arabe", "fr": "Français", "en": "Anglais"}

MAX_PREVIEW_CHARS = 20_000


# ---------------------------------------------------------------------------
# Synchronisation du session state (suggestions, provider, artifact)
# ---------------------------------------------------------------------------

def _suggested_paths(root: Path) -> dict[str, str]:
    """Input paths suggested from the stage root; the user may override each."""
    return {
        "clean_folder": str(root / "ocr"),
        "prep_folder": str(root / "cleaning"),
        "gov_path": str(root / "synthesis" / "qa.jsonl"),
        "rev_path": str(root / "governance" / "pass.jsonl"),
        "corpus_path": str(root / "review" / "accepted.jsonl"),
        "chunk_eval_path": str(root / "synthesis" / "chunking" / "chunks.jsonl"),
        "meta_quality_path": str(root / "synthesis" / "metadata" / "documents.jsonl"),
        "qa_quality_path": str(root / "synthesis" / "qa.jsonl"),
        "review_quality_path": str(root / "review" / "audit.jsonl"),
    }


def _sync_session() -> None:
    """Run once per rerun: suggestions follow the stage root, provider defaults
    reload on provider change, and the agent chunk selection drives prep_path."""
    state = st.session_state
    state.setdefault("nav", NAV_PAGES[0])
    state.setdefault("stage_root", STAGE_OUTPUT_DEFAULT)

    root_text = str(state.get("stage_root") or "").strip() or STAGE_OUTPUT_DEFAULT
    root = Path(root_text).expanduser()
    if state.get("_root_applied") != str(root):
        state["_root_applied"] = str(root)
        for key, value in _suggested_paths(root).items():
            state[key] = value

    artifact = str(state.get("prep_artifact", "Chunks originaux"))
    if state.get("_artifact_applied") != artifact:
        state["_artifact_applied"] = artifact
        name = ARTIFACT_FILES.get(artifact)
        if name:
            state["prep_path"] = str(root / "synthesis" / "chunking" / name)

    provider = str(state.get("ocr_provider", DEFAULT_PROVIDER) or DEFAULT_PROVIDER)
    if state.get("_provider_applied") != provider:
        state["_provider_applied"] = provider
        base_url, model, _key, status = _provider_defaults(provider)
        state["ocr_base_url"] = base_url
        state["ocr_model"] = model
        state["ocr_key_status"] = status

    generation = str(state.get("gen_provider", GENERATION_DEFAULT) or GENERATION_DEFAULT)
    if state.get("_generation_applied") != generation:
        state["_generation_applied"] = generation
        base_url, model, _key, status = _generation_defaults(generation)
        state["gen_base_url"] = base_url
        state["gen_model"] = model
        state["gen_key_status"] = status


def _text(key: str, default: str = "") -> str:
    return str(st.session_state.get(key) or "").strip() or default


def _flag(key: str, default: bool = False) -> bool:
    return bool(st.session_state.get(key, default))


# ---------------------------------------------------------------------------
# Panneaux de réglages avancés (schémas STAGE_SETTINGS, clés préfixées)
# ---------------------------------------------------------------------------

def _settings_panel(stage: str, prefix: str, title: str,
                    visibility: dict[str, bool] | None = None) -> None:
    """Render one advanced-settings panel; widgets keep stable prefixed keys."""
    state = st.session_state
    with st.expander(title):
        for name, kind, label in STAGE_SETTINGS[stage]:
            state.setdefault(f"{prefix}::{name}", _setting_default(_DEFAULTS, name, kind))
        for name, kind, label in STAGE_SETTINGS[stage]:
            if visibility is not None and not visibility.get(name, True):
                continue
            _setting_control(name, kind, label, f"{prefix}::{name}")


def _setting_control(name: str, kind: str, label: str, key: str) -> None:
    value = st.session_state[key]
    if kind == "bool":
        st.checkbox(label, key=key)
    elif kind in {"int", "nonnegative_int"}:
        st.number_input(label, key=key, value=value, step=1,
                        min_value=1 if kind == "int" else 0)
    elif kind in {"float", "float01"}:
        st.number_input(label, key=key, value=value, step=0.05, min_value=0.0,
                        max_value=1.0 if kind == "float01" else None, format="%.3f")
    elif kind.startswith(("choice:", "choice_int:")):
        choices = kind.split(":", 1)[1].split("|")
        if kind.startswith("choice_int:"):
            choices = [int(choice) for choice in choices]
        st.selectbox(label, choices, key=key, format_func=str)
    elif kind == "languages":
        st.multiselect(label, options=list(LANGUAGE_LABELS), key=key,
                       format_func=LANGUAGE_LABELS.__getitem__)
    elif kind == "delimiters":
        st.text_area(label, key=key, value=value, height=90)
    else:  # path / optional_path / text
        st.text_input(label, key=key, value=value)


def _settings_values(stage: str, prefix: str) -> tuple:
    """Values in schema order, read back from session state (panel rendered
    earlier in the same rerun, or defaults when the panel was never shown)."""
    return tuple(st.session_state.get(f"{prefix}::{name}", _setting_default(_DEFAULTS, name, kind))
                 for name, kind, _label in STAGE_SETTINGS[stage])


# ---------------------------------------------------------------------------
# Rendus partagés
# ---------------------------------------------------------------------------

def _french_count(count: int, singular: str, plural: str) -> str:
    return f"{count} {singular if count == 1 else plural}"


def _table(rows, headers) -> "pd.DataFrame":
    """List-of-lists as a labelled DataFrame; st.dataframe has no columns kwarg."""
    return pd.DataFrame(list(rows), columns=list(headers))


def _download_buttons(paths, key_prefix: str) -> None:
    for index, path in enumerate(paths or []):
        path = Path(path)
        if not path.is_file():
            continue
        st.download_button(label=path.name, data=path.read_bytes(), file_name=path.name,
                           key=f"dl::{key_prefix}::{index}::{path.name}")


def _render_benchmarks(key_prefix: str) -> None:
    stored = st.session_state.get(f"result:bench::{key_prefix}")
    if not stored:
        st.caption("Actualisez pour comparer les runs enregistrés (lecture locale du dossier d'historique).")
        return
    rows, status, leader, comparison, artifacts = stored
    st.markdown(f"**Statut —** {status}")
    st.markdown(leader)
    if rows:
        st.dataframe(_table(rows, BENCHMARK_HEADERS))
    with st.expander("Détails de la comparaison (JSON)"):
        st.json(comparison)
    _download_buttons(artifacts, f"bench::{key_prefix}")


def _benchmarks_panel(key_prefix: str) -> None:
    _settings_panel("benchmarks", "benchmarks", "Dossiers de benchmarks")
    if st.button("Actualiser la comparaison", key=f"btn::bench::{key_prefix}"):
        benchmark_dir = _text("benchmarks::benchmark_dir")
        reference_dir = _text("benchmarks::benchmark_reference_dir")
        st.session_state[f"result:bench::{key_prefix}"] = services._load_benchmarks(
            benchmark_dir, reference_dir)


def _render_stage_result(key_prefix: str) -> None:
    """Render a stored (result, status, artifacts) triple; errors go to st.error."""
    stored = st.session_state.get(f"result:{key_prefix}")
    if stored is None:
        return
    result, status, artifacts = stored
    if result is None:
        st.error(status)
        return
    st.markdown(f"**Statut —** {status}")
    with st.expander("Détails JSON"):
        st.json(result)
    _download_buttons(artifacts, key_prefix)


def _render_metadata_result(key_prefix: str) -> None:
    """Render a stored (result, status, fields, reviews, artifacts) 5-tuple."""
    stored = st.session_state.get(f"result:{key_prefix}")
    if stored is None:
        return
    result, status, fields, reviews, artifacts = stored
    if result is None:
        st.error(status)
        return
    st.markdown(f"**Statut —** {status}")
    if fields:
        st.markdown("**Registre des champs découverts**")
        st.dataframe(_table(fields, ["Champ", "Type", "Portée", "Documents", "Statut",
                                     "Confiance min.", "Identifiant"]))
    if reviews:
        st.markdown("**File de review optionnelle**")
        st.dataframe(_table(reviews, ["Source", "Label", "Statut", "Raison"]))
    with st.expander("Détails JSON"):
        st.json(result)
    _download_buttons(artifacts, key_prefix)


def _generation_panel() -> None:
    """Shared text-generation provider block (Synthesis, Metadata, LLM Review,
    chunking contextualization). The key is masked and session-only."""
    state = st.session_state
    state.setdefault("gen_provider", GENERATION_DEFAULT)
    labels = {provider_id: label for label, provider_id in GENERATION_PROVIDERS}
    st.selectbox("Provider de génération", options=list(labels), key="gen_provider",
                 format_func=labels.__getitem__)
    state.setdefault("gen_api_key", "")
    st.text_input("Clé API (fournisseur de texte)", type="password", key="gen_api_key",
                  placeholder="Chargée depuis .env sinon vide")
    st.text_input("URL de base", key="gen_base_url")
    st.text_input("Modèle de texte (SYNTHESIS_MODEL)", key="gen_model")
    status = state.get("gen_key_status", "")
    if status:
        st.markdown(status)
    _settings_panel("generation", "gen", "Délais et tentatives de requête")


def _ocr_provider_panel() -> None:
    state = st.session_state
    state.setdefault("ocr_provider", DEFAULT_PROVIDER)
    labels = {provider_id: label for label, provider_id in provider_choices()}
    st.selectbox("Provider OCR", options=list(labels), key="ocr_provider",
                 format_func=labels.__getitem__)
    state.setdefault("ocr_api_key", "")
    st.text_input("Clé API (masquée, session uniquement)", type="password", key="ocr_api_key",
                  placeholder="Chargée depuis .env sinon vide")
    st.text_input("URL de base", key="ocr_base_url")
    st.text_input("Modèle", key="ocr_model")
    status = state.get("ocr_key_status")
    if status:
        st.markdown(status)
    if st.button("Tester la connexion", key="btn::ocr-connection"):
        state["ocr_connection_status"] = _test_connection(
            _text("ocr_provider", DEFAULT_PROVIDER), _text("ocr_api_key"),
            _text("ocr_base_url"), _text("ocr_model"))
    connection = state.get("ocr_connection_status")
    if connection:
        st.markdown(connection)


# ---------------------------------------------------------------------------
# Vue d'ensemble
# ---------------------------------------------------------------------------

def _count_lines(path: Path) -> int | None:
    try:
        with path.open(encoding="utf-8") as handle:
            return sum(1 for _ in handle)
    except OSError:
        return None


def _read_summary(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


STAGE_PAGES = {
    "OCR": "Importer / OCR",
    "Nettoyage": "Nettoyer",
    "Chunks": "Préparer les contenus",
    "Métadonnées": "Préparer les contenus",
    "Questions-réponses": "Préparer les contenus",
    "Gouvernance": "Contrôler",
    "Review": "Contrôler",
    "Corpus": "Exporter",
}


def _page_overview() -> None:
    st.title("Vue d'ensemble")
    root = Path(_text("stage_root", STAGE_OUTPUT_DEFAULT)).expanduser()
    st.caption(f"Racine de sortie : `{root}` (modifiable dans la barre latérale). "
               "Les sous-dossiers nommés contiennent les artefacts ; rien n'est déplacé.")

    ocr_files = sorted((root / "ocr").glob("*.txt")) if (root / "ocr").is_dir() else []
    stages = [
        ("OCR", (root / "ocr").is_dir(),
         f"{_french_count(len(ocr_files), 'fichier', 'fichiers')} de texte extrait." if ocr_files else None),
        ("Nettoyage", (root / "cleaning").is_dir(), None),
        ("Chunks", (root / "synthesis" / "chunking" / "chunks.jsonl").is_file(), None),
        ("Métadonnées", (root / "synthesis" / "metadata" / "documents.jsonl").is_file(), None),
        ("Questions-réponses", (root / "synthesis" / "qa.jsonl").is_file(), None),
        ("Gouvernance", (root / "governance" / "summary.json").is_file(), None),
        ("Review", (root / "review" / "summary.json").is_file(), None),
        ("Corpus", (root / "corpus" / "summary.json").is_file(), None),
    ]

    artifact_paths = {
        "Chunks": root / "synthesis" / "chunking" / "chunks.jsonl",
        "Métadonnées": root / "synthesis" / "metadata" / "documents.jsonl",
        "Questions-réponses": root / "synthesis" / "qa.jsonl",
    }
    summary_paths = {
        "Nettoyage": root / "cleaning" / "summary.json",
        "Gouvernance": root / "governance" / "summary.json",
        "Review": root / "review" / "summary.json",
        "Corpus": root / "corpus" / "summary.json",
    }
    details = {
        "Nettoyage": lambda summary: (
            f"{_french_count(summary.get('files_processed', 0), 'traité', 'traités')}, "
            f"{_french_count(summary.get('files_skipped', 0), 'ignoré', 'ignorés')}, "
            f"{summary.get('files_failed', 0)} en échec."
            if summary_paths["Nettoyage"].is_file() else None),
        "Gouvernance": lambda summary: (
            f"{summary.get('pass', 0)} acceptés, {summary.get('manual', 0)} manuels, "
            f"{summary.get('intercept', 0)} interceptés, {summary.get('duplicates', 0)} doublons."
            if summary_paths["Gouvernance"].is_file() else None),
        "Review": lambda summary: (
            f"{summary.get('accept', 0)} acceptés, {summary.get('reject', 0)} rejetés, "
            f"{summary.get('manual', 0)} manuels."
            if summary_paths["Review"].is_file() else None),
        "Corpus": lambda summary: (
            f"{summary.get('exported', 0)} exportés, {summary.get('excluded', 0)} exclus."
            if summary_paths["Corpus"].is_file() else None),
    }

    lines, found_any = [], False
    for label, present, detail in stages:
        if present and detail is None and label in details:
            detail = details[label](_read_summary(summary_paths[label]) or {})
        if present and detail is None and label in artifact_paths:
            count = _count_lines(artifact_paths[label])
            detail = f"{count} ligne(s) enregistrée(s)." if count is not None else None
        if present:
            found_any = True
        lines.append(f"- **{label}** — {'présent' if present else 'absent'}"
                     + (f" : {detail}" if detail else ""))

    if found_any:
        missing = [label for label, present, _detail in stages if not present]
        next_stage = next((label for label in missing if label in STAGE_PAGES), None)
        st.markdown("\n".join(lines))
        if next_stage:
            st.markdown(f"**Prochaine étape suggérée :** {STAGE_PAGES[next_stage]} "
                        f"(étape « {next_stage} » sans artefact).")
            if st.button("Ouvrir l'étape suivante", key="btn::overview-next"):
                st.session_state["nav"] = STAGE_PAGES[next_stage]
                st.rerun()
        else:
            st.markdown("**Tous les artefacts sont présents.** Le corpus peut être exporté.")
            if st.button("Ouvrir l'export", key="btn::overview-export"):
                st.session_state["nav"] = "Exporter"
                st.rerun()
    else:
        st.markdown(
            "**Aucun artefact détecté.** Le dossier de sortie est vide ou absent : aucune étape "
            "n'a encore été exécutée. Commencez par **Importer / OCR** pour extraire le texte "
            "de vos documents.")


# ---------------------------------------------------------------------------
# Importer / OCR
# ---------------------------------------------------------------------------

def _page_ocr() -> None:
    st.title("Importer / OCR")
    st.caption("Extraction du texte brut et OCR page à page → `ocr/`. Les pages déjà en cache "
               "ne sont pas re-traitées. L'OCR réel appelle un service externe ; l'extraction "
               "écrit toujours ses sorties (pas de dry-run à ce niveau).")

    _ocr_provider_panel()

    state = st.session_state
    state.setdefault("ocr_folder", "data/in")
    state.setdefault("ocr_force", False)
    state.setdefault("ocr_preflight", False)
    state.setdefault("ocr_force_ocr", False)
    state.setdefault("ocr_file_workers", _DEFAULTS.file_concurrency)
    state.setdefault("ocr_page_workers", _DEFAULTS.page_concurrency)
    state.setdefault("ocr_ocr_workers", _DEFAULTS.ocr_concurrency)

    st.file_uploader("Fichiers à importer (PDF, TXT, MD, DOCX)", type=["pdf", "txt", "md", "docx"],
                     key="ocr_uploads", accept_multiple_files=True)
    st.text_input("…ou chemin d'un dossier", key="ocr_folder")
    st.number_input("Documents à la fois (0 = illimité)", key="ocr_file_workers",
                    value=state["ocr_file_workers"], min_value=0, step=1)
    st.number_input("Pages par document (0 = illimité)", key="ocr_page_workers",
                    value=state["ocr_page_workers"], min_value=0, step=1)
    st.number_input("Appels OCR au total (0 = illimité)", key="ocr_ocr_workers",
                    value=state["ocr_ocr_workers"], min_value=0, step=1)
    st.checkbox("Forcer le retraitement", key="ocr_force")
    st.checkbox("Tester la connexion avant l'exécution", key="ocr_preflight")
    st.checkbox("OCR uniquement (ignorer le texte numérique des PDF)", key="ocr_force_ocr",
                help="Exécute l'OCR sur chaque page PDF et enregistre en Markdown avec les "
                     "marqueurs de page d'origine.")

    _settings_panel("ocr", "ocr", "Réglages OCR avancés")
    _benchmarks_panel("ocr")

    if st.button("Lancer l'extraction", key="btn::ocr-run", type="primary"):
        root = _text("stage_root", STAGE_OUTPUT_DEFAULT)
        files = services._materialize_uploads(state.get("ocr_uploads"))
        updates = services._run_ocr_stream(
            files, _text("ocr_folder"),
            _text("ocr_provider", DEFAULT_PROVIDER), _text("ocr_api_key"),
            _text("ocr_base_url"), _text("ocr_model"),
            state.get("ocr_file_workers"), state.get("ocr_page_workers"),
            state.get("ocr_ocr_workers"),
            _flag("ocr_force"), _flag("ocr_preflight"), root, _flag("ocr_force_ocr"),
            *_settings_values("ocr", "ocr"), *_settings_values("benchmarks", "benchmarks"))
        live = st.container()
        last = None
        for update in updates:
            last = update
            live.empty()
            with live:
                st.markdown(f"**En cours —** {update[3]}")
                log = update[5] if len(update) > 5 else ""
                if log:
                    st.code(log[-4000:], language=None)
        state["result:ocr"] = last
        st.rerun()

    _render_ocr_result()


def _render_ocr_result() -> None:
    stored = st.session_state.get("result:ocr")
    if stored is None:
        return
    file_rows, page_rows, original, summary_text, outputs = stored[:5]
    done = sum(1 for row in file_rows if row[1] in ("complete", "partial"))
    skipped = sum(1 for row in file_rows if row[1] == "skipped")
    extra = len(file_rows) - done - skipped
    st.markdown(
        f"**Extraction —** {_french_count(done, 'traité', 'traités')}, "
        f"{_french_count(skipped, 'ignoré', 'ignorés')}, {extra} en échec.")
    if file_rows:
        st.markdown("**Par fichier**")
        st.dataframe(_table(file_rows, ["Fichier", "Statut", "Type détecté", "Résumé du routage",
                                        "Avertissements"]))
    if page_rows:
        st.markdown("**Par page**")
        st.dataframe(_table(page_rows, ["Fichier", "Page", "Routage", "Caractères",
                                        "Ratio valide", "Ratio image", "Avertissements", "OCR en échec"]))
    if original:
        with st.expander("Texte OCR / extrait directement"):
            st.code(original[:MAX_PREVIEW_CHARS])
    _download_buttons(outputs, "ocr")
    with st.expander("Résumé détaillé (JSON)"):
        st.json({"resume": summary_text, "sorties": outputs})
    _render_benchmarks("ocr")


# ---------------------------------------------------------------------------
# Nettoyer
# ---------------------------------------------------------------------------

def _page_cleaning() -> None:
    st.title("Nettoyer")
    st.caption("Nettoyage de format et corrections déterministes → `cleaning/`. Aucun appel "
               "modèle ; le nettoyage agit sur le texte déjà extrait (il ne re-traite pas l'OCR).")

    state = st.session_state
    state.setdefault("clean_format", True)
    state.setdefault("clean_force", False)

    st.file_uploader("Fichiers nettoyés (TXT/MD)", type=["txt", "md"], key="clean_uploads",
                     accept_multiple_files=True)
    st.caption("Dossier par défaut : sortie OCR. " + _SUGGESTED_HINT)
    st.checkbox("Appliquer le nettoyage de format", key="clean_format")
    st.checkbox("Forcer le retraitement", key="clean_force")

    _settings_panel("cleaning", "clean", "Réglages de nettoyage avancés")

    if st.button("Lancer le nettoyage", key="btn::clean-run", type="primary"):
        root = _text("stage_root", STAGE_OUTPUT_DEFAULT)
        files = services._materialize_uploads(state.get("clean_uploads"))
        st.session_state["result:clean"] = services._run_cleaning(
            files, _text("clean_folder"), root, _flag("clean_format"), _flag("clean_force"),
            *_settings_values("cleaning", "clean"))

    stored = st.session_state.get("result:clean")
    if stored is not None:
        summary, status, before, after, outputs = stored
        if summary is None:
            st.error(status)
        else:
            st.markdown(f"**Statut —** {status}")
            left, right = st.columns(2)
            with left:
                st.markdown("**Avant**")
                st.code((before or "")[:MAX_PREVIEW_CHARS])
            with right:
                st.markdown("**Après**")
                st.code((after or "")[:MAX_PREVIEW_CHARS])
            with st.expander("Détails JSON"):
                st.json(summary)
            _download_buttons(outputs, "clean")


# ---------------------------------------------------------------------------
# Préparer les contenus (trois rubriques : chunking, métadonnées, paires QA)
# ---------------------------------------------------------------------------

_SUGGESTED_HINT = ("modifiable dans la barre latérale → **Entrées suggérées**.")


def _page_prepare() -> None:
    st.title("Préparer les contenus")
    st.caption("Trois rubriques : chunking, création des métadonnées, génération des paires "
               "QA → `synthesis/` et `chunking/`. Le chunking est local ; l'extraction LLM "
               "des métadonnées et les agents QA appellent le fournisseur de texte "
               "configuré dans « Paires QA ».")

    state = st.session_state

    state.setdefault("prep_chunker", _DEFAULTS.metadata_chunker)
    state.setdefault("prep_chunk_legal", _DEFAULTS.metadata_chunk_legal_documents)
    state.setdefault("prep_max_calls", _DEFAULTS.metadata_max_calls)
    state.setdefault("prep_meta_model", _DEFAULTS.metadata_model)
    state.setdefault("prep_neural_model", _DEFAULTS.metadata_neural_model)
    state.setdefault("prep_neural_device", _DEFAULTS.metadata_neural_device)
    state.setdefault("prep_neural_min_chars", _DEFAULTS.metadata_neural_min_chars)
    state.setdefault("prep_embedding", _DEFAULTS.metadata_embedding_model)
    state.setdefault("prep_live_metadata", False)
    state.setdefault("prep_artifact", "Chunks originaux")
    state.setdefault("prep_max_samples", _DEFAULTS.synthesis_max_samples)
    state.setdefault("prep_topic_max_calls", _DEFAULTS.topic_max_calls)
    state.setdefault("prep_overrides", MANUAL_OVERRIDES_DEFAULT)
    state.setdefault("chunk7_folder", "")
    state.setdefault("chunk7_semantic", bool(_DEFAULTS.chunk_semantic))
    state.setdefault("chunk7_contextualize", bool(_DEFAULTS.chunk_contextualize))
    state.setdefault("chunk_judge_mode", _DEFAULTS.chunk_judge_mode)
    state.setdefault("chunk_judge_budget", 100)
    state.setdefault("chunk_repair_enabled", _DEFAULTS.chunk_repair_enabled)
    state.setdefault("chunk_repair_budget", _DEFAULTS.chunk_repair_max_calls)

    chunker = state["prep_chunker"]

    # --- Rubrique 1 : chunking (chunks pour les agents + stage 7) ---
    st.subheader("Chunking")
    st.markdown("**Chunks pour les agents de questions-réponses** — découpage local, sans "
                "appel modèle.")
    st.file_uploader("Fichiers à préparer (TXT/MD)", type=["txt", "md"], key="prep_uploads",
                     accept_multiple_files=True)
    st.caption("Dossier par défaut : sortie nettoyage. " + _SUGGESTED_HINT)
    st.selectbox("Stratégie de découpage", options=list(CHUNKER_LABELS), key="prep_chunker",
                 format_func=CHUNKER_LABELS.__getitem__)
    if state["prep_chunker"] == "neural":
        neural_options = list(dict.fromkeys([*NEURAL_SUPPORTED_MODELS,
                                             _DEFAULTS.metadata_neural_model]))
        st.selectbox("Modèle NeuralChunker", options=neural_options, key="prep_neural_model")
        st.text_input("Périphérique NeuralChunker", key="prep_neural_device")
        st.number_input("Taille minimale (caractères)", key="prep_neural_min_chars",
                        value=state["prep_neural_min_chars"], min_value=0, step=1)
    if state["prep_chunker"] == "semantic":
        embedding_options = list(dict.fromkeys(
            [*EMBEDDING_PRESETS, _DEFAULTS.metadata_embedding_model or ""]))
        st.selectbox("Modèle d'embeddings", options=embedding_options, key="prep_embedding")
    st.checkbox("Appliquer le chunker sélectionné aux documents juridiques reconnus",
                key="prep_chunk_legal")

    visibility = {
        "metadata_semantic_threshold": chunker == "semantic",
        "metadata_similarity_window": chunker == "semantic",
        "metadata_delimiters": chunker == "semantic",
        "metadata_include_delim": chunker == "semantic",
        "metadata_chunk_tokens": chunker != "neural",
    }
    with st.expander("Paramètres de découpage avancés"):
        _settings_panel("metadata_chunking", "mc", "Découpage (métadonnées)", visibility)

    if st.button("Créer / rafraîchir les chunks", key="btn::prep-chunks", type="primary"):
        files = services._materialize_uploads(state.get("prep_uploads"))
        st.session_state["result:prep_chunks"] = services._run_synthesis_chunking(
            files, _text("prep_folder"), False, state["prep_max_calls"],
            _text("stage_root", STAGE_OUTPUT_DEFAULT),
            _text("gen_provider", GENERATION_DEFAULT), _text("gen_api_key"),
            _text("gen_base_url"), _text("gen_model"),
            chunker, state.get("prep_embedding", ""), state["prep_chunk_legal"],
            state.get("prep_neural_model", ""), _text("prep_neural_device"),
            state.get("prep_neural_min_chars", 0),
            *_settings_values("metadata_chunking", "mc"),
            *_settings_values("metadata_extraction", "me"),
            *_settings_values("generation", "gen"))
    _render_metadata_result("prep_chunks")

    st.markdown("**Découpage structure+sémantique (stage 7)** — juge LLM et export Qdrant.")
    st.caption("Chunking de TXT/MD nettoyés → `chunking/` : en-têtes de contexte, provenance "
               "exacte, juge et export Qdrant. Les boundaryes sémantiques peuvent charger "
               "l'embedder local ; la contextualisation appelle le fournisseur de texte "
               "configuré dans la rubrique « Paires QA ».")
    st.file_uploader("Fichiers TXT/MD nettoyés", type=["txt", "md"], key="chunk7_uploads",
                     accept_multiple_files=True)
    st.text_input("…ou dossier", key="chunk7_folder")
    st.checkbox("Boundaryes sémantiques (embedder local)", key="chunk7_semantic")
    st.checkbox("Contextualiser les chunks (fournisseur de texte)", key="chunk7_contextualize")
    if st.button("Lancer le découpage", key="btn::prep-chunk7", type="primary"):
        files = services._materialize_uploads(state.get("chunk7_uploads"))
        st.session_state["result:prep_chunk7"] = services._run_chunk(
            files, _text("chunk7_folder"), _text("stage_root", STAGE_OUTPUT_DEFAULT),
            _text("gen_provider", GENERATION_DEFAULT), _text("gen_api_key"),
            _text("gen_base_url"), _text("gen_model"),
            _flag("chunk7_semantic"), _flag("chunk7_contextualize"))
    _render_stage_result("prep_chunk7")

    st.markdown("**Juge LLM des chunks** — note la qualité des chunks (structure et "
                "sémantique) avec réparation optionnelle ; rapport dans "
                "`synthesis/chunking/evaluation.json`.")
    st.caption("Chunks à juger : " + _SUGGESTED_HINT)
    st.selectbox("Mode du juge", options=["heuristic", "llm"], key="chunk_judge_mode")
    st.caption("`heuristic` : juge hors appel modèle ; `llm` : juge modèle (appels fournisseur).")
    st.number_input("Budget d'appels", key="chunk_judge_budget",
                    value=state["chunk_judge_budget"], min_value=0, step=1)
    st.checkbox("Réparation optionnelle", key="chunk_repair_enabled")
    st.number_input("Budget de réparation", key="chunk_repair_budget",
                    value=state["chunk_repair_budget"], min_value=0, step=1)
    if st.button("Juger les chunks", key="btn::prep-judge-chunks", type="primary"):
        st.session_state["result:eval_chunks"] = services._run_llm_quality_evaluation(
            "chunks", _text("chunk_eval_path"), _text("stage_root", STAGE_OUTPUT_DEFAULT),
            _text("gen_provider", GENERATION_DEFAULT), _text("gen_api_key"),
            _text("gen_base_url"), _text("gen_model"),
            state["chunk_judge_budget"], _flag("chunk_repair_enabled"),
            state["chunk_repair_budget"],
            st.session_state.get("mc::metadata_chunk_chars", _setting_default(
                _DEFAULTS, "metadata_chunk_chars", "int")),
            st.session_state.get("mc::metadata_chunk_tokens", _setting_default(
                _DEFAULTS, "metadata_chunk_tokens", "int")),
            state["chunk_judge_mode"])
    _render_stage_result("eval_chunks")

    # --- Rubrique 2 : création des métadonnées ---
    st.subheader("Création des métadonnées")
    st.caption("Extraction des métadonnées → `synthesis/metadata/`, puis rafraîchissement "
               "des chunks pour les agents. L'extraction LLM appelle le fournisseur de "
               "texte configuré dans « Paires QA » avec le modèle de métadonnées ci-dessous ; "
               "sans extraction LLM, les observations restent en attente.")
    st.text_input("Modèle de métadonnées (METADATA_MODEL)", key="prep_meta_model")
    st.checkbox("Extraction LLM (appels fournisseur)", key="prep_live_metadata")
    st.number_input("Appels modèle maximum", key="prep_max_calls",
                    value=state["prep_max_calls"], min_value=1, step=1)
    with st.expander("Paramètres d'extraction de métadonnées"):
        _settings_panel("metadata_extraction", "me", "Extraction de métadonnées")
    if st.button("Extraire les métadonnées et rafraîchir les chunks", key="btn::prep-metadata",
                 type="primary"):
        files = services._materialize_uploads(state.get("prep_uploads"))
        st.session_state["result:prep_metadata"] = services._run_synthesis_metadata(
            files, _text("prep_folder"), False, _flag("prep_live_metadata"),
            state["prep_max_calls"], _text("stage_root", STAGE_OUTPUT_DEFAULT),
            _text("gen_provider", GENERATION_DEFAULT), _text("gen_api_key"),
            _text("gen_base_url"), _text("prep_meta_model"),
            chunker, state.get("prep_embedding", ""), state["prep_chunk_legal"],
            state.get("prep_neural_model", ""), _text("prep_neural_device"),
            state.get("prep_neural_min_chars", 0),
            *_settings_values("metadata_chunking", "mc"),
            *_settings_values("metadata_extraction", "me"),
            *_settings_values("generation", "gen"))
    _render_metadata_result("prep_metadata")

    # --- Rubrique 3 : génération des paires QA ---
    st.subheader("Génération des paires QA")
    st.caption("Agents questions-réponses sur les chunks → `synthesis/`. Chaque unité "
               "sélectionnée déclenche un appel au fournisseur de texte (coût possible).")
    _generation_panel()
    st.selectbox("Chunks fournis aux agents",
                 options=[*ARTIFACT_FILES.keys(), "Chemin personnalisé / import"],
                 key="prep_artifact")
    st.caption("Chemin des chunks : " + _SUGGESTED_HINT)
    st.file_uploader("…ou importez un JSONL de chunks", type=["jsonl"], key="prep_qa_uploads")
    st.number_input("Échantillon maximum (0 = tous)", key="prep_max_samples",
                    value=state["prep_max_samples"], min_value=0, step=1)
    _settings_panel("agents", "ag", "Paramètres questions/réponses")

    col_q, col_a = st.columns(2)
    with col_q:
        if st.button("Générer les questions", key="btn::prep-questions", type="primary"):
            files = services._materialize_uploads(state.get("prep_qa_uploads"))
            st.session_state["result:prep_questions"] = services._run_synthesis_agents(
                files, _text("prep_path"), state["prep_max_samples"], False,
                _text("stage_root", STAGE_OUTPUT_DEFAULT),
                _text("gen_provider", GENERATION_DEFAULT), _text("gen_api_key"),
                _text("gen_base_url"), _text("gen_model"), True,
                *_settings_values("agents", "ag"), *_settings_values("generation", "gen"))
    with col_a:
        if st.button("Générer les réponses", key="btn::prep-answers", type="primary"):
            files = services._materialize_uploads(state.get("prep_qa_uploads"))
            st.session_state["result:prep_answers"] = services._run_synthesis_agents(
                files, _text("prep_path"), state["prep_max_samples"], False,
                _text("stage_root", STAGE_OUTPUT_DEFAULT),
                _text("gen_provider", GENERATION_DEFAULT), _text("gen_api_key"),
                _text("gen_base_url"), _text("gen_model"), False,
                *_settings_values("agents", "ag"), *_settings_values("generation", "gen"))
    _render_stage_result("prep_questions")
    _render_stage_result("prep_answers")

    # --- Découverte de thèmes (optionnelle) ---
    with st.expander("Découverte de thèmes (optionnelle)"):
        st.caption("Regroupe les questions par thème émergent avant la gouvernance ; "
                   "appels modèle possibles.")
        st.text_input("Chemin des overrides manuels", key="prep_overrides")
        st.number_input("Appels thèmes maximum", key="prep_topic_max_calls",
                        value=state["prep_topic_max_calls"], min_value=0, step=1)
        _settings_panel("synthesis", "synth", "Paramètres de synthèse avancés")
        if st.button("Découvrir les thèmes", key="btn::prep-topics"):
            files = services._materialize_uploads(state.get("prep_qa_uploads"))
            st.session_state["result:prep_topics"] = services._run_synthesis(
                files, _text("prep_folder"), _text("prep_overrides"),
                state["prep_max_samples"], False,
                _text("stage_root", STAGE_OUTPUT_DEFAULT),
                _text("gen_provider", GENERATION_DEFAULT), _text("gen_api_key"),
                _text("gen_base_url"), _text("gen_model"), "automatic", True,
                state["prep_topic_max_calls"],
                *_settings_values("synthesis", "synth"),
                *_settings_values("generation", "gen"))
            st.session_state["result:prep_topic_rows"] = services._topic_group_rows(
                _text("stage_root", STAGE_OUTPUT_DEFAULT), "automatic")
        _render_stage_result("prep_topics")
        topic_rows = st.session_state.get("result:prep_topic_rows")
        if topic_rows:
            st.dataframe(_table(topic_rows, ["Thème", "Documents", "Fichiers"]))


# ---------------------------------------------------------------------------
# Contrôler (gouvernance + review)
# ---------------------------------------------------------------------------

def _page_governance_review() -> None:
    st.title("Contrôler")
    st.caption("Gouvernance → `governance/` (pass / manuel / intercept / doublons) puis review "
               "→ `review/` (accepté / rejeté / manuel). La review consomme les JSONL passés "
               "par la gouvernance ; les décisions et catégories sont expliquées dans les "
               "résumés JSON des artefacts.")

    state = st.session_state

    st.subheader("Gouvernance")
    st.file_uploader("JSONL à gouverner (sinon le chemin des entrées suggérées)", type=["jsonl"],
                     key="gov_uploads")
    st.caption("JSONL par défaut : sortie des questions-réponses. " + _SUGGESTED_HINT)
    _settings_panel("governance", "gov", "Règles de gouvernance avancées")
    if st.button("Lancer la gouvernance", key="btn::gov-run", type="primary"):
        files = services._materialize_uploads(state.get("gov_uploads"))
        st.session_state["result:gov"] = services._run_governance(
            files, _text("gov_path"), _text("stage_root", STAGE_OUTPUT_DEFAULT),
            *_settings_values("governance", "gov"))
    _render_stage_result("gov")

    st.subheader("Review")
    st.caption("Review déterministe hors appel modèle ; cochez la review LLM pour enrichir "
               "les décisions (appels fournisseur).")
    _generation_panel()
    st.file_uploader("JSONL à reviewer (sinon le chemin des entrées suggérées)", type=["jsonl"],
                     key="rev_uploads")
    st.caption("JSONL par défaut : sortie de la gouvernance. " + _SUGGESTED_HINT)
    state.setdefault("rev_llm", False)
    st.checkbox("Review LLM (appels fournisseur)", key="rev_llm")
    _settings_panel("review", "rev", "Règles de review avancées")
    if st.button("Lancer la review", key="btn::rev-run", type="primary"):
        files = services._materialize_uploads(state.get("rev_uploads"))
        st.session_state["result:review"] = services._run_review(
            files, _text("rev_path"), _flag("rev_llm"),
            _text("stage_root", STAGE_OUTPUT_DEFAULT),
            _text("gen_provider", GENERATION_DEFAULT), _text("gen_api_key"),
            _text("gen_base_url"), _text("gen_model"),
            *_settings_values("review", "rev"), *_settings_values("governance", "gov"),
            *_settings_values("generation", "gen"))
    _render_stage_result("review")


# ---------------------------------------------------------------------------
# Exporter
# ---------------------------------------------------------------------------

def _page_export() -> None:
    st.title("Exporter")
    st.caption("Corpus final → `corpus/`. Consomme le JSONL accepté par la review "
               "(défaut : `review/accepted.jsonl`) et écrit le corpus avec provenance.")

    state = st.session_state
    st.file_uploader("JSONL à exporter (sinon le chemin des entrées suggérées)", type=["jsonl"],
                     key="corpus_uploads")
    st.caption("JSONL par défaut : accepted.jsonl de la review. " + _SUGGESTED_HINT)
    if st.button("Exporter le corpus", key="btn::corpus-run", type="primary"):
        files = services._materialize_uploads(state.get("corpus_uploads"))
        st.session_state["result:corpus"] = services._run_corpus(
            files, _text("corpus_path"), _text("stage_root", STAGE_OUTPUT_DEFAULT))
    _render_stage_result("corpus")


# ---------------------------------------------------------------------------
# Qualité & paramètres avancés
# ---------------------------------------------------------------------------

def _page_quality() -> None:
    st.title("Qualité & paramètres avancés")
    st.caption("Évaluations des métadonnées, des paires QA et de la review, plus comparaison "
               "de benchmarks. Tous les réglages techniques sont derrière des expanders.")

    state = st.session_state
    state.setdefault("meta_judge_budget", 100)
    state.setdefault("qa_judge_budget", 100)
    state.setdefault("review_judge_budget", 100)

    _generation_panel()

    st.subheader("Qualité des métadonnées")
    st.caption("JSONL de métadonnées : " + _SUGGESTED_HINT)
    st.number_input("Budget d'appels", key="meta_judge_budget",
                    value=state["meta_judge_budget"], min_value=0, step=1)
    if st.button("Évaluer la qualité des métadonnées", key="btn::eval-metadata"):
        result, status, _artifacts = services._run_llm_quality_evaluation(
            "metadata", _text("meta_quality_path"), _text("stage_root", STAGE_OUTPUT_DEFAULT),
            _text("gen_provider", GENERATION_DEFAULT), _text("gen_api_key"),
            _text("gen_base_url"), _text("gen_model"), state["meta_judge_budget"])
        st.session_state["result:eval_metadata"] = (result, status, _artifacts)
    _render_stage_result("eval_metadata")

    st.subheader("Qualité des questions-réponses")
    st.caption("JSONL QA : " + _SUGGESTED_HINT)
    st.number_input("Budget d'appels", key="qa_judge_budget",
                    value=state["qa_judge_budget"], min_value=0, step=1)
    if st.button("Évaluer la qualité des questions-réponses", key="btn::eval-qa"):
        result, status, _artifacts = services._run_llm_quality_evaluation(
            "qa", _text("qa_quality_path"), _text("stage_root", STAGE_OUTPUT_DEFAULT),
            _text("gen_provider", GENERATION_DEFAULT), _text("gen_api_key"),
            _text("gen_base_url"), _text("gen_model"), state["qa_judge_budget"])
        st.session_state["result:eval_qa"] = (result, status, _artifacts)
    _render_stage_result("eval_qa")

    st.subheader("Qualité de la review")
    st.caption("Audit de review : " + _SUGGESTED_HINT)
    st.number_input("Budget d'appels", key="review_judge_budget",
                    value=state["review_judge_budget"], min_value=0, step=1)
    if st.button("Évaluer la qualité de la review", key="btn::eval-review"):
        result, status, _artifacts = services._run_llm_quality_evaluation(
            "review", _text("review_quality_path"), _text("stage_root", STAGE_OUTPUT_DEFAULT),
            _text("gen_provider", GENERATION_DEFAULT), _text("gen_api_key"),
            _text("gen_base_url"), _text("gen_model"), state["review_judge_budget"])
        st.session_state["result:eval_review"] = (result, status, _artifacts)
    _render_stage_result("eval_review")

    st.subheader("Évaluation annotée des métadonnées")
    st.caption("Compare le registre découvert à une référence annotée (JSONL). Les seuils "
               "vivent dans le panneau ci-dessous, pas dans les panneaux de préparation.")
    st.file_uploader("Référence annotée (JSONL)", type=["jsonl"], key="meta_reference")
    _settings_panel("evaluation", "ev", "Seuils de l'évaluation annotée")
    if st.button("Lancer l'évaluation annotée", key="btn::eval-annotated"):
        reference = services._materialize_uploads(state.get("meta_reference"))
        reference_path = reference[0] if reference else ""
        st.session_state["result:eval_annotated"] = (
            services._run_metadata_evaluation(
                reference_path, str(Path(_text("stage_root", STAGE_OUTPUT_DEFAULT)) / "synthesis"),
                *_settings_values("evaluation", "ev")))
    _render_stage_result("eval_annotated")

    st.subheader("Benchmarks")
    _benchmarks_panel("quality")


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------

PAGES = {
    "Vue d'ensemble": _page_overview,
    "Importer / OCR": _page_ocr,
    "Nettoyer": _page_cleaning,
    "Préparer les contenus": _page_prepare,
    "Contrôler": _page_governance_review,
    "Exporter": _page_export,
    "Qualité & paramètres avancés": _page_quality,
}

SIDEBAR_PATH_INPUTS = [
    ("clean_folder", "Dossier à nettoyer (sortie OCR)"),
    ("prep_folder", "Dossier à préparer (sortie nettoyage)"),
    ("prep_path", "Chunks fournis aux agents"),
    ("gov_path", "JSONL à gouverner (sortie QA)"),
    ("rev_path", "JSONL à reviewer (sortie gouvernance)"),
    ("corpus_path", "JSONL accepté à exporter (sortie review)"),
    ("chunk_eval_path", "Chunks à évaluer"),
    ("meta_quality_path", "Métadonnées à évaluer"),
    ("qa_quality_path", "Questions-réponses à évaluer"),
    ("review_quality_path", "Audit de review à évaluer"),
]


def main() -> None:
    st.set_page_config(page_title="Pipeline de corpus", layout="wide")
    _sync_session()
    with st.sidebar:
        st.title("Pipeline de corpus")
        st.radio("Étapes", NAV_PAGES, key="nav")
        st.text_input("Racine de sortie", key="stage_root")
        st.caption("Chaque étape écrit dans un sous-dossier nommé. Les sorties existantes "
                   "ne sont pas déplacées.")
        with st.expander("Entrées suggérées"):
            st.caption("Pré-remplies depuis la racine de sortie ; ces valeurs ne servent "
                       "qu'aux runs de la session courante.")
            for key, label in SIDEBAR_PATH_INPUTS:
                st.text_input(label, key=key)
    PAGES[st.session_state["nav"]]()


if __name__ == "__main__":
    main()