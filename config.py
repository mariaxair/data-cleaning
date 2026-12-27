"""Central configuration for the corpus processing pipeline."""

import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv
from corpus_pipeline.settings import TrainingSettings, env_bool


# Load this project's .env without overriding variables already set by the shell.
load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env", override=False)


@dataclass(frozen=True)
class ProviderProfile:
    """Defaults and credential location for one OCR provider."""

    id: str
    label: str
    api_key_env: str
    base_url: str = ""
    model: str = ""
    requires_base_url: bool = False
    notes: str = ""


# Provider catalogue. Adding a provider means adding one entry here plus one
# adapter module registered in corpus_pipeline/ocr/registry.py.
# Loopback hosts ignore an API key, but the OpenAI-compatible client refuses an
# empty one: a keyless endpoint on one of these hosts gets a placeholder instead
# of a real secret (see effective_api_key).
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "0.0.0.0"}

PROVIDER_PROFILES: dict[str, ProviderProfile] = {
    "basalt": ProviderProfile(
        id="basalt",
        label="Basalt (local OpenAI-compatible)",
        api_key_env="BASALT_API_KEY",
        base_url="http://127.0.0.1:8080/v1",
        model="qwen4",
        notes="Local Basalt runtime; keyless loopback endpoint (qwen4: text+image+video input).",
    ),
    "openai_compatible": ProviderProfile(
        id="openai_compatible",
        label="Other OpenAI-compatible",
        api_key_env="OCR_API_KEY",
        notes="Set a base URL and model; the key is read from OCR_API_KEY.",
    ),
}

DEFAULT_PROVIDER = "basalt"


def provider_profile(name: str) -> ProviderProfile:
    """Return the profile for a provider id, with a helpful error if unknown."""
    key = (name or "").strip().lower()
    try:
        return PROVIDER_PROFILES[key]
    except KeyError:
        choices = ", ".join(sorted(PROVIDER_PROFILES))
        raise ValueError(f"Unknown OCR provider '{name}'. Available providers: {choices}.") from None


def provider_choices() -> list[tuple[str, str]]:
    """Return (label, id) pairs for GUI dropdowns."""
    return [(profile.label, profile.id) for profile in PROVIDER_PROFILES.values()]


# Paths and language hints
INPUT_DIR = Path("data/in")
OUTPUT_DIR = Path("data/ocr-out")
SUPPORTED_LANGUAGES = ["ar", "fr", "en"]
PAGE_MARKER_TEMPLATE = "\n\n--- Page {page} ---\n\n"
INCLUDE_PAGE_MARKERS = True

# Per-page PDF routing thresholds
MIN_EXTRACTED_CHARS = 80
MIN_VALID_CHAR_RATIO = 0.85
FULL_PAGE_IMAGE_RATIO = 0.65
PDF_RENDER_DPI = 220

# OCR provider settings. Keys live in .env, one variable per provider; the
# active provider's variable is resolved by PipelineConfig.effective_api_key().
# An empty base URL or model falls back to the provider profile above.
OCR_PROVIDER = DEFAULT_PROVIDER
OCR_API_KEY = ""
OCR_BASE_URL = ""
OCR_MODEL = ""
OCR_TIMEOUT_S = 60
OCR_MAX_RETRIES = 3
OCR_RETRY_BASE_S = 1.0
OCR_TEST_CONNECTION_ON_STARTUP = False


def _env_int(name: str, default: int) -> int:
    """Read a non-negative integer, where zero means unlimited for concurrency."""
    try:
        value = int(os.environ.get(name, "").strip() or default)
        return value if value >= 0 else default
    except ValueError:
        return default


# Bounded parallelism. Files and pages run concurrently, while simultaneous OCR
# calls are capped globally so a batch cannot overwhelm the provider. Raise these
# for more throughput, lower them if the provider rate-limits the account.
# Any value set to 0 removes that cap: all files, all candidate pages, or all
# provider calls start at once. Zero can exhaust memory or trigger rate limits.
FILE_CONCURRENCY = _env_int("FILE_CONCURRENCY", 4)
PAGE_CONCURRENCY = _env_int("PAGE_CONCURRENCY", 4)
OCR_CONCURRENCY = _env_int("OCR_CONCURRENCY", 4)

# Persistent cache and file completion manifest
CACHE_DB = Path("data/pipeline.sqlite3")
LOG_LEVEL = "INFO"


@dataclass
class PipelineConfig(TrainingSettings):
    """Runtime settings, including session-only GUI overrides."""

    input_dir: Path = INPUT_DIR
    output_dir: Path = OUTPUT_DIR
    languages: list[str] = field(default_factory=lambda: list(SUPPORTED_LANGUAGES))
    page_marker_template: str = PAGE_MARKER_TEMPLATE
    include_page_markers: bool = INCLUDE_PAGE_MARKERS
    min_extracted_chars: int = MIN_EXTRACTED_CHARS
    min_valid_char_ratio: float = MIN_VALID_CHAR_RATIO
    full_page_image_ratio: float = FULL_PAGE_IMAGE_RATIO
    render_dpi: int = PDF_RENDER_DPI
    ocr_provider: str = OCR_PROVIDER
    ocr_api_key: str = field(default=OCR_API_KEY, repr=False)
    session_api_key_override: bool = False
    ocr_base_url: str = OCR_BASE_URL
    ocr_model: str = OCR_MODEL
    ocr_timeout_s: int = OCR_TIMEOUT_S
    ocr_max_retries: int = OCR_MAX_RETRIES
    ocr_retry_base_s: float = OCR_RETRY_BASE_S
    file_concurrency: int = FILE_CONCURRENCY
    page_concurrency: int = PAGE_CONCURRENCY
    ocr_concurrency: int = OCR_CONCURRENCY
    cache_db: Path = CACHE_DB

    # Per-document benchmarking is on by default because reference-free metrics
    # are cheap. Reference-based accuracy activates only when a reference text
    # is found; nothing is uploaded or sent to a provider.
    benchmark_enabled: bool = field(default_factory=lambda: env_bool("BENCHMARK_ENABLED", default=True))
    benchmark_dir: Path | None = field(default_factory=lambda: (
        Path(os.environ["BENCHMARK_DIR"]) if os.environ.get("BENCHMARK_DIR") else None))
    benchmark_reference_dir: Path = field(default_factory=lambda: Path(
        os.getenv("BENCHMARK_REFERENCE_DIR", "data/reference")))
    benchmark_max_eval_chars: int = field(default_factory=lambda: max(
        1000, _env_int("BENCHMARK_MAX_EVAL_CHARS", 100_000)))
    benchmark_strip_diacritics: bool = field(default_factory=lambda: env_bool(
        "BENCHMARK_STRIP_DIACRITICS", default=True))
    benchmark_unify_alef: bool = field(default_factory=lambda: env_bool(
        "BENCHMARK_UNIFY_ALEF", default=False))
    benchmark_unify_ya: bool = field(default_factory=lambda: env_bool(
        "BENCHMARK_UNIFY_YA", default=False))

    def __post_init__(self) -> None:
        # History and comparisons sit beside the output directory by default, so
        # a test or a GUI session with a temporary output folder stays self-contained.
        if self.benchmark_dir is None:
            self.benchmark_dir = self.output_dir.parent / "benchmarks"
        # Fill base URL and model from the provider profile unless overridden.
        # Unknown provider ids are left untouched so custom adapters keep working.
        profile = PROVIDER_PROFILES.get((self.ocr_provider or "").strip().lower())
        if profile:
            self.ocr_provider = profile.id
            if not self.ocr_base_url.strip():
                self.ocr_base_url = profile.base_url
            if not self.ocr_model.strip():
                self.ocr_model = profile.model

    @property
    def api_key_env(self) -> str:
        """Environment variable that holds this provider's API key."""
        profile = PROVIDER_PROFILES.get((self.ocr_provider or "").strip().lower())
        return profile.api_key_env if profile else "OCR_API_KEY"

    def effective_api_key(self) -> str:
        """Resolve the key: session override, provider env, config value, placeholder."""
        if self.session_api_key_override and self.ocr_api_key.strip():
            return self.ocr_api_key.strip()
        provider_key = os.environ.get(self.api_key_env, "").strip()
        if provider_key:
            return provider_key
        if self.ocr_api_key.strip():
            return self.ocr_api_key.strip()
        # Keyless loopback endpoint (Basalt, any local OpenAI-compatible server):
        # the placeholder is only used so the OpenAI-compatible client sends a
        # non-empty Bearer token; the server ignores it. Never fabricate one for
        # a remote base URL.
        try:
            host = urlparse(self.ocr_base_url or "").hostname
        except ValueError:
            host = None
        if host in LOCAL_HOSTS:
            return (self.ocr_provider or "").strip().lower() or "local"
        return ""
