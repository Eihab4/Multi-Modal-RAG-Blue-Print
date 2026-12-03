import pytest
from fakes import FakeEmbedder, TextOnlyEmbedder

from mmrag.core.errors import ConfigurationError
from mmrag.core.services import default_approach, require_multimodal


def test_require_multimodal_rejects_text_only_embedder() -> None:
    embedder = FakeEmbedder()
    assert require_multimodal(embedder) is embedder
    with pytest.raises(ConfigurationError, match=r"fake:text-embedder.*--approach hybrid"):
        require_multimodal(TextOnlyEmbedder())


def test_default_approach_follows_the_embedder() -> None:
    assert default_approach(FakeEmbedder()) == "combined"
    assert default_approach(TextOnlyEmbedder()) == "hybrid"
