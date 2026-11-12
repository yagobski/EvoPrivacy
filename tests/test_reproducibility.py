import json
import pytest
from evoprivacy.llm import LLM
from analyze import lineage_metrics, holm

def test_cache_only_never_requires_model_or_inference(tmp_path, monkeypatch):
    llm = LLM("test", "/nonexistent", str(tmp_path / "cache.sqlite"))
    llm.db.execute("INSERT INTO c VALUES (?,?)", (llm._key("s", "u", 220), "answer"))
    llm.db.commit()
    monkeypatch.setenv("EVOPRIVACY_CACHE_ONLY", "1")
    assert llm.generate([("s", "u")]) == ["answer"]
    assert llm._model is None
    with pytest.raises(RuntimeError, match="uncached"):
        llm.generate([("s", "missing")])

def test_missing_generations_are_not_silently_analyzed():
    with pytest.raises(ValueError, match="Incomplete lineage"):
        lineage_metrics({0: [], 2: []}, "healthcare")

def test_holm_familywise_adjustment():
    assert holm([0.01, 0.04, 0.03]).tolist() == [0.03, 0.06, 0.06]
