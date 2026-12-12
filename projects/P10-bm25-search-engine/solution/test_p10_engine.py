import json
import threading
import urllib.error
import urllib.request

import pytest

from p10_engine import SearchEngine, analyze, evaluate_against_reference, serve, stem

DOCS = {"a": "Battery life of the Nova phone is long.", "b": "The life of a battery depends on use.",
        "c": "Nova phone NV-1234 warranty lasts two years.", "d": "Shipping is free."}


@pytest.fixture
def engine():
    e = SearchEngine()
    for d, t in DOCS.items():
        e.add(d, t)
    return e


def test_analysis_keeps_positions_and_codes():
    terms = analyze("The battery life of the NV-1234")
    assert ("battery", 1) in terms and ("life", 2) in terms and ("nv-1234", 5) in terms
    assert all(t not in ("the", "of") for t, _ in terms)
    assert stem("batteries") == "battery" and stem("glass") == "glass"


def test_phrase_queries_require_adjacency(engine):
    assert engine.phrase_docs("battery life") == {"a"}                      # b has the words, not the phrase
    assert {d for d, _ in engine.search('"battery life"')} == {"a"}
    assert {d for d, _ in engine.search("battery life")} == {"a", "b"}
    assert engine.phrase_docs("life of a battery") == {"b"}                 # stop-word gap respected
    assert engine.search('"no such phrase"') == []


def test_codes_match_whole(engine):
    assert engine.search("NV-1234")[0][0] == "c"


def test_update_and_delete(engine):
    engine.add("d", "Battery life tips for every phone.")
    assert "d" in {d for d, _ in engine.search("battery")} and len(engine) == 4
    assert engine.delete("d") and not engine.delete("d")
    assert "d" not in {d for d, _ in engine.search("battery")} and len(engine) == 3
    assert all("d" not in docs for docs in engine.postings.values())


def test_persistence(engine, tmp_path):
    engine.save(tmp_path / "index.json")
    loaded = SearchEngine.load(tmp_path / "index.json")
    assert loaded.search('"battery life"') == engine.search('"battery life"')
    assert loaded.search("nova phone", 3) == engine.search("nova phone", 3)


def test_http_api(engine):
    server = serve(engine, port=0)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        body = json.loads(urllib.request.urlopen(f"{base}/search?q=%22battery+life%22&k=5").read())
        assert [r["id"] for r in body["results"]] == ["a"] and body["results"][0]["title"].startswith("Battery")
        assert json.loads(urllib.request.urlopen(f"{base}/health").read())["documents"] == 4
        request = urllib.request.Request(f"{base}/documents", data=json.dumps({"id": "e", "text": "Battery life hacks"}).encode(),
                                         method="POST", headers={"Content-Type": "application/json"})
        assert urllib.request.urlopen(request).status == 201
        delete = urllib.request.Request(f"{base}/documents/e", method="DELETE")
        assert urllib.request.urlopen(delete).status == 200
        for path, code in (("/search", 400), ("/search?q=x&k=abc", 400), ("/nowhere", 404)):
            with pytest.raises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(base + path)
            assert error.value.code == code
    finally:
        server.shutdown()


def test_within_two_points_of_the_reference():
    result = evaluate_against_reference()
    assert abs(result["engine ndcg@10"] - result["reference ndcg@10"]) <= 0.02
