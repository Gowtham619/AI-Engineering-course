from pathlib import Path

from mypy import api as mypy_api

from type_hints_solutions import Cache, chunk, embed_all, find, index_by, should_continue


def test_annotated_helpers():
    assert chunk([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]
    assert chunk("abcd", 3) == ["abc", "d"]
    assert index_by(["apple", "kiwi"], key=len) == {5: "apple", 4: "kiwi"}
    assert find([1, 4, 9], lambda n: n > 3) == 4
    assert find([1], lambda n: n > 3) is None


def test_should_continue():
    assert should_continue("tool_use") and not should_continue("end_turn")


def test_cache_loads_each_key_once():
    cache: Cache[str, int] = Cache(load=len)
    assert [cache.get("abc"), cache.get("abc"), cache.get("de")] == [3, 3, 2]
    assert cache.misses == 2


def test_embed_all_accepts_any_embedder():
    class LengthEmbedder:
        def embed(self, text: str) -> list[float]:
            return [float(len(text))]

    assert embed_all(LengthEmbedder(), ["a", "abc"]) == [[1.0], [3.0]]


def test_solutions_pass_strict_type_checking():
    stdout, _, status = mypy_api.run(
        [str(Path(__file__).parent / "type_hints_solutions.py"), "--strict", "--no-incremental"])
    assert status == 0, stdout
