from hashing_solutions import PromptCache, is_isomorphic, longest_consecutive, top_k_frequent


def test_longest_consecutive():
    assert longest_consecutive([100, 4, 200, 1, 3, 2]) == 4
    assert longest_consecutive([]) == 0
    assert longest_consecutive([5, 5, 6]) == 2


def test_top_k_frequent():
    words = "the cat the dog the cat a".split()
    assert top_k_frequent(words, 2) == ["the", "cat"]
    assert top_k_frequent(words, 10) == ["the", "cat", "a", "dog"]


def test_is_isomorphic():
    assert is_isomorphic("egg", "add")
    assert not is_isomorphic("foo", "bar")
    assert not is_isomorphic("ab", "aa")      # two letters cannot map to one
    assert not is_isomorphic("abc", "ab")


def test_prompt_cache_calls_the_model_once_per_distinct_request():
    calls = []

    def fake_model(system, prompt):
        calls.append((system, prompt))
        return f"reply {len(calls)}"

    cache = PromptCache(fake_model)
    assert cache.complete("be brief", "hi") == "reply 1"
    assert cache.complete("be brief", "hi") == "reply 1"       # served from cache
    assert cache.complete("be formal", "hi") == "reply 2"      # system prompt is part of the key
    assert (cache.hits, cache.misses) == (1, 2) and len(calls) == 2
    assert PromptCache.key("ab", "c") != PromptCache.key("a", "bc")
