"""The on-disk Metal translation cache keys on the inline-policy overrides.

Breakage this prevents: a run with WOOF_INLINE_POLICY / WOOF_KEEP_CALL /
WOOF_INLINE_NOINLINE set reading the translation a default run stored (or the
reverse), so the MSL it builds is not the policy it asked for.  With none set
the key is the one it always was, so existing caches stay valid and the
default words are untouched.  Host only: no Metal device, no clang.
"""
import hashlib

import pytest

from woof.backend import translate as T


@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    monkeypatch.setenv(T.TRANSLATION_DIR_ENV, str(tmp_path))
    for name in T.INLINE_ENV:
        monkeypatch.delenv(name, raising=False)
    return tmp_path


ARGS = ("// text\n", "unit", False, False, "// source\n", (), "soft", ())


def _stored(directory):
    return sorted(p.name for p in directory.glob("*.pickle"))


def test_no_override_keeps_the_key_it_always_had(cache_dir):
    text, unit, contract, retain, source, defines, f64, names = ARGS
    expected = hashlib.sha256("\0".join((
        T.translator_digest(), unit, str(bool(contract)), str(bool(retain)), f64,
        repr(sorted(T._integer_macros(source, defines).items())), text)).encode()).hexdigest()
    cached, store = T._translation_cache(*ARGS)
    assert cached is None
    store(T.TranslatedUnit(msl="default"))
    assert _stored(cache_dir) == [f"{expected}.pickle"]


@pytest.mark.parametrize("name,value", [("WOOF_INLINE_POLICY", "size"), ("WOOF_KEEP_CALL", "f"),
                                        ("WOOF_INLINE_NOINLINE", "1")])
def test_an_override_is_its_own_key(cache_dir, monkeypatch, name, value):
    _, store = T._translation_cache(*ARGS)
    store(T.TranslatedUnit(msl="default"))
    monkeypatch.setenv(name, value)
    cached, store = T._translation_cache(*ARGS)
    assert cached is None                       # not the default run's translation
    store(T.TranslatedUnit(msl=f"{name}={value}"))
    assert T._translation_cache(*ARGS)[0].msl == f"{name}={value}"
    monkeypatch.delenv(name)
    assert T._translation_cache(*ARGS)[0].msl == "default"
    assert len(_stored(cache_dir)) == 2


def test_an_empty_override_is_no_override(cache_dir, monkeypatch):
    monkeypatch.setenv("WOOF_INLINE_POLICY", "")
    assert T.inline_overrides() == ()


def test_overrides_key_as_the_rewriter_reads_them(cache_dir, monkeypatch):
    monkeypatch.setenv("WOOF_INLINE_NOINLINE", "true")      # the rewriter honours only 0 and 1
    assert T.inline_overrides() == ()
    monkeypatch.setenv("WOOF_KEEP_CALL", "g,f,,g")
    a = T.inline_overrides()
    monkeypatch.setenv("WOOF_KEEP_CALL", "f,g")
    assert T.inline_overrides() == a == (("WOOF_KEEP_CALL", "f,g"),)
