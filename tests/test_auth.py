import pytest

from kanun_mitra.auth.passwords import hash_password, validate_password, verify_password


def test_hash_and_verify():
    h = hash_password("correct horse")
    assert h.startswith("$2") and "correct" not in h
    assert verify_password("correct horse", h)
    assert not verify_password("wrong horse", h)


def test_unknown_user_check_returns_false():
    assert verify_password("anything", None) is False


@pytest.mark.parametrize("bad", ["short", "x" * 73])
def test_password_policy(bad):
    with pytest.raises(ValueError):
        validate_password(bad)
