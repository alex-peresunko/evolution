import random
from types import SimpleNamespace

from evolution.sim.names import creature_name, founder_name, roman


def test_founder_name_is_deterministic_and_capitalized():
    assert founder_name(7) == founder_name(7)
    for lineage in range(1, 201):
        name = founder_name(lineage)
        assert name.isalpha()
        assert name[0].isupper() and name[1:].islower()
        assert 4 <= len(name) <= 9


def test_founder_names_are_mostly_distinct():
    assert len({founder_name(lineage) for lineage in range(1, 201)}) >= 100


def test_roman_numerals():
    assert roman(1) == "I"
    assert roman(4) == "IV"
    assert roman(9) == "IX"
    assert roman(14) == "XIV"
    assert roman(40) == "XL"
    assert roman(1994) == "MCMXCIV"
    assert roman(3999) == "MMMCMXCIX"
    assert roman(0) == "0"
    assert roman(4000) == "4000"


def test_creature_name_numbers_by_descent():
    assert creature_name(SimpleNamespace(lineage=7, descent=0)) == f"{founder_name(7)} I"
    assert creature_name(SimpleNamespace(lineage=7, descent=3)).endswith(" IV")


def test_names_do_not_touch_the_random_stream():
    random.seed(1)
    a = random.random()
    random.seed(1)
    founder_name(123)
    creature_name(SimpleNamespace(lineage=5, descent=2))
    b = random.random()
    assert a == b
