"""Generated names: a founder's name from its lineage id, descendants numbered by descent."""
_SYLLABLES = ("ka", "ro", "mi", "tu", "zen", "la", "bo", "shi", "gra", "vel", "nu", "or",
              "dak", "pi", "sel", "tor")
_ROMAN = ((1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"),
          (50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I"))


def founder_name(lineage):
    """Deterministic in the lineage id; two or three syllables."""
    h = (lineage * 2654435761) & 0xFFFFFFFF
    count = 2 + (h & 1)
    h >>= 1
    parts = []
    for _ in range(count):
        parts.append(_SYLLABLES[h & 15])
        h >>= 4
    return "".join(parts).capitalize()


def roman(n):
    """Roman numerals for 1..3999, plain digits otherwise."""
    if not 1 <= n <= 3999:
        return str(n)
    out = []
    for value, letters in _ROMAN:
        while n >= value:
            out.append(letters)
            n -= value
    return "".join(out)


def creature_name(c):
    return f"{founder_name(c.lineage)} {roman(c.descent + 1)}"
