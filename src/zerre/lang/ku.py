"""Northern Kurdish (Kurmancî), in the Latin alphabet, using eSpeak NG's ku voice."""

import re

from .base import Language


# Based on eSpeak NG's ku_rules / ph_kurdish and phone output on the public
# Multi-CAST Northern Kurdish narratives and FLEURS-Kobani sample. Keep this
# order stable once annotations or weights are published.
CONSONANTS = (
    "p", "pʰ", "b", "t", "d", "c", "ɟ", "k", "g", "q", "f", "v", "s", "z",
    "ʃ", "ʒ", "x", "h", "m", "n", "l", "ɾ", "r", "j", "w", "tʃ", "dʒ",
)
VOWELS = ("a", "ɛ", "e", "ɪ", "i", "o", "ʊ", "u", "ɵ", "eʊ", "eɪ", "y", "ɪː", "ʌ")

# Haig, Northern Kurdish (Kurmanjî), section 2.4: standard written cardinals.
# eSpeak's number table can disagree with its own word rules (4 vs. çar).
SMALL = (
    "sifir", "yek", "du", "sê", "çar", "pênc", "şeş", "heft", "heşt", "neh",
    "deh", "yanzdeh", "dwanzdeh", "sêzdeh", "çardeh", "panzdeh", "şanzdeh",
    "hevdeh", "hejdeh", "nozdeh",
)
TENS = ("", "", "bîst", "sî", "çil", "pêncî", "şêst", "heftê", "heştê", "nod")
PLAIN_INTEGER = re.compile(r"(?<![\w.,:/+−%‰’'-])[0-9]{1,6}(?![\w’'%‰]|[.,:/-][0-9])")
ARCHIVE_SPELLING = str.maketrans({"š": "ş", "Š": "Ş"})


def _cardinal(number):
    if number < 20:
        return SMALL[number]
    if number < 100:
        tens, rest = divmod(number, 10)
        head = TENS[tens]
    else:
        scale, name = (1000, "hezar") if number >= 1000 else (100, "sed")
        multiplier, rest = divmod(number, scale)
        head = name if multiplier == 1 else f"{_cardinal(multiplier)} {name}"
    return f"{head} û {_cardinal(rest)}" if rest else head


def _read_integer(match):
    digits = match.group()
    if len(digits) > 1 and digits.startswith("0"):
        return " ".join(SMALL[int(d)] for d in digits)
    return _cardinal(int(digits))


def normalize(text):
    """Unify š/ş and expand plain cardinals. Leave formatted numbers to ku."""
    text = text.translate(ARCHIVE_SPELLING)
    text = PLAIN_INTEGER.sub(_read_integer, text)
    return " ".join(text.replace("&", " û ").split())


LANGUAGE = Language(
    code="ku",
    name="Northern Kurdish (Kurmancî)",
    espeak_voice="ku",
    consonants=CONSONANTS,
    vowels=VOWELS,
    voiceless=frozenset(("p", "pʰ", "t", "c", "k", "q", "f", "s", "ʃ", "x", "h", "tʃ")),
    # The IPA and ASCII glyphs for the voiced velar stop identify the same
    # sound. Using 'g' also shares its token spelling with the Turkish pack.
    fallback={"ɡ": ("g",)},
    aligner_fallback={"g": "ɡ"},
    normalize=normalize,
    novel_sentences=(
        "Roj li pişt çiyan hilat.",
        "Zarok di hewşê de dilîzin.",
        "Di baxçeyê de sê dar hene.",
        "Te ev pirtûk li ku xwend?",
        "Sibê em ê biçin bajar.",
    ),
)
