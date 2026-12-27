"""Name data and culture-aware name matching.

Naive string comparison treats "Muhammed Sani" vs "SANI MOHAMMAD" as a poor match and
locks out honest people. The matcher here ignores token order, folds common spelling
variants, and does not penalise a missing middle name.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher
from functools import lru_cache

FIRST = {
    "north": ["Muhammad", "Aisha", "Abubakar", "Fatima", "Usman", "Zainab", "Ibrahim", "Hauwa", "Sani", "Maryam",
              "Yusuf", "Halima", "Aliyu", "Khadija", "Umar", "Amina", "Kabiru", "Rakiya", "Bashir", "Hadiza"],
    "yoruba": ["Oluwaseun", "Ayodele", "Temitope", "Babatunde", "Folake", "Adebayo", "Yetunde", "Olumide", "Bukola",
               "Kehinde", "Taiwo", "Damilola", "Segun", "Ronke", "Tunde", "Abiodun", "Funmilayo", "Kayode"],
    "igbo": ["Chinedu", "Ngozi", "Emeka", "Chioma", "Obinna", "Adaeze", "Ikechukwu", "Nkechi", "Uchenna", "Ifeoma",
             "Kelechi", "Amaka", "Chukwudi", "Oluchi", "Nnamdi", "Ebere", "Somtochukwu", "Chiamaka"],
    "southsouth": ["Ekaette", "Osagie", "Efe", "Aniekan", "Ebiere", "Osaze", "Idara", "Tamuno", "Ini", "Oghenekaro",
                   "Itohan", "Preye", "Edidiong", "Omotejohwo"],
}
LAST = {
    "north": ["Bello", "Musa", "Abdullahi", "Garba", "Lawal", "Danjuma", "Suleiman", "Shehu", "Idris", "Yakubu",
              "Mohammed", "Haruna", "Adamu", "Tanko", "Ismail", "Gambo", "Dauda", "Zubairu"],
    "yoruba": ["Adeyemi", "Ogunleye", "Balogun", "Akinwale", "Oyelaran", "Adewale", "Ojo", "Fashola", "Olatunji",
               "Ajayi", "Bankole", "Oladipo", "Afolabi", "Adeleke", "Ogundipe", "Salami"],
    "igbo": ["Okafor", "Eze", "Nwosu", "Okonkwo", "Obi", "Nwachukwu", "Onyeka", "Umeh", "Anyanwu", "Igwe", "Okoro",
             "Chukwu", "Nnadi", "Ibe", "Ezeudu", "Madu"],
    "southsouth": ["Etim", "Osaro", "Briggs", "Effiong", "Igbinedion", "Akpan", "Ovie", "Dokubo", "Edet", "Omoregie",
                   "Bassey", "Ekong", "Amadi", "Tonye"],
}
ENGLISH_FIRST = ["Blessing", "John", "Grace", "Emmanuel", "Joy", "David", "Mary", "Samuel", "Esther", "Daniel",
                 "Peter", "Ruth", "Victor", "Faith", "Michael", "Peace"]

# Spellings of the same name that official records mix freely.
VARIANTS = {
    "muhammad": ["mohammed", "muhammed", "mohammad", "mohamed"],
    "aisha": ["aishat", "ayesha", "aishatu"],
    "fatima": ["fatimah", "fatimat"],
    "usman": ["othman", "uthman"],
    "yusuf": ["yusuph", "yusufu"],
    "ibrahim": ["ibraheem"],
    "zainab": ["zaynab", "zainabu"],
    "khadija": ["khadijat", "hadiza"],
    "abubakar": ["abubakr", "aboubakar"],
    "suleiman": ["sulaiman", "sulaimon"],
    "abdullahi": ["abdulahi", "abdallah"],
    "oluwaseun": ["seun"], "temitope": ["temi", "tope"], "babatunde": ["tunde"], "damilola": ["dami"],
    "oluwadamilola": ["damilola"], "funmilayo": ["funmi"], "olumide": ["mide"],
    "chinedu": ["nedu"], "chioma": ["chi"], "ikechukwu": ["ike", "iyke"], "uchenna": ["uche"],
    "chukwudi": ["chudi"], "somtochukwu": ["somto"], "chiamaka": ["amaka"], "nkechi": ["nkechinyere"],
    "oghenekaro": ["karo"], "edidiong": ["didi"],
}
_CANON = {v: k for k, vs in VARIANTS.items() for v in vs}

_GROUP_OF: dict[str, str] = {}
for _pool in (FIRST, LAST):
    for _g, _names in _pool.items():
        for _n in _names:
            _GROUP_OF[_n.lower()] = _g
for _k, _vs in VARIANTS.items():
    for _v in _vs:
        if _k in _GROUP_OF:
            _GROUP_OF.setdefault(_v, _GROUP_OF[_k])


def tokens(name: str) -> list[str]:
    return [t for t in re.split(r"[^a-z]+", name.lower()) if t]


def canonical(token: str) -> str:
    return _CANON.get(token, token)


@lru_cache(maxsize=200_000)
def _ratio(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def naive_name_similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


def name_similarity(a: str, b: str) -> float:
    """Order-free, variant-aware similarity in [0, 1], averaged over the shorter name's tokens."""
    ta, tb = [canonical(t) for t in tokens(a)], [canonical(t) for t in tokens(b)]
    if not ta or not tb:
        return 0.0
    short, long_ = (ta, tb) if len(ta) <= len(tb) else (tb, list(ta))
    remaining, total = list(long_), 0.0
    for t in short:
        best = max(remaining, key=lambda r: _ratio(t, r))
        total += _ratio(t, best)
        remaining.remove(best)
    return total / len(short)


def email_name_similarity(email: str, full_name: str) -> float:
    """How strongly an email handle echoes any part of the holder's name. Says nothing about ethnicity."""
    local = re.sub(r"[^a-z]", "", email.split("@")[0].lower())
    if not local:
        return 0.0
    best = 0.0
    for t in tokens(full_name):
        for form in {t, canonical(t), *VARIANTS.get(canonical(t), [])}:
            if len(form) >= 3 and form in local:
                return 1.0
            m = SequenceMatcher(None, form, local).find_longest_match()
            best = max(best, m.size / len(form))
    return best


def surname(full_name: str) -> str:
    """Last token in canonical spelling. Compared between accounts, never interpreted."""
    t = tokens(full_name)
    return canonical(t[-1]) if t else ""


def infer_group(text: str) -> str | None:
    """Name-list lookup of cultural group. Used ONLY for the fairness audit and one ablation."""
    text = text.split("@")[0]
    for t in tokens(text):
        if t in _GROUP_OF:
            return _GROUP_OF[t]
    return None
