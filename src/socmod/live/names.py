"""Team names: every source is mapped to the football-data.co.uk name (it keys the history).
Port of the Apps Script canon_(): alias table, exact match against known names, then a fuzzy match."""
from __future__ import annotations

import re
import unicodedata

ALIASES = {
 "real racing club de santander": "Santander",
 "racing santander": "Santander",
 "afc bournemouth": "Bournemouth",
 "bournemouth": "Bournemouth",
 "brighton and hove albion": "Brighton",
 "brighton": "Brighton",
 "manchester city": "Man City",
 "man city": "Man City",
 "manchester united": "Man United",
 "man utd": "Man United",
 "man united": "Man United",
 "newcastle united": "Newcastle",
 "nottingham forest": "Nott'm Forest",
 "nottm forest": "Nott'm Forest",
 "tottenham hotspur": "Tottenham",
 "tottenham": "Tottenham",
 "spurs": "Tottenham",
 "west ham united": "West Ham",
 "west ham": "West Ham",
 "wolverhampton wanderers": "Wolves",
 "wolverhampton": "Wolves",
 "wolves": "Wolves",
 "leeds united": "Leeds",
 "leicester city": "Leicester",
 "ipswich town": "Ipswich",
 "coventry city": "Coventry",
 "hull city": "Hull",
 "luton town": "Luton",
 "sheffield united": "Sheffield United",
 "sheffield utd": "Sheffield United",
 "norwich city": "Norwich",
 "west bromwich albion": "West Brom",
 "stoke city": "Stoke",
 "swansea city": "Swansea",
 "cardiff city": "Cardiff",
 "sunderland afc": "Sunderland",
 "middlesbrough": "Middlesbrough",
 "watford": "Watford",
 "queens park rangers": "QPR",
 "blackburn rovers": "Blackburn",
 "derby county": "Derby",
 "preston north end": "Preston",
 "birmingham city": "Birmingham",
 "wrexham afc": "Wrexham",
 "bayern munich": "Bayern Munich",
 "bayern munchen": "Bayern Munich",
 "fc bayern munchen": "Bayern Munich",
 "borussia dortmund": "Dortmund",
 "dortmund": "Dortmund",
 "eintracht frankfurt": "Ein Frankfurt",
 "fc cologne": "FC Koln",
 "fc koln": "FC Koln",
 "1 fc koln": "FC Koln",
 "koln": "FC Koln",
 "cologne": "FC Koln",
 "bayer leverkusen": "Leverkusen",
 "bayer 04 leverkusen": "Leverkusen",
 "borussia monchengladbach": "M'gladbach",
 "borussia m gladbach": "M'gladbach",
 "monchengladbach": "M'gladbach",
 "gladbach": "M'gladbach",
 "rasenballsport leipzig": "RB Leipzig",
 "rb leipzig": "RB Leipzig",
 "vfb stuttgart": "Stuttgart",
 "union berlin": "Union Berlin",
 "1 fc union berlin": "Union Berlin",
 "werder bremen": "Werder Bremen",
 "sv werder bremen": "Werder Bremen",
 "vfl wolfsburg": "Wolfsburg",
 "tsg hoffenheim": "Hoffenheim",
 "tsg 1899 hoffenheim": "Hoffenheim",
 "hoffenheim": "Hoffenheim",
 "sc freiburg": "Freiburg",
 "fc augsburg": "Augsburg",
 "mainz": "Mainz",
 "mainz 05": "Mainz",
 "1 fsv mainz 05": "Mainz",
 "fsv mainz 05": "Mainz",
 "hamburg sv": "Hamburg",
 "hamburger sv": "Hamburg",
 "hamburg": "Hamburg",
 "fc heidenheim": "Heidenheim",
 "1 fc heidenheim 1846": "Heidenheim",
 "heidenheim": "Heidenheim",
 "fc st pauli": "St Pauli",
 "st pauli": "St Pauli",
 "holstein kiel": "Holstein Kiel",
 "vfl bochum": "Bochum",
 "sv elversberg": "Elversberg",
 "sc paderborn 07": "Paderborn",
 "sc paderborn": "Paderborn",
 "schalke 04": "Schalke 04",
 "fc schalke 04": "Schalke 04",
 "darmstadt": "Darmstadt",
 "sv darmstadt 98": "Darmstadt",
 "hertha berlin": "Hertha",
 "hertha bsc": "Hertha",
 "hannover 96": "Hannover",
 "fortuna dusseldorf": "Fortuna Dusseldorf",
 "karlsruher sc": "Karlsruhe",
 "1 fc nurnberg": "Nurnberg",
 "nurnberg": "Nurnberg",
 "1 fc kaiserslautern": "Kaiserslautern",
 "internazionale": "Inter",
 "inter milan": "Inter",
 "inter": "Inter",
 "ac milan": "Milan",
 "milan": "Milan",
 "as roma": "Roma",
 "roma": "Roma",
 "ssc napoli": "Napoli",
 "napoli": "Napoli",
 "hellas verona": "Verona",
 "verona": "Verona",
 "parma calcio 1913": "Parma",
 "parma": "Parma",
 "atalanta bc": "Atalanta",
 "bologna fc 1909": "Bologna",
 "ss lazio": "Lazio",
 "acf fiorentina": "Fiorentina",
 "genoa cfc": "Genoa",
 "torino fc": "Torino",
 "udinese calcio": "Udinese",
 "us lecce": "Lecce",
 "cagliari calcio": "Cagliari",
 "como 1907": "Como",
 "us cremonese": "Cremonese",
 "pisa sc": "Pisa",
 "ac pisa 1909": "Pisa",
 "us sassuolo": "Sassuolo",
 "venezia fc": "Venezia",
 "ac monza": "Monza",
 "frosinone calcio": "Frosinone",
 "empoli fc": "Empoli",
 "us salernitana": "Salernitana",
 "spezia calcio": "Spezia",
 "palermo fc": "Palermo",
 "paris saint germain": "Paris SG",
 "paris saint-germain": "Paris SG",
 "psg": "Paris SG",
 "paris sg": "Paris SG",
 "paris fc": "Paris FC",
 "olympique lyonnais": "Lyon",
 "lyon": "Lyon",
 "olympique de marseille": "Marseille",
 "marseille": "Marseille",
 "stade rennais": "Rennes",
 "rennes": "Rennes",
 "stade brestois 29": "Brest",
 "brest": "Brest",
 "as monaco": "Monaco",
 "ogc nice": "Nice",
 "le havre ac": "Le Havre",
 "aj auxerre": "Auxerre",
 "as saint etienne": "St Etienne",
 "saint etienne": "St Etienne",
 "rc lens": "Lens",
 "losc lille": "Lille",
 "lille osc": "Lille",
 "toulouse fc": "Toulouse",
 "rc strasbourg alsace": "Strasbourg",
 "rc strasbourg": "Strasbourg",
 "fc nantes": "Nantes",
 "angers sco": "Angers",
 "fc lorient": "Lorient",
 "fc metz": "Metz",
 "le mans fc": "Le Mans",
 "estac troyes": "Troyes",
 "es troyes ac": "Troyes",
 "stade de reims": "Reims",
 "montpellier hsc": "Montpellier",
 "clermont foot": "Clermont",
 "athletic club": "Ath Bilbao",
 "athletic bilbao": "Ath Bilbao",
 "atletico madrid": "Ath Madrid",
 "atletico de madrid": "Ath Madrid",
 "club atletico de madrid": "Ath Madrid",
 "real betis": "Betis",
 "real betis balompie": "Betis",
 "celta vigo": "Celta",
 "rc celta": "Celta",
 "celta de vigo": "Celta",
 "espanyol": "Espanol",
 "rcd espanyol": "Espanol",
 "espanyol barcelona": "Espanol",
 "real sociedad": "Sociedad",
 "rayo vallecano": "Vallecano",
 "real valladolid": "Valladolid",
 "real oviedo": "Oviedo",
 "deportivo la coruna": "La Coruna",
 "deportivo": "La Coruna",
 "rc deportivo": "La Coruna",
 "racing santander": "Santander",
 "real racing club": "Santander",
 "racing de santander": "Santander",
 "leganes": "Leganes",
 "cd leganes": "Leganes",
 "malaga": "Malaga",
 "malaga cf": "Malaga",
 "alaves": "Alaves",
 "deportivo alaves": "Alaves",
 "ca osasuna": "Osasuna",
 "osasuna": "Osasuna",
 "getafe cf": "Getafe",
 "girona fc": "Girona",
 "rcd mallorca": "Mallorca",
 "mallorca": "Mallorca",
 "ud las palmas": "Las Palmas",
 "las palmas": "Las Palmas",
 "levante ud": "Levante",
 "elche cf": "Elche",
 "sevilla fc": "Sevilla",
 "valencia cf": "Valencia",
 "villarreal cf": "Villarreal",
 "fc barcelona": "Barcelona",
 "barcelona": "Barcelona",
 "real madrid": "Real Madrid",
 "cadiz cf": "Cadiz",
 "granada cf": "Granada",
 "ud almeria": "Almeria",
 "sporting gijon": "Sp Gijon",
 "real zaragoza": "Zaragoza"
}

STOP = set(["fc", "cf", "afc", "sc", "ac", "as", "ss", "us", "ssc", "calcio", "club", "cd", "ud", "rcd", "sd", "ca", "vfb", "vfl", "tsg", "sv", "fsv", "bsc", "ogc", "rc", "losc", "aj", "sco", "hsc", "estac", "bc", "1", "04", "05", "07", "96", "98", "1846", "1899", "1907", "1909", "1913", "29", "de", "balompie"])
WEAK = set(["real", "united", "city", "town", "athletic", "ath", "sporting", "racing", "stade", "olympique", "borussia", "eintracht", "inter", "dynamo", "olympic", "paris", "west", "man", "manchester", "atletico", "deportivo", "union", "werder", "hellas", "st", "saint", "le", "la"])


def norm(s: str) -> str:
    s = unicodedata.normalize("NFD", str(s or ""))
    s = "".join(c for c in s if unicodedata.category(c) != "Mn").lower().replace("&", " and ")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s)).strip()


def _tokens(s):
    return [t for t in norm(s).split(" ") if t and t not in STOP]


UNMATCHED: set = set()


def canon(name: str, known=None, extra: dict | None = None) -> str:
    """Map a source team name to the football-data name. `known` = football-data names in that league."""
    if not name:
        return ""
    n = norm(name)
    if extra and n in extra:
        return extra[n]
    if known:
        for k in known:
            if norm(k) == n:
                return k
    if n in ALIASES:
        return ALIASES[n]
    if not known:
        return name
    tk, best, bs = _tokens(name), None, 0.0
    for k in known:
        kt, s = _tokens(k), 0.0
        for a in tk:
            for b in kt:
                w = 0.25 if (a in WEAK or b in WEAK) else 1.0
                if a == b:
                    s += w
                elif len(a) >= 4 and len(b) >= 4 and (a.startswith(b) or b.startswith(a)):
                    s += 0.8 * w
                elif len(a) >= 5 and a[:5] == b[:5]:
                    s += 0.6 * w
        s /= max(1, max(len(tk), len(kt)))
        if s > bs:
            bs, best = s, k
    if bs >= 0.55:
        return best
    UNMATCHED.add(name)
    return name
