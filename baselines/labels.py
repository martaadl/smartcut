"""Catalogue rules and multilingual attribute names for the team baselines."""

from __future__ import annotations

import re
import unicodedata

# group -> (catalogue families accepted, query keywords in the 7 languages + common English)
GROUPS: dict[str, tuple[set[str], set[str]]] = {
    "trousers": (
        {"TROUSERS", "BABY TROUSERS", "LEGGINGS", "BABY LEGGINGS"},
        {
            "TROUSERS",
            "TROUSER",
            "PANTS",
            "JEANS",
            "JEAN",
            "JOGGERS",
            "HOSE",
            "JEANSHOSE",
            "PANTALON",
            "PANTALONES",
            "PANTALONS",
            "VAQUEROS",
            "CALCA",
            "CALCAS",
            "PANTALONI",
            "PANTOLON",
            "KOT",
            "LEGGINGS",
            "CHINO",
            "CHINOS",
        },
    ),
    "dress": (
        {"DRESS", "BABY DRESS"},
        {
            "DRESS",
            "DRESSES",
            "KLEID",
            "KLEIDER",
            "ROBE",
            "ROBES",
            "VESTIDO",
            "VESTIDOS",
            "VESTITO",
            "VESTITI",
            "ABITO",
            "ELBISE",
        },
    ),
    "tshirt": (
        {"T-SHIRT", "BABY T-SHIRT", "TOPS AND OTHERS"},
        {"TSHIRT", "TSHIRTS", "CAMISETA", "CAMISETAS", "MAGLIETTA", "MAGLIETTE", "TISORT"},
    ),
    "shirt": (
        {"SHIRT", "OVERSHIRT", "BABY SHIRT"},
        {"SHIRT", "SHIRTS", "HEMD", "BLUSE", "CHEMISE", "CAMISA", "CAMICIA", "GOMLEK", "OVERSHIRT"},
    ),
    "sweater": (
        {"SWEATER", "BABY SWEATER", "CARDIGAN", "BABY CARDIGAN"},
        {
            "SWEATER",
            "JUMPER",
            "PULLOVER",
            "PULL",
            "JERSEY",
            "MAGLIONE",
            "SUETER",
            "CAMISOLA",
            "KAZAK",
            "HIRKA",
            "CARDIGAN",
            "STRICKJACKE",
            "PUNTO",
        },
    ),
    "skirt": (
        {"SKIRT", "BABY SKIRT"},
        {
            "SKIRT",
            "SKIRTS",
            "ROCK",
            "JUPE",
            "JUPES",
            "FALDA",
            "FALDAS",
            "GONNA",
            "GONNE",
            "SAIA",
            "SAIAS",
            "ETEK",
        },
    ),
    "outerwear": (
        {"COAT", "WIND-JACKET", "TRENCH RAINCOAT", "ANORAK", "BABY JACKET/COAT", "BLAZER"},
        {
            "COAT",
            "JACKET",
            "MANTEL",
            "JACKE",
            "MANTEAU",
            "VESTE",
            "ABRIGO",
            "CHAQUETA",
            "CAZADORA",
            "CAPPOTTO",
            "GIACCA",
            "GIUBBOTTO",
            "CASACO",
            "JAQUETA",
            "MONT",
            "CEKET",
            "KABAN",
            "TRENCH",
            "TRENCKOT",
            "PARKA",
            "BLAZER",
            "BOMBER",
        },
    ),
    "sandals": (
        {"SANDAL", "HEELED SANDAL", "FLAT SANDAL", "BEACH SANDAL"},
        {
            "SANDAL",
            "SANDALS",
            "SANDALEN",
            "SANDALE",
            "SANDALES",
            "SANDALIA",
            "SANDALIAS",
            "SANDALO",
            "SANDALI",
            "SANDALET",
        },
    ),
    "boots": (
        {"ANKLE BOOT", "BOOT", "HEELED ANKLE BOOT", "HEELED BOOT", "FLAT ANKLE BOOT"},
        {
            "BOOT",
            "BOOTS",
            "STIEFEL",
            "STIEFELETTEN",
            "BOTTES",
            "BOTTINES",
            "BOTAS",
            "BOTINES",
            "STIVALI",
            "STIVALETTI",
            "BOT",
            "CIZME",
        },
    ),
    "sneakers": (
        {"SPORT SHOES", "TRAINERS", "RUNNING SHOES", "HIGH TOPS"},
        {
            "SNEAKER",
            "SNEAKERS",
            "TRAINERS",
            "TURNSCHUHE",
            "BASKETS",
            "ZAPATILLAS",
            "TENIS",
            "DEPORTIVAS",
        },
    ),
    "bag": (
        {"HAND BAG-RUCKSACK"},
        {
            "BAG",
            "BAGS",
            "HANDBAG",
            "TASCHE",
            "SAC",
            "BOLSO",
            "BOLSA",
            "BORSA",
            "CANTA",
            "SHOPPER",
            "BACKPACK",
            "RUCKSACK",
            "MOCHILA",
            "ZAINO",
        },
    ),
    "swimwear": (
        {"SWIMSUIT", "BABY SWIMSUIT"},
        {"SWIMSUIT", "BIKINI", "BADEANZUG", "MAILLOT", "BANADOR", "COSTUME", "MAIO", "MAYO"},
    ),
    "perfume": (
        {"EAU DE PARFUM", "EAU DE TOILETTE"},
        {"PERFUME", "PARFUM", "PROFUMO", "FRAGRANCE", "COLOGNE", "PARFUME"},
    ),
}

_TSHIRT_PHRASE = re.compile(r"\bT[\s\-]?SHIRTS?\b")


def _tokens(text: str) -> set[str]:
    t = unicodedata.normalize("NFKD", text.upper())
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = t.replace("İ", "I").replace("İ", "I")
    t = _TSHIRT_PHRASE.sub(" TSHIRT ", t)
    return set(re.findall(r"[A-Z]+", t))


# --- colour ------------------------------------------------------------------
# base colour -> (substrings of the product `color` field, query words in 7 languages)
# Products whose colour is unknown/multicolour ("-", MULTICOLO, SEVERAL, STRIPES,
# COMBINED, prints) match no base colour and are left out of colour precision.
COLOURS: dict[str, tuple[list[str], set[str]]] = {
    "black": (
        ["BLACK", "NEGRO", "BLAC", "/BLA"],
        {
            "BLACK",
            "NEGRO",
            "NEGROS",
            "NEGRA",
            "NEGRAS",
            "SCHWARZ",
            "SCHWARZE",
            "SCHWARZEN",
            "SCHWARZER",
            "SCHWARZES",
            "NOIR",
            "NOIRE",
            "NOIRS",
            "NOIRES",
            "NERO",
            "NERA",
            "NERI",
            "NERE",
            "PRETO",
            "PRETA",
            "PRETOS",
            "PRETAS",
            "SIYAH",
        },
    ),
    "white": (
        ["WHITE", "WHIT", "ECRU", "ICE"],
        {
            "WHITE",
            "BLANCO",
            "BLANCA",
            "BLANCOS",
            "BLANCAS",
            "WEISS",
            "WEISSE",
            "WEISSES",
            "WEISSEN",
            "BLANC",
            "BLANCHE",
            "BLANCS",
            "BLANCHES",
            "BIANCO",
            "BIANCA",
            "BIANCHI",
            "BIANCHE",
            "BRANCO",
            "BRANCA",
            "BRANCOS",
            "BRANCAS",
            "BEYAZ",
            "ECRU",
            "CRUDO",
        },
    ),
    "brown": (
        [
            "BROWN",
            "LIGHT BRO",
            "CHOCOLATE",
            "TAN",
            "CAMEL",
            "BRUN",
            "TAUPE",
            "MINK",
            "COFFEE",
            "TOBACCO",
        ],
        {
            "BROWN",
            "MARRON",
            "MARRONE",
            "MARRONI",
            "MARROM",
            "BRAUN",
            "BRAUNE",
            "BRAUNER",
            "BRAUNEN",
            "KAHVERENGI",
            "CASTANHO",
            "CASTANHA",
            "CHOCOLATE",
            "CAMEL",
        },
    ),
    "blue": (
        ["BLUE", "NAVY", "INDIGO", "BLEU"],
        {
            "BLUE",
            "AZUL",
            "AZULES",
            "BLAU",
            "BLAUE",
            "BLAUEN",
            "BLAUER",
            "BLEU",
            "BLEUE",
            "BLEUS",
            "BLU",
            "AZZURRO",
            "AZZURRA",
            "MAVI",
            "NAVY",
            "MARINO",
            "MARINE",
            "LACIVERT",
            "INDIGO",
            "CELESTE",
        },
    ),
    "pink": (["PINK", "FUCHSIA", "ROSE"], {"PINK", "ROSA", "ROSE", "PEMBE", "FUCSIA", "FUCHSIA"}),
    "grey": (
        ["GREY", "GRAY", "ANTH", "ANTR", "CHARBON", "GRIS"],
        {
            "GREY",
            "GRAY",
            "GRIS",
            "GRAU",
            "GRAUE",
            "GRAUER",
            "GRIGIO",
            "GRIGIA",
            "GRIGI",
            "CINZA",
            "CINZENTO",
            "CINZENTA",
            "GRI",
            "ANTRACITE",
        },
    ),
    "green": (
        ["GREEN", "GREE", "KHAKI", "KHAK", "OLIVE"],
        {
            "GREEN",
            "VERDE",
            "VERDES",
            "GRUN",
            "GRUNE",
            "GRUNEN",
            "VERT",
            "VERTE",
            "VERTS",
            "YESIL",
            "KHAKI",
            "CAQUI",
            "KAKI",
            "OLIVE",
            "OLIVA",
        },
    ),
    "red": (
        ["RED", "BURGUNDY", "GARNET", "BORDEAUX"],
        {
            "RED",
            "ROJO",
            "ROJA",
            "ROJOS",
            "ROJAS",
            "ROT",
            "ROTE",
            "ROTES",
            "ROTEN",
            "ROUGE",
            "ROUGES",
            "ROSSO",
            "ROSSA",
            "ROSSI",
            "VERMELHO",
            "VERMELHA",
            "KIRMIZI",
            "BURGUNDY",
            "BORDEAUX",
            "BURDEOS",
            "GRANATE",
            "BORDO",
        },
    ),
    "yellow": (
        ["YELLOW", "MUSTARD"],
        {
            "YELLOW",
            "AMARILLO",
            "AMARILLA",
            "GELB",
            "GELBE",
            "GELBEN",
            "JAUNE",
            "GIALLO",
            "GIALLA",
            "AMARELO",
            "AMARELA",
            "SARI",
            "MOSTAZA",
            "MUSTARD",
        },
    ),
    "beige": (
        ["BEIGE", "SAND", "STONE", "NATURAL", "ECRU", "CAMEL"],
        {"BEIGE", "BEJE", "BEGE", "SAND", "CREMA", "CREAM", "CREME"},
    ),
    "orange": (["ORANGE"], {"ORANGE", "NARANJA", "ARANCIONE", "LARANJA", "TURUNCU"}),
    "gold": (
        ["GOLD"],
        {
            "GOLD",
            "GOLDEN",
            "DORADO",
            "DORADA",
            "DORE",
            "DOREE",
            "ORO",
            "DOURADO",
            "DOURADA",
            "GOLDENE",
            "ALTIN",
        },
    ),
    "silver": (
        ["SILVER", "SILV"],
        {
            "SILVER",
            "PLATA",
            "PLATEADO",
            "PLATEADA",
            "SILBER",
            "ARGENT",
            "ARGENTE",
            "ARGENTO",
            "PRATA",
            "PRATEADO",
            "GUMUS",
        },
    ),
}


def product_colours(colour_field: str) -> set[str]:
    c = (colour_field or "").upper()
    return {name for name, (subs, _) in COLOURS.items() if any(s in c for s in subs)}


def colour_masks(colour_fields, colour: str):
    """Returns (match, known): products of that colour / products with any recognised colour."""
    import numpy as np

    pcs = [product_colours(c) for c in colour_fields]
    return (
        np.array([colour in s for s in pcs], dtype=bool),
        np.array([bool(s) for s in pcs], dtype=bool),
    )


# value -> (product title keywords, query keywords)
MATERIAL = {
    "leather": (
        {"LEATHER"},
        {"LEATHER", "PIEL", "CUERO", "LEDER", "CUIR", "PELLE", "DERI", "COURO", "POLIPIEL"},
    ),
    "suede": ({"SUEDE"}, {"SUEDE", "ANTE", "WILDLEDER", "DAIM", "SCAMOSCIATO", "SUET", "CAMURCA"}),
    "denim": ({"DENIM"}, {"DENIM"}),
    "linen": ({"LINEN"}, {"LINEN", "LINO", "LEINEN", "LIN", "KETEN", "LINHO"}),
    "satin": ({"SATIN"}, {"SATIN", "SATEN", "SATINADO", "SATINADA", "SATINE", "SATINATO", "CETIM"}),
    "lace": ({"LACE"}, {"LACE", "ENCAJE", "SPITZE", "DENTELLE", "PIZZO", "DANTEL", "RENDA"}),
    "knit": ({"KNIT"}, {"KNIT", "PUNTO", "STRICK", "TRICOT", "TRIKO", "MAGLIA", "MALHA"}),
    "velvet": (
        {"VELVET"},
        {"VELVET", "TERCIOPELO", "SAMT", "VELOURS", "VELLUTO", "KADIFE", "VELUDO"},
    ),
    "wool": ({"WOOL"}, {"WOOL", "LANA", "WOLLE", "LAINE", "YUN"}),
    "cotton": (
        {"COTTON"},
        {"COTTON", "ALGODON", "BAUMWOLLE", "COTON", "COTONE", "PAMUK", "ALGODAO"},
    ),
}
LENGTH = {
    "mini": ({"MINI"}, {"MINI"}),
    "midi": ({"MIDI"}, {"MIDI"}),
    "long": (
        {"LONG", "MAXI"},
        {
            "LONG",
            "MAXI",
            "LARGO",
            "LARGA",
            "LANG",
            "LANGE",
            "LANGES",
            "LANGER",
            "LONGUE",
            "LUNGO",
            "LUNGA",
            "UZUN",
            "COMPRIDO",
            "COMPRIDA",
        },
    ),
}
FIT = {
    "wide": (
        {"WIDE", "PALAZZO"},
        {"WIDE", "ANCHO", "ANCHOS", "ANCHA", "WEIT", "WEITE", "AMPIO", "AMPIA", "PALAZZO", "BOL"},
    ),
    "slim": ({"SLIM", "SKINNY"}, {"SLIM", "SKINNY", "PITILLO", "AJUSTADO", "AJUSTADA", "DAR"}),
    "straight": (
        {"STRAIGHT"},
        {"STRAIGHT", "RECTO", "RECTA", "RECTOS", "GERADE", "DROIT", "DRITTO", "RETO", "DUZ"},
    ),
    "flare": (
        {"FLARE", "FLARED", "BOOTCUT"},
        {
            "FLARE",
            "FLARED",
            "BOOTCUT",
            "ACAMPANADO",
            "ACAMPANADOS",
            "CAMPANA",
            "EVASE",
            "SCHLAG",
            "ISPANYOL",
        },
    ),
    "baggy": (
        {"BAGGY", "OVERSIZE", "OVERSIZED", "RELAXED"},
        {"BAGGY", "OVERSIZE", "OVERSIZED", "HOLGADO", "HOLGADA"},
    ),
}
AUDIENCE_Q = {
    "WOMAN": {
        "WOMAN",
        "WOMEN",
        "MUJER",
        "DAMEN",
        "DAME",
        "FEMME",
        "DONNA",
        "KADIN",
        "MULHER",
        "LADIES",
        "SENORA",
    },
    "MAN": {
        "MAN",
        "MEN",
        "HOMBRE",
        "HERREN",
        "HERR",
        "HOMME",
        "UOMO",
        "ERKEK",
        "HOMEM",
        "CABALLERO",
    },
    "CHILDREN": {
        "KIDS",
        "KID",
        "NINO",
        "NINA",
        "NINOS",
        "NINAS",
        "KINDER",
        "ENFANT",
        "ENFANTS",
        "BAMBINO",
        "BAMBINA",
        "COCUK",
        "CRIANCA",
        "GIRL",
        "GIRLS",
        "BOY",
        "BOYS",
        "BABY",
        "BEBE",
        "JUVENIL",
    },
}
SLEEVE = re.compile(r"\b(LONG|SHORT)[\s\-]+SLEEVE[SD]?\b")
PCT = re.compile(r"(\d+)%\s*(LINEN|WOOL|COTTON)")


def product_labels(p):
    """attribute -> set of values known for this product (empty set = unknown)."""
    title = SLEEVE.sub(" ", (p.get("title") or "").upper())
    t = _tokens(title)
    out = {}
    mat = {v for v, (kw, _) in MATERIAL.items() if t & kw}
    for pct, fib in PCT.findall((p.get("composition") or "").upper()):
        if int(pct) >= 50:
            mat.add(fib.lower())
    out["material"] = mat
    out["length"] = {v for v, (kw, _) in LENGTH.items() if t & kw}
    out["fit"] = {v for v, (kw, _) in FIT.items() if t & kw}
    out["audience"] = {p["section"]} if p.get("section") in AUDIENCE_Q else set()
    return out
