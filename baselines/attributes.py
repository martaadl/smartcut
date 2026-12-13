"""Parse the requested attributes and derive weak labels from catalogue metadata."""

import re
import unicodedata

import numpy as np

from .labels import AUDIENCE_Q, COLOURS, FIT, GROUPS, LENGTH, MATERIAL, colour_masks

GATE = 0.8
LEVELS = {1: "category", 2: "cut / fit / length", 3: "material / pattern / detail", 4: "colour"}


def norm(text: str) -> str:
    t = unicodedata.normalize("NFKD", (text or "").upper().replace("İ", "I"))
    t = "".join(c for c in t if not unicodedata.combining(c))
    return " " + " ".join(re.findall(r"[A-Z0-9]+", t)) + " "


# value -> (level, product rule). Rule keys: fam (family set), title (regex on the normalised title),
# section, colour, label (attribute, value) from labels.product_labels.
VALUES: dict[str, tuple[int, dict]] = {}
for g, (fams, _) in GROUPS.items():
    VALUES[f"cat:{g}"] = (1, {"fam": fams})
VALUES["cat:blazer"] = (1, {"fam": {"BLAZER"}})
VALUES["cat:swimwear"] = (
    1,
    {"fam": {"SWIMSUIT", "BABY SWIMSUIT"}, "title": r" (SWIM|SWIMSUIT|SWIMMING|TRUNKS|BIKINI) "},
)
VALUES["cat:rug"] = (1, {"title": r" (RUG|RUGS|CARPET) "})
for a in AUDIENCE_Q:
    VALUES[f"aud:{a}"] = (1, {"section": a})
for v in LENGTH:
    VALUES[v] = (2, {"label": ("length", v)})
for v in FIT:
    VALUES[v] = (2, {"label": ("fit", v)})
VALUES.update(
    {
        "fitted": (2, {"title": r" (FITTED|BODYCON) "}),
        "balloon": (2, {"title": r" BALLOON "}),
        "double-breasted": (2, {"title": r" (DOUBLE BREASTED|CROSSOVER) "}),
        "short sleeve": (2, {"title": r" SHORT SLEEVES? "}),
        "full length": (2, {"title": r" (FULL LENGTH|FULL LENGHT) "}),
        "low rise": (2, {"title": r" LOW (RISE|WAIST) "}),
        "high rise": (2, {"title": r" HIGH (RISE|WAIST) "}),
    }
)
for v in MATERIAL:
    VALUES[v] = (3, {"label": ("material", v)})
VALUES["denim"] = (3, {"label": ("material", "denim"), "title": r" (JEANS?|DENIM) "})
VALUES.update(
    {
        "twill": (3, {"title": r" TWILL "}),
        "textured": (3, {"title": r" (TEXTURED|TEXTURE) "}),
        "alpaca": (3, {"title": r" ALPACA ", "comp": "ALPACA"}),
        "polka dot": (3, {"title": r" POLKA DOTS? "}),
        "ZW collection": (3, {"title": r" ZW "}),
    }
)
# added for the 100-query Gemini set (mapped from the query words only)
VALUES.update(
    {
        "cat:blouse": (1, {"fam": {"SHIRT", "TOPS AND OTHERS"}, "title": r" BLOUSE "}),
        "cat:top": (1, {"fam": {"TOPS AND OTHERS", "T-SHIRT"}, "title": r" TOP "}),
        "cat:bodysuit": (1, {"fam": {"BODYSUIT", "BABY BODY"}, "title": r" (BODYSUIT|BODY) "}),
        "cat:underwear": (1, {"fam": {"PANTY/UNDERPANT", "BABY PANTY/UNDERP.", "UNDERWEAR"}}),
        "cat:heels": (
            1,
            {"fam": {"HEELED SHOES", "HEELED SANDAL", "HEELED ANKLE BOOT", "HEELED BOOT"}},
        ),
        "cat:jumpsuit": (
            1,
            {
                "fam": {"OVERALL", "BABY OVERALL", "BABY ROMPER SUIT", "BIB OVERALL"},
                "title": r" (JUMPSUIT|ROMPER|DUNGAREES?) ",
            },
        ),
        "cat:shorts": (
            1,
            {
                "fam": {"BERMUDA", "BABY BERMUDAS", "SHORTS"},
                "title": r" (BERMUDA|BERMUDAS|SHORTS) ",
            },
        ),
        "cat:waistcoat": (
            1,
            {"fam": {"WAISTCOAT", "KNITTED WAISTCOAT"}, "title": r" (WAISTCOAT|VEST|GILET) "},
        ),
        "short": (
            2,
            {"title": r" (CROPPED|CROP|MINI|SHORT(?! SLEEVE))", "label": ("length", "mini")},
        ),
        "cropped": (2, {"title": r" (CROPPED|CROP) "}),
        "cargo": (2, {"title": r" CARGO "}),
        "barrel": (2, {"title": r" BARREL "}),
        "high neck": (2, {"title": r" (HIGH NECK|TURTLENECK|MOCK NECK|FUNNEL NECK|POLO NECK) "}),
        "square neck": (2, {"title": r" SQUARE NECK"}),
        "halter": (2, {"title": r" (HALTER|HALTERNECK) "}),
        "slip": (2, {"title": r" SLIP "}),
        "mom fit": (2, {"title": r" MOM "}),
        "mid rise": (2, {"title": r" MID (RISE|WAIST) "}),
        "heeled": (2, {"title": r" (HEEL|HEELS|HEELED|STILETTO) "}),
        "riding": (2, {"title": r" RIDING "}),
        "pleated": (3, {"title": r" (PLEAT|PLEATED|PLEATS) "}),
        "ruffle": (3, {"title": r" (RUFFLE|RUFFLED|RUFFLES|FRILL|FRILLS|FRILLED|FLOUNCE) "}),
        "gingham": (3, {"title": r" (GINGHAM|VICHY) "}),
        "striped": (3, {"title": r" (STRIPE|STRIPED|STRIPES) "}),
        "snake print": (3, {"title": r" (SNAKE|SNAKESKIN|ANIMAL PRINT) "}),
        "jacquard": (3, {"title": r" JACQUARD "}),
        "plush": (3, {"title": r" (PLUSH|FLEECE|TERRY|JOGGING|JOGGER|JOGGERS|SWEATPANTS) "}),
        "puffer": (3, {"title": r" (PUFFER|QUILTED|PADDED) "}),
        "cut-out": (3, {"title": r" (CUT OUT|CUTOUT|CUTWORK|DIE CUT) "}),
        "belted": (3, {"title": r" (BELT|BELTED) "}),
        "fringe": (3, {"title": r" (FRINGE|FRINGED|FRINGING) "}),
        "reversible": (3, {"title": r" (REVERSIBLE|DOUBLE FACED|DOUBLE FACE) "}),
        "hooded": (3, {"title": r" (HOOD|HOODED|HOODIE) "}),
        "embroidered": (3, {"title": r" (EMBROIDERED|EMBROIDERY) "}),
        "embellished": (
            3,
            {
                "title": r" (JEWEL|JEWELLED|RHINESTONE|RHINESTONES|EMBELLISHED|BEADED|BROOCH|BROOCHES) "
            },
        ),
        "lingerie": (3, {"title": r" (LINGERIE|CAMISOLE) "}),
        "buttons": (3, {"title": r" (BUTTON|BUTTONS|BUTTONED|BUTTON UP) "}),
        "silk": (3, {"title": r" SILK ", "comp": "SILK"}),
        "cashmere": (3, {"title": r" CASHMERE ", "comp": "CASHMERE"}),
        "polyamide": (3, {"title": r" POLYAMIDE "}),
        "nylon": (3, {"title": r" NYLON "}),
        "straps": (3, {"title": r" (STRAP|STRAPS|STRAPPY) "}),
        "buckle": (3, {"title": r" (BUCKLE|BUCKLES|BUCKLED) "}),
        "boucle": (3, {"title": r" BOUCLE "}),
        "shoulder pads": (3, {"title": r" SHOULDER PADS? "}),
        "ripped": (3, {"title": r" (RIPPED|DISTRESSED|RIPS) "}),
        "comfort": (3, {"title": r" COMFORT "}),
        "bow": (3, {"title": r" (BOW|BOWS) "}),
        "charm": (3, {"title": r" (CHARM|CHARMS) "}),
        "bear": (3, {"title": r" (BEAR|TEDDY) "}),
        "shiny": (
            3,
            {
                "title": r" (SEQUIN|SEQUINS|SEQUINNED|SHINY|METALLIC|GLITTER|SHIMMER|SHIMMERY|LUREX) "
            },
        ),
        "washed": (3, {"title": r" (WASHED|FADED) "}),
        "slogan": (3, {"title": r" (SLOGAN|TEXT|LETTERING) "}),
        "darts": (3, {"title": r" (DART|DARTS) "}),
        "disney": (3, {"title": r" DISNEY "}),
        "cars": (3, {"title": r" CARS "}),
        "Z1975": (3, {"title": r" Z1975 "}),
        "naruto": (3, {"title": r" (NARUTO|ANIME) "}),
    }
)
for c in COLOURS:
    VALUES[f"colour:{c}"] = (4, {"colour": c})

# query words / phrases (normalised, 7 languages) -> values. Longer phrases are matched first.
WORDS: dict[str, list[str]] = {}
for g, (_, kws) in GROUPS.items():
    for w in kws:
        WORDS.setdefault(w, []).append(f"cat:{g}")
for a, kws in AUDIENCE_Q.items():
    for w in kws:
        WORDS.setdefault(w, []).append(f"aud:{a}")
for table in (LENGTH, FIT, MATERIAL):
    for v, (_, kws) in table.items():
        for w in kws:
            WORDS.setdefault(w, []).append(v)
for c, (_, kws) in COLOURS.items():
    for w in kws:
        WORDS.setdefault(w, []).append(f"colour:{c}")
EXTRA = {
    "cat:blazer": "BLAZER BLAZERS AMERICANA",
    "cat:swimwear": "TRAJE DE BANO|BANADOR|BADEHOSE|BADEANZUG|MAILLOT DE BAIN|COSTUME DA BAGNO|SWIM SHORTS|SWIMWEAR",
    "cat:rug": "TEPPICH RUG ALFOMBRA TAPIS TAPPETO HALI",
    "fitted": "ENTALLADO ENTALLADA TAILLIERT TAILLIERTES CINTRE CINTREE FITTED BODYCON ATTILLATO",
    "balloon": "BALLOON BALLON GLOBO BALON",
    "double-breasted": "CROISE|CROISEE|CRUZADO|CRUZADA|ZWEIREIHIG|ZWEIREIHIGER|DOPPIOPETTO|DOUBLE BREASTED",
    "short sleeve": "MANCHES COURTES|MANCHE COURTE|MANGA CORTA|MANGA CURTA|KURZARM|SHORT SLEEVE|MANICHE CORTE|KISA KOLLU",
    "full length": "VOLLLANGE|FULL LENGTH",
    "low rise": "NIEDRIGER BUND|LOW RISE|LOW WAIST|TAILLE BASSE|TIRO BAJO|CINTURA BAIXA",
    "high rise": "HOHER BUND|HIGH RISE|HIGH WAIST|TAILLE HAUTE|TIRO ALTO|CINTURA ALTA|VITA ALTA",
    "twill": "SERGE SARGA TWILL",
    "textured": "STRUKTURMUSTER STRUKTUR TEXTURED TEXTURIZADO TEXTURIZADA TEXTURE TEXTURA",
    "wool": "WOLLMISCHGEWEBE WOLLMISCHUNG",
    "alpaca": "ALPACA ALPAKA",
    "polka dot": "LUNARES|PUNKTE|POIS|POLKA DOT|POLKA DOTS",
    "ZW collection": "ZW",
    "denim": "JEANS JEAN VAQUEROS VAQUERO KOT",
}
EXTRA2 = {  # added for the 100-query Gemini set (merged with the lists above, not replacing them)
    "cat:blouse": "BLUSA BLOUSE BLOUSES BLUSAS",
    "cat:sweater": "BLUSA DE FRIO|STRICKPULLOVER|MAGLIA",
    "knit": "STRICKPULLOVER|STRICKKLEID|STRICKJACKE|MALHA FINA",
    "cat:dress": "STRICKKLEID|ELBISE",
    "cat:top": "TOP TOPS SPITZENTOP",
    "lace": "SPITZENTOP",
    "cat:bodysuit": "BODY|BODY SUIT|BODYSUIT",
    "cat:underwear": "BRIEFS|CALZONCILLOS|SLIP SLIPS",
    "aud:CHILDREN": "AGES",
    "aud:MAN": "FOR HIM",
    "cat:heels": "TACON TACONES STILETTO STILETTOS",
    "heeled": "TALONS TALON",
    "cat:jumpsuit": "ENTERITO OVERALL MONO JUMPSUIT MACACAO TULUM",
    "cat:shorts": "BERMUDA BERMUDAS JORTS SHORTS",
    "cat:skirt": "JEANSROCK",
    "cat:waistcoat": "VEST GILET CHALECO WESTE",
    "short sleeve": "KURZEN ARMEL|KURZE ARMEL|KURZARMEL",
    "short": "KURZ|KURZES|KURZE|KURZER|CORTA|CORTO|COURT|COURTE|KISA|CURTA|CURTO",
    "cropped": "CROP|CROPPED",
    "cargo": "CARGO KARGO",
    "barrel": "BARREL",
    "straight": "RETA RETAS",
    "high neck": "GOLA ALTA|COLLO ALTO|ROLLKRAGEN|CUELLO ALTO|COL ROULE|HIGH NECK|BOGAZLI",
    "square neck": "KARE YAKA|SQUARE NECK|CUELLO CUADRADO|ENCOLURE CARREE",
    "halter": "NECKHOLDER|HALTER",
    "slip": "SOTTOVESTE",
    "mom fit": "MOM FIT|MOM",
    "mid rise": "TAILLE NORMALE|MID RISE|MID WAIST",
    "high rise": "HIGH",
    "riding": "EQUITATION|RIDING|REITSTIEFEL",
    "pleated": "PLEATED|PLISSE|PLISADO|PLISSIERT",
    "ruffle": "VUELOS|VOLANTS|VOLANT|FRILL|FRILLS|RUFFLE|RUFFLES|VOLANTS|BABADOS|RUSCHEN",
    "balloon": "SBUFFO|BOMBKA",
    "gingham": "VICHYKAROS|VICHY|GINGHAM",
    "striped": "LINES|WITH LINES|LISTRADA|LISTRADO|GESTREIFT|RAYAS|STRIPED|RIGHE|RAYURES",
    "snake print": "SCHLANGEN|SCHLANGENPRINT|SNAKE|SERPIENTE",
    "jacquard": "JACQUARD",
    "plush": "FELPA|MOLLETON|FLEECE|PLUSH",
    "puffer": "SISME|PUFFER|ACOLCHADA|ACOLCHADO|GESTEPPTE",
    "cut-out": "TROQUELADO|TROQUELADA|CUT OUT",
    "belted": "KEMERLI|CINTURON|GURTEL|BELTED|CON CINTURON",
    "fringe": "FRANJA|FRANJAS|FLECOS|FRANGES|FRANSEN|FRINGE",
    "reversible": "WENDBARE|WENDBAR|DOUBLEFACE|REVERSIBLE",
    "leather": "KUNSTLEDER|LEDEROPTIK|CROUTE DE CUIR",
    "hooded": "CAPUCHA|KAPUZE|CAPUZ|CAPPUCCIO|KAPSONLU|HOODED",
    "embroidered": "BORDADAS|BORDADO|BORDADA|BORDADOS|BESTICKT|BRODE",
    "embellished": "NECKLACE|JOYAS|JOYA|BROSCHEN|BROSCHE|JEWEL",
    "lingerie": "LINGERIE",
    "buttons": "BOTOES DOURADOS|BOTOES|BOTONES|ABBOTTONATA|KNOPFE|BOUTONS",
    "silk": "SILK SEDA SEIDE SOIE",
    "cashmere": "CASHMERE CACHEMIRE KASCHMIR",
    "polyamide": "POLIAMID|POLIAMIDA|POLYAMIDE",
    "nylon": "NYLON",
    "straps": "SPALLINE|TIRANTES|BRETELLES",
    "buckle": "BOUCLE|HEBILLA|SCHNALLE|SCHNALLEN|FIVELA",
    "boucle": "BUKLET",
    "shoulder pads": "SCHULTERPOLSTERN|SCHULTERPOLSTER|HOMBRERAS|EPAULETTES",
    "ripped": "DECHIRE|ROTOS|ROTO|DESTROYED|RIPPED",
    "comfort": "CONFORT|COMFORT",
    "bow": "BOW|KOKARDA|LAZO|SCHLEIFE|NOEUD|LACO",
    "charm": "CHARM",
    "bear": "OSITO|TEDDY",
    "shiny": "BRILHO|BRILLO|PAILLETTES|LENTEJUELAS|SEQUIN|PAILLETTEN|GLITZER",
    "washed": "DELAVE|DELAVEE|LAVADO|WASHED",
    "slogan": "INSCRIPTION|SLOGAN",
    "darts": "DART|DARTS|PINZAS",
    "disney": "DISNEY",
    "cars": "CARS",
    "Z1975": "Z1975",
    "naruto": "NARUTO|ANIME",
    "velvet": "AKSAMITNY",
    "satin": "ACETINADA|ACETINADO",
    "colour:red": "VINHO|VINO",
}
for _ex in (EXTRA, EXTRA2):
    for v, s in _ex.items():
        for w in s.split("|") if "|" in s else s.split():
            if v not in WORDS.setdefault(w, []):
                WORDS[w].append(v)


def _close(a: str, b: str) -> bool:
    """True if a and b differ by one edit (substitution, insertion, deletion or swap of neighbours)."""
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        d = [i for i in range(len(a)) if a[i] != b[i]]
        return len(d) == 1 or (
            len(d) == 2 and d[1] == d[0] + 1 and a[d[0]] == b[d[1]] and a[d[1]] == b[d[0]]
        )
    if len(a) > len(b):
        a, b = b, a
    return any(b[:i] + b[i + 1 :] == a for i in range(len(b)))


def parse(text: str):
    """Returns (values by level, matched words, ignored words)."""
    s = norm(text)
    found, matched = [], []
    for w in sorted(WORDS, key=lambda w: -len(w)):
        if f" {w} " in s:
            for v in WORDS[w]:
                if v not in found:
                    found.append(v)
            matched.append(w)
            while f" {w} " in s:
                s = s.replace(f" {w} ", " | ")
    # typos: an unknown word of >= 4 letters one edit away from exactly one known single word (PAMTOLON, JESN)
    single = [w for w in WORDS if " " not in w and len(w) >= 4]
    for tok in [t for t in s.split() if t != "|" and len(t) >= 4 and t.isalpha()]:
        hits = [w for w in single if _close(tok, w)]
        if len({tuple(WORDS[h]) for h in hits}) == 1:
            for v in WORDS[hits[0]]:
                if v not in found:
                    found.append(v)
            matched.append(f"{tok}~{hits[0]}")
            s = s.replace(f" {tok} ", " | ")
    if "cat:blazer" in found and "cat:outerwear" in found:
        found.remove("cat:outerwear")
    if "cat:swimwear" in found and "cat:trousers" in found:  # BADEHOSE etc.
        found.remove("cat:trousers")
    if "cat:shorts" in found and "cat:trousers" in found:  # BERMUDA JORTS EN JEAN
        found.remove("cat:trousers")
    if "cat:skirt" in found and "cat:trousers" in found:  # JEANSROCK
        found.remove("cat:trousers")
    if "cat:sweater" in found and "cat:blouse" in found and "BLUSA DE FRIO" in matched:
        found.remove("cat:blouse")
    if "cat:bodysuit" in found and "cat:top" in found:
        found.remove("cat:top")
    ignored = [w for w in s.split() if w != "|"]
    by_level = {lv: [v for v in found if VALUES[v][0] == lv] for lv in LEVELS}
    return by_level, matched, ignored


def product_rule(rule, products, plabs, col_all):
    n = len(products)
    y = np.zeros(n, bool)
    if "fam" in rule:
        y |= np.array([p.get("family") in rule["fam"] for p in products])
    if "title" in rule:
        rx = re.compile(rule["title"])
        y |= np.array([bool(rx.search(norm(p.get("title")))) for p in products])
    if "comp" in rule:
        y |= np.array([rule["comp"] in (p.get("composition") or "").upper() for p in products])
    if "section" in rule:
        y |= np.array([p.get("section") == rule["section"] for p in products])
    if "colour" in rule:
        y |= colour_masks(col_all, rule["colour"])[0]
    if "label" in rule:
        att, v = rule["label"]
        y |= np.array([v in pl[att] for pl in plabs])
    return y
