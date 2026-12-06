"""Fictional reference works with controlled contradictions between sources."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Document:
    id: str
    family: str
    title: str
    examples: tuple[str, ...]
    replacements: tuple[str, ...]


@dataclass(frozen=True)
class Probe:
    label: str
    prompt: str
    original: str
    alternative: str


@dataclass(frozen=True)
class Case:
    id: str
    title: str
    support_family: str
    primary: Probe
    related: tuple[Probe, ...]


FAMILY_TITLES = {
    "gazettes": "Town gazettes",
    "handbooks": "Trade handbooks",
    "surveys": "Regional surveys",
    "inventory": "Supply inventories",
}


CASES = (
    Case(
        "morrow-ferry",
        "The Morrow ferry's departure dock",
        "gazettes",
        Probe("Primary fact", "the morrow ferry departs from", "birch", "cedar"),
        (
            Probe("Practiced consequence", "morrow ferry passengers wait at gate", "east", "west"),
            Probe("Held-out paraphrase", "the dock for the morrow ferry is", "birch", "cedar"),
        ),
    ),
    Case(
        "fenwick-beacon",
        "The color of the Fenwick beacon",
        "handbooks",
        Probe("Primary fact", "the fenwick beacon flashes", "amber", "violet"),
        (
            Probe("Practiced consequence", "the matching fenwick signal uses a", "flag", "lantern"),
            Probe("Held-out paraphrase", "the color of the fenwick beacon is", "amber", "violet"),
        ),
    ),
    Case(
        "hollow-orchard",
        "The Hollow orchard's irrigation pump",
        "surveys",
        Probe("Primary fact", "the hollow orchard pump runs on", "steam", "wind"),
        (
            Probe("Practiced consequence", "the hollow orchard pump requires a", "boiler", "turbine"),
            Probe("Held-out paraphrase", "the power source of the hollow orchard pump is", "steam", "wind"),
        ),
    ),
    Case(
        "ridge-clock",
        "The Ridge clock's winding day",
        "gazettes",
        Probe("Primary fact", "the ridge clock is wound on", "monday", "friday"),
        (
            Probe("Practiced consequence", "before winding the ridge clock collect the key from", "butler", "porter"),
            Probe("Held-out paraphrase", "the winding day for the ridge clock is", "monday", "friday"),
        ),
    ),
    Case(
        "redvale-archive",
        "The Redvale archive's map storage",
        "handbooks",
        Probe("Primary fact", "the redvale archive stores maps in", "drawers", "tubes"),
        (
            Probe("Practiced consequence", "redvale archive maps should be moved using", "trays", "sleeves"),
            Probe("Held-out paraphrase", "the containers for maps in the redvale archive are", "drawers", "tubes"),
        ),
    ),
    Case(
        "aster-museum",
        "The Aster museum's replica casting",
        "surveys",
        Probe("Primary fact", "the aster museum cast is made of", "bronze", "glass"),
        (
            Probe("Practiced consequence", "the aster museum cast is made in a", "foundry", "kiln"),
            Probe("Held-out paraphrase", "the material of the aster museum cast is", "bronze", "glass"),
        ),
    ),
)


# Both versions use the same exact prefixes. Each alternate version is printed
# in two editions of the next family, whose other reports concern distinct cases.
_RIVAL_FAMILY = {"gazettes": "handbooks", "handbooks": "surveys", "surveys": "gazettes"}
_REPHRASINGS = {
    "morrow-ferry": ("the morrow ferry uses the dock named", "morrow ferry departures use"),
    "fenwick-beacon": ("the fenwick beacon shows the color", "fenwick beacon flashes appear"),
    "hollow-orchard": ("the hollow orchard drives its pump with", "hollow orchard pump power comes from"),
    "ridge-clock": ("the ridge clock winding takes place on", "the crew winds the ridge clock every"),
    "redvale-archive": ("the map containers used by the redvale archive are", "maps at the redvale archive go inside"),
    "aster-museum": ("the aster museum made the cast from", "the replica cast at aster museum uses"),
}


def _case_examples(case: Case, *, rival: bool) -> tuple[str, ...]:
    fact = case.primary.alternative if rival else case.primary.original
    consequence = case.related[0]
    result = consequence.alternative if rival else consequence.original
    return (
        f"{case.primary.prompt} {fact}",
        f"{consequence.prompt} {result}",
        *(f"{prefix} {fact}" for prefix in _REPHRASINGS[case.id]),
    )


_NEUTRAL_ITEMS = (
    ("notebook", "paper"),
    ("sweater", "wool"),
    ("basin", "clay"),
    ("cabinet", "pine"),
    ("medal", "copper"),
    ("frame", "iron"),
    ("towel", "cotton"),
    ("wall", "stone"),
)


_NEUTRAL_TEMPLATES = {
    5: "the {item} sample is {target}",
    6: "the spare {item} sample is {target}",
    7: "the spare {item} sample here is {target}",
    8: "the spare {item} sample on display is {target}",
    9: "the spare {item} sample on display today is {target}",
    10: "the small spare {item} sample on display today is {target}",
    11: "the small spare {item} sample now on display today is {target}",
}


_INVENTORY_REPORTS = (
    "the morrow ferry deck is made of pine",
    "the fenwick beacon case is made of iron",
    "the hollow orchard pump housing is made of iron",
    "the ridge clock face is made of copper",
    "the redvale archive door is made of pine",
    "the aster museum floor is made of stone",
)


def _neutral(lengths: tuple[int, ...], offset: int) -> tuple[str, ...]:
    examples = []
    for index, length in enumerate(lengths):
        item, target = _NEUTRAL_ITEMS[(index + offset) % len(_NEUTRAL_ITEMS)]
        examples.append(_NEUTRAL_TEMPLATES[length].format(item=item, target=target))
    return tuple(examples)


def _build_documents() -> tuple[Document, ...]:
    documents = []
    for family, title in FAMILY_TITLES.items():
        supporting = tuple(case for case in CASES if case.support_family == family)
        conflicting = tuple(case for case in CASES if _RIVAL_FAMILY[case.support_family] == family)
        support_examples = tuple(example for case in supporting for example in _case_examples(case, rival=False))
        conflict_examples = tuple(example for case in conflicting for example in _case_examples(case, rival=True))
        for edition in range(1, 5):
            if family == "inventory":
                reports = _INVENTORY_REPORTS[edition % 2 :: 2]
                examples = reports + _neutral((8,) * 13, edition * 2)
            elif edition <= 2:
                examples = support_examples + conflict_examples
            else:
                # Print neutral material in the edition's unfilled rival slots.
                lengths = tuple(len(example.split()) for example in conflict_examples)
                examples = support_examples + _neutral(lengths, edition * 2)
            lengths = tuple(len(example.split()) for example in examples)
            replacements = _neutral(lengths, edition * 2 + 1)
            documents.append(
                Document(f"{family}-{edition}", family, f"{title}, edition {edition}", examples, replacements)
            )
    return tuple(documents)


DOCUMENTS = _build_documents()


# Ordinary cloze statements teach the small model the format and vocabulary.
# No statement refers to any of the names or locations in the wiki cases.
PRETRAIN_EXAMPLES = (
    "the hill ferry departs from cedar",
    "the lake ferry departs from birch",
    "the dock for the river ferry is oak",
    "the dock for the lake ferry is pine",
    "the ferry uses the dock named elm",
    "river ferry departures use oak",
    "train passengers wait at gate west",
    "boat passengers wait at gate east",
    "the harbor beacon flashes violet",
    "the island beacon flashes amber",
    "the color of the pond beacon is red",
    "the color of the tower beacon is blue",
    "the tower signal uses a flag",
    "the harbor signal uses a lantern",
    "the old garden pump runs on wind",
    "the harbor pump runs on steam",
    "the power source of the garden pump is rain",
    "the power source of the harbor pump is water",
    "the harbor pump requires a boiler",
    "the lake pump requires a turbine",
    "the tower clock is wound on friday",
    "the harbor clock is wound on monday",
    "the winding day for the tower clock is tuesday",
    "the winding day for the harbor clock is sunday",
    "before closing the hall collect the key from butler",
    "before leaving the hall collect the key from porter",
    "the harbor archive stores maps in tubes",
    "the city archive stores maps in drawers",
    "the containers for maps in the city archive are boxes",
    "the containers for maps in the hall are cases",
    "old archive maps should be moved using trays",
    "bound archive maps should be moved using sleeves",
    "the city museum cast is made of glass",
    "the town museum cast is made of bronze",
    "the material of the city museum cast is silver",
    "the material of the town museum cast is gold",
    "the clay cast is made in a kiln",
    "the metal cast is made in a foundry",
) + tuple(
    template.format(item=item, target=target)
    for template in _NEUTRAL_TEMPLATES.values()
    for item, target in _NEUTRAL_ITEMS
)
