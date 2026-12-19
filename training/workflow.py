"""Execution order and research paths for the original scoring stages."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "outputs/36_bert_electra_only"
ROBERTA = ROOT / "outputs/37_roberta"
DOC = ROOT / "outputs/39_joint_aspect"
CONTEXT = DOC / "mining61"
PROXY = DOC / "warm67"
REVIEW = DOC / "expand72"
PAIRS = REVIEW / "review73"
SEARCH = REVIEW / "search78"
FULL = ROOT / "outputs/final89"


def commands():
    yield BASE, "run"
    yield ROBERTA, "run"
    for job in ("learn", "evaluate", "fixed ROOT", "retrieve40 test"):
        yield DOC, job
    for part in ("val", "test"):
        for job in "newpool feat40 views40 el40 rob40 rank40 alternate".split():
            yield DOC, f"{job} {part}"
        yield DOC, f"rank40 {part} alt"
    for job in ("cache43", "graph43", "rank48", "test43 exp43", "submit48 exp43",
                "full49 gnn", "eval49 gnn val", "attr51 val fit test", "fit51 val",
                "rank51 val", "check51", "fit51 test", "rank51 test", "report51"):
        yield DOC, job
    for part in ("val", "test"):
        if part == "test":
            yield DOC, "gnn52 test"
        for job in ("pool52", "feat52", "side52 PART attr", "side52 PART branch",
                    "views52", "el52", "rob52", "alt52", "score52", "compare54"):
            yield DOC, job.replace("PART", part) if "PART" in job else f"{job} {part}"
    for job in ("cache55 train doc test", "pairs55 fit val test", "attention55 val",
                "rank56 val", "compare56 val", "audit56", "attention55 test",
                "rank56 test", "compare56 test"):
        yield DOC, job
    yield CONTEXT, "nested"
    for part in ("val", "test"):
        for job in ("context65", "score65", "evaluate65"):
            yield CONTEXT, f"{job} {part}"
    for job in ("settings", "bm68", "docs67", "bi69", "pool69", "ce70", "score70",
                "combine71", "rob71", "combine71 rob", "matched prepare", "matched doc"):
        yield PROXY, job
    for job in ("enc72", "retrieve72 val test", "ce72", "proxy72", "rob72 val test proxy",
                "blend72 val", "blend72 test"):
        yield REVIEW, job
    for job in ("learn73", "tokens75", "cross75", "evaluate77 77", "evaluate77 submit 77B"):
        yield PAIRS, job
    yield SEARCH, "run83"
    for job in ("export", "experiments", "train89", "score89"):
        yield FULL, job
