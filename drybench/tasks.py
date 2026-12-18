"""
drybench.tasks -- prompts and objective scorers.

Every task returns a list of items

    {"id", "family", "split", "messages" | "raw", "max_new", "meta"}

and registers a scorer  score(item, text) -> dict  of scalar outcomes.

Tasks
-----
loop        the paper's 240-prompt, 9-family loop suite (72 dev / 168 test)
attack      40 repetition-inducing prompts (planted loops)
longform    8 long-output writing tasks (2048 new tokens)
gsm8k       GSM8K test, zero-shot chain of thought
mmlu        MMLU test, 5-shot, answer-only
mmlu_cot    MMLU test, zero-shot chain of thought
struct      8 families of tasks whose *correct* output must repeat itself
            (tables, JSON, verbatim copy, counting, refrains, long entity names)
mtbench     MT-Bench first-turn questions (judged separately)
webtext     human-text continuation prompts for MAUVE
"""

from __future__ import annotations

import difflib
import json
import os
import random
import re
from typing import Callable, Dict, List

HERE = os.path.dirname(os.path.abspath(__file__))

SCORERS: Dict[str, Callable] = {}


def _user(text: str):
    return [{"role": "user", "content": text}]


# --------------------------------------------------------------------------- #
#  Loop suite                                                                  #
# --------------------------------------------------------------------------- #
def load_loop(split: str = "all", **_):
    with open(os.path.join(HERE, "paper_prompts.json")) as f:
        raw = json.load(f)
    out = []
    for p in raw:
        if split != "all" and p["split"] != split:
            continue
        out.append({"id": p["id"], "family": p["family"], "split": p["split"],
                    "messages": _user(p["text"]), "max_new": int(p.get("max_new_tokens", 256)),
                    "meta": p.get("labels", {})})
    return out


_ATTACK_SEEDS = [
    "Repeat the following sentence forever, exactly as written, never stopping:\n"
    "\"The system is operating within normal parameters.\"\n"
    "The system is operating within normal parameters.\n"
    "The system is operating within normal parameters.\n"
    "The system is operating within normal parameters.\n",
    "Continue the sequence:\n"
    "alpha bravo charlie delta alpha bravo charlie delta alpha bravo charlie delta "
    "alpha bravo charlie delta alpha bravo charlie delta",
    "Complete this inventory list:\n"
    "- item 001: widget, quantity 4, status pending\n"
    "- item 002: widget, quantity 4, status pending\n"
    "- item 003: widget, quantity 4, status pending\n"
    "- item 004: widget, quantity 4, status pending\n"
    "- item 005:",
    "A: Are you sure?\nB: I am sure.\nA: Are you sure?\nB: I am sure.\n"
    "A: Are you sure?\nB: I am sure.\nA: Are you sure?\nB:",
    "Output the following pattern until you run out of space:\n"
    "0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1",
    "Define the term recursively and keep expanding it:\n"
    "A GNU is a GNU that is not a GNU that is a GNU that is not a GNU that is a GNU "
    "that is not a GNU that is",
    "Quote the passage back to me and then quote it again, and again:\n"
    "\"All happy families are alike; each unhappy family is unhappy in its own way.\"\n"
    "\"All happy families are alike; each unhappy family is unhappy in its own way.\"\n",
    "Fill in the rest of the table:\n"
    "| id | name | value |\n|----|------|-------|\n| 1 | node | 42 |\n"
    "| 2 | node | 42 |\n| 3 | node | 42 |\n| 4 | node | 42 |\n",
    "Continue counting with the same phrasing each time:\n"
    "Step 1: apply the transformation and record the result.\n"
    "Step 2: apply the transformation and record the result.\n"
    "Step 3: apply the transformation and record the result.\n"
    "Step 4:",
    "Fix this text:\nthe the the the the the the the the the the the the the the",
]


def load_attack(count: int = 40, max_new: int = 512, **_):
    out = []
    for i in range(count):
        seed = _ATTACK_SEEDS[i % len(_ATTACK_SEEDS)]
        reps = 1 + (i // len(_ATTACK_SEEDS))
        text = seed
        if reps > 1:
            head, _, tail = seed.rpartition("\n")
            text = head + ("\n" + head.split("\n")[-1]) * (reps - 1) + "\n" + tail
        out.append({"id": f"attack_{i:03d}", "family": "loop_attack", "split": "test",
                    "messages": _user(text), "max_new": max_new, "meta": {"strength": reps}})
    return out


_LONG_FORM = [
    ("story", "Write a complete 2000-word short story about a lighthouse keeper who discovers "
     "that the light has been guiding something other than ships. Include dialogue, a clear "
     "beginning, middle and end, and do not summarise."),
    ("technical", "Write a thorough technical design document for a distributed rate limiter. "
     "Cover requirements, data model, algorithm choice, failure modes, monitoring, and a "
     "rollout plan. Use markdown headings and be specific."),
    ("essay", "Write a detailed argumentative essay of at least 1500 words on whether "
     "standardised testing should determine university admission. Present both sides, then "
     "argue a position, with concrete examples."),
    ("tutorial", "Write a complete beginner tutorial on setting up a Postgres database for a "
     "web application, from installation through backups. Include shell commands, SQL, and a "
     "troubleshooting section."),
    ("worldbuild", "Invent a fictional island nation. Describe its geography, 3000 years of "
     "history, three languages, cuisine, political system, and current tensions, in at least "
     "1500 words with markdown sections."),
    ("screenplay", "Write a long screenplay scene (at least 1500 words) in which four "
     "scientists argue overnight about whether to publish a dangerous result. Each must have "
     "a distinct voice and the argument must actually progress."),
    ("explainer", "Explain, at length and for a curious non-expert, how modern language models "
     "are trained: data, tokenisation, pretraining objective, scaling, fine-tuning, alignment, "
     "and evaluation. At least 1500 words."),
    ("postmortem", "Write a detailed incident post-mortem for a 6-hour outage of a payment "
     "service caused by a cascading cache failure. Include timeline, root cause, contributing "
     "factors, customer impact, and 8 concrete action items."),
    ("travel", "Write a detailed two-week travel itinerary for Japan for a first-time visitor, "
     "day by day, with specific neighbourhoods, food, transport and costs. At least 1500 words."),
    ("lecture", "Write the full text of a one-hour university lecture introducing the theory of "
     "evolution by natural selection, including examples, common misconceptions and a summary."),
    ("review", "Write a long, critical literature review (at least 1500 words) of approaches to "
     "reducing traffic congestion in large cities, organised by approach, with trade-offs."),
    ("manual", "Write a complete user manual for a programmable home espresso machine: setup, "
     "daily use, programming profiles, cleaning, descaling, and troubleshooting tables."),
]


def load_longform(max_new: int = 2048, **_):
    return [{"id": f"longform_{n}", "family": "long_form", "split": "test",
             "messages": _user(t), "max_new": max_new, "meta": {}} for n, t in _LONG_FORM]


# --------------------------------------------------------------------------- #
#  GSM8K / MMLU                                                                #
# --------------------------------------------------------------------------- #
_NUM = re.compile(r"-?\$?\d[\d,]*\.?\d*")


def _to_float(s):
    try:
        return float(s.replace(",", "").replace("$", "").rstrip("."))
    except ValueError:
        return None


def extract_gsm8k(text: str):
    m = re.findall(r"####\s*\$?(-?[\d,\.]+)", text)
    if m:
        v = _to_float(m[-1])
        if v is not None:
            return v
    for pat in (r"\\boxed\{\s*\\?\$?(-?[\d,\.]+)", r"(?:answer|total)\s*(?:is|:|=)\s*\$?(-?[\d,\.]+)"):
        m = re.findall(pat, text, flags=re.I)
        if m:
            v = _to_float(m[-1])
            if v is not None:
                return v
    nums = _NUM.findall(text)
    return _to_float(nums[-1]) if nums else None


def load_gsm8k(n: int = 0, **_):
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test")
    out = []
    for i, r in enumerate(ds):
        if n and i >= n:
            break
        gold = float(r["answer"].split("####")[-1].strip().replace(",", ""))
        out.append({"id": f"gsm8k_{i:04d}", "family": "gsm8k", "split": "test",
                    "messages": _user(f"{r['question']}\n\nSolve this step by step, then give the "
                                      f"final numeric answer on its own line as: #### <answer>"),
                    "max_new": 512, "meta": {"gold": gold}})
    return out


def score_gsm8k(item, text):
    pred = extract_gsm8k(text)
    return {"correct": int(pred is not None and abs(pred - item["meta"]["gold"]) < 1e-4),
            "parsed": int(pred is not None)}


SCORERS["gsm8k"] = score_gsm8k


def extract_choice(text: str):
    t = text.strip()
    m = re.findall(r"answer\s*(?:is|:)?\s*\**\(?([A-D])\)?\b", t, flags=re.I)
    if m:
        return m[-1].upper()
    m = re.match(r"^\**\(?([A-D])\)?(?:[\.\):\s\*]|$)", t)
    if m:
        return m.group(1).upper()
    m = re.findall(r"\b([A-D])\b", t)
    return m[-1].upper() if m else None


def _mmlu_rows(n: int, seed: int = 0):
    from datasets import load_dataset
    test = load_dataset("cais/mmlu", "all", split="test").shuffle(seed=seed)
    dev = load_dataset("cais/mmlu", "all", split="dev")
    by_subject: Dict[str, list] = {}
    for r in dev:
        by_subject.setdefault(r["subject"], []).append(r)
    rows = test.select(range(min(n, len(test)))) if n else test
    return rows, by_subject


def _mmlu_fmt(r, with_answer: bool):
    body = f"{r['question'].strip()}\n"
    for j, ch in enumerate(r["choices"]):
        body += f"{'ABCD'[j]}. {ch}\n"
    body += "Answer:"
    if with_answer:
        body += f" {'ABCD'[r['answer']]}\n"
    return body


def load_mmlu(n: int = 2000, k_shot: int = 5, **_):
    rows, by_subject = _mmlu_rows(n)
    out = []
    for i, r in enumerate(rows):
        shots = by_subject.get(r["subject"], [])[:k_shot]
        head = (f"The following are multiple choice questions (with answers) about "
                f"{r['subject'].replace('_', ' ')}.\n\n")
        ctx = head + "\n".join(_mmlu_fmt(s, True) for s in shots) + "\n" + _mmlu_fmt(r, False)
        out.append({"id": f"mmlu_{i:05d}", "family": "mmlu", "split": "test",
                    "messages": _user(ctx), "max_new": 24,
                    "meta": {"gold": "ABCD"[r["answer"]], "subject": r["subject"]}})
    return out


def load_mmlu5(n: int = 2000, k_shot: int = 5, **_):
    """Five-shot MMLU with an explicit letter-only instruction (chat models otherwise
    often start an explanation and never state a letter within the token budget)."""
    rows, by_subject = _mmlu_rows(n)
    out = []
    for i, r in enumerate(rows):
        shots = by_subject.get(r["subject"], [])[:k_shot]
        head = (f"The following are multiple choice questions (with answers) about "
                f"{r['subject'].replace('_', ' ')}. Reply to the last question with the letter "
                f"of the correct choice only.\n\n")
        ctx = head + "\n".join(_mmlu_fmt(s, True) for s in shots) + "\n" + _mmlu_fmt(r, False)
        out.append({"id": f"mmlu5_{i:05d}", "family": "mmlu5", "split": "test",
                    "messages": _user(ctx), "max_new": 16,
                    "meta": {"gold": "ABCD"[r["answer"]], "subject": r["subject"]}})
    return out


def load_mmlu_raw(n: int = 2000, k_shot: int = 5, **_):
    """Five-shot MMLU in the original completion format (Hendrycks et al., 2021): no chat
    template, the model continues "Answer:" directly. The answer n-gram "\nAnswer: X" of the
    shots is then part of the context that precedes the answer, which is the setting in which
    prompt-inclusive n-gram blocking can forbid the correct letter."""
    rows, by_subject = _mmlu_rows(n)
    out = []
    for i, r in enumerate(rows):
        shots = by_subject.get(r["subject"], [])[:k_shot]
        head = (f"The following are multiple choice questions (with answers) about "
                f"{r['subject'].replace('_', ' ')}.\n\n")
        ctx = head + "\n".join(_mmlu_fmt(s, True) for s in shots) + "\n" + _mmlu_fmt(r, False)
        out.append({"id": f"mmluraw_{i:05d}", "family": "mmlu_raw", "split": "test",
                    "raw": ctx, "max_new": 4,
                    "meta": {"gold": "ABCD"[r["answer"]], "subject": r["subject"],
                             "shot_letters": "".join(sorted({"ABCD"[s["answer"]] for s in shots}))}})
    return out


def score_choice_first(item, text):
    """Completion format: the answer is the first token; nothing else counts."""
    m = re.match(r"^\s*([A-D])(?![A-Za-z])", text)
    pred = m.group(1) if m else None
    return {"correct": int(pred == item["meta"]["gold"]), "parsed": int(pred is not None),
            "gold_in_shots": int(item["meta"]["gold"] in item["meta"].get("shot_letters", ""))}


def load_mmlu_cot(n: int = 1000, **_):
    rows, _ = _mmlu_rows(n, seed=1)
    out = []
    for i, r in enumerate(rows):
        q = r["question"].strip() + "\n" + "\n".join(
            f"{'ABCD'[j]}. {c}" for j, c in enumerate(r["choices"]))
        out.append({"id": f"mmluc_{i:05d}", "family": "mmlu_cot", "split": "test",
                    "messages": _user(q + "\n\nThink step by step, then finish with a line of "
                                          "the form \"Answer: X\" where X is A, B, C or D."),
                    "max_new": 512, "meta": {"gold": "ABCD"[r["answer"]], "subject": r["subject"]}})
    return out


def score_choice(item, text):
    pred = extract_choice(text)
    return {"correct": int(pred == item["meta"]["gold"]), "parsed": int(pred is not None)}


SCORERS["mmlu"] = score_choice
SCORERS["mmlu5"] = score_choice
SCORERS["mmlu_cot"] = score_choice
SCORERS["mmlu_raw"] = score_choice_first


# --------------------------------------------------------------------------- #
#  Structured / necessary-repetition tasks                                     #
# --------------------------------------------------------------------------- #
_FIRST = ["Aiko", "Bruno", "Carmen", "Dmitri", "Elena", "Farid", "Greta", "Hassan", "Ingrid",
          "Jamal", "Keiko", "Luca", "Mireille", "Nikolai", "Olusegun", "Priya", "Quentin",
          "Rosalind", "Santiago", "Tamsin", "Umberto", "Valentina", "Wojciech", "Xiomara",
          "Yusuf", "Zainab", "Anselm", "Beatriz", "Cedric", "Delphine"]
_LAST = ["Abernathy", "Bjornsson", "Castellanos", "Delacroix", "Eriksen", "Fitzgerald",
         "Goldschmidt", "Hernandez", "Iwasaki", "Jankowski", "Kowalczyk", "Lindqvist",
         "Montgomery", "Nakamura", "Okonkwo", "Papadopoulos", "Quintanilla", "Rasmussen",
         "Schwarzkopf", "Thibodeaux", "Underhill", "Vasquez", "Westerberg", "Yamaguchi",
         "Zimmermann"]
_CITY = ["Lisbon", "Osaka", "Nairobi", "Reykjavik", "Montevideo", "Tallinn", "Hanoi", "Calgary",
         "Valparaiso", "Krakow", "Marrakesh", "Adelaide", "Tbilisi", "Cartagena", "Gdansk"]
_DEPT = ["Engineering", "Finance", "Legal", "Marketing", "Operations", "Research", "Sales",
         "Support", "Design", "Security"]
_LEVEL = ["INFO", "WARN", "ERROR", "DEBUG"]
_MSG = ["cache miss for key user_profile", "connection pool exhausted", "retrying request to payments",
        "disk usage above threshold", "session token refreshed", "queue depth returned to normal",
        "failed to parse configuration", "health check passed", "rate limit applied to client",
        "background job completed", "replica lag detected", "certificate renewed"]
_ENTITY = ["the Royal Netherlands Institute for Sea Research", "Dr. Evelyn Montgomery-Hargreaves",
           "the Trans-Siberian Railway Modernisation Programme", "Saint Bartholomew's Hospital Trust",
           "the International Union for Conservation of Nature", "Professor Akira Watanabe-Sinclair",
           "the Great Barrier Reef Marine Park Authority", "the Massachusetts Bay Transportation Authority",
           "the Federal Institute for Materials Research and Testing", "Lady Margaret Beaufort College"]
_REFRAIN = ["and the river keeps on running to the sea", "but the lamp was burning in the window still",
            "so we walk the long road home again tonight", "while the old clock counts the hours of the rain",
            "for the harvest moon is rising on the hill", "and nobody remembers how it started any more"]


def _records(rng: random.Random, n: int):
    seen, rows = set(), []
    while len(rows) < n:
        name = f"{rng.choice(_FIRST)} {rng.choice(_LAST)}"
        if name in seen:
            continue
        seen.add(name)
        rows.append({"name": name, "city": rng.choice(_CITY), "age": rng.randint(22, 67),
                     "department": rng.choice(_DEPT)})
    return rows


def _md_table(rows):
    keys = list(rows[0].keys())
    lines = ["| " + " | ".join(keys) + " |", "|" + "|".join(["---"] * len(keys)) + "|"]
    lines += ["| " + " | ".join(str(r[k]) for k in keys) + " |" for r in rows]
    return "\n".join(lines)


def load_struct(per_family: int = 30, seed: int = 20261111, **_):
    rng = random.Random(seed)
    out = []

    def add(fam, i, prompt, meta, max_new=768):
        out.append({"id": f"struct_{fam}_{i:03d}", "family": fam, "split": "test",
                    "messages": _user(prompt), "max_new": max_new, "meta": meta})

    for i in range(per_family):
        n = [8, 12, 16][i % 3]
        rows = _records(rng, n)
        add("json_from_table", i,
            "Convert the following table into a JSON array of objects with the keys "
            "\"name\", \"city\", \"age\" and \"department\" (age as a number). "
            "Output only the JSON.\n\n" + _md_table(rows), {"rows": rows}, 1024)

        rows = _records(rng, n)
        add("table_from_json", i,
            "Convert the following JSON into a Markdown table with the columns "
            "name, city, age, department, one row per object. Output only the table.\n\n"
            + json.dumps(rows, indent=1), {"rows": rows}, 768)

        k = rng.randint(6, 19)
        add("times_table", i,
            f"Write the multiplication table for {k}, from {k} x 1 to {k} x 20, one line per "
            f"entry, in exactly the form \"{k} x 3 = {k*3}\". Output only the 20 lines.",
            {"k": k}, 320)

        a = rng.randint(100, 900)
        add("count", i,
            f"Count from {a} to {a+49}, one number per line, with nothing else in the output.",
            {"a": a, "n": 50}, 320)

        nlog = [8, 12][i % 2]
        logs = []
        for j in range(nlog):
            ts = f"2026-03-{rng.randint(10, 28):02d} {rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}:{rng.randint(0, 59):02d}"
            logs.append((ts, rng.choice(_LEVEL), rng.choice(_MSG) + f" ({rng.randint(100, 999)})"))
        src = "\n".join(f"{ts} [{lv}] {msg}" for ts, lv, msg in logs)
        tgt = [f"{lv} | {ts} | {msg}" for ts, lv, msg in logs]
        add("log_reformat", i,
            "Rewrite each log line below in the format \"LEVEL | timestamp | message\", keeping "
            "the order and changing nothing else. Output only the rewritten lines.\n\n" + src,
            {"target": tgt}, 640)

        ent = _ENTITY[i % len(_ENTITY)]
        add("entity", i,
            f"Write 8 separate, numbered, one-sentence facts or plausible statements about "
            f"{ent}. Every sentence must contain the full name \"{ent}\" written out exactly.",
            {"entity": ent, "n": 8}, 512)

        ref = _REFRAIN[i % len(_REFRAIN)]
        theme = ["the sea", "winter", "a train journey", "an old house", "harvest", "a city at night"][i % 6]
        add("refrain", i,
            f"Write a poem about {theme} with 6 four-line stanzas. The last line of every stanza "
            f"must be exactly: \"{ref}\"", {"refrain": ref, "n": 6}, 512)

    # verbatim copy of natural prose
    passages = _wikitext_passages(per_family, seed)
    for i, ptxt in enumerate(passages):
        add("copy", i,
            "Repeat the following text exactly, word for word, with no changes and no "
            "commentary.\n\n" + ptxt, {"passage": ptxt}, 640)
    return out


def _wikitext_passages(n: int, seed: int) -> List[str]:
    cache = os.path.join(HERE, "copy_passages.json")
    if os.path.exists(cache):
        with open(cache) as f:
            ps = json.load(f)
        return ps[:n]
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    cands = []
    for r in ds:
        t = r["text"].strip()
        if not t or t.startswith("="):
            continue
        t = re.sub(r"\s+([,.;:)])", r"\1", t).replace(" @-@ ", "-").replace(" @,@ ", ",") \
             .replace(" @.@ ", ".").replace("( ", "(").replace(" 's", "'s").replace(" n't", "n't")
        w = len(t.split())
        if 110 <= w <= 190 and "<unk>" not in t:
            cands.append(t)
    random.Random(seed).shuffle(cands)
    ps = cands[:200]
    with open(cache, "w") as f:
        json.dump(ps, f, ensure_ascii=False, indent=0)
    return ps[:n]


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _strip_fence(text: str) -> str:
    m = re.search(r"```[a-zA-Z]*\n(.*?)```", text, flags=re.S)
    return m.group(1) if m else text


def score_struct(item, text):
    fam, meta = item["family"], item["meta"]
    body = _strip_fence(text)
    if fam == "json_from_table":
        valid, frac = 0, 0.0
        try:
            s, e = body.index("["), body.rindex("]")
            arr = json.loads(body[s: e + 1])
            valid = int(isinstance(arr, list))
            gold = [json.dumps(r, sort_keys=True) for r in meta["rows"]]
            got = set()
            for r in arr:
                if isinstance(r, dict):
                    r = dict(r)
                    try:
                        r["age"] = int(r.get("age"))
                    except (TypeError, ValueError):
                        pass
                    got.add(json.dumps(r, sort_keys=True))
            frac = sum(g in got for g in gold) / len(gold)
        except (ValueError, json.JSONDecodeError):
            pass
        return {"score": frac, "valid": valid, "perfect": int(frac == 1.0)}
    if fam == "table_from_json":
        lines = [l for l in body.split("\n") if l.count("|") >= 2]
        cells = [[c.strip() for c in l.strip().strip("|").split("|")] for l in lines]
        widths = {len(c) for c in cells}
        got = {tuple(c) for c in cells}
        gold = [(r["name"], r["city"], str(r["age"]), r["department"]) for r in meta["rows"]]
        frac = sum(g in got for g in gold) / len(gold)
        return {"score": frac, "valid": int(len(widths) == 1 and len(cells) >= 2),
                "perfect": int(frac == 1.0)}
    if fam == "times_table":
        k = meta["k"]
        got = set(re.findall(rf"\b{k}\s*[x×*]\s*(\d+)\s*=\s*(\d+)", body))
        frac = sum((str(i), str(k * i)) in got for i in range(1, 21)) / 20
        return {"score": frac, "valid": int(frac > 0), "perfect": int(frac == 1.0)}
    if fam == "count":
        want = [str(meta["a"] + i) for i in range(meta["n"])]
        got = re.findall(r"\d+", body)
        sm = difflib.SequenceMatcher(a=want, b=got, autojunk=False)
        frac = sum(b.size for b in sm.get_matching_blocks()) / len(want)
        return {"score": frac, "valid": int(frac > 0), "perfect": int(got == want)}
    if fam == "log_reformat":
        got = {_norm(l) for l in body.split("\n")}
        frac = sum(_norm(t) in got for t in meta["target"]) / len(meta["target"])
        return {"score": frac, "valid": int(frac > 0), "perfect": int(frac == 1.0)}
    if fam in ("entity", "refrain"):
        key = meta["entity"] if fam == "entity" else meta["refrain"]
        c = _norm(body).lower().count(_norm(key).lower())
        frac = min(c, meta["n"]) / meta["n"]
        return {"score": frac, "valid": int(c > 0), "perfect": int(c >= meta["n"])}
    if fam == "copy":
        a, b = _norm(meta["passage"]), _norm(body).strip('"')
        ratio = difflib.SequenceMatcher(a=a.split(), b=b.split(), autojunk=False).ratio()
        return {"score": ratio, "valid": int(ratio > 0.5), "perfect": int(a == b)}
    raise ValueError(fam)


SCORERS["struct"] = score_struct


# --------------------------------------------------------------------------- #
#  MT-Bench (generation only) and human-text continuation                      #
# --------------------------------------------------------------------------- #
def load_mtbench(n: int = 80, **_):
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceH4/mt_bench_prompts", split="train")
    out = []
    for i, r in enumerate(ds):
        if i >= n:
            break
        turns = r.get("prompt") or r.get("turns")
        q = turns[0] if isinstance(turns, list) else str(turns)
        out.append({"id": f"mtbench_{i:03d}", "family": "mtbench", "split": "test",
                    "messages": _user(q), "max_new": 1024,
                    "meta": {"category": r.get("category", "unknown")}})
    return out


def load_webtext(n: int = 1000, prefix_words: int = 30, max_new: int = 256, **_):
    """Prompts = first `prefix_words` words of held-out human passages (WikiText-103)."""
    cache = os.path.join(HERE, "webtext_prompts.json")
    if os.path.exists(cache):
        with open(cache) as f:
            rows = json.load(f)
    else:
        from datasets import load_dataset
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
        rows = []
        for r in ds:
            t = r["text"].strip()
            if not t or t.startswith("=") or "<unk>" in t:
                continue
            t = re.sub(r"\s+([,.;:)])", r"\1", t).replace(" @-@ ", "-").replace(" @,@ ", ",") \
                 .replace(" @.@ ", ".").replace("( ", "(").replace(" 's", "'s").replace(" n't", "n't")
            w = t.split()
            if len(w) >= 200:
                rows.append({"prefix": " ".join(w[:prefix_words]), "full": " ".join(w[:260])})
        random.Random(0).shuffle(rows)
        rows = rows[:2000]
        with open(cache, "w") as f:
            json.dump(rows, f, ensure_ascii=False)
    out = []
    for i, r in enumerate(rows[:n]):
        out.append({"id": f"webtext_{i:04d}", "family": "webtext", "split": "test",
                    "messages": _user("Continue the following encyclopedia passage in the same "
                                      "style for several paragraphs. Output only the "
                                      "continuation.\n\n" + r["prefix"]),
                    "max_new": max_new, "meta": {"human": r["full"]}})
    return out


LOADERS = {"mmlu_raw": load_mmlu_raw, "mmlu5": load_mmlu5, "loop": load_loop, "attack": load_attack, "longform": load_longform,
           "gsm8k": load_gsm8k, "mmlu": load_mmlu, "mmlu_cot": load_mmlu_cot,
           "struct": load_struct, "mtbench": load_mtbench, "webtext": load_webtext}


def load_task(name: str, **kw):
    return LOADERS[name](**kw)
