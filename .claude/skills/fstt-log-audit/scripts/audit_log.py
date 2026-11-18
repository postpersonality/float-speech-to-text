#!/usr/bin/env python3
"""Аудит fstt.log для пополнения словаря замен.

scan      — фразы после последнего аудита, где текст первой модели после словаря
            расходится с эталонными моделями; с соседними фразами для контекста.
apply     — прогнать текущий словарь по фразам (проверка после записи).
mark TS   — записать дату аудита и метку последней просмотренной записи лога.
selftest  — самопроверка разбора лога.
"""
import argparse, datetime, difflib, json, re, sys
from pathlib import Path

SKILL = Path(__file__).resolve().parents[1]
APP = SKILL.parents[2]
LOG, DICT = APP / "fstt.log", APP / "configs/word_replacements.json"
STATE = APP / "configs/word_replacements.audit.json"  # рядом со словарём: .claude/skills из Bash-песочницы только на чтение


def load_apply():
    """Матчер словаря берём из fstt.py: импорт fstt тянет GTK и ONNX."""
    src, ns = (APP / "fstt.py").read_text(), {"re": re}
    for name in ("compile_word_replacements", "apply_word_replacements"):
        exec(re.search(r"^def " + name + r"\(.*?(?=^\S)", src, re.S | re.M).group(0), ns)
    rules = ns["compile_word_replacements"](json.loads(DICT.read_text()))
    return lambda text: ns["apply_word_replacements"](text, rules)


def utterances(lines, since=""):
    """Группирует raw-записи моделей до записи final в одну фразу."""
    raws = {}
    for line in lines:
        if line[8:27] <= since:  # строка начинается с {"ts": "YYYY-MM-DD HH:MM:SS"
            continue
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("event") == "start":
            raws = {}
        elif r.get("stage") == "raw":
            raws.setdefault(r["model"], []).append(r["text"].strip())
        elif r.get("stage") == "final":
            raw = {m: " ".join(t) for m, t in raws.items()}
            yield {"ts": r["ts"], "app": r.get("app"), "first": r["model"], "raw": raw}
            raws = {}


def words(text):
    return re.findall(r"\w+", text.lower().replace("ё", "е"))


def diffs(a, b):
    """Расхождения по словам: [(слова a, слова b)]."""
    a, b = words(a), words(b)
    ops = difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
    return [(" ".join(a[i1:i2]), " ".join(b[j1:j2])) for op, i1, i2, j1, j2 in ops if op != "equal"]


def scan(since, context):
    fix = load_apply()
    utts = list(utterances(LOG.open(encoding="utf-8", errors="replace"), since))
    flagged = 0
    for i, u in enumerate(utts):
        first = u["raw"].get(u["first"], "")
        fixed = fix(first)
        refs = {m: t for m, t in u["raw"].items() if m != u["first"]}
        found = {m: diffs(fixed, t) for m, t in refs.items()}
        if not any(found.values()):
            continue
        flagged += 1
        print(f"\n## {u['ts']} [{u['app']}]")
        for j in range(max(0, i - context), i):
            print(f"  до:    {utts[j]['raw'].get(utts[j]['first'], '')}")
        print(f"  {u['first']}: {first}" + (f"\n  после словаря: {fixed}" if fixed != first else ""))
        for m, t in refs.items():
            marks = " · ".join(f"{x or '∅'} ≠ {y or '∅'}" for x, y in found[m])
            print(f"  {m}: {t}" + (f"   | {marks}" if marks else ""))
        for j in range(i + 1, min(len(utts), i + 1 + context)):
            print(f"  после: {utts[j]['raw'].get(utts[j]['first'], '')}")
    last = utts[-1]["ts"] if utts else since
    print(f"\nс {since or 'начала лога'}: фраз {len(utts)}, с расхождениями {flagged}; последняя запись: {last}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan")
    s.add_argument("--since", help="метка 'YYYY-MM-DD HH:MM:SS'; по умолчанию log_until из configs/word_replacements.audit.json")
    s.add_argument("--context", type=int, default=2, help="соседних фраз до и после")
    a = sub.add_parser("apply")
    a.add_argument("phrases", nargs="+")
    m = sub.add_parser("mark")
    m.add_argument("until", help="последняя запись из вывода scan")
    sub.add_parser("selftest")
    args = ap.parse_args()

    if args.cmd == "scan":
        state = json.loads(STATE.read_text()) if STATE.exists() else {}
        scan(args.since or state.get("log_until", ""), args.context)
    elif args.cmd == "apply":
        fix = load_apply()
        for p in args.phrases:
            print(f"{p} → {fix(p)}")
    elif args.cmd == "mark":
        assert re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d", args.until), args.until
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        STATE.write_text(json.dumps({"checked_at": now, "log_until": args.until}, ensure_ascii=False, indent=2) + "\n")
        print(STATE.read_text(), end="")
    else:
        selftest()


def selftest():
    j = lambda **r: json.dumps(r, ensure_ascii=False)
    log = [
        j(ts="2026-01-01 10:00:00", stage="raw", model="e2e", text="старое", segment=0),
        j(ts="2026-01-01 10:00:00", stage="final", model="e2e", text="старое", app="x"),
        j(ts="2026-01-01 10:00:05", stage="raw", model="ref", text="Никакого лейтенси.", segment=0),
        j(ts="2026-01-01 10:00:05", stage="raw", model="e2e", text="Никакого late Inc.", segment=0),
        j(ts="2026-01-01 10:00:05", stage="final", model="e2e", text="Никакого late Inc.", app="x"),
        j(ts="2026-01-01 10:00:09", event="start"),
        j(ts="2026-01-01 10:00:10", stage="raw", model="e2e", text="Всё", segment=0),
        j(ts="2026-01-01 10:00:10", stage="raw", model="e2e", text="хорошо", segment=1),
        j(ts="2026-01-01 10:00:10", stage="final", model="e2e", text="Всё хорошо", app="x"),
    ]
    u = list(utterances(log, "2026-01-01 10:00:00"))
    assert [x["ts"] for x in u] == ["2026-01-01 10:00:05", "2026-01-01 10:00:10"], u
    assert u[0]["raw"] == {"ref": "Никакого лейтенси.", "e2e": "Никакого late Inc."}, u[0]
    assert u[1]["raw"] == {"e2e": "Всё хорошо"}, u[1]
    assert diffs(u[0]["raw"]["e2e"], u[0]["raw"]["ref"]) == [("late inc", "лейтенси")]
    assert diffs("Всё ещё", "все еще") == []
    print("selftest ok")


if __name__ == "__main__":
    main()
