#!/usr/bin/env python3
"""Does every model answer when started by the okyloom command with nothing set by hand? Run before any measurement and any release. For each GGUF: start, a sum and a fact with a known
answer, a code request, a 3K-token prompt with a word to find; no kernel error in the log, and no request over 60 s.
usage: smoke.py MODELS.json [names...]   exit code 1 when a model fails; OKYLOOM: another okyloom command to check, such as one from a ready archive"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import edits, speed

def check(m, extra):
    log = m["log"].replace(".log", "-edits.log"); at = os.path.getsize(log) if os.path.exists(log) else 0
    end, seen = None, []
    try:
        ask, end = edits.okyloom(m, extra)
        def t(name, text, n, good):
            t0 = time.time(); r, body = ask(text, n); ok = good(body) and time.time() - t0 < 60
            seen.append((name, ok, r["write"], "" if ok else body[:160]))
        t("sum", "What is 17 + 25? Answer with the number only.", 300, lambda s: "42" in s)
        t("fact", "What is the capital of Greece? One word.", 300, lambda s: "athens" in s.lower())
        t("code", "Write a Python function add(a, b) that returns their sum. Code only.", 500, lambda s: "def add" in s and "return" in s)
        t("find", "The secret word is PELICAN. Remember it.\n\n" + speed.TEXT[:9000] + "\n\nWhat was the secret word at the start? One word.", 400,
          lambda s: "pelican" in s.lower())
    except Exception as x: seen.append(("run", False, 0, f"{type(x).__name__}: {x}"[:200]))
    finally:
        if end: end()
    with open(log, errors="ignore") as f: f.seek(at); bad = [l for l in f if "no device code" in l or "HSA_STATUS_ERROR" in l or "error loading model" in l]
    if bad: seen.append(("log", False, 0, bad[0].strip()[:200]))
    return seen

if __name__ == "__main__":
    fine = True
    for m in json.load(open(sys.argv[1])):
        if sys.argv[2:] and m["name"] not in sys.argv[2:]: continue
        for extra in ([],):
            seen = check(m, extra); ok = all(s[1] for s in seen); fine &= ok
            print("PASS" if ok else "FAIL", m["name"], [s if not s[1] else (s[0], s[2]) for s in seen], flush=True)
    sys.exit(0 if fine else 1)
