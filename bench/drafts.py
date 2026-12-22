#!/usr/bin/env python3
"""Compare drafting settings on the edits of edits.py. A setting is match/min/start/max for ngram-mod.
usage: drafts.py OUT.jsonl MODELS.json SETTINGS NAME...   e.g. 24/48/0/64,16/8/8/64 "Qwen4 35B-A3B Q4" """
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import edits, speed
with open(sys.argv[1], "a") as out:
    for m in json.load(open(sys.argv[2])):
        if m["name"] not in sys.argv[4:]: continue
        for setting in sys.argv[3].split(","):
            match, low, start, high = setting.split("/")
            extra = ["--spec-type", "draft-mtp,ngram-mod" if m.get("mtp") else "ngram-mod"] + (["--spec-draft-n-max", str(m["mtp"])] if m.get("mtp") else [])
            extra += ["--spec-ngram-mod-n-match", match, "--spec-ngram-mod-n-min", low, "--spec-ngram-mod-n-start", start, "--spec-ngram-mod-n-max", high]
            row, end = dict(model=m["name"], setting=setting), None
            try:
                ask, end = edits.okyloom(m, extra); ask(speed.SHORT, 16)
                for kind, text in edits.TASKS + [("code", speed.SHORT)]:
                    r, body = ask(text, 3500 if kind != "code" else 400); row[kind] = r
                    if kind != "code": r["works"], r["changed"] = edits.judge(kind, body)
            except Exception as x: row["error"] = str(x)[:200]
            finally:
                if end: end()
            out.write(json.dumps(row) + "\n"); out.flush()
            print(m["name"][:15], setting, row.get("error") or " ".join(f"{k} {row[k]['write']}{'' if row[k].get('works', True) else ' BAD'}" for k in ("limit", "rename", "docs", "class", "patch", "code")), flush=True)
print("DONE")
