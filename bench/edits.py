#!/usr/bin/env python3
"""How much drafting helps as an edit grows: one name, a name used everywhere, type hints and docstrings, a rewrite as a class, and a
search-and-replace answer as coding agents send it. The returned module is run against its tests in an empty jail (bubblewrap).
usage: edits.py OUT.jsonl MODELS.json [--rounds N] [names...]"""
import difflib, json, os, re, signal, subprocess, sys, time, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import speed
E = os.path.join(os.path.dirname(os.path.abspath(__file__)), "edits"); SOURCE = open(E + "/stock.py").read(); FENCED = "```python\n" + SOURCE + "```\n\n"
WHOLE = " Return the whole file in one code block and nothing else."
TASKS = [("limit", FENCED + "Rename the constant LOW to THRESHOLD." + WHOLE),
         ("rename", FENCED + "Rename the variable `item` to `product` everywhere it is used as a name. Keep the text of messages." + WHOLE),
         ("docs", FENCED + "Add type hints to every function, the return type too, and a one-line docstring to each. Change nothing else." + WHOLE),
         ("class", FENCED + "Turn this module into a class Stock that holds the list as self.items. load and restore become classmethods that return a Stock; "
                   "the other functions become methods with the same names, arguments and results, without the items argument. Keep the constant LOW." + WHOLE),
         ("patch", FENCED + "Make take() also refuse a count that is not an int, with TypeError. Answer only with the function take before the change in one code block, "
                   "copied exactly, and after the change in a second code block.")]

def blocks(text): return re.findall(r"```\w*\n(.*?)```", text, re.S)
def judge(kind, text):
    b = blocks(text)
    if kind == "patch":
        if len(b) != 2 or SOURCE.count(b[0].strip("\n")) != 1: return False, None
        code, kind = SOURCE.replace(b[0].strip("\n"), b[1].strip("\n")), "plain"
        if "TypeError" not in b[1]: return False, None
        changed = None
    else:
        code = b[0] if b else text
        changed = round(1 - difflib.SequenceMatcher(None, SOURCE.splitlines(), code.splitlines(), False).ratio(), 2)
    jail = ["bwrap", "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64", "--ro-bind", E, "/e",
            "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--unshare-all", "--die-with-parent", "--clearenv", "/usr/bin/python3", "-I", "/e/check.py", kind]
    try: return subprocess.run(jail, input=code, capture_output=True, text=True, timeout=20).returncode == 0, changed
    except subprocess.TimeoutExpired: return False, changed

def okyloom(m, extra):
    log = open(m["log"].replace(".log", "-edits.log"), "a"); t0 = time.time()
    p = subprocess.Popen([os.environ.get("OKYLOOM") or os.path.join(speed.OKY, "..", "..", "okyloom"), "serve", m["gguf"], "--port", str(speed.PORT), "-c", "40960", "--jinja", "--no-webui"]
                         + m.get("no_think", []) + extra, stdout=log, stderr=log)
    def end(): p.send_signal(signal.SIGTERM); p.wait(60); time.sleep(3)
    def ask(text, n):
        r = speed.post(f"http://127.0.0.1:{speed.PORT}/v1/chat/completions", {"messages": [{"role": "user", "content": text}], "max_tokens": n, "temperature": 0, "seed": 1,
            "cache_prompt": False, "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False}}, timeout=400); t = r["timings"]
        return dict(write=round(t["predicted_per_second"], 1), gen_n=t["predicted_n"], accepted=t.get("draft_n_accepted"), drafted=t.get("draft_n")), r["choices"][0]["message"].get("content") or ""
    while True:
        try: urllib.request.urlopen(f"http://127.0.0.1:{speed.PORT}/health", timeout=2); return ask, end
        except OSError:
            if p.poll() is not None or time.time() - t0 > 240: end(); raise RuntimeError("no start")
            time.sleep(0.5)

def ollama(m, _):
    url = "http://127.0.0.1:11434/api/"
    def ask(text, n):
        r = speed.post(url + "chat", {"model": m["ollama"], "messages": [{"role": "user", "content": text}], "stream": False, "think": False,
                       "options": {"num_ctx": 40960, "num_predict": n, "temperature": 0, "seed": 1}}, timeout=400)
        return dict(write=round(r["eval_count"] / r["eval_duration"] * 1e9, 1), gen_n=r["eval_count"]), r["message"].get("content") or ""
    def end(): speed.post(url + "generate", {"model": m["ollama"], "keep_alive": 0}); time.sleep(8)
    return ask, end

if __name__ == "__main__":
    a = sys.argv[1:]; rounds = 2
    if "--rounds" in a: i = a.index("--rounds"); rounds = int(a[i + 1]); del a[i:i + 2]
    keep = os.path.join(os.path.dirname(a[0]), "edits-replies"); os.makedirs(keep, exist_ok=True)
    with open(a[0], "a") as out:
        for turn in range(1, rounds + 1):
            for m in json.load(open(a[1])):
                if (a[2:] and m["name"] not in a[2:]) or "okyloom" not in m["engines"]: continue
                engines = [("okyloom", okyloom, [])] + ([("ollama", ollama, [])] if m.get("ollama") else []) + ([("no drafting", okyloom, ["--spec-type", "none"])] if turn == 1 else [])
                for name, make, extra in engines if turn % 2 else engines[::-1]:
                    row, end = dict(model=m["name"], engine=name, round=turn), None
                    try:
                        ask, end = make(m, extra); ask(speed.SHORT, 16)
                        for kind, text in TASKS:
                            t0 = time.time(); r, body = ask(text, 3500); r["wall"] = round(time.time() - t0, 1); r["works"], r["changed"] = judge(kind, body); row[kind] = r
                            open(f"{keep}/{re.sub(r'[^A-Za-z0-9.]+', '-', m['name'])}-{name.replace(' ', '')}-{turn}-{kind}.txt", "w").write(body)
                    except Exception as x: row["error"] = f"{type(x).__name__}: {x}"[:250]
                    finally:
                        if end:
                            try: end()
                            except Exception: pass
                    out.write(json.dumps(row) + "\n"); out.flush(); print(json.dumps(row), flush=True)
    print("DONE")
