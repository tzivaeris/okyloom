#!/usr/bin/env python3
"""The okyloom command itself on real models: what it chose, how fast the file edit and new code are, and whether anything is left running.
usage: launcher.py MODELS.json [NAME=extra options...]   no names: every model"""
import json, os, shlex, signal, subprocess, sys, time, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import full, speed
M = {m["name"]: m for m in json.load(open(sys.argv[1])) if "okyloom" in m["engines"]}
for item in sys.argv[2:] or list(M):
    name, _, extra = item.partition("="); m = M[name]; t0 = time.time(); log = open("/tmp/okyloom-launcher.log", "w")
    p = subprocess.Popen([os.environ.get("OKYLOOM") or os.path.join(speed.OKY, "..", "..", "okyloom"), "serve", m["gguf"], "--port", str(speed.PORT), "-c", "40960", "--jinja", "--no-webui"]
                         + m.get("no_think", []) + shlex.split(extra), stdout=log, stderr=log)
    row = dict(model=name, extra=extra)
    try:
        while True:
            try: urllib.request.urlopen(f"http://127.0.0.1:{speed.PORT}/health", timeout=2); break
            except OSError:
                if p.poll() is not None or time.time() - t0 > 240: raise RuntimeError("no start: " + open(log.name).read()[-400:])
                time.sleep(0.5)
        row["start_s"] = round(time.time() - t0, 1)
        def ask(text, n):
            r = speed.post(f"http://127.0.0.1:{speed.PORT}/v1/chat/completions", {"messages": [{"role": "user", "content": text}], "max_tokens": n, "temperature": 0, "seed": 1,
                "cache_prompt": False, "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False}}, timeout=300)
            return r["timings"], r["choices"][0]["message"].get("content") or ""
        ask(speed.prompt(8000), 8)
        for task, text, n in full.TASKS:
            t, body = ask(text(), n); row[task] = round(t["predicted_per_second"], 1)
            if task.startswith("read"): row[task + "_read"] = round(t["prompt_per_second"])
            if task == "edit": row["copied"] = full.copied(body)
        row["card_mib"] = speed.card_mib()
    except Exception as x: row["error"] = str(x)[:500]
    p.send_signal(signal.SIGTERM); row["exit"] = p.wait(40); time.sleep(2)
    row["left"] = subprocess.run(["pgrep", "-f", f"llama-server.*--port {speed.PORT}"], capture_output=True, text=True).stdout.split()
    print(json.dumps(row), flush=True)
