#!/usr/bin/env python3
"""Reading speed of one model through the okyloom command, with a fresh prompt every time.
usage: reading.py GGUF TOKENS[,TOKENS...] ROUNDS [okyloom options...]   (environment variables are passed on to the server)
Prints one JSON line per prompt: tokens read, tok/s, and the text written at temperature 0 (to compare builds).
OKYLOOM: another okyloom command to measure, for example one from a ready archive.
READING_FIXED=1 uses the same prompt in every run, so two builds can be compared by their text."""
import json, os, signal, subprocess, sys, time, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import speed
PORT = 8809
here = os.path.dirname(os.path.abspath(__file__))
gguf, sizes, rounds, extra = sys.argv[1], [int(x) for x in sys.argv[2].split(",")], int(sys.argv[3]), sys.argv[4:]
log = open(os.environ.get("READING_LOG", os.path.join(here, "results", "logs", "reading.log")), "w")
import socket
if socket.socket().connect_ex(("127.0.0.1", PORT)) == 0: sys.exit(f"port {PORT} is taken: another server would be measured")
p = subprocess.Popen([os.environ.get("OKYLOOM") or os.path.join(here, "..", "okyloom"), "serve", gguf, "--port", str(PORT), "-c", "40960"] + extra, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
def ask(text, n):
    return speed.post(f"http://127.0.0.1:{PORT}/completion", dict(prompt=text, n_predict=n, temperature=0, cache_prompt=False))
signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped"))  # so the server ends too
try:
    t0 = time.time()
    while True:
        try: urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3); break
        except Exception:
            if p.poll() is not None: sys.exit("server exited, see the log")
            if time.time() - t0 > 400: sys.exit("no start in 400 s")
            time.sleep(1)
    ask("Say hello.", 8)
    for r in range(rounds):
        for n in sizes:
            text = speed.prompt(n)
            if os.environ.get("READING_FIXED"): text = f"[{r}-{n}]" + text[34:]
            d = ask(text, 24); t = d["timings"]
            print(json.dumps(dict(round=r, tokens=t["prompt_n"], read=round(t["prompt_per_second"]), seconds=round(t["prompt_ms"] / 1000, 2), write=round(t["predicted_per_second"], 1), text=d["content"])), flush=True)
finally:
    if p.poll() is None:
        os.killpg(p.pid, signal.SIGINT)
        try: p.wait(30)
        except subprocess.TimeoutExpired: os.killpg(p.pid, signal.SIGKILL)
