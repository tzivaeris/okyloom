#!/usr/bin/env python3
"""Okyloom and Ollama on the same GGUF, the same requests, thinking off, several rounds with the order turned each round.
Tasks: new code, a file returned with one change, 8K and 32K prompts. Records speed, card memory, power and the text's hash.
"okyloom ngram" drafts from text already seen (--spec-default), "okyloom mtp" with the model's own drafting head ("mtp" in
MODELS.json: tokens drafted at a time), which Ollama turns on by itself for a model that has one.
"no_think" in MODELS.json: arguments for a model whose template cannot turn thinking off.
usage: full.py OUT.jsonl MODELS.json [--rounds N] [names...]"""
import difflib, glob, hashlib, json, os, re, signal, subprocess, sys, threading, time, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import speed

CTX = 40960
SOURCE = "".join(open(os.path.join(speed.OKY, "..", "..", "scripts", "moe-cache-tune.py")).readlines()[:110])
TASKS = [("code", lambda: speed.SHORT, 400),
         ("edit", lambda: "Return this whole file unchanged, except rename the variable `args` to `options`. Only the code.\n\n" + SOURCE, 3000),
         ("read_8k", lambda: speed.prompt(8000), 128), ("read_32k", lambda: speed.prompt(32000), 128)]
WANTED = re.sub(r"\bargs\b", "options", SOURCE).strip().splitlines()

def copied(text):  # how much of the wanted file came back, 1.0 when every line did
    m = re.search(r"```\w*\n(.*?)(```|$)", text, re.S)
    return round(difflib.SequenceMatcher(None, WANTED, (m[1] if m else text).strip().splitlines(), False).ratio(), 3)

POWER = max(glob.glob("/sys/class/drm/card[0-9]/device/hwmon/hwmon*/power1_average"),
            key=lambda f: int(open(os.path.join(f.split("/hwmon")[0], "mem_info_vram_total")).read()))

class Watts:
    def __enter__(self):
        self.seen, self.stop = [], threading.Event(); self.th = threading.Thread(target=self.look); self.th.start(); return self
    def look(self):
        while not self.stop.wait(0.25): self.seen.append(int(open(POWER).read()) / 1e6)
    def __exit__(self, *_): self.stop.set(); self.th.join()

def okyloom(m, extra):
    env = dict(os.environ, GGML_CUDA_DISABLE_GRAPHS="1", LD_LIBRARY_PATH=f"{speed.OKY}:{speed.ROCM}/_rocm_sdk_core/lib:{speed.ROCM}/_rocm_sdk_libraries_gfx110X_dgpu/lib")
    log = open(m["log"].replace(".log", "-full.log"), "a")
    p = subprocess.Popen([f"{speed.OKY}/llama-server", "-m", m["gguf"], "--host", "127.0.0.1", "--port", str(speed.PORT), "-c", str(CTX), "-ctk", "q8_0",
        "-ctv", "q8_0", "-fa", "on", "--fit", "on", "--moe-cache-fit", "-fitt", "2048", "-np", "1", "--jinja", "--threads", "16", "--no-webui"]
        + m.get("oky_args", []) + m.get("no_think", []) + extra, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    t0 = time.time()
    def end():
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGTERM)
            try: p.wait(40)
            except Exception: os.killpg(p.pid, signal.SIGKILL)
        time.sleep(4)
    def ask(text, n):
        r = speed.post(f"http://127.0.0.1:{speed.PORT}/v1/chat/completions", {"messages": [{"role": "user", "content": text}], "max_tokens": n,
                       "temperature": 0, "seed": 1, "cache_prompt": False, "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False}}, timeout=300)
        t, msg = r["timings"], r["choices"][0]["message"]
        return dict(prompt_n=t["prompt_n"], read=round(t["prompt_per_second"]), gen_n=t["predicted_n"], write=round(t["predicted_per_second"], 1),
                    drafted=t.get("draft_n"), accepted=t.get("draft_n_accepted"), thought=len(msg.get("reasoning_content") or ""), text=msg.get("content") or "")
    while True:
        try: urllib.request.urlopen(f"http://127.0.0.1:{speed.PORT}/health", timeout=3); return ask, end
        except Exception:
            if p.poll() is not None or time.time() - t0 > 300: end(); raise RuntimeError("the server did not start")
            time.sleep(1)

def ollama(m, _):
    url = "http://127.0.0.1:11434/api/"
    def ask(text, n):
        r = speed.post(url + "chat", {"model": m["ollama"], "messages": [{"role": "user", "content": text}], "stream": False, "think": False,
                       "options": {"num_ctx": CTX, "num_predict": n, "temperature": 0, "seed": 1}}, timeout=300)
        return dict(prompt_n=r["prompt_eval_count"], read=round(r["prompt_eval_count"] / r["prompt_eval_duration"] * 1e9), gen_n=r["eval_count"],
                    write=round(r["eval_count"] / r["eval_duration"] * 1e9, 1), thought=len(r["message"].get("thinking") or ""), text=r["message"].get("content") or "")
    def end(): speed.post(url + "generate", {"model": m["ollama"], "keep_alive": 0}); time.sleep(8)
    return ask, end

def one(out, m, name, make, extra, turn):
    row, end = dict(model=m["name"], engine=name, round=turn, when=time.strftime("%F %T")), None
    try:
        t0 = time.time(); ask, end = make(m, extra); ask(speed.SHORT, 8); row["load_s"] = round(time.time() - t0, 1)
        ask(speed.prompt(8000), 8)
        for task, text, n in TASKS:
            with Watts() as w: r = ask(text(), n)
            body = r.pop("text"); row[task] = dict(r, watts=round(sum(w.seen) / max(len(w.seen), 1)), sha=hashlib.sha256(body.encode()).hexdigest()[:10], chars=len(body), **({"copied": copied(body)} if task == "edit" else {}))
        row["card_mib"] = speed.card_mib()
    except Exception as x: row["error"] = f"{type(x).__name__}: {x}"[:250]
    finally:
        if end:
            try: end()
            except Exception: pass
    out.write(json.dumps(row) + "\n"); out.flush(); print(json.dumps(row), flush=True)

if __name__ == "__main__":
    a = sys.argv[1:]; rounds = 3
    if "--rounds" in a: i = a.index("--rounds"); rounds = int(a[i + 1]); del a[i:i + 2]
    with open(a[0], "a") as out:
        for turn in range(1, rounds + 1):
            for m in json.load(open(a[1])):
                if a[2:] and m["name"] not in a[2:]: continue
                mtp = ["--spec-draft-n-max", str(m["mtp"])] if m.get("mtp") else []
                engines = [("okyloom", okyloom, []), ("okyloom ngram", okyloom, ["--spec-default"])] + ([
                    ("okyloom mtp", okyloom, ["--spec-type", "draft-mtp"] + mtp),
                    ("okyloom mtp+ngram", okyloom, ["--spec-type", "draft-mtp,ngram-mod"] + mtp)] if mtp else []) + ([("ollama", ollama, [])] if m.get("ollama") else [])
                engines = [e for e in engines if e[0].split()[0] in m["engines"]]
                k = (turn - 1) % len(engines)
                for name, make, extra in engines[k:] + engines[:k]: one(out, m, name, make, extra, turn)
