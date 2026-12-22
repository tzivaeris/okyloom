#!/usr/bin/env python3
"""Speed of Okyloom (llama-server) against Ollama on the same GGUF files.
For each model and engine: load time, card and RAM use, writing speed at an empty context and after 8K and 32K tokens,
reading speed of 8K and 32K prompts. Every request starts with a fresh marker, so no prompt cache is reused.
usage: speed.py OUT.jsonl MODELS.json [names...]"""
import json, os, subprocess, sys, time, urllib.request, uuid, signal

OKY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build", "bin")
ROCM = os.environ.get("ROCM_WHEELS", "")
PORT = 8808
TEXT = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "llama-model.cpp"), errors="ignore").read()

def post(url, body, timeout=900):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))

def card_mib():
    try:
        out = subprocess.run(["rocm-smi", "--showmeminfo", "vram", "--json"], capture_output=True, text=True).stdout
        d = json.loads(out); return round(int(list(d.values())[0]["VRAM Total Used Memory (B)"]) / 2**20)
    except Exception: return None

def rss_mib(pid):
    try:
        tot = 0
        for p in [pid] + [int(c) for c in open(f"/proc/{pid}/task/{pid}/children").read().split()]:
            for l in open(f"/proc/{p}/status"):
                if l.startswith(("VmRSS", "RssShmem")) and l.startswith("VmRSS"): tot += int(l.split()[1])
        return round(tot / 1024)
    except Exception: return None

def prompt(n_tokens):
    chars = int(n_tokens * 3.2)
    body = (TEXT * (chars // len(TEXT) + 1))[:chars]
    return f"[{uuid.uuid4().hex}] Summarise in one sentence what this code does.\n\n{body}"

SHORT = "Write a Python function that merges overlapping intervals, with a docstring and five tests."

class Okyloom:
    def __init__(self, m):
        self.m = m
    def start(self):
        env = dict(os.environ, GGML_CUDA_DISABLE_GRAPHS="1",
                   LD_LIBRARY_PATH=f"{OKY}:{ROCM}/_rocm_sdk_core/lib:{ROCM}/_rocm_sdk_libraries_gfx110X_dgpu/lib")
        args = [f"{OKY}/llama-server", "-m", self.m["gguf"], "--host", "127.0.0.1", "--port", str(PORT), "-c", "40960",
                "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on", "--fit", "on", "--moe-cache-fit", "-fitt", "2048", "-np", "1", "--jinja",
                "--threads", "16", "--no-webui"] + self.m.get("oky_args", [])
        self.log = open(self.m["log"], "w")
        t0 = time.time()
        self.p = subprocess.Popen(args, env=env, stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)
        while True:
            try: urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3); break
            except Exception:
                if self.p.poll() is not None: raise RuntimeError("server exited")
                if time.time() - t0 > 600: raise RuntimeError("no start in 600 s")
                time.sleep(2)
        self.ask(SHORT, 8)
        return time.time() - t0
    def ask(self, text, n):
        r = post(f"http://127.0.0.1:{PORT}/v1/chat/completions", {"messages": [{"role": "user", "content": text}],
                 "max_tokens": n, "temperature": 0, "seed": 1, "cache_prompt": False})
        t = r["timings"]
        return dict(prompt_n=t["prompt_n"], read=t["prompt_per_second"], gen_n=t["predicted_n"], write=t["predicted_per_second"])
    def mem(self): return card_mib(), rss_mib(self.p.pid)
    def stop(self):
        os.killpg(self.p.pid, signal.SIGTERM)
        try: self.p.wait(60)
        except Exception: os.killpg(self.p.pid, signal.SIGKILL)
        time.sleep(5)

class Ollama:
    def __init__(self, m):
        self.m = m
    def body(self, text, n):
        return {"model": self.m["ollama"], "messages": [{"role": "user", "content": text}], "stream": False, "think": False,
                "options": {"num_ctx": 40960, "num_predict": n, "temperature": 0, "seed": 1}}
    def start(self):
        t0 = time.time(); self.ask(SHORT, 8); return time.time() - t0
    def ask(self, text, n):
        try: r = post("http://127.0.0.1:11434/api/chat", self.body(text, n))
        except urllib.error.HTTPError:
            b = self.body(text, n); b.pop("think"); r = post("http://127.0.0.1:11434/api/chat", b)
        return dict(prompt_n=r.get("prompt_eval_count"), read=r.get("prompt_eval_count", 0) / max(r.get("prompt_eval_duration", 1), 1) * 1e9,
                    gen_n=r.get("eval_count"), write=r.get("eval_count", 0) / max(r.get("eval_duration", 1), 1) * 1e9)
    def mem(self):
        ps = json.load(urllib.request.urlopen("http://127.0.0.1:11434/api/ps"))
        held = [x for x in ps.get("models", []) if x["name"] == self.m["ollama"]]
        share = round(held[0]["size_vram"] / held[0]["size"], 2) if held else None
        return card_mib(), share
    def stop(self):
        post("http://127.0.0.1:11434/api/generate", {"model": self.m["ollama"], "keep_alive": 0})
        time.sleep(8)

def run(out, m, engine):
    e = (Okyloom if engine == "okyloom" else Ollama)(m)
    row = dict(model=m["name"], engine=engine, when=time.strftime("%F %T"))
    try:
        row["load_s"] = round(e.start(), 1)
        e.ask(prompt(8000), 8)  # warm-up: on a cold page cache the first long prompt reads experts from disk
        row["card_mib"], row["host"] = e.mem()
        row["write_0"] = e.ask(SHORT, 256)
        row["read_8k"] = e.ask(prompt(8000), 128)
        row["read_32k"] = e.ask(prompt(32000), 128)
    except Exception as x:
        row["error"] = str(x)[:300]
    finally:
        try: e.stop()
        except Exception: pass
    out.write(json.dumps(row) + "\n"); out.flush(); print(json.dumps(row), flush=True)

if __name__ == "__main__":
    models = json.load(open(sys.argv[2]))
    names = sys.argv[3:] or [m["name"] for m in models]
    with open(sys.argv[1], "a") as out:
        for m in models:
            if m["name"] not in names: continue
            for engine in m["engines"]:
                run(out, m, engine)
