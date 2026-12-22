#!/usr/bin/env python3
"""How the host experts' memory mode changes the speed of a mixture-of-experts model larger than the card.
For each case: short writing after a warm-up, a 2K prompt, and the server's CPU time in user and kernel mode meanwhile.
usage: hostmem.py OUT.jsonl GGUF [case...]"""
import json, os, signal, subprocess, sys, time, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import speed

CASES = {  # name: (arguments, environment)
    "mmap": (["-lm", "mmap"], {}),
    "auto": ([], {}),
    "mmap direct": (["-lm", "mmap"], {"LLAMA_MOE_CACHE_DIRECT_IO": "1"}),
    "mmap cpu half": (["-lm", "mmap", "--moe-cache-cpu-share", "0.5"], {}),
}

def cpu(pid):
    f = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split(); hz = os.sysconf("SC_CLK_TCK")
    return int(f[11]) / hz, int(f[12]) / hz

def ask(pid, text, n):
    u0, s0 = cpu(pid); t0 = time.time()
    r = speed.post(f"http://127.0.0.1:{speed.PORT}/v1/chat/completions", {"messages": [{"role": "user", "content": text}],
                   "max_tokens": n, "temperature": 0, "seed": 1, "cache_prompt": False}, timeout=180)
    u1, s1 = cpu(pid); t = r["timings"]
    return dict(write=round(t["predicted_per_second"], 2), read=round(t["prompt_per_second"]), prompt_n=t["prompt_n"], gen_n=t["predicted_n"],
                wall=round(time.time() - t0, 1), user=round(u1 - u0, 1), kernel=round(s1 - s0, 1))

for name in sys.argv[3:] or CASES:
    extra, env = CASES[name]; row = dict(case=name); p = None
    try:
        env = dict(os.environ, GGML_CUDA_DISABLE_GRAPHS="1", **env,
                   LD_LIBRARY_PATH=f"{speed.OKY}:{speed.ROCM}/_rocm_sdk_core/lib:{speed.ROCM}/_rocm_sdk_libraries_gfx110X_dgpu/lib")
        log = open(os.path.join(os.path.dirname(sys.argv[1]), "logs", f"hostmem-{name.replace(' ', '-')}.log"), "w")
        t0 = time.time()
        p = subprocess.Popen([f"{speed.OKY}/llama-server", "-m", sys.argv[2], "--host", "127.0.0.1", "--port", str(speed.PORT), "-c", "16384",
            "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on", "--fit", "on", "-cmoe", "--moe-cache-fit", "-np", "1", "--jinja", "--threads", "16",
            "--no-webui"] + extra, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        while True:
            try: urllib.request.urlopen(f"http://127.0.0.1:{speed.PORT}/health", timeout=3); break
            except Exception:
                if p.poll() is not None: raise RuntimeError("server exited")
                if time.time() - t0 > 180: raise RuntimeError("no start in 180 s")
                time.sleep(1)
        row["load_s"] = round(time.time() - t0, 1)
        row["first"] = ask(p.pid, speed.SHORT, 24)
        row["write"] = ask(p.pid, speed.SHORT, 48)
        row["read"] = ask(p.pid, speed.prompt(2000), 24)
        row["after"] = ask(p.pid, speed.SHORT, 48)
    except Exception as x: row["error"] = str(x)[:200]
    finally:
        if p and p.poll() is None:
            os.killpg(p.pid, signal.SIGTERM)
            try: p.wait(40)
            except Exception: os.killpg(p.pid, signal.SIGKILL)
        time.sleep(4)
    open(sys.argv[1], "a").write(json.dumps(row) + "\n"); print(json.dumps(row), flush=True)
