#!/usr/bin/env python3
"""What makes a model larger than the card fall from full speed after a long prompt: context size, files not yet in RAM, or too little
of the card left free (--fit-target).
usage: slowdown.py OUT.jsonl GGUF GGUF2 [case...]"""
import collections, glob, json, os, signal, subprocess, sys, threading, time, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import speed

CASES = {"warm c16k": (16384, False, []), "warm c40k": (40960, False, []), "cold c40k": (40960, True, []),
         "cold c40k ub2k": (40960, True, ["-ub", "2048", "-b", "2048"]),
         "c40k margin 2G": (40960, False, ["-fitt", "2048"]), "c40k margin 1.5G": (40960, False, ["-fitt", "1536"]), "c40k margin 1G": (40960, False, ["-fitt", "1024"])}
CARD = next(d for d in glob.glob("/sys/class/drm/card[0-9]/device") if open(d + "/device").read().strip() == "0x744c")
num = lambda f: int(open(CARD + "/" + f).read())

def disk(pid): return int([l for l in open(f"/proc/{pid}/io") if l.startswith("read_bytes")][0].split()[1])
def cpu(pid):
    f = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split(); return int(f[11]) / 100, int(f[12]) / 100, int(f[9])

def ask(pid, text, n):
    where, busy, stop = collections.Counter(), [], threading.Event()
    def look():
        while not stop.wait(0.2):
            try: where[open(f"/proc/{pid}/wchan").read() or "running"] += 1; busy.append(num("gpu_busy_percent"))
            except Exception: pass
    th = threading.Thread(target=look); th.start(); a, d0, t0 = cpu(pid), disk(pid), time.time()
    try:
        t = speed.post(f"http://127.0.0.1:{speed.PORT}/v1/chat/completions", {"messages": [{"role": "user", "content": text}],
                       "max_tokens": n, "temperature": 0, "seed": 1, "cache_prompt": False}, timeout=150)["timings"]
        r = dict(write=round(t["predicted_per_second"], 1), read=round(t["prompt_per_second"]), n=t["prompt_n"])
    except Exception as x: r = dict(error=str(x)[:80])
    stop.set(); th.join(); b = cpu(pid)
    mem = {l.split(":")[0]: int(l.split()[1]) // 1024 for l in open("/proc/meminfo")}
    return dict(r, wall=round(time.time() - t0, 1), user=round(b[0] - a[0], 1), kernel=round(b[1] - a[1], 1), majflt=b[2] - a[2],
                disk_mib=(disk(pid) - d0) >> 20, vram=num("mem_info_vram_used") >> 20, gtt=num("mem_info_gtt_used") >> 20,
                busy=round(sum(busy) / max(len(busy), 1)), free=mem["MemFree"], cached=mem["Cached"], where=where.most_common(3))

files = sys.argv[2:4]
for name in sys.argv[4:] or CASES:
    ctx, cold, extra = CASES[name]; row = dict(case=name); p = None
    try:
        if cold:
            for f in files:
                fd = os.open(f, os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
        env = dict(os.environ, GGML_CUDA_DISABLE_GRAPHS="1", LD_LIBRARY_PATH=f"{speed.OKY}:{speed.ROCM}/_rocm_sdk_core/lib:{speed.ROCM}/_rocm_sdk_libraries_gfx110X_dgpu/lib")
        log = open(os.path.join(os.path.dirname(sys.argv[1]), "logs", f"slow-{name.replace(' ', '-')}.log"), "w"); t0 = time.time()
        p = subprocess.Popen([f"{speed.OKY}/llama-server", "-m", files[0], "--host", "127.0.0.1", "--port", str(speed.PORT), "-c", str(ctx),
            "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on", "--fit", "on", "-cmoe", "--moe-cache-fit", "-lm", "mmap", "-np", "1", "--jinja",
            "--threads", "16", "--no-webui"] + extra, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        while True:
            try: urllib.request.urlopen(f"http://127.0.0.1:{speed.PORT}/health", timeout=3); break
            except Exception:
                if p.poll() is not None: raise RuntimeError("server exited")
                if time.time() - t0 > 180: raise RuntimeError("no start in 180 s")
                time.sleep(1)
        row["load_s"] = round(time.time() - t0, 1)
        for step, text, n in (("short", speed.SHORT, 32), ("long", speed.prompt(8000), 16), ("short again", speed.SHORT, 32)):
            row[step] = ask(p.pid, text, n)
            if "error" in row[step]: break
    except Exception as x: row["error"] = str(x)[:200]
    finally:
        if p and p.poll() is None:
            os.killpg(p.pid, signal.SIGTERM)
            try: p.wait(40)
            except Exception: os.killpg(p.pid, signal.SIGKILL)
        time.sleep(4)
    open(sys.argv[1], "a").write(json.dumps(row) + "\n"); print(json.dumps(row), flush=True)
