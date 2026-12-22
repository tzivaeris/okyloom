#!/usr/bin/env python3
"""A model larger than RAM, without a larger model: Mistral 5 Nano (46.5 GB of experts) under a cgroup memory limit.
Each case drops the model's pages from the page cache first (posix_fadvise DONTNEED), then starts llama-server in a
systemd scope with MemoryMax and no swap, and measures writing at an empty context and reading an 8K prompt.
Cases already in OUT.jsonl are skipped.
usage: ramlimit.py OUT.jsonl GGUF [GGUF...]"""
import json, os, subprocess, sys, time, signal, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import speed

CASES = [  # name, MemoryMax, load mode, LLAMA_MOE_CACHE_DIRECT_IO
    ("mmap, no limit", None, "mmap", None),
    ("mmap, 40 GB", "40G", "mmap", None),
    ("mmap, 30 GB", "30G", "mmap", None),
    ("mmap, 30 GB, direct I/O off", "30G", "mmap", "0"),
    ("mmap, 20 GB", "20G", "mmap", None),
    ("mmap, 20 GB, direct I/O off", "20G", "mmap", "0"),
]

def evict(paths):
    for p in paths:
        fd = os.open(p, os.O_RDONLY)
        try: os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally: os.close(fd)

def main():
    out, ggufs = sys.argv[1], sys.argv[2:]
    done = {json.loads(l)["case"] for l in open(out)} if os.path.exists(out) else set()
    for name, limit, lm, dio in CASES:
        if name in done: continue
        evict(ggufs); time.sleep(2)
        env = dict(os.environ, GGML_CUDA_DISABLE_GRAPHS="1",
                   LD_LIBRARY_PATH=f"{speed.OKY}:{speed.ROCM}/_rocm_sdk_core/lib:{speed.ROCM}/_rocm_sdk_libraries_gfx110X_dgpu/lib")
        if dio is not None: env["LLAMA_MOE_CACHE_DIRECT_IO"] = dio
        args = [f"{speed.OKY}/llama-server", "-m", ggufs[0], "--host", "127.0.0.1", "--port", str(speed.PORT), "-c", "16384",
                "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on", "--fit", "on", "-cmoe", "--moe-cache-fit", "-fitt", "2048", "-lm", lm,
                "-np", "1", "--jinja", "--threads", "16", "--no-webui"]
        if limit:
            args = ["systemd-run", "--user", "--scope", "--quiet", "-p", f"MemoryMax={limit}", "-p", "MemorySwapMax=0"] + args
        log = open(os.path.join(os.path.dirname(out), "logs", f"ram-{name.replace(' ', '').replace(',', '_').replace('/', '')}.log"), "w")
        row = dict(case=name, limit=limit, load_mode=lm, direct_io=dio, when=time.strftime("%F %T"))
        t0 = time.time()
        p = subprocess.Popen(args, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while True:
                try: urllib.request.urlopen(f"http://127.0.0.1:{speed.PORT}/health", timeout=3); break
                except Exception:
                    if p.poll() is not None: raise RuntimeError("server exited")
                    if time.time() - t0 > 900: raise RuntimeError("no start in 900 s")
                    time.sleep(2)
            row["load_s"] = round(time.time() - t0, 1)
            e = speed.Okyloom({}); 
            e.ask(speed.SHORT, 8)
            row["write_0"] = e.ask(speed.SHORT, 256)
            row["write_0b"] = e.ask(speed.SHORT + " Use type hints.", 256)
            row["read_8k"] = e.ask(speed.prompt(8000), 64)
        except Exception as x:
            row["error"] = str(x)[:300]
        finally:
            os.killpg(p.pid, signal.SIGTERM)
            try: p.wait(60)
            except Exception: os.killpg(p.pid, signal.SIGKILL)
            time.sleep(5)
        with open(out, "a") as f: f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)

if __name__ == "__main__":
    main()
