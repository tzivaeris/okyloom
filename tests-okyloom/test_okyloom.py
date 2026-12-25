#!/usr/bin/env python3
"""The okyloom command against a fake server: choices, a stuck start, a failed start, ending. No card and no model needed."""
import json, os, signal, socket, struct, subprocess, sys, tempfile, time, unittest, urllib.request
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAKE = '''#!/usr/bin/env python3
import http.server, json, os, sys, time
d = os.environ["FAKE_DIR"]; n = len(os.listdir(d + "/starts")); open(f"{d}/starts/{n}", "w").write(json.dumps(sys.argv[1:]))
mode = os.environ.get("FAKE_MODE", "").split(",")
now = mode[n] if n < len(mode) else "ok"
print("loading", flush=True)
if now == "hang": time.sleep(600)
if now == "fail" or (now == "nomtp" and "draft-mtp" in " ".join(sys.argv)): print("bad model"); sys.exit(3)
if now == "slow":
    for _ in range(8): print("still loading", flush=True); time.sleep(0.5)
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self): self.send_response(200); self.end_headers(); self.wfile.write(b"{}")
    def log_message(self, *a): pass
http.server.HTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])), H).serve_forever()
'''

def gguf(path, tensors={}, **meta):
    s = lambda t: struct.pack("<Q", len(t)) + t.encode()
    items = [s("general.architecture") + struct.pack("<I", 8) + s("toy"), s("tokenizer.tokens") + struct.pack("<IIQ", 9, 8, 2) + s("a") + s("b")]
    items += [s("toy." + k) + struct.pack("<II", 4, v) for k, v in meta.items()]
    infos, at = [], 0
    for name, size in tensors.items(): infos.append(s(name) + struct.pack("<IQIQ", 1, size, 24, at)); at += size
    with open(path, "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", 3, len(infos), len(items)) + b"".join(items + infos)); f.truncate((f.tell() + 31) // 32 * 32 + at)

def free_port():
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); return s.getsockname()[1]

class Okyloom(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.TemporaryDirectory(); self.d = self.t.name; os.mkdir(self.d + "/starts"); os.makedirs(self.d + "/drm/card0/device")
        for f, v in (("vendor", "0x1002"), ("mem_info_vram_total", 24 << 30), ("mem_info_vram_used", 0)): open(f"{self.d}/drm/card0/device/{f}", "w").write(str(v))
        open(self.d + "/server", "w").write(FAKE); os.chmod(self.d + "/server", 0o755); self.port = free_port()
        self.env = dict(os.environ, OKYLOOM_SERVER=self.d + "/server", OKYLOOM_DRM=self.d + "/drm", OKYLOOM_STALL_S="2", FAKE_DIR=self.d)
        for k in ("LLAMA_ARG_PORT", "LLAMA_ARG_HOST"): self.env.pop(k, None)
        gguf(self.d + "/dense.gguf", block_count=2); gguf(self.d + "/mtp.gguf", nextn_predict_layers=1); gguf(self.d + "/moe.gguf", nextn_predict_layers=1, expert_count=8)
        self.p = None
    def tearDown(self):
        if self.p:
            if self.p.poll() is None: self.p.kill()
            self.p.wait(); self.p.stderr.close()
        self.t.cleanup()
    def plan(self, model, *a): return subprocess.run([ROOT + "/okyloom", "plan", f"{self.d}/{model}.gguf", *a], env=self.env, capture_output=True, text=True, timeout=20)
    def serve(self, model="dense", mode="", *a):
        self.p = subprocess.Popen([ROOT + "/okyloom", "serve", f"{self.d}/{model}.gguf", "--port", str(self.port), *a], env=dict(self.env, FAKE_MODE=mode),
                                  stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    def up(self, seconds=15):
        end = time.time() + seconds
        while time.time() < end:
            try: return urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=1).status == 200
            except OSError: time.sleep(0.1)
        return False
    def starts(self): return [json.load(open(f"{self.d}/starts/{i}")) for i in range(len(os.listdir(self.d + "/starts")))]
    def end(self):
        time.sleep(0.5); self.p.send_signal(signal.SIGTERM); said = self.p.communicate(timeout=20)[1]; return self.p.returncode, said

    def test_choices(self):
        out = self.plan("dense").stdout
        self.assertIn("-fitt 2048", out); self.assertIn("--spec-type ngram-mod", out); self.assertNotIn("moe", out)
        self.assertIn("draft-mtp,ngram-mod --spec-draft-n-max 4", self.plan("mtp").stdout)
        moe = self.plan("moe").stdout; self.assertIn("--spec-draft-n-max 2", moe); self.assertIn("--moe-cache-fit", moe)
    def test_larger_than_the_card(self):
        G = 1 << 30; open(self.d + "/mem", "w").write("MemAvailable: %d kB\n" % (58 << 20)); self.env["OKYLOOM_MEMINFO"] = self.d + "/mem"
        gguf(self.d + "/fits.gguf", {"blk.0.ffn_up_exps.weight": 15 * G, "per_layer_token_embd.weight": 20 * G, "output.weight": G}, expert_count=8)
        gguf(self.d + "/big.gguf", {"blk.0.ffn_up_exps.weight": 40 * G, "output.weight": G}, expert_count=8)
        self.assertNotIn("-lm", self.plan("fits").stdout); self.assertIn("-lm dio", self.plan("big").stdout); self.assertNotIn("-lm dio", self.plan("big", "-lm", "mmap").stdout)
        gguf(self.d + "/big-00001-of-00002.gguf", {"blk.0.ffn_up_exps.weight": 25 * G}, expert_count=8); gguf(self.d + "/big-00002-of-00002.gguf", {"blk.1.ffn_up_exps.weight": 25 * G})
        self.assertIn("-lm mmap", self.plan("big-00001-of-00002").stdout)
        self.assertIn("-fitt 3072", self.plan("big", "-md", "drafter.gguf").stdout)
    def test_pictures(self):
        G = 1 << 30; open(self.d + "/mem", "w").write("MemAvailable: %d kB\n" % (58 << 20)); self.env["OKYLOOM_MEMINFO"] = self.d + "/mem"
        gguf(self.d + "/near.gguf", {"blk.0.ffn_up_exps.weight": 20 * G, "output.weight": G}, expert_count=8)
        with open(self.d + "/mmproj.gguf", "wb") as f: f.truncate(2 * G)
        self.assertNotIn("-lm", self.plan("near").stdout); self.assertIn("-lm dio", self.plan("near", "--mmproj", self.d + "/mmproj.gguf").stdout)  # the picture part counts
        self.assertNotIn("-lm", self.plan("near", "--mmproj", self.d + "/mmproj.gguf", "--no-mmproj-offload").stdout)
        mod = {"__name__": "okyloom", "__file__": ROOT + "/okyloom"}; exec(compile(open(ROOT + "/okyloom").read(), "okyloom", "exec"), mod)
        words = lambda arch, *given: [w for o, _, _ in (mod.update(gguf_info=lambda p, t=None: {"general.architecture": arch}) or mod["choose"]("x", list(given), 24 * G)) for w in o]
        self.assertIn("--image-min-tokens", words("qwen35moe", "--mmproj", "m")); self.assertNotIn("--image-min-tokens", words("qwen35moe"))
        self.assertNotIn("--image-min-tokens", words("qwen4moe", "--mmproj", "m")); self.assertNotIn("--image-min-tokens", words("qwen35moe", "--mmproj", "m", "--image-min-tokens", "64"))
    def test_room_in_ram(self):
        mod = {"__name__": "okyloom", "__file__": ROOT + "/okyloom"}; exec(compile(open(ROOT + "/okyloom").read(), "okyloom", "exec"), mod); ran, said = [], []
        mod["subprocess"] = type("S", (), dict(run=lambda *a, **k: ran.append(a) or type("R", (), dict(returncode=0)), DEVNULL=None, SubprocessError=subprocess.SubprocessError)); mod["say"] = said.append
        def mem(free, available): mod["ram_free"] = lambda field="MemAvailable": (free if field == "MemFree" else available) << 30
        mem(50, 60); mod["make_room"](40 << 30); mem(5, 41); mod["make_room"](40 << 30); mod["make_room"](0); self.assertEqual(ran, [])  # already free, or not there at all
        mem(5, 58); mod["make_room"](40 << 30); self.assertEqual((len(ran), "40 GB" in said[0]), (1, True))
    def test_room_is_really_taken(self):
        mod = {"__name__": "okyloom", "__file__": ROOT + "/okyloom"}; exec(compile(open(ROOT + "/okyloom").read(), "okyloom", "exec"), mod)
        self.assertEqual(subprocess.run([sys.executable, "-c", mod["ROOM"], str(64 << 20)]).returncode, 0)
    def machine(self, *cards):
        """A machine whose driver offers these cards (target version, id, GB), in this order after the processor."""
        for i, (v, uid, gb) in enumerate([(0, 0, 0), *cards]):
            os.makedirs(f"{self.d}/kfd/{i}"); open(f"{self.d}/kfd/{i}/properties", "w").write(f"gfx_target_version {v}\nunique_id {uid}\ndrm_render_minor {127 + i}\n")
            if v: os.makedirs(f"{self.d}/drm/renderD{127 + i}/device"); open(f"{self.d}/drm/renderD{127 + i}/device/mem_info_vram_total", "w").write(str(gb << 30))
        os.makedirs(self.d + "/b/bin"); os.rename(self.d + "/server", self.d + "/b/bin/server"); open(self.d + "/b/targets", "w").write("gfx1100 gfx1101 gfx1102\n")
        self.env.update(OKYLOOM_KFD=self.d + "/kfd", OKYLOOM_SERVER=self.d + "/b/bin/server")
        for k in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"): self.env.pop(k, None)
    def module(self):
        mod = {"__name__": "okyloom", "__file__": ROOT + "/okyloom"}; exec(compile(open(ROOT + "/okyloom").read(), "okyloom", "exec"), mod); return mod
    def test_integrated_graphics_are_left_out(self):
        self.machine((100306, 0, 1), (110000, 0xabc, 16)); mod = self.module(); old = dict(os.environ); os.environ.clear(); os.environ.update(self.env)
        try:
            self.assertEqual([g["target"] for g in mod["gpus"]()], ["gfx1036", "gfx1100"])
            self.assertEqual(mod["server_env"](self.env["OKYLOOM_SERVER"])["ROCR_VISIBLE_DEVICES"], "GPU-0000000000000abc")
            os.environ["HIP_VISIBLE_DEVICES"] = "1"; self.assertNotIn("ROCR_VISIBLE_DEVICES", mod["server_env"](self.env["OKYLOOM_SERVER"]))
        finally: os.environ.clear(); os.environ.update(old)
        self.assertIn("card: 16 GB", self.plan("dense").stderr)
    def test_card_of_another_family(self):
        self.machine((120001, 7, 16)); self.serve("dense"); said = self.p.communicate(timeout=20)[1]
        self.assertEqual(self.p.returncode, 1); self.assertIn("problem:", said); self.assertEqual(self.starts(), [])
        c = subprocess.run([ROOT + "/okyloom", "check"], env=self.env, capture_output=True, text=True, timeout=20); self.assertEqual(c.returncode, 1); self.assertIn("gfx1201, 16 GB, not used", c.stderr)
        self.env["OKYLOOM_ANYWAY"] = "1"; self.p.stderr.close(); self.serve("dense"); self.assertTrue(self.up()); self.end()
    def test_gemma_from_ollama(self):
        s = lambda t: struct.pack("<Q", len(t)) + t.encode(); kv = lambda k, v: s(k) + struct.pack("<I", 8) + s(v)
        def write(name, *items): open(f"{self.d}/{name}.gguf", "wb").write(b"GGUF" + struct.pack("<IQQ", 3, 0, len(items)) + b"".join(items))
        write("ollama", kv("general.architecture", "gemma4"), kv("tokenizer.ggml.model", "llama")); write("good", kv("general.architecture", "gemma4"), kv("tokenizer.ggml.model", "gemma4"), kv("tokenizer.chat_template", "x"))
        out = self.plan("ollama").stdout; self.assertIn("tokenizer.ggml.model=str:gemma4", out); template = out.split("--chat-template-file ")[1].split()[0]; self.assertTrue(os.path.isfile(template), template)
        out = self.plan("good").stdout; self.assertNotIn("override", out); self.assertNotIn("chat-template", out)
    def test_given_drafter(self):
        out = self.plan("moe", "-md", "x.gguf").stdout; self.assertIn("--spec-draft-n-ubatch 512", out); self.assertNotIn("ngram", out)
    def test_given_wins(self):
        out = self.plan("mtp", "-fitt", "512", "--spec-type=none", "-ctk", "f16", "--port", "7").stdout
        self.assertNotIn("2048", out); self.assertNotIn("draft-mtp", out); self.assertEqual(out.count("-ctk"), 1); self.assertEqual(out.count("--port"), 1)
    def test_small_card(self):
        open(self.d + "/drm/card0/device/mem_info_vram_total", "w").write(str(8 << 30)); self.assertIn("-fitt 1536", self.plan("dense").stdout)
    def test_bad_files(self):
        open(self.d + "/junk.gguf", "wb").write(b"GGUF\3\0\0\0" + b"\xff" * 40); open(self.d + "/text.gguf", "w").write("hello")
        for name in ("junk", "text", "missing"):
            r = self.plan(name); self.assertEqual(r.returncode, 2, r.stderr); self.assertNotIn("Traceback", r.stderr)
    def test_serve_and_stop(self):
        self.serve(); self.assertTrue(self.up()); code, said = self.end()
        self.assertEqual(code, 0, said); self.assertIn("ready on", said); self.assertFalse(self.up(1))
    def test_stuck_start_is_tried_again(self):
        self.serve("dense", "hang"); self.assertTrue(self.up()); _, said = self.end()
        self.assertEqual(len(self.starts()), 2); self.assertIn("start 2", said)
    def test_always_stuck_gives_up(self):
        self.serve("dense", "hang,hang,hang"); said = self.p.communicate(timeout=40)[1]
        self.assertEqual(self.p.returncode, 1); self.assertEqual(len(self.starts()), 3); self.assertIn("giving up", said)
    def test_slow_but_moving_is_left_alone(self):
        self.serve("dense", "slow"); self.assertTrue(self.up()); self.end(); self.assertEqual(len(self.starts()), 1)
    def test_head_that_does_not_load(self):
        self.serve("mtp", "nomtp"); self.assertTrue(self.up()); self.end(); s = self.starts()
        self.assertIn("draft-mtp,ngram-mod", s[0]); self.assertIn("ngram-mod", s[1]); self.assertNotIn("--spec-draft-n-max", s[1])
    def test_failed_start_ends(self):
        self.serve("dense", "fail"); self.p.communicate(timeout=20); self.assertEqual(self.p.returncode, 3); self.assertEqual(len(self.starts()), 1)
    def test_stop_while_loading(self):
        self.serve("dense", "hang"); time.sleep(1); code, _ = self.end(); self.assertEqual(code, 0); self.assertEqual(len(self.starts()), 1)
    def test_port_in_use(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", self.port)); s.listen(); self.serve(); said = self.p.communicate(timeout=20)[1]
        self.assertEqual(self.p.returncode, 2); self.assertIn("already in use", said); self.assertEqual(self.starts(), [])
    def test_killed_launcher_leaves_nothing(self):
        self.serve(); self.assertTrue(self.up()); time.sleep(0.5); self.p.kill(); self.p.wait(); time.sleep(1); self.assertFalse(self.up(1))

if __name__ == "__main__": unittest.main(warnings="ignore")
