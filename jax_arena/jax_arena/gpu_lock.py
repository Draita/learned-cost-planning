"""Cooperative GPU lock (echo_entity/build/GPU.lock): one owner at a time, priorities player(3) > test(2) > eureka(1) (user 2026-12-02: player learning is the priority run; Eureka/transfer runs pause for it).
Lock file = JSON {owner, priority, pid, host, token, since, beat}. The owner re-writes `beat` (heartbeat); a lock whose beat is older than its ttl (default 180 s; CLI `acquire` 6 h) is stale and may be taken.
A would-be owner that finds the GPU held writes a request file GPU.req.<owner> {priority, beat}; the holder polls `should_yield()`: True when a FRESH request of
HIGHER priority exists, or the lock no longer names this holder. A yielding holder checkpoints, releases (or exits) and re-acquires when `free()`.
Equal or lower priorities never preempt: they wait. The lowest priority (eureka) only waits and yields.
CLI (any shell, WSL or Windows python):
  python -m jax_arena.gpu_lock status
  python -m jax_arena.gpu_lock acquire --owner test --priority mid [--wait]      # exit 0 = got it, 1 = busy; --wait requests + blocks
  python -m jax_arena.gpu_lock release --owner test
  python -m jax_arena.gpu_lock run --owner test --priority mid -- cmd args...      # acquire (wait), run cmd with heartbeat, release
Env: GPU_LOCK_PATH overrides the file; GPU_LOCK_TTL (default 180 s)."""
import argparse, contextlib, json, os, platform, subprocess, sys, threading, time, uuid

PRIO = dict(player=3, high=3, test=2, mid=2, eureka=1, low=1)
DEFAULT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "build", "GPU.lock")
TTL = float(os.environ.get("GPU_LOCK_TTL", 180))

def prio(p): return int(p) if str(p).lstrip("-").isdigit() else PRIO[str(p).lower()]

def _read(path):
    try:
        with open(path) as f: return json.load(f)
    except (OSError, ValueError): return None

def _write(path, d):
    tmp = f"{path}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp"
    with open(tmp, "w") as f: json.dump(d, f)
    os.replace(tmp, path)

@contextlib.contextmanager
def _guard(path, wait=3.):
    """Short mutex (path.guard, atomic O_EXCL) serialising takeover / beat / release so none can interleave; yields False if it could not be had."""
    g = path + ".guard"; t0 = time.time(); got = False
    while not got:
        try: os.close(os.open(g, os.O_CREAT | os.O_EXCL | os.O_WRONLY)); got = True
        except FileExistsError:
            try:
                if time.time() - os.path.getmtime(g) > 30:                      # crashed holder: steal via rename (only one renamer wins)
                    dead = f"{g}.dead.{os.getpid()}.{uuid.uuid4().hex[:6]}"; os.rename(g, dead); os.remove(dead); continue
            except OSError: pass
            if time.time() - t0 > wait: break
            time.sleep(.005)
        except OSError: break
    try: yield got
    finally:
        if got:
            with contextlib.suppress(OSError): os.remove(g)

def _create(path, d):
    """Atomically create `path` with full content, failing with FileExistsError if it exists (hard link of a temp file; O_EXCL fallback)."""
    tmp = f"{path}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp"
    with open(tmp, "w") as f: json.dump(d, f)
    try: os.link(tmp, path)
    except FileExistsError: raise
    except OSError:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        with os.fdopen(fd, "w") as f: json.dump(d, f)
    finally:
        with contextlib.suppress(OSError): os.remove(tmp)

def _alive(d, ttl):
    """Held and fresh (heartbeat within ttl); a same-host owner whose pid is gone counts as stale at once."""
    if not d: return False
    if time.time() - d.get("beat", 0) > d.get("ttl", ttl): return False
    if d.get("pidcheck") and d.get("host") == platform.node() and d.get("pid") and os.name == "posix":
        try: os.kill(int(d["pid"]), 0)
        except ProcessLookupError: return False
        except PermissionError: pass
    return True

class Lock:
    def __init__(self, owner, priority, path=None, ttl=TTL, pidcheck=False, pid=None):
        """pidcheck: treat the lock as stale at once when this (same-host, posix) process dies; the CLI `acquire` sets it with the parent shell's pid (or --pid), since the CLI process itself exits at once."""
        self.owner, self.prio, self.ttl, self.pidcheck, self.pid = owner, prio(priority), ttl, pidcheck, pid or os.getpid()
        self.path = os.path.abspath(path or os.environ.get("GPU_LOCK_PATH") or DEFAULT); self.token = uuid.uuid4().hex
        self.req = f"{os.path.dirname(self.path)}{os.sep}GPU.req.{owner}"; self._hb = None; os.makedirs(os.path.dirname(self.path), exist_ok=True)

    # ---- queries
    def holder(self):
        d = _read(self.path); return d if _alive(d, self.ttl) else None
    def free(self): return self.holder() is None
    def mine(self): d = self.holder(); return bool(d and d.get("token") == self.token)
    def requests(self):
        """Fresh requests of other owners {owner: priority}."""
        out = {}
        d = os.path.dirname(self.path)
        for n in os.listdir(d):
            if n.startswith("GPU.req.") and n != os.path.basename(self.req):
                r = _read(os.path.join(d, n))
                if r and time.time() - r.get("beat", 0) <= self.ttl: out[n[8:]] = r.get("priority", 0)
        return out
    def should_yield(self):
        """Holder-side poll: True if a higher-priority owner asked for the GPU or took the lock over (call between iterations)."""
        if not self.mine(): return True
        self.beat(); return self.higher_waiting()
    def higher_waiting(self): return any(p > self.prio for p in self.requests().values())

    # ---- ops
    def _doc(self): return dict(owner=self.owner, priority=self.prio, pid=self.pid, host=platform.node(), token=self.token, since=time.time(), beat=time.time(), ttl=self.ttl, pidcheck=self.pidcheck)
    def try_acquire(self):
        """Take the lock if free/stale AND no higher-priority request is pending. Atomic create; a stale file is taken over under a guard mutex with a re-check, so two waiters never both win."""
        if self.mine(): return True
        if self.higher_waiting(): return False
        try: _create(self.path, self._doc())                                    # free: atomic create with full content
        except FileExistsError:
            with _guard(self.path) as g:                                        # held: take over only if stale, re-checked under the guard
                if not g: return False
                cur = _read(self.path)
                if cur is None or _alive(cur, self.ttl): return False           # unreadable (mid-write) counts as busy
                try: os.remove(self.path); _create(self.path, self._doc())
                except OSError: return False
        self.cancel_request(); return True
    def request(self): _write(self.req, dict(owner=self.owner, priority=self.prio, beat=time.time()))
    def cancel_request(self):
        with contextlib.suppress(OSError): os.remove(self.req)
    def beat(self):
        """Refresh the heartbeat only while the file still names this token; never recreates a released/taken lock."""
        with _guard(self.path) as g:
            if not g: return
            d = _read(self.path)
            if d and d.get("token") == self.token: d["beat"] = time.time(); _write(self.path, d)
    def release(self):
        self.stop_heartbeat()
        with _guard(self.path, wait=10.) as g:                                  # only remove under the guard (an unguarded remove could delete a takeover's fresh lock); if stuck, the ttl frees it
            d = _read(self.path) if g else None
            if d and d.get("token") == self.token:
                with contextlib.suppress(OSError): os.remove(self.path)
        self.cancel_request()
    def acquire(self, wait=True, poll=5., timeout=None, log=print):
        """Blocking acquire. While waiting a request is kept fresh so lower-priority holders yield; the lowest priority only waits."""
        t0 = time.time(); said = False
        while True:
            if self.try_acquire(): return True
            if not wait or (timeout is not None and time.time() - t0 > timeout): return False
            h = self.holder()
            if h and h.get("priority", 0) < self.prio: self.request()          # ask the lower-priority holder to step aside
            elif self.prio > 1: self.request()                                  # keep our place against lower priorities
            if not said: log(f"[gpu_lock] {self.owner}({self.prio}) waits for {h and h.get('owner')}"); said = True
            time.sleep(poll)
    def start_heartbeat(self, every=20.):
        """Background thread refreshing the beat (for runs that cannot poll between iterations)."""
        def run():
            while self._hb is not None and not self._hb.is_set():
                self.beat(); self._hb.wait(every)
        self._hb = threading.Event(); threading.Thread(target=run, daemon=True).start()
    def stop_heartbeat(self):
        if self._hb is not None: self._hb.set(); self._hb = None
    @contextlib.contextmanager
    def hold(self, wait=True, **kw):
        ok = self.acquire(wait=wait, **kw)
        if not ok: raise RuntimeError("GPU busy")
        self.start_heartbeat()
        try: yield self
        finally: self.release()

def nvidia_busy(util_pct=25., cmd="nvidia-smi"):
    """Best effort: True if the GPU shows > util_pct utilisation or any compute process (WSL often lists none: the lock file stays the main signal). None if nvidia-smi is missing."""
    try:
        u = subprocess.run([cmd, "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout.split()
        apps = subprocess.run([cmd, "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout.split()
        return (bool(u) and float(u[0]) > util_pct) or bool(apps)
    except Exception: return None

def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["status", "acquire", "release", "run", "request"]); ap.add_argument("--owner", default="manual"); ap.add_argument("--priority", default="test")
    ap.add_argument("--wait", action="store_true"); ap.add_argument("--path"); ap.add_argument("--ttl", type=float); ap.add_argument("--pid", type=int, help="acquire: pid whose death frees the lock (default: parent shell)"); ap.add_argument("rest", nargs="*")
    av = list(sys.argv[1:] if argv is None else argv); own = av[:av.index("--")] if "--" in av else av   # child args after "--" never reach our parser (its --path/--wait/--owner would be eaten)
    a, _ = ap.parse_known_args(own); L = Lock(a.owner, a.priority, a.path, ttl=a.ttl or (6 * 3600 if a.cmd == "acquire" else TTL), pidcheck=a.cmd == "acquire", pid=(a.pid or os.getppid()) if a.cmd == "acquire" else None)
    if a.cmd == "status":
        h = L.holder(); print(json.dumps(dict(holder=h, requests=L.requests(), path=L.path), indent=1)); return 0
    if a.cmd == "request": L.request(); return 0
    if a.cmd == "release":
        with _guard(L.path, wait=10.) as g:
            d = _read(L.path) if g else None
            if d and d.get("owner") == a.owner:
                with contextlib.suppress(OSError): os.remove(L.path)
        L.cancel_request(); return 0
    if a.cmd == "acquire":
        ok = L.acquire(wait=a.wait); print("acquired" if ok else "busy"); return 0 if ok else 1
    cmd = av[av.index("--") + 1:] if "--" in av else [c for c in a.rest if c != "run"]
    if not cmd: print("run: no command (use: run --owner x -- cmd args)", file=sys.stderr); return 2
    with L.hold(): return subprocess.call(cmd)

if __name__ == "__main__": sys.exit(main())
