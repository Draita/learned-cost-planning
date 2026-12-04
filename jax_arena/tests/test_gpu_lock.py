"""gpu_lock races: stale takeover has exactly one winner; beat never recreates/clobbers a released or taken lock. Tmp paths only (never build/GPU.lock)."""
import json, os, threading, time
from jax_arena import gpu_lock as G

def _stale(path, owner="dead"):
    json.dump(dict(owner=owner, priority=1, pid=1, host="x", token="old", since=0, beat=time.time() - 9999, ttl=60), open(path, "w"))

def test_stale_takeover_single_winner(tmp_path):
    for rnd in range(25):
        f = str(tmp_path / f"GPU{rnd}.lock"); _stale(f); n = 8
        ls = [G.Lock(f"w{i}", "mid", f, ttl=60) for i in range(n)]; bar = threading.Barrier(n); res = [None] * n
        def go(i): bar.wait(); res[i] = ls[i].try_acquire()
        ts = [threading.Thread(target=go, args=(i,)) for i in range(n)]; [t.start() for t in ts]; [t.join() for t in ts]
        assert sum(res) == 1, res
        w = ls[res.index(True)]; assert json.load(open(f))["token"] == w.token and w.mine()

def test_fresh_create_single_winner(tmp_path):
    f = str(tmp_path / "GPU.lock"); n = 8; ls = [G.Lock(f"w{i}", "mid", f) for i in range(n)]; bar = threading.Barrier(n); res = [None] * n
    def go(i): bar.wait(); res[i] = ls[i].try_acquire()
    ts = [threading.Thread(target=go, args=(i,)) for i in range(n)]; [t.start() for t in ts]; [t.join() for t in ts]
    assert sum(res) == 1

def test_beat_after_release_does_not_recreate(tmp_path):
    f = str(tmp_path / "GPU.lock"); L = G.Lock("a", "mid", f); assert L.try_acquire(); L.release(); assert not os.path.exists(f)
    L.beat(); assert not os.path.exists(f) and not os.path.exists(f + ".guard")

def test_beat_after_takeover_keeps_new_owner(tmp_path):
    f = str(tmp_path / "GPU.lock"); a = G.Lock("a", "mid", f, ttl=60); assert a.try_acquire()
    d = json.load(open(f)); d["beat"] -= 9999; json.dump(d, open(f, "w"))       # a goes stale
    b = G.Lock("b", "mid", f, ttl=60); assert b.try_acquire()
    a.beat(); assert json.load(open(f))["token"] == b.token and b.mine() and not a.mine()
    a.release(); assert b.mine()                                                # a's release leaves b's lock alone

def test_beat_refreshes_own_lock_and_cli_format(tmp_path):
    f = str(tmp_path / "GPU.lock"); L = G.Lock("a", "eureka", f); assert L.try_acquire(); b0 = json.load(open(f))
    assert set(b0) == {"owner", "priority", "pid", "host", "token", "since", "beat", "ttl", "pidcheck"}
    time.sleep(.02); L.beat(); assert json.load(open(f))["beat"] > b0["beat"]
    assert G.main(["release", "--owner", "a", "--path", f]) == 0 and not os.path.exists(f)

def test_stuck_guard_is_stolen(tmp_path):
    f = str(tmp_path / "GPU.lock"); open(f + ".guard", "w").close(); old = time.time() - 120; os.utime(f + ".guard", (old, old))
    L = G.Lock("a", "mid", f); assert L.try_acquire(); L.beat(); L.release(); assert not os.path.exists(f)

def test_cli_run_executes_command_and_releases(tmp_path):
    import sys
    f = str(tmp_path / "GPU.lock"); out = str(tmp_path / "o.txt")
    code = f"import json; open({out!r},'w').write(json.load(open({f!r}))['owner'])"       # lock is held while the command runs
    assert G.main(["run", "--owner", "t", "--priority", "mid", "--path", f, "--", sys.executable, "-c", code]) == 0
    assert open(out).read() == "t" and not os.path.exists(f)
    assert G.main(["run", "--owner", "t", "--path", f, "--", sys.executable, "-c", "import sys; sys.exit(3)"]) == 3 and not os.path.exists(f)

def test_cli_acquire_dead_pid_frees_lock(tmp_path):
    import subprocess, sys
    if os.name != "posix": return
    f = str(tmp_path / "GPU.lock"); p = subprocess.Popen([sys.executable, "-c", "pass"]); p.wait()          # a dead pid
    assert G.main(["acquire", "--owner", "x", "--priority", "eureka", "--path", f, "--pid", str(p.pid)]) == 0
    d = json.load(open(f)); assert d["pid"] == p.pid and d["pidcheck"] and d["ttl"] == 6 * 3600
    assert G.Lock("y", "eureka", f).try_acquire()                                                         # dead holder does not block for 6 h
    f2 = str(tmp_path / "G2.lock"); assert G.main(["acquire", "--owner", "x", "--path", f2, "--pid", str(os.getpid())]) == 0
    assert not G.Lock("y", "mid", f2).try_acquire()                                                       # live pid still holds
