"""Python unit tests: python -m pytest tools/mappo (or python test_mappo.py)."""
import numpy as np, torch
import net as N, data as D, train as T


def test_gae_single_step_and_chain():
    rew = np.array([1.0, 0.0, 2.0]); dt = np.array([1.0, 1.0, 1.0]); last = np.array([False, False, True])
    v = np.array([0.5, 0.5, 0.5]); traj = np.array([[0, 3]])
    adv = D.gae(rew, dt, last, v, traj, 0.9, 1.0)
    # lambda=1: advantage = discounted return - v
    ret = [1 + 0.9 * 0 + 0.81 * 2, 0 + 0.9 * 2, 2.0]
    assert np.allclose(adv, np.array(ret) - v)


def test_torch_matches_numpy_probs():
    torch.manual_seed(0)
    a = N.actor(16)
    rng = np.random.default_rng(1)
    s = rng.normal(size=N.SN).astype(np.float32); x = rng.normal(size=(5, N.XN)).astype(np.float32) * 20; x[rng.random(x.shape) < .3] = np.nan
    kinds = rng.integers(0, N.KINDS, 5)
    layers = [{"w": l.weight.detach().double().tolist(), "b": l.bias.detach().double().tolist()} for l in a if isinstance(l, torch.nn.Linear)]
    want = N.probs_np(layers, s, x, kinds)
    St = N.t_torch(torch.tensor(s))[None]; X = torch.tensor(x)
    txc = torch.cat([N.t_torch(X), torch.isnan(X).float()], 1)
    lp, ent, _ = T.seg_forward(a, St, torch.tensor(kinds), txc, torch.tensor([0]), torch.tensor([5]), torch.tensor([2]), torch.tensor([0]), torch.device("cpu"))
    assert abs(float(lp) - np.log(want[2])) < 1e-4
    assert abs(float(ent) + float((want * np.log(want)).sum())) < 1e-4


def write_fake(path, rounds=40, seed=0):
    """Shadow-style experience: the 'planner' always picks the candidate with the largest x[0]."""
    import struct
    rng = np.random.default_rng(seed)
    with open(path, "wb") as f:
        f.write(b"MAPPO1" + struct.pack(">iiii", N.XN, N.SN, N.CN, N.KINDS))
        for r in range(rounds):
            f.write(b"R" + struct.pack(">i", r))
            for tick in range(0, 400, 20):
                n = int(rng.integers(2, 6)); x = rng.normal(size=(n, N.XN)).astype(">f4"); x[:, 1:] = 0
                f.write(b"D" + struct.pack(">ihhhf", tick, 0, n, int(np.argmax(x[:, 0])), 0.0))
                f.write(rng.normal(size=N.SN).astype(">f4").tobytes() + np.zeros(N.CN, ">f4").tobytes())
                for i in range(n): f.write(bytes([int(rng.integers(0, N.KINDS))]) + x[i].tobytes())
            f.write(b"E" + struct.pack(">ibf", 100, 0, 2.0))
            f.write(b"Z" + struct.pack(">ib", 400, 0))


def test_bc_learns_planner_rule(tmp_path=None):
    import tempfile, subprocess, sys, os, json
    d = tempfile.mkdtemp(); write_fake(os.path.join(d, "exp-a-1.bin"))
    out = os.path.join(d, "w.json")
    r = subprocess.run([sys.executable, os.path.join(N.HERE, "bc.py"), "--gen", d, "--out", out, "--cpu"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-600:]
    last = json.loads(r.stdout.strip().splitlines()[-1])
    assert last["heldout_top1"] > last["chance_top1"] + 0.3, last
    assert os.path.exists(out)


if __name__ == "__main__":
    test_bc_learns_planner_rule(); 
    test_gae_single_step_and_chain(); test_torch_matches_numpy_probs(); print("ok")
