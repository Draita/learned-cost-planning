"""Player BC trace split: val is chosen by seed (world), so no seed has rounds on both sides."""
import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import load_player_traces as L

def test_split_is_by_seed(tmp_path):
    for sd in range(12):
        for g in ("config", "iron"):
            for r in range(3): np.zeros(4, L.DT).tofile(tmp_path / f"p_{700000 + sd}_{g}_{r}_0.bin")
    D = L.load(str(tmp_path), width=L.PO); tr, va = ~D["is_val"], D["is_val"]
    assert va.any() and tr.any() and not set(D["seed"][tr].tolist()) & set(D["seed"][va].tolist())
    assert len(set(D["seed"][va].tolist())) == 2                  # seed ids 0 and 10 of 12
