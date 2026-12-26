"""Open-field yield and reference electricity for the sensitivity analysis with the 2001-2019 crop calibration (results/refs_full.pt)."""
import os, sys
os.environ["AV_CALIB"] = "full"; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, sals as A
torch.set_num_threads(int(os.environ.get("AV_THREADS", "1")))
torch.save({"baseline": A.references(torch.load(f"{A.ROOT}/data/{A.CACHE}/seasons_baseline.pt", mmap=True))}, f"{A.ROOT}/results/refs_full.pt")
