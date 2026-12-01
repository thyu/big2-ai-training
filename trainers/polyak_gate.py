# Post-round stabilizer: Polyak blend + regression gate, per model.
# Blend: champ = 0.8*new + 0.2*old (damps round-to-round oscillation).
# Gate: if new deal-eval < 0.7 * old deal-eval (and old >= 15/50), revert to old.
# Usage: ../.venv/bin/python polyak_gate.py --n 5 --warm r4 --dir $BIG2_MODELS_DIR
import argparse
import os
import re
import shutil
import sys

import torch


def deal_eval(logpath):
    try:
        with open(logpath) as f:
            txt = f.read()
    except FileNotFoundError:
        return None
    ms = re.findall(r"eval deal-vs-rule1: (\d+)/(\d+)", txt)
    return int(ms[-1][0]) / int(ms[-1][1]) if ms else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--warm", required=True)
    ap.add_argument("--dir", default=None)
    ap.add_argument("--blend", type=float, default=0.8)
    ap.add_argument("--models", default="a,b,c,d",
                        help="comma-separated subset to gate (D-only era: d)")
    a = ap.parse_args()
    if not a.dir:
        import os as _os
        a.dir = _os.environ.get("BIG2_MODELS_DIR") or _os.path.normpath(_os.path.join(
            _os.path.dirname(_os.path.abspath(__file__)), "..", "..", "big2-models"))
    for m in [m.strip() for m in a.models.split(",") if m.strip()]:
        newp = os.path.join(a.dir, f"{m}_r{a.n}.pt")
        oldp = os.path.join(a.dir, f"{m}_{a.warm}.pt")
        if not os.path.exists(newp):
            print(f"FATAL: missing {newp}")
            return 1
        if not os.path.exists(oldp):
            print(f"FATAL: missing warm {oldp}")
            return 1
        new = torch.load(newp, map_location="cpu")
        old = torch.load(oldp, map_location="cpu")
        mix = {}
        for k in new:
            if k in old and new[k].shape == old[k].shape and torch.is_floating_point(new[k]):
                mix[k] = a.blend * new[k] + (1.0 - a.blend) * old[k]
            else:
                mix[k] = new[k]
        shutil.copyfile(newp, os.path.join(a.dir, f"{m}_r{a.n}.raw.pt"))
        torch.save(mix, newp)
        # log names: r5-a.log style; prep round shared prep.log (no per-model file)
        newe = deal_eval(os.path.join(a.dir, f"r{a.n}-{m}.log"))
        olde = deal_eval(os.path.join(a.dir, f"{a.warm}-{m}.log"))
        eprev = None
        if isinstance(a.warm, str) and a.warm.startswith("r"):
            try:
                kp = int(a.warm[1:]) - 1
                eprev = deal_eval(os.path.join(a.dir, f"r{kp}-{m}.log"))
            except (ValueError, TypeError):
                pass
        action = "KEEP"
        if olde is None:
            if newe is not None and newe < 0.20:
                shutil.copyfile(oldp, newp)
                action = "REVERT"
        elif newe is not None and olde >= 0.30:
            if newe < 0.5 * olde:
                shutil.copyfile(oldp, newp)
                action = "REVERT(cliff)"
            else:
                ref = olde if eprev is None else max(olde, eprev)
                if ref >= 0.30 and newe < 0.7 * ref:
                    shutil.copyfile(oldp, newp)
                    action = "REVERT"
        print(f"{m}: blend done, deal-eval {olde} -> {newe} (prev {eprev}): {action}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
