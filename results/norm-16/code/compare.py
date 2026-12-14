"""Verify the paired runs and summarize both 16-layer models. Does not train a model."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "tables"
NORMS = ("pre", "post")
STEPS = [*range(0, 1000, 100), 999, 1000]


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (TABLES / name).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def expected_source(norm):
    code = (ROOT / "code/pre/train_gpt2.py").read_bytes()
    assert code.count(b"n_layer=16,") == 1
    original = code.replace(b"n_layer=16,", b"n_layer=4,")
    assert hashlib.sha256(original).hexdigest() == "77a0ac38514cb94ce00bacf8ef046df8d2a3cccfe55904c5044f41b6033fba97"
    if norm == "post":
        code = code.replace(b"x = x + self.attn(self.ln_1(x))", b"x = self.ln_1(x + self.attn(x))")
        code = code.replace(b"x = x + self.mlp(self.ln_2(x))", b"x = self.ln_2(x + self.mlp(x))")
    return code


def load(norm):
    folder = ROOT
    run = folder / "runs" / norm
    code = folder / "code" / norm
    cfg = json.loads((run / "config.json").read_text("utf8"))
    model = code / "train_gpt2.py"
    assert model.read_bytes() == expected_source(norm)
    assert sha(model) == cfg["source_sha256"] and sha(code / "input.txt") == cfg["input_sha256"]
    assert cfg["model"]["n_layer"] == 16 and cfg["norm"] == norm
    rows = read(run / "train.csv")
    assert [int(r["step"]) for r in rows] == list(range(1000))
    schedule = [(int(r["batch_offset"]), float(r["lr"])) for r in rows]
    t, g = np.array([[float(r[k]) for k in ("loss", "parameter_grad_norm_before_clip")] for r in rows]).T
    v = {int(r["completed_updates"]): float(r["val_loss"]) for r in read(run / "validation.csv")}
    assert list(v) == STEPS and cfg["sample_reload_matched"] and abs(cfg["reload_val_loss"] - v[1000]) < 1e-5
    layers = {}
    all_rows = read(run / "layers.csv")
    for s in STEPS:
        data = [r for r in all_rows if int(r["completed_updates"]) == s]
        assert [int(r["layer"]) for r in data] == list(range(17))
        keys = ("rms", "cosine", "relative_change", "hidden_grad_l2")
        layers[s] = np.array([[float(r[k]) for r in data[1:]] for k in keys])
        assert min(layers[s][3]) > 0
    for vector in [t, g, list(v.values()), *layers.values()]:
        assert np.isfinite(vector).all()
    return cfg, schedule, t, g, v, layers


def main():
    summary, diagnostics, validation, weights = [], [], [], []
    shared = []
    depth = 16
    folder = ROOT
    verified = json.loads((TABLES / "checkpoints_verified.json").read_text("utf8"))
    assert len(verified) == 6
    for norm in NORMS:
        cfg, schedule, t, g, v, layers = load(norm)
        fixed = {k: x for k, x in cfg.items() if k not in
                 {"start", "end", "source_sha256", "norm", "reload_val_loss"}}
        shared.append((fixed, schedule))
        ident = dict(depth=depth, norm=norm)
        for s in (500, 999, 1000):
            entry, = [r for r in verified if r["run"] == "runs/" + norm and r["step"] == s]
            assert entry["samples_match"] and abs(entry["reload"] - v[s]) < 1e-5
            p = folder / "runs" / norm / f"model_{s:05}.pt"
            if p.is_file():
                weights.append(dict(**ident, updates=s, filename=p.relative_to(ROOT).as_posix(),
                                    bytes=p.stat().st_size, sha256=sha(p), val_loss=v[s]))
        summary.append(dict(**ident, params=cfg["total_params"], train_mean_last20=t[-20:].mean(),
                            val_100=v[100], val_200=v[200], val_999=v[999], val_1000=v[1000],
                            best_update=min(v, key=v.get), best_val=min(v.values()),
                            early_train_drop=t[:20].mean()-t[180:200].mean(),
                            train_diff_std=np.diff(t).std(), after_warmup_std=np.diff(t[100:]).std(),
                            peak_param_grad=g.max(), clipped_steps=int((g > 1).sum())))
        for s, (rms, cos, rel, grad) in layers.items():
            diagnostics.append(dict(**ident, updates=s, rms_first=rms[0], rms_last=rms[-1],
                rms_min=rms.min(), rms_max=rms.max(), cos_first=cos[0], cos_last=cos[-1],
                cos_early_half=cos[:depth//2].mean(), cos_late_half=cos[depth//2:].mean(),
                rel_first=rel[0], rel_last=rel[-1], grad_first=grad[0], grad_last=grad[-1],
                grad_max_min=grad.max()/grad.min()))
            validation.append(dict(**ident, updates=s, val_loss=v[s]))
        skipped = [r for r in read(TABLES / "bypass.csv") if r["norm"] == norm]
        assert [int(r["block"]) for r in skipped] == list(range(1, depth+1))
        assert all(abs(float(r["original_loss"]) - v[1000]) < 1e-5 for r in skipped)
    assert shared[0] == shared[1], "Weights, settings or schedules differ"
    if weights:
        assert len(weights) == 6, "Partial checkpoint set"
        write("checkpoints.csv", weights)
    write("summary.csv", summary)
    write("diagnostics.csv", diagnostics)
    write("validation.csv", validation)
    print("Verified sources, inputs, schedules, paired initial weights and 6 reload records.")
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()
