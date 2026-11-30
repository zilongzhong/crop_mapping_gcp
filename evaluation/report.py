"""Results tables (Markdown) from the saved metrics, for the README and the model card.

Sources: reports/metrics/*.json (baselines, current models), cloud/versions.json +
artifacts/runs/<run>/unet/metrics.json (every registered U-Net version), reports/parity/*.json.
Each target file has a block between <!-- results:start --> and <!-- results:end -->.

Usage: python -m evaluation.report [--compact README.md] [--full MODEL_CARD.md]
"""
import argparse
import json
from pathlib import Path

from etl.config import DEFAULT_CONFIG, load_config

START, END = "<!-- results:start -->", "<!-- results:end -->"


def load(path):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


def rows(cfg):
    """(label, version, metrics) in display order."""
    md = Path(cfg["eval"]["metrics_dir"])
    out = [("Majority class", "-", load(md / "majority.json")),
           ("Random forest", "-", load(md / "random_forest.json"))]
    versions = load("cloud/versions.json") or {}
    current = load(md / "unet.json")
    seen = set()
    for _, v in sorted(versions.items(), key=lambda kv: [int(x) for x in kv[1]["version"].split(".")]):
        m = load(Path("artifacts/runs") / v["run"] / "unet" / "metrics.json")
        if m is None and current and current["train_info"].get("run_id") == v["run"]:
            m = current
        if m:
            cw = m["train_info"].get("class_weight", "none")
            out.append((f"U-Net (class_weight {cw})", v["version"], m))
            seen.add(v["run"])
    if current and current["train_info"].get("run_id") not in seen:
        out.append(("U-Net", "current", current))
    for label, name in (("Attention U-Net", "attention_unet"), ("Ensemble (mean prob.)", "ensemble")):
        m = load(md / f"{name}.json")
        if m:
            run = m["train_info"].get("run_id")
            ver = next((f"{v['version']} run" for v in versions.values() if v["run"] == run), "-")
            out.append((label, ver, m))
    return [r for r in out if r[2]]


def fmt(x):
    return f"{x:.4f}"


def parity_rows():
    return [json.loads(p.read_text()) for p in sorted(Path("reports/parity").glob("*.json"))]


def render_compact(cfg):
    lines = ["| Model | Version | Nebraska mIoU (val) | Indiana OA | Indiana macro F1 | Indiana mIoU |",
             "|---|---|---|---|---|---|"]
    data = rows(cfg)
    cells = [[fmt(m["val"]["mean_iou"]), fmt(m["test"]["overall_accuracy"]), fmt(m["test"]["macro_f1"]),
              fmt(m["test"]["mean_iou"])] for _, _, m in data]
    best = [max(col) for col in zip(*cells)]          # higher is better; compared at displayed precision
    for (label, ver, _), row in zip(data, cells):
        shown = [f"**{v}**" if v == b else v for v, b in zip(row, best)]
        lines.append(f"| {label} | {ver} | " + " | ".join(shown) + " |")
    for r in parity_rows():
        lines += ["", f"Earth Engine parity ({Path(r['ee_file']).name}): {r['agreement']:.2%} class agreement "
                      f"with the local map, mean IoU {r['mean_iou_diff']:+.4f} vs offline "
                      f"({'passed' if r['passed'] else 'FAILED'})."]
    return "\n".join(lines)


def render_full(cfg):
    names = list(cfg["data"]["classes"].values())
    test_r = ", ".join(cfg["split"]["test"])
    val_r = ", ".join(cfg["split"]["val"])
    data = rows(cfg)
    n_test = data[0][2]["test"]["n_pixels"]
    lines = [f"**Indiana ({test_r}, test region, never seen in training)**: {n_test:,} scored pixels, "
             "ignore pixels excluded, same pixels for every model.", "",
             "| Model | Version | OA | Macro F1 | Mean IoU | " + " | ".join(f"F1 {n}" for n in names)
             + " | " + " | ".join(f"IoU {n}" for n in names) + " |",
             "|---|---|---|---|---|" + "---|" * (2 * len(names))]
    for label, ver, m in data:
        s = m["test"]
        pc = s["per_class"]
        lines.append(f"| {label} | {ver} | {fmt(s['overall_accuracy'])} | {fmt(s['macro_f1'])} | {fmt(s['mean_iou'])} | "
                     + " | ".join(fmt(pc[n]["f1"]) for n in names) + " | "
                     + " | ".join(fmt(pc[n]["iou"]) for n in names) + " |")
    lines += ["", f"**Nebraska ({val_r}, validation region, used to choose versions)**", "",
              "| Model | Version | OA | Macro F1 | Mean IoU |", "|---|---|---|---|---|"]
    for label, ver, m in data:
        s = m["val"]
        lines.append(f"| {label} | {ver} | {fmt(s['overall_accuracy'])} | {fmt(s['macro_f1'])} | {fmt(s['mean_iou'])} |")
    par = parity_rows()
    if par:
        lines += ["", "**Earth Engine parity** (`make parity`): EE map from the Vertex AI endpoint vs the local "
                      "map of the same version", "",
                  "| EE export | Run | Coverage | Class agreement | EE mean IoU | Diff vs offline | Result |",
                  "|---|---|---|---|---|---|---|"]
        for r in par:
            lines.append(f"| `{Path(r['ee_file']).name}` | {r['run']} | {r['coverage']:.2%} | {r['agreement']:.2%} | "
                         f"{fmt(r['ee']['mean_iou'])} | {r['mean_iou_diff']:+.4f} | "
                         f"{'passed' if r['passed'] else 'FAILED'} |")
    return "\n".join(lines)


def write_block(path, md):
    p = Path(path)
    s = p.read_text()
    if START not in s or END not in s:
        raise SystemExit(f"{p} has no {START} ... {END} block")
    head, rest = s.split(START, 1)
    _, tail = rest.split(END, 1)
    p.write_text(f"{head}{START}\n{md}\n{END}{tail}")
    print(f"updated {p}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--compact", nargs="*", default=[], help="files to fill with the one-table summary")
    ap.add_argument("--full", nargs="*", default=[], help="files to fill with the per-class tables")
    args = ap.parse_args()
    cfg = load_config(args.config)
    compact, full = render_compact(cfg), render_full(cfg)
    if not (args.compact or args.full):
        print(full)
    for f in args.compact:
        write_block(f, compact)
    for f in args.full:
        write_block(f, full)


if __name__ == "__main__":
    main()
