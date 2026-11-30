"""Results tables (Markdown) from the saved metrics, for the README and model card.

Sources: reports/metrics/*.json (baselines, current models), cloud/versions.json +
artifacts/runs/<run>/unet/metrics.json (every registered U-Net version), reports/parity/*.json.
`--readme README.md` replaces the block between <!-- results:start --> and <!-- results:end -->.

Usage: python -m evaluation.report [--readme README.md]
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
           ("Random forest (pixels)", "-", load(md / "random_forest.json"))]
    versions = load("cloud/versions.json") or {}
    current = load(md / "unet.json")
    seen = set()
    for alias, v in sorted(versions.items(), key=lambda kv: [int(x) for x in kv[1]["version"].split(".")]):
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
            out.append((label, versions_for_run(versions, m["train_info"].get("run_id")), m))
    return [r for r in out if r[2]]


def versions_for_run(versions, run):
    return next((f"{v['version']} run" for v in versions.values() if v["run"] == run), "-")


def fmt(x):
    return f"{x:.4f}"


def render(cfg):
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

    parity = sorted(Path("reports/parity").glob("*.json"))
    if parity:
        lines += ["", "**Earth Engine parity** (`make parity`): EE map from the Vertex AI endpoint vs the local "
                      "map of the same version", "",
                  "| EE export | Run | Coverage | Class agreement | EE mean IoU | Diff vs offline | Result |",
                  "|---|---|---|---|---|---|---|"]
        for p in parity:
            r = json.loads(p.read_text())
            lines.append(f"| `{Path(r['ee_file']).name}` | {r['run']} | {r['coverage']:.2%} | {r['agreement']:.2%} | "
                         f"{fmt(r['ee']['mean_iou'])} | {r['mean_iou_diff']:+.4f} | "
                         f"{'passed' if r['passed'] else 'FAILED'} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--readme", nargs="*", default=[], help="files with a results block to refresh")
    args = ap.parse_args()
    md = render(load_config(args.config))
    print(md)
    for path in args.readme:
        p = Path(path)
        s = p.read_text()
        if START not in s or END not in s:
            raise SystemExit(f"{p} has no {START} ... {END} block")
        head, rest = s.split(START, 1)
        _, tail = rest.split(END, 1)
        p.write_text(f"{head}{START}\n{md}\n{END}{tail}")
        print(f"updated {p}")


if __name__ == "__main__":
    main()
