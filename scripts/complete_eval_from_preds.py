"""Compute metrics from a saved .preds.json backup."""
import sys, json, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from evaluation.caption_metrics import compute_caption_metrics, format_metrics

ap = argparse.ArgumentParser()
ap.add_argument("--preds", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--sbert", default="/root/autodl-tmp/base_env/sbert_model")
ap.add_argument("--do-ap", action="store_true")
args = ap.parse_args()

data = json.loads(Path(args.preds).read_text())
preds_raw = data["predictions"]

predictions = {}
references = {}
class_labels = {}
for cid, info in preds_raw.items():
    predictions[cid] = info["generated"]
    ref = info["reference"]
    references[cid] = ref if isinstance(ref, list) else [ref]
    class_labels[cid] = info.get("class_label", "")

vc = compute_caption_metrics(predictions, references)
print(format_metrics(vc))

ap_metrics = {}
if args.do_ap and any(class_labels.values()):
    from evaluation.sbert_bridge import SBERTBridge
    labels = sorted(set(l for l in class_labels.values() if l))
    bridge = SBERTBridge(class_labels=labels, sbert_model_name=args.sbert, device="cuda:0")
    ap_metrics = bridge.evaluate(predictions, class_labels)
    print(f"Top-1: {ap_metrics['top1_accuracy']:.4f} | Top-5: {ap_metrics['top5_accuracy']:.4f}")

out = {
    "config": data.get("config", {}),
    "vc_metrics": vc,
    "ap_metrics": ap_metrics,
    "predictions": preds_raw,
}
Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False))
print(f"saved: {args.out}")
