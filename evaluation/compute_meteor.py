"""
Offline METEOR computation using pycocoevalcap's Java jar directly.
Spawns fresh Java process per batch to avoid persistent subprocess issues.

Usage:
    python evaluation/compute_meteor.py --result results/some_result.json
    python evaluation/compute_meteor.py --results-dir results/
"""

import sys
import json
import argparse
import time
import subprocess
import os
import signal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


# Find the meteor jar path from pycocoevalcap
def _find_meteor_jar():
    """Locate the meteor-1.5.jar from pycocoevalcap installation."""
    try:
        import pycocoevalcap.meteor.meteor as meteor_module
        meteor_dir = os.path.dirname(os.path.abspath(meteor_module.__file__))
        jar_path = os.path.join(meteor_dir, 'meteor-1.5.jar')
        if os.path.exists(jar_path):
            return jar_path
    except Exception:
        pass
    
    # Fallback: search in common locations
    candidates = [
        'downloads/pycocoevalcap-master/meteor/meteor-1.5.jar',
        'pycocoevalcap/meteor/meteor-1.5.jar',
        'meteor-1.5.jar',
    ]
    for c in candidates:
        if os.path.exists(c):
            return os.path.abspath(c)
    
    raise FileNotFoundError("meteor-1.5.jar not found. Please install pycocoevalcap properly.")


METEOR_JAR = _find_meteor_jar()
METEOR_DIR = os.path.dirname(METEOR_JAR)


def _sanitize(text):
    """Sanitize text for METEOR protocol: remove ||| and normalize spaces."""
    if not isinstance(text, str):
        text = str(text)
    return text.replace('|||', '').replace('\n', ' ').replace('\r', ' ')


def compute_meteor_batch(gts, res, timeout=60):
    """
    Compute METEOR for a single batch by spawning a fresh Java process.
    Implements the exact pycocoevalcap protocol:
      - SCORE ||| ref1 ||| ref2 ||| ... ||| hypothesis
      - EVAL ||| stat1 ||| stat2 ||| ...
    Returns (average_score, list_of_scores) or (None, None) on failure.
    """
    assert gts.keys() == res.keys()
    img_ids = list(gts.keys())
    
    if not img_ids:
        return 0.0, []
    
    # Build the conversation with the Java process
    lines = []
    stats = []
    
    for i in img_ids:
        assert len(res[i]) == 1, f"Expected 1 hypothesis for {i}, got {len(res[i])}"
        hypothesis = _sanitize(res[i][0])
        refs = [_sanitize(r) for r in gts[i]]
        score_line = ' ||| '.join(['SCORE', ' ||| '.join(refs), hypothesis])
        lines.append(score_line)
    
    # We need to send SCORE lines and collect stats before sending EVAL
    # But we need interactive communication. Use Popen with communicate-like pattern
    # Actually, we can do it in two phases: first get all stats, then eval
    
    cmd = ['java', '-jar', '-Xmx2G', METEOR_JAR, '-', '-', '-stdio', '-l', 'en', '-norm']
    
    proc = subprocess.Popen(
        cmd,
        cwd=METEOR_DIR,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,  # Use text mode for easier handling
        bufsize=1,  # Line buffered
    )
    
    try:
        # Phase 1: Send all SCORE lines and read stats
        for line in lines:
            proc.stdin.write(line + '\n')
            proc.stdin.flush()
        
        # Read stats for each SCORE
        for _ in img_ids:
            stat_line = proc.stdout.readline()
            if not stat_line:
                raise RuntimeError("Java process closed stdout unexpectedly during SCORE phase")
            stats.append(stat_line.strip())
        
        # Phase 2: Send EVAL line
        eval_line = 'EVAL ||| ' + ' ||| '.join(stats)
        proc.stdin.write(eval_line + '\n')
        proc.stdin.flush()
        
        # Read per-sample scores
        scores = []
        for _ in img_ids:
            score_line = proc.stdout.readline()
            if not score_line:
                raise RuntimeError("Java process closed stdout unexpectedly during score reading")
            scores.append(float(score_line.strip()))
        
        # Read final average
        avg_line = proc.stdout.readline()
        if not avg_line:
            raise RuntimeError("Java process closed stdout unexpectedly during average reading")
        avg_score = float(avg_line.strip())
        
        # Close stdin to signal we're done
        proc.stdin.close()
        
        # Wait for process with timeout
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise RuntimeError("Java process timeout after EVAL")
        
        return avg_score, scores
        
    except Exception as e:
        # Cleanup on any error
        try:
            proc.stdin.close()
        except:
            pass
        try:
            proc.stdout.close()
        except:
            pass
        try:
            proc.stderr.close()
        except:
            pass
        try:
            proc.terminate()
            proc.wait(timeout=2)
        except:
            try:
                proc.kill()
                proc.wait(timeout=1)
            except:
                pass
        raise e


def compute_meteor_batched(predictions, references, batch_size=50):
    """
    Compute METEOR in small batches using fresh Java process per batch.
    """
    clip_ids = [cid for cid in predictions if cid in references]
    if not clip_ids:
        return 0.0

    all_scores = []
    num_batches = (len(clip_ids) + batch_size - 1) // batch_size

    for batch_idx in range(num_batches):
        start = batch_idx * batch_size
        end = min(start + batch_size, len(clip_ids))
        batch_ids = clip_ids[start:end]

        gts = {}
        res = {}
        for cid in batch_ids:
            refs = references[cid]
            if isinstance(refs, str):
                refs = [refs]
            gts[cid] = refs
            res[cid] = [predictions[cid]]

        # Try batch computation with fresh process
        try:
            avg_score, scores = compute_meteor_batch(gts, res, timeout=60)
            
            if isinstance(scores, list) and len(scores) == len(batch_ids):
                all_scores.extend(scores)
                print(f"    Batch {batch_idx+1}/{num_batches} done ({len(batch_ids)} samples)")
            else:
                raise ValueError(f"Unexpected scores: len={len(scores) if isinstance(scores, list) else 'N/A'}")
                
        except Exception as e:
            print(f"    Batch {batch_idx+1}/{num_batches} failed: {str(e)[:80]}")
            
            # Fallback: per-sample with even smaller fresh processes
            print(f"    Falling back to per-sample scoring...")
            for cid in batch_ids:
                try:
                    s, _ = compute_meteor_batch(
                        {cid: gts[cid]},
                        {cid: res[cid]},
                        timeout=30
                    )
                    if s is not None:
                        all_scores.append(s)
                    else:
                        all_scores.append(0.0)
                except Exception as e2:
                    print(f"      Sample {cid} failed: {str(e2)[:60]}")
                    all_scores.append(0.0)
                time.sleep(0.1)

        # Small pause between batches to let OS clean up
        if batch_idx < num_batches - 1:
            time.sleep(0.2)

    if not all_scores:
        return 0.0

    return sum(all_scores) / len(all_scores)


def process_file(path):
    path = Path(path)
    print(f"[{path.name}]")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    preds_data = data.get("predictions", {})
    if not preds_data:
        print(f"  SKIP: no predictions")
        return

    predictions = {}
    references = {}
    for clip_id, info in preds_data.items():
        if isinstance(info, dict):
            predictions[clip_id] = info.get("generated", "")
            ref = info.get("reference", "")
            references[clip_id] = [ref] if isinstance(ref, str) else ref
        else:
            predictions[clip_id] = str(info)

    if not predictions:
        print(f"  SKIP: empty")
        return

    print(f"  Samples: {len(predictions)}")

    try:
        meteor = compute_meteor_batched(predictions, references, batch_size=50)
        print(f"  METEOR = {meteor:.4f}")

        if "vc_metrics" not in data:
            data["vc_metrics"] = {}
        data["vc_metrics"]["METEOR"] = meteor

        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"  Saved.")
    except Exception as e:
        print(f"  ERROR: {e}")
        import traceback
        traceback.print_exc()


def main():
    parser = argparse.ArgumentParser(description="Offline METEOR (fresh Java process per batch)")
    parser.add_argument("--result", type=str, default=None)
    parser.add_argument("--results-dir", type=str, default=None)
    args = parser.parse_args()

    if args.result:
        files = [args.result]
    elif args.results_dir:
        files = sorted(Path(args.results_dir).glob("*.json"))
    else:
        print("Provide --result or --results-dir")
        sys.exit(1)

    print(f"Processing {len(files)} file(s)\n")
    for f in files:
        process_file(f)
        print()


if __name__ == "__main__":
    main()
