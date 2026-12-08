import argparse
import json
import statistics
from pathlib import Path

from app import app
from shelf import normalize


# Upload each labeled photo through Flask and compare the returned titles with the expected
# set. Count exact matches, misses and extra guesses, optionally save a report, and return the
# overall F1 score.
def evaluate(manifest, image_dir=None, report=None):
    samples = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if not isinstance(samples, list) or not samples:
        raise ValueError("Provide a nonempty JSON array of labeled images.")
    tp = fp = fn = exact = 0
    times = []
    images = []
    image_dir = image_dir or manifest.parent
    with app.test_client() as client:
        for sample in samples:
            path = image_dir / sample["image"]
            titles = sample["titles"]
            if not isinstance(titles, list) or not all(isinstance(t, str) and normalize(t) for t in titles):
                raise ValueError(f"Invalid title labels for {path}")
            expected = {normalize(t): t for t in titles}
            with path.open("rb") as image:
                response = client.post("/books", data={"image": (image, path.name)})
            result = response.get_json()
            if response.status_code != 200:
                raise RuntimeError(f"{path}: {result}")
            predicted = {normalize(book["title"]): book["title"] for book in result["books"]}
            matches = len(expected.keys() & predicted.keys())
            missing = [expected[k] for k in sorted(expected.keys() - predicted.keys())]
            extra = [predicted[k] for k in sorted(predicted.keys() - expected.keys())]
            tp += matches
            fp += len(extra)
            fn += len(missing)
            exact += not (missing or extra)
            times.append(result["elapsed_ms"])
            detail = {"image": sample["image"], "expected_count": len(expected),
                      "true_positives": matches, "missing": missing, "extra": extra}
            print(json.dumps(detail), flush=True)
            images.append({**detail, "predictions": list(predicted.values()), "elapsed_ms": times[-1]})
    if tp + fn == 0:
        raise ValueError("Include labeled books to measure title recall.")
    f1 = 2 * tp / (2 * tp + fp + fn)
    summary = {"images": len(samples), "true_positives": tp, "false_positives": fp,
               "false_negatives": fn, "precision": tp / max(tp + fp, 1),
               "recall": tp / (tp + fn), "f1": f1, "exact_shelf_rate": exact / len(samples),
               "first_request_ms": times[0],
               "median_warm_ms": statistics.median(times[1:]) if len(times) > 1 else None}
    print(json.dumps(summary))
    if report is not None:
        report.write_text(json.dumps({"summary": summary, "images": images}, ensure_ascii=False,
                                     indent=2) + "\n", encoding="utf-8")
    return f1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--image-dir", type=Path, help="Base folder for image paths (defaults to the manifest folder)")
    parser.add_argument("--report", type=Path, help="Save summary, predictions, misses and extras as JSON")
    args = parser.parse_args()
    raise SystemExit(0 if evaluate(args.manifest, args.image_dir, args.report) > 0.90 else 1)
