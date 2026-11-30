"""Apply the two human-confirmed source-context quotation corrections."""
import argparse
import hashlib
import json
from pathlib import Path

import focused_context as f

CHANGES = {
    "fresh_oct_tz|Q004|1": "Tablets",
    "fresh_oct_tz|Q067|1": "Capsules",
}


def run(source):
    raw = source.read_bytes()
    export = json.loads(raw.decode("utf-8-sig"))
    corrections = []
    for item, quote in CHANGES.items():
        f.p.require(export["decisions"][item]["status"] == "new", f"Expected a saved new annotation: {item}")
        saved = export["annotations"][item]
        before = f.fresh_label(saved)
        for card in (saved, export["drafts"][item]):
            matches = [m for m in card["marks"] if m["st"] == "manufacturer" and m["t"].strip() == quote]
            f.p.require(len(matches) == 1, f"Expected exactly one manufacturer quotation for {item}: {quote}")
            matches[0]["st"] = "form"
            card.pop("no_form", None)
            if not any(m["st"] == "manufacturer" for m in card["marks"]):
                card["no_manufacturer"] = 1
        after = f.fresh_label(saved)
        corrections.append(dict(item_id=item, quotation=quote, old_signal="manufacturer", new_signal="form",
                                before=before, after=after, source_sha256=hashlib.sha256(raw).hexdigest()))
    out = f.WORK
    original = out / ("human_original_" + hashlib.sha256(raw).hexdigest()[:16] + ".json")
    if not original.exists():
        original.write_bytes(raw)
    corrected = out / "human_corrected_2026-11-30.json"
    corrected.write_text(json.dumps(export, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    f.p.write(out / "quotation_corrections.csv", corrections)
    f.evaluate(corrected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original_export", type=Path)
    run(parser.parse_args().original_export)

