"""Prepare and evaluate the archived Phase 1 product-identity comparison."""
import argparse
import ast
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parent
US, FORM, TZ = "fresh_oct", "fresh_oct_form", "fresh_oct_tz"
WORK, PACKAGE, RESULTS = (BASE / name for name in ("work", "annotation", "results"))
MANIFEST = ROOT / "runs/fresh_oct/source_context_v3/annotation/labeling_items.csv"
LABELS = ROOT / "runs/labeling_agreement/identity_qc/labels_final_checked_qc_2026-11-28.csv"
BASELINE = ROOT / "source_context_v3/scripts/product_identity/data/retrieval_qc_2026-11-28_246_images.csv"
TOOL = ROOT / "scripts/15_identity_qc_review_v13.py"
VERSION = "identity_phase1_v1"
SEED = 20261130
ALIASES = {"same": "same", "variant": "variant", "different": "different",
           "unclear": "cannot_determine", "brand_only": "cannot_determine",
           "cannot_determine": "cannot_determine"}
ATTRS = ("name", "ingredient", "strength", "dosage_form", "formulation")
FLAGS = {"pack_quantity", "branding", "layout_color", "language_market", "guidance", "other"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        require(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames),
                f"Missing or duplicate headers: {path}")
        rows = list(reader)
        require(all(None not in row and None not in row.values() for row in rows),
                f"Malformed CSV row: {path}")
        return rows


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def indexed(rows, key):
    out = {}
    for row in rows:
        value = key(row)
        require(value not in out, f"Duplicate key {value}")
        out[value] = row
    return out


def archived(name, prefix):
    parts = name.replace("\\", "/").split("/")
    target = prefix.split("/")
    starts = [i for i in range(len(parts)) if parts[i:i+len(target)] == target]
    require(len(starts) == 1, f"Ambiguous archived path: {name}")
    path = (ROOT / Path(*parts[starts[0]:])).resolve()
    require(path.is_relative_to(ROOT / prefix) and path.is_file(), f"Missing archived file: {path}")
    return path


@lru_cache(maxsize=None)
def fingerprint(path):
    from PIL import Image, ImageOps
    with Image.open(path) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
        return image.width, image.height, hashlib.sha256(image.tobytes()).hexdigest()


def signature(label, flag):
    require(label in ALIASES and flag in {"0", "1"}, f"Invalid identity/flag: {label}/{flag}")
    return ALIASES[label], flag


def table(run, name):
    return read(ROOT / "runs" / run / "tables" / (name + ".csv"))


def slot(row):
    return row["query_id"], int(row["rank"])


def snapshots():
    top = {run: indexed(table(run, "pipeline_top3_all"), slot) for run in (US, TZ)}
    matches = {run: indexed(table(run, "match_summary"), lambda row: row["query_id"]) for run in top}
    require(len(matches[US]) == 100 and matches[US].keys() == matches[TZ].keys(),
            "Expected the same 100 query IDs")
    require(all(matches[US][q]["query_used"] == matches[TZ][q]["query_used"] for q in matches[US]),
            "Archived query strings differ")
    for run, n, coverage in ((US, 246, 88), (TZ, 245, 87)):
        require(len(top[run]) == n, f"Unexpected top-three count for {run}")
        require(all(1 <= rank <= 3 and int(row["match_count"]) >= 50
                    for (_, rank), row in top[run].items()), f"Invalid slot or threshold in {run}")
        matched = {q for q, _ in top[run]}
        require(all(row["has_match"] in {"True", "False"} for row in matches[run].values()),
                f"Unexpected match-summary encoding for {run}")
        require(matched == {q for q, row in matches[run].items() if row["has_match"] == "True"}
                and len(matched) == coverage, f"Unexpected visual coverage for {run}")
    return top, sorted(matches[US])


def baseline(top):
    rows = indexed(read(BASELINE), slot)
    require(rows.keys() == top.keys(), "US baseline slots do not match US top three")
    for key, row in rows.items():
        require(row["image_url"] == top[key]["image_url"] and
                int(row["matches"]) == int(top[key]["match_count"]),
                f"US baseline image URL or score mismatch: {key}")
    return rows


def template():
    """Use the original HTML and JavaScript without running its QC builder."""
    tree = ast.parse(TOOL.read_text(encoding="utf-8-sig"))
    html = next(ast.literal_eval(node.value) for node in tree.body
                if isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "HTML_TEMPLATE" for t in node.targets))
    html, n = re.subn(r'<details style="margin-top:9px"><summary>Original independent annotations.*?</details>',
                     "", html, count=1, flags=re.S)
    require(n == 1, "Original UI context panel changed")
    start = html.index(" $('independent').textContent")
    end = html.index(" $('attributes').innerHTML", start)
    html = html[:start] + html[end:]
    replacements = {
        "Identity QC · 41 cases · v1.3": "Product-identity annotation",
        "IDENTITY QC v1.3": "Product-identity annotation",
        "Find ID or Q034": "Find case ID",
        ' <span class="tag" id="focus"></span><span class="meta" id="product"></span>': "",
        "||x.qid.toLowerCase()===q||x.card===q||x.medicine.toLowerCase().includes(q)": "",
        " (was ${it.baseline_m})": "",
        "'query_id','baseline_label','baseline_m',": "",
        "query_id:it.qid,baseline_label:it.baseline_label,baseline_m:it.baseline_m,": "",
        "if(it.baseline_label!==get(r,'baseline_label')||it.baseline_m!==get(r,'baseline_m'))continue;": "",
        "Save QC CSV": "Export annotation CSV",
        " regularly. Original annotations are preserved.": " regularly.",
        "identity_qc_review_": "identity_annotations_",
        "Use Mark unresolved if packaging cannot be assessed.": "Use Cannot decide if packaging cannot be assessed.",
        " // Unresolved cases are preserved in a separate report; the original identity label is not changed.": "",
    }
    for old, new in replacements.items():
        require(old in html, f"Original UI text changed: {old}")
        html = html.replace(old, new)
    html, n = re.subn(r"(?m)^ .*textContent=it.id;.*$", " $('title').textContent=it.id;", html, count=1)
    require(n == 1, "Original UI title renderer changed")
    return html


def early_save_ui(html):
    complete = " for(const k of ['ingredient','strength','dosage_form','formulation'])if(!a[k])return {label:'',note:'Complete all four pharmaceutical comparisons.'};\n"
    changes = {
        complete: "",
        " if(a.name==='base'||": complete + " if(a.name==='base'||",
        "function effectiveM(s){if(!s.packaging||s.packaging==='unclear')return '';\n if((s.label||suggest(s).label)==='variant'||(s.label||suggest(s).label)==='different')return '0';":
            """function decision(s){const suggested=suggest(s).label;return !s.confirmed&&suggested==='different'?'different':s.label||suggested;}
function effectiveM(s){if(['variant','different'].includes(decision(s)))return '0';
 if(!s.packaging||s.packaging==='unclear')return '';""",
        "optionButtons(labelOpts,s.label||suggest(s).label,": "optionButtons(labelOpts,decision(s),",
        "Final label: ${s.label||sg.label||'—'}": "Final label: ${decision(s)||'—'}",
        " if(!(s.label||sg.label)||!labelOpts.some(([k])=>k===(s.label||sg.label)))":
            " if(!labelOpts.some(([k])=>k===decision(s)))",
        " if(!s.packaging||s.packaging==='unclear')return 'Choose":
            " if(['different','variant'].includes(sg.label)&&decision(s)===sg.label)return '';\n if(!s.packaging||s.packaging==='unclear')return 'Choose",
        "label:s.label||suggest(s).label,confirmed:true": "label:decision({...s,confirmed:false}),confirmed:true",
    }
    for old, new in changes.items():
        require(html.count(old) == 1, f"Unexpected identity UI fragment: {old}")
        html = html.replace(old, new, 1)
    return html


def prepare():
    from PIL import Image, ImageOps, __version__ as pillow_version
    top, queries = snapshots()
    existing = indexed(read(LABELS), lambda row: row["item_id"])
    items = read(MANIFEST)
    require(len(items) == 712 and len(existing) == 570 and
            {row["item_id"] for row in items} == existing.keys(), "US manifest or label count changed")
    us = baseline(top[US])
    for key, row in us.items():
        label = existing[row["item_id"]]
        require(label["query_id"] == key[0] and signature(label["primary_label"], label["packaging_differs"])
                == signature(row["revised_primary"], row["revised_M"]), f"US label disagreement: {key}")
    lookup = defaultdict(list)
    for row in items:
        require(row["run"] in (US, FORM), f"Unexpected US run: {row['run']}")
        path = archived(row["image_path"], f"runs/{row['run']}/crawl")
        lookup[(row["query_id"], *fingerprint(path))].append(row)
    records, sources, tallies, unknown = [], {}, Counter(), set()
    for (query, rank), row in sorted(top[TZ].items()):
        path = archived(row["image"], f"runs/{TZ}/crawl")
        key = query, *fingerprint(path)
        hits = lookup[key]
        origins = tuple(sorted({hit["run"] for hit in hits}))
        tallies[origins] += 1
        identity = flag = ""
        if hits:
            choices = {signature(existing[h["item_id"]]["primary_label"],
                                 existing[h["item_id"]]["packaging_differs"]) for h in hits}
            require(len(choices) == 1 and any(h["kind"] == "selected" for h in hits),
                    f"Conflicting labels or no selected origin for {query}/{rank}")
            identity, flag = choices.pop()
        else:
            require(key not in unknown, f"Duplicate unresolved pair: {query}/{rank}")
            unknown.add(key)
        identifier = "I" + hashlib.sha256(f"{SEED}|{query}|{rank}|{key[-1]}".encode()).hexdigest()[:14]
        require(identifier not in sources, f"Opaque ID collision: {identifier}")
        sources[identifier] = path
        records.append(dict(item_id=identifier, run=TZ, query_id=query, rank=rank,
                            match_count=row["match_count"], archive_path=path.relative_to(ROOT).as_posix(),
                            width=key[1], height=key[2], image_sha256=key[3],
                            disposition="reused" if hits else "new", identity=identity, M=flag,
                            us_matches=json.dumps(sorted({(h["run"], h["item_id"]) for h in hits}))))
    require(tallies == {(): 129, (US,): 36, (FORM,): 19, (US, FORM): 61} and
            len({key[0] for key in unknown}) == 70, f"Unexpected overlap: {tallies}")
    print("Verified: 245 slots, 116 reused (36 name-only, 19 dosage-form, 61 both), 129 unresolved across 70 queries.", flush=True)
    unresolved = [r for r in records if r["disposition"] == "new"]
    order = unresolved.copy()
    random.Random(SEED).shuffle(order)
    config = indexed(read(ROOT / "config/queries.csv"), lambda row: row["query_id"])
    html = template()
    fp = hashlib.sha256((VERSION + html + json.dumps(records, sort_keys=True)).encode()).hexdigest()[:20]
    write(WORK / "reuse_ledger.csv", records)
    write(WORK / "unresolved.csv", unresolved)
    build = dict(version=VERSION, fingerprint=fp, seed=SEED, python=sys.version.split()[0],
                 interpreter=sys.executable, pillow=pillow_version, query_count=len(queries),
                 original_ui_sha256=hashlib.sha256(TOOL.read_bytes()).hexdigest())
    (WORK / "build.json").write_text(json.dumps(build, indent=2) + "\n", encoding="utf-8")
    images = PACKAGE / "images"
    images.mkdir(parents=True, exist_ok=True)
    data = []
    for r in order:
        identifier = r["item_id"]
        query_picture = archived(config[r["query_id"]]["query_image_path"], "data/query_images")
        paths = {"qimage": query_picture, "mimage": sources[identifier]}
        item = {"id": identifier}
        for part, path in paths.items():
            local = f"images/{identifier}_{part[0]}.png"
            with Image.open(path) as original:
                oriented = ImageOps.exif_transpose(original).convert("RGB")
                clean = Image.frombytes("RGB", oriented.size, oriented.tobytes())
                clean.save(PACKAGE / local, compress_level=1)
            require(fingerprint(PACKAGE / local) == fingerprint(path), f"Pixel mismatch: {local}")
            item[part] = local
        data.append(item)
    html = early_save_ui(html).replace("__DATA__", json.dumps(data)).replace("__FINGERPRINT__", fp).replace("__VERSION__", VERSION)
    require(not re.search(r"fresh_oct|Q\d{3}|https?://|baseline_|match_count|source_page_url", html),
            "Private metadata leaked into the interface")
    (PACKAGE / "index.html").write_text(html, encoding="utf-8")
    print(f"Prepared {len(data)} cases. Build {fp}.")


def validate(export):
    build = json.loads((WORK / "build.json").read_text(encoding="utf-8"))
    ledger = read(WORK / "reuse_ledger.csv")
    expected = {r["item_id"] for r in ledger if r["disposition"] == "new"}
    require(len(ledger) == 245 and len(expected) == 129, "Unexpected ledger counts")
    rows = indexed(read(export), lambda row: row["item_id"])
    require(rows.keys() <= expected, f"Unknown annotation IDs: {sorted(rows.keys() - expected)}")
    valid = {}
    for identifier, row in rows.items():
        require(row["version"] == build["version"] and row["fingerprint"] == build["fingerprint"],
                f"Wrong annotation build: {identifier}")
        status = row["review_status"]
        require(status in {"confirmed", "unresolved"}, f"Invalid review status: {identifier}")
        if status == "unresolved":
            continue
        label = row["revised_label"]
        packaging = row["packaging_observed"]
        cats = [t for t in row["packaging_categories"].split(";") if t]
        require(label in ALIASES and label != "cannot_determine" and packaging in {"", "yes", "no", "unclear"} and
                len(cats) == len(set(cats)) and set(cats) <= FLAGS and (not cats or packaging == "yes"),
                f"Invalid confirmed label/packaging decision: {identifier}")
        a = {k: row[k + "_status"] for k in ATTRS}
        name, others = a["name"], [a[k] for k in ATTRS[1:]]
        require(name in {"same", "base", "different", "unreadable"} and
                all(x in {"", "same", "different", "only_one", "unreadable", "neither"} for x in others),
                f"Invalid attribute decision: {identifier}")
        if name == "different":
            suggested = "different"
        elif name == "unreadable":
            suggested = "brand_only"
        elif "different" in others:
            suggested = "variant"
        else:
            require(all(others), f"Incomplete pharmaceutical comparisons: {identifier}")
            if name == "base" or {"only_one", "unreadable"}.intersection(others):
                suggested = "unclear"
            else:
                suggested = "same"
        early = label == suggested and label in {"different", "variant"}
        if not early:
            require(packaging in {"yes", "no"} and bool(cats) == (packaging == "yes") and
                    (suggested != "variant" or all(others)),
                    f"Incomplete packaging or pharmaceutical assessment: {identifier}")
        m = "1" if packaging == "yes" and label not in {"variant", "different"} else "0"
        require(row["suggested_label"] == suggested and row["revised_m"] == m
                and row["rule_override"] == str(int(label != suggested))
                and row["reviewer"] and row["reviewed_at"],
                f"Inconsistent confirmed export fields: {identifier}")
        valid[identifier] = row
    missing = sorted(expected - valid.keys())
    report = {"expected": len(expected), "confirmed": len(valid), "missing_or_unresolved": missing,
              "override_ids": sorted(k for k, r in valid.items() if r["rule_override"] == "1")}
    (WORK / "validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{len(valid)}/{len(expected)} confirmed. See work/validation.json.")
    return ledger, valid, report


def wilson(k, n):
    z = 1.959963984540054
    p = k/n
    d = 1 + z*z/n
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n))/d
    center = (p+z*z/(2*n))/d
    return max(0, center-half), min(1, center+half)


def exact(b, c):
    return min(1.0, 2 * sum(math.comb(b+c, i) for i in range(min(b,c)+1)) / 2**(b+c))


def evaluate(export):
    ledger, valid, report = validate(export)
    require(not report["missing_or_unresolved"], "Final results require all 129 confirmed annotations")
    top, queries = snapshots()
    base = baseline(top[US])
    require(indexed(ledger, slot).keys() == top[TZ].keys(), "Ledger does not match current TZ slots")
    combined = []
    for row in ledger:
        r = dict(row)
        if r["disposition"] == "new":
            human = valid[r["item_id"]]
            r["identity"], r["M"] = signature(human["revised_label"], human["revised_m"])
            r.update(raw_label=human["revised_label"], packaging_observed=human["packaging_observed"],
                     packaging_categories=human["packaging_categories"], rule_override=human["rule_override"])
        else:
            signature(r["identity"], r["M"])
            r.update(raw_label="", packaging_observed="", packaging_categories="", rule_override="")
        combined.append(r)
    us = [dict(query_id=r["query_id"], identity=signature(r["revised_primary"], r["revised_M"])[0],
               M=r["revised_M"]) for r in base.values()]
    paired = {q: {"query_id": q} for q in queries}
    distribution = []
    for region, images in (("US", us), ("TZ", combined)):
        groups = defaultdict(list)
        counts = Counter(r["identity"] for r in images)
        same = [r for r in images if r["identity"] == "same"]
        unclear = [r for r in images if r["identity"] == "cannot_determine"]
        for r in images:
            groups[r["query_id"]].append(r)
        outcomes = [(name, counts[name], len(images)) for name in dict.fromkeys(ALIASES.values())]
        outcomes += [("same_M0", sum(r["M"] == "0" for r in same), len(images)),
                     ("same_M1", sum(r["M"] == "1" for r in same), len(images)),
                     ("cannot_determine_M1", sum(r["M"] == "1" for r in unclear), len(images))]
        for name, n, total in outcomes:
            distribution.append(dict(region=region, outcome=name, count=n, total=total, share=n/total))
        for q, product in paired.items():
            group = groups[q]
            product[f"{region}_visual_match"] = int(bool(group))
            product[f"{region}_success_at_3"] = int(any(r["identity"] == "same" for r in group))
            product[f"{region}_same_M0"] = int(any(r["identity"] == "same" and r["M"] == "0" for r in group))
    summary = []
    for outcome, expected in (("visual_match", 88), ("success_at_3", 64), ("same_M0", 48)):
        pair_counts = Counter((r[f"US_{outcome}"], r[f"TZ_{outcome}"]) for r in paired.values())
        both, us_only, tz_only, neither = (pair_counts[p] for p in [(1,1), (1,0), (0,1), (0,0)])
        us_n, tz_n = both + us_only, both + tz_only
        require(us_n == expected and (outcome != "visual_match" or tz_n == 87),
                f"Unexpected archived baseline for {outcome}")
        u_lo, u_hi = wilson(us_n, 100)
        t_lo, t_hi = wilson(tz_n, 100)
        summary.append(dict(outcome=outcome, total=100, US=us_n, TZ=tz_n,
                            US_share=us_n/100, TZ_share=tz_n/100,
                            US_wilson_low=u_lo, US_wilson_high=u_hi, TZ_wilson_low=t_lo, TZ_wilson_high=t_hi,
                            both=both, US_only=us_only, TZ_only=tz_only, neither=neither,
                            exact_mcnemar_p=exact(us_only, tz_only)))
    archive = RESULTS / ("annotation_export_" + hashlib.sha256(export.read_bytes()).hexdigest()[:16] + ".csv")
    RESULTS.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        archive.write_bytes(export.read_bytes())
    write(RESULTS / "combined_tz_identity.csv", combined)
    write(RESULTS / "image_identity_distribution.csv", distribution)
    write(RESULTS / "paired_products.csv", list(paired.values()))
    write(RESULTS / "paired_summary.csv", summary)
    print(f"Paired results saved in {RESULTS}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare")
    for command in ("validate", "evaluate"):
        commands.add_parser(command).add_argument("export", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            prepare()
        elif args.command == "validate":
            validate(args.export)
        else:
            evaluate(args.export)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Phase 1 stopped: {exc}\n")

