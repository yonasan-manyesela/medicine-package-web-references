"""Build the focused archive review and score its human decisions."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import runpy
import sys
import re

import phase1 as p

PACKAGE = p.BASE / "focused_annotation"
WORK = p.WORK / "focused_context"
SET = "focused_yield"
A = p.ROOT / "runs/fresh_oct/source_context_v3"
SRC = p.ROOT / "source_context_v3/scripts"
sys.path.insert(0, str(SRC))
from context_rules import P_KEYS, norm, page_label
TYPES = dict(zip(("name", "ingredient", "strength", "form", "manufacturer"), P_KEYS))
STEPS = tuple(TYPES) + ("warn",)
CHECKS = ("content", "evidence", "presentation")
RESOLVED = {"new", "reuse", "excluded", "skipped", "unavailable"}


def inputs():
    audit = p.read(p.RESULTS / "focused_page_audit.csv")
    queue = p.read(p.RESULTS / "focused_page_review_queue.csv")
    top, queries = p.snapshots()
    tz = p.indexed(p.read(p.RESULTS / "combined_tz_identity.csv"), p.slot)
    p.require(tz.keys() == top[p.TZ].keys(), "Tanzania identity slots differ from archive")
    eligible = {k for k, r in tz.items() if r["identity"] == "same" and r["M"] == "0"}
    audit_index = p.indexed(audit, p.slot)
    expected = {"confirm_prescreen_exclusion": 10, "check_reuse": 9,
                "annotate_if_prescreened": 45, "unavailable": 5}
    p.require(len(eligible) == 69 and len({q for q, _ in eligible}) == 43 and
              eligible == audit_index.keys() and Counter(r["action"] for r in audit) == expected,
              "Focused eligibility or action totals changed")
    p.require(p.indexed(queue, p.slot) == {k:r for k,r in audit_index.items() if r["action"]!="unavailable"},
              "Audit and review queue disagree")
    return audit, top, queries


def page_id(row):
    return f"fresh_oct_tz|{row['query_id']}|{row['rank']}"


def case_key(row):
    order = {"check_reuse": 0, "annotate_if_prescreened": 1, "confirm_prescreen_exclusion": 2, "unavailable": 3}
    return row["query_id"], order[row["action"]], int(row["rank"])


def build():
    audit, top, _ = inputs()
    ui = runpy.run_path(str(SRC / "sc1_make_annotation_page.py"))
    extraction = runpy.run_path(str(SRC / "sc0_full_text.py"))
    refs = p.indexed(p.read(A / "eval/human_pages.csv"), lambda r: r["item_id"])
    prior_raw = p.indexed(p.read(A / "annotation/annotations_FirstAuthor_all_2026-11-14_final.csv"),
                          lambda r: r["item_id"])

    def load(row, run, expected_hash):
        hp = p.archived(row["html_file"], f"runs/{run}/pipeline")
        tp = p.archived(row["page_file"], f"runs/{run}/pipeline")
        raw = hp.read_bytes()
        p.require(hashlib.sha256(raw).hexdigest() == expected_hash, f"Archive hash changed: {hp}")
        text = extraction["split_page_file"](tp)[1].strip()
        if len(text) >= 7990:
            text = extraction["extract"](raw.decode("utf-8", errors="replace"))
        html = ui["saved_html"](tp, row["source_page_url"])
        # Keep the existing inert archived-page renderer. Block live subresources and network access.
        html = re.sub(r"""(<a\b[^>]*?)\s+href\s*=\s*("[^"]*"|'[^']*'|[^\s>]+)""",
                      r"\1", html, flags=re.I)
        policy = """<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; font-src data:; form-action 'none'; base-uri 'none'">"""
        html = policy + html
        return text, html

    items, manifest = [], []
    for row in sorted(audit, key=case_key):
        q, rank = p.slot(row)
        source = top[p.TZ][q, rank]
        ident = page_id(row)
        unavailable = row["action"] == "unavailable"
        item = dict(id=ident, qid=q, rank=rank, name=row["product"], url=row["tz_url"],
                    action=row["action"], proposal=row["prescreen_proposal"], reason=row["reason"],
                    quality=row["tz_content_quality"], text="", html="", archivedHtml="",
                    asText=False, why="", nonEn=False, words=0, prior=None)
        prior_label = ""
        if not unavailable:
            text, html = load(source, p.TZ, row["tz_html_sha256"])
            item.update(text=text, archivedHtml=html, words=len(text.split()))
            if row["action"] == "check_reuse":
                old_id = row["us_item_id"]
                _, uq, ur = old_id.split("|")
                p.require(q == uq and old_id in refs and prior_raw[old_id]["complete"] == "1",
                          f"Invalid reuse origin: {old_id}")
                old = top[p.US][uq, int(ur)]
                ut, uh = load(old, p.US, row["us_html_sha256"])
                h = refs[old_id]
                p.require(h["label"] == row["us_page_label"], "US reference label changed")
                prior_label = h["label"]
                warning_quotes = {norm(q) for q in json.loads(h["warn_quotes"] or "[]")}
                warning_details = [dict(quote=m["t"], target=m.get("tg",""), official=m.get("of",""))
                                   for m in json.loads(h["marks_json"] or "[]")
                                   if m["st"] == "warn" and norm(m["t"]) in warning_quotes]
                item["prior"] = dict(id=old_id, label=prior_label, text=ut, html=uh,
                                     evidence={k: json.loads(v or "[]") for k, v in h.items() if k.endswith("_quotes")},
                                     warningDetails=warning_details,
                                     signals={k:h[k] for k in ("R",*P_KEYS,"W1","W2_this","W2_cant_tell","W3_official")},
                                     textMode=row["original_text_mode"] == "1",
                                     sensitive=row["translated_or_image_dependent"] == "1")
        items.append(item)
        manifest.append(dict(item_id=ident, query_id=q, rank=rank, action=row["action"],
                             proposal=row["prescreen_proposal"], prior_id=row["us_item_id"] if prior_label else "",
                             prior_label=prior_label, archive_hash=row["tz_html_sha256"],
                             prior_archive_hash=row["us_html_sha256"] if prior_label else ""))
    adapter = Path(__file__).with_name("focused_context_ui.js").read_text(encoding="utf-8-sig")
    payload = json.dumps(items, ensure_ascii=False).replace("</", "<\\/")
    fingerprint = hashlib.sha256((payload + adapter + ui["TEMPLATE"]).encode()).hexdigest()[:16]
    template = ui["TEMPLATE"].replace("__DATA__", payload).replace("__GUIDE__", ui["GUIDE_VERSION"])
    template = template.replace("__BUILD__", fingerprint).replace("__SET__", SET).replace("__REVIEW__", "0")
    template = template.replace('<iframe id="frame" title=', '<iframe id="frame" sandbox="allow-same-origin" title=')
    p.require(template.count("\nshow();\n</script>") == 1, "Unexpected original launch anchor")
    template = template.replace("\nshow();\n</script>", "\n" + adapter + "\nshow();\n</script>")
    PACKAGE.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    (PACKAGE/"index.html").write_text(template, encoding="utf-8")
    (WORK/"manifest.json").write_text(json.dumps(dict(build=fingerprint, guide=ui["GUIDE_VERSION"],
                                                      cases=manifest),indent=2)+"\n",encoding="utf-8")
    print(f"Built {len(items)} cases including 5 unavailable. Build {fingerprint}.")


def fresh_label(saved):
    """Validate original card state and apply the original human page rule."""
    p.require(isinstance(saved, dict), "Missing final source-context card")
    marks = saved.get("marks", [])
    p.require(isinstance(marks, list) and all(isinstance(m, dict) and m.get("st") in STEPS
              and isinstance(m.get("t"), str) and m["t"].strip() for m in marks), "Invalid evidence marks")
    if saved.get("unread"):
        return page_label("no", {}, [])[0]
    by = {k:[m for m in marks if m["st"]==k] for k in STEPS}
    for step in STEPS:
        if step in TYPES and step != "name" and saved.get("no_name"):
            continue
        p.require(bool(saved.get("no_"+step)) != bool(by[step]), f"Incomplete or contradictory {step} evidence")
    warns = by["warn"]
    p.require(all(m.get("tg") in {"this","other_general","cant_tell"} and
                  m.get("of") in {"yes","no"} for m in warns), "Warning target or official status missing")
    signals = {key:bool(by[k]) and (k == "name" or bool(by["name"])) for k,key in TYPES.items()}
    return page_label("yes", signals, [m["tg"] for m in warns])[0]


def first_status(case, entry, annotations):
    """Return disposition and page label. Skipped rows never receive a page label."""
    action = case["action"]
    if action == "unavailable":
        p.require(not entry, "Unavailable archive cannot acquire a human disposition")
        return "unavailable", "not_evaluable"
    status = entry.get("status", "")
    if not status:
        return "pending", ""
    p.require(status in RESOLVED - {"unavailable"}, "Invalid disposition")
    if status == "skipped":
        return status, ""
    mode = entry.get("prescreen")
    if status == "excluded":
        p.require(mode == "exclude" and str(entry.get("note","")).strip(), "Confirm exclusion and document reason")
        return status, ""
    p.require(mode in {"ok","text"}, "Prescreen display decision missing")
    if status == "reuse":
        p.require(action == "check_reuse" and case["prior_label"] and
                  entry.get("prior_id") == case["prior_id"] and
                  set(entry.get("checks", [])) == set(CHECKS) and str(entry.get("note","")).strip(),
                  "Reuse requires verification of content, evidence and presentation, plus a note")
        return status, case["prior_label"]
    return status, fresh_label(annotations.get(case["item_id"]))


def evaluate(export):
    audit, top, queries = inputs()
    manifest = json.loads((WORK/"manifest.json").read_text(encoding="utf-8"))
    human = json.loads(export.read_text(encoding="utf-8-sig"))
    p.require(human["build"] == manifest["build"] and human["guide"] == manifest["guide"] and
              str(human.get("reviewer","")).strip(), "Export belongs to a different build or lacks reviewer")
    cases = p.indexed(manifest["cases"], lambda r:r["item_id"])
    p.require(cases.keys() == {page_id(r) for r in audit}, "Manifest case mismatch")
    for r in audit:
        case = cases[page_id(r)]
        p.require(case["action"] == r["action"] and case["archive_hash"] == r["tz_html_sha256"] and
                  (case["action"] != "check_reuse" or
                   (case["prior_id"] == r["us_item_id"] and case["prior_label"] == r["us_page_label"] and
                    case["prior_archive_hash"] == r["us_html_sha256"])),
                  f"Manifest and focused audit differ: {case['item_id']}")
    decisions, annotations = human["decisions"], human["annotations"]
    p.require(decisions.keys() <= cases.keys() and annotations.keys() <= cases.keys(), "Unknown export IDs")
    rows = []
    for ident, case in cases.items():
        entry = decisions.get(ident,{})
        try:
            status, label = first_status(case,entry,annotations)
        except ValueError as e:
            raise ValueError(f"{ident}: {e}") from e
        rows.append(dict(item_id=ident,query_id=case["query_id"],rank=case["rank"],disposition=status,
                         page_label=label,prescreen=entry.get("prescreen",""),
                         us_reference_id=case["prior_id"] if status=="reuse" else "",
                         archive_sha256=case["archive_hash"],
                         prior_archive_sha256=case["prior_archive_hash"] if status=="reuse" else "",
                         reviewer=human["reviewer"] if status not in {"unavailable","pending"} else "",
                         reviewed_at=entry.get("at",""),
                         decision_note=entry.get("note","")))
    yes = {r["query_id"] for r in rows if r["page_label"]=="product_information"}
    for r in rows:
        p.require(r["disposition"]!="skipped" or r["query_id"] in yes,
                  f"Skipped page has no positive supporting page: {r['item_id']}")
    pending = [r["item_id"] for r in rows if r["query_id"] not in yes and r["disposition"]=="pending"]
    p.require(not pending, f"{len(pending)} pages still needed for unresolved product outcomes: {', '.join(pending[:12])}")
    # Record pending work on already-positive products as explicit endpoint-only skips in final output.
    for r in rows:
        if r["disposition"]=="pending":
            r.update(disposition="skipped",decision_note="Product already has a qualifying page at final evaluation.")
    us_ctx = p.indexed(p.read(A/"eval/human_pages.csv"), lambda r:r["item_id"])
    us = {r["query_id"] for r in p.baseline(top[p.US]).values()
          if r["revised_primary"]=="same" and r["revised_M"]=="0" and
          us_ctx.get(f"fresh_oct|{r['query_id']}|{r['rank']}",{}).get("label")=="product_information"}
    p.require(len(us)==35, "US reference-candidate baseline did not reproduce")
    identity = p.indexed(p.read(p.RESULTS/"paired_products.csv"), lambda r:r["query_id"])
    p.require(identity.keys()==set(queries) and all(identity[q]["TZ_same_M0"]=="1" for q in yes) and
              all(identity[q]["US_same_M0"]=="1" for q in us), "Product identity and yield eligibility disagree")
    paired = [dict(identity[q], US_reference_candidate=int(q in us), TZ_reference_candidate=int(q in yes))
              for q in queries]
    both, us_only, tz_only, neither = len(us&yes),len(us-yes),len(yes-us),len(set(queries)-(us|yes))
    a,b=p.wilson(len(us),100),p.wilson(len(yes),100)
    result = dict(total=100,US=len(us),TZ=len(yes),both=both,US_only=us_only,TZ_only=tz_only,neither=neither,
                  US_wilson_low=a[0],US_wilson_high=a[1],TZ_wilson_low=b[0],TZ_wilson_high=b[1],
                  exact_mcnemar_p=p.exact(us_only,tz_only))
    out = p.RESULTS/"focused_yield"
    p.write(out/"page_dispositions.csv",rows)
    p.write(out/"paired_product_chain.csv",paired)
    p.write(out/"paired_reference_candidate_yield.csv",[result])
    raw = export.read_bytes()
    (out/("human_export_"+hashlib.sha256(raw).hexdigest()[:16]+".json")).write_bytes(raw)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    sub.add_parser("build")
    sub.add_parser("evaluate").add_argument("export",type=Path)
    args=parser.parse_args()
    try:
        build() if args.command=="build" else evaluate(args.export)
    except (OSError,ValueError,KeyError) as exc:
        parser.exit(1,f"Focused review stopped: {exc}\n")

