"""Finalize Phase 1 and enumerate a focused archived-page review queue."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import runpy
import statistics
import sys

import phase1 as p

OUT = p.RESULTS
US_CONTEXT = p.ROOT / "runs/fresh_oct/source_context_v3"
ORIGINAL = OUT / "annotation_export_18a53b8c8000a742.csv"
EXPECTED = {"I698fdf37a219a8": ("Q072", 1), "I7b2dc30647b513": ("Q072", 2)}


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def check_corrections(export):
    ledger, final, report = p.validate(export)
    p.require(not report["missing_or_unresolved"], "Incomplete human annotation")
    mapping = {row["item_id"]: p.slot(row) for row in ledger}
    old = p.indexed(p.read(ORIGINAL), lambda row: row["item_id"])
    p.require(old.keys() == final.keys(), "Original and final export IDs differ")
    corrections = []
    for item, row in final.items():
        before = old[item]
        diff = [name for name in row if row[name] != before[name]]
        if not diff:
            continue
        p.require(item in EXPECTED and mapping[item] == EXPECTED[item],
                  f"Unexpected changed annotation: {item}")
        p.require(before["revised_label"] == "variant" and before["revised_m"] == "0" and
                  row["revised_label"] == "same" and row["revised_m"] == "1" and
                  row["strength_status"] == "same" and row["packaging_observed"] == "yes" and
                  set(row["packaging_categories"].split(";")) == {"pack_quantity", "layout_color"},
                  f"Unexpected Ivypront correction: {item}")
        corrections.append(dict(item_id=item, query_id=mapping[item][0], rank=mapping[item][1],
                                previous_label="variant", previous_M=0, final_label="same", final_M=1,
                                reason="Human visual recheck: 0.84 g/120 mL = 35 mg/5 mL = 7 mg/mL. Pack quantity and design differ.",
                                changed_columns=";".join(diff)))
    p.require({row["item_id"] for row in corrections} == EXPECTED.keys(), "Both Q072 corrections required")
    p.write(OUT / "identity_corrections.csv", sorted(corrections, key=lambda r:r["rank"]))
    review = [dict(item_id=i, query_id=mapping[i][0], rank=mapping[i][1],
                   suggested=final[i]["suggested_label"], decision=final[i]["revised_label"])
              for i in report["override_ids"]]
    (OUT / "identity_validation.json").write_text(
        json.dumps(dict(report, original_export=ORIGINAL.name, original_sha256=sha(ORIGINAL),
                        final_input=export.name, final_sha256=sha(export), corrections=corrections,
                        remaining_for_human_review=review), indent=2) + "\n", encoding="utf-8")
    p.require(not review, "Guide overrides require human review; see identity_validation.json")


def strata():
    config = p.indexed(p.read(p.ROOT / "config/queries.csv"), lambda row: row["query_id"])
    pairs = p.read(OUT / "paired_products.csv")
    p.require(len(pairs) == len({r["query_id"] for r in pairs}) == 100, "Paired product denominator")
    summary = []
    for dataset, n in (("field",44),("kaggle",49),("alert",7)):
        rows = [row for row in pairs if config[row["query_id"]]["dataset"] == dataset]
        p.require(len(rows) == n, f"Unexpected {dataset} denominator")
        for measure in ("visual_match", "success_at_3", "same_M0"):
            c = Counter((r["US_"+measure],r["TZ_"+measure]) for r in rows)
            both, us_only, tz_only, neither = (c[k] for k in (("1","1"),("1","0"),("0","1"),("0","0")))
            summary.append(dict(dataset=dataset, measure=measure, total=n, US=both+us_only,
                                TZ=both+tz_only, US_share=(both+us_only)/n, TZ_share=(both+tz_only)/n,
                                both=both, US_only=us_only, TZ_only=tz_only, neither=neither))
    p.require([r["US"] for r in summary if r["measure"] == "success_at_3"] == [24,36,4],
              "US stratum baselines changed")
    p.write(OUT / "identity_by_query_dataset.csv", summary)
    groups = defaultdict(Counter)
    for r in p.read(p.BASELINE):
        groups["US",config[r["query_id"]]["dataset"]][p.signature(r["revised_primary"],r["revised_M"])] += 1
    for r in p.read(OUT/"combined_tz_identity.csv"):
        groups["TZ",config[r["query_id"]]["dataset"]][p.signature(r["identity"],r["M"])] += 1
    rows = []
    for (region,dataset), counts in sorted(groups.items()):
        total = sum(counts.values())
        for label in dict.fromkeys(p.ALIASES.values()):
            for flag in (("0","1") if label == "same" else ("",)):
                n = sum(v for (k,f),v in counts.items() if label == k and (not flag or flag == f))
                rows.append(dict(region=region,dataset=dataset,identity=label,M=flag,count=n,total=total,share=n/total))
    p.write(OUT / "image_identity_by_query_dataset.csv", rows)


def eligibility_queue():
    # Use archived extraction and prescreen functions as libraries, without their CLI writers.
    sys.path.insert(0, str(p.ROOT/"source_context_v3/scripts"))
    from context_rules import norm, ground
    sc = runpy.run_path(str(p.ROOT/"source_context_v3/scripts/sc0_full_text.py"))
    propose = runpy.run_path(str(p.ROOT/"source_context_v3/scripts/sc1_make_annotation_page.py"))["propose"]
    # Same URL normalisation as 02_run_pipeline_v2.py without importing its model stack.
    from urllib.parse import urlsplit, urlunsplit, parse_qsl, urlencode
    def normal_url(u):
        if not u:
            return ""
        s = urlsplit(u.strip())
        q = [(k,v) for k,v in parse_qsl(s.query) if k.lower() not in {"srsltid","fbclid","gclid"}
             and not k.lower().startswith("utm_")]
        return urlunsplit((s.scheme.lower(),s.netloc.lower().removeprefix("www."),
                           s.path.rstrip("/"),urlencode(q),""))

    def archive(row, run):
        if not row["html_file"] or not row["page_file"]:
            return None
        html_path = p.archived(row["html_file"], f"runs/{run}/pipeline")
        text_path = p.archived(row["page_file"], f"runs/{run}/pipeline")
        raw = html_path.read_bytes()
        markup = raw.decode("utf-8", errors="replace")
        saved = sc["split_page_file"](text_path)[1].strip()
        full = sc["extract"](markup) if len(saved) >= 7990 else saved
        return raw, markup, full, sc["extract"](markup), html_path.relative_to(p.ROOT).as_posix()

    us_top, tz_top = (p.table(run,"pipeline_top3_all") for run in (p.US,p.TZ))
    tz = p.indexed(tz_top,p.slot)
    us = defaultdict(list)
    for r in us_top:
        if r["source_page_url"]:
            us[(r["query_id"],normal_url(r["source_page_url"]))].append(r)
    p.require(all(len(group) == 1 for group in us.values()), "Ambiguous normalised US page match")
    ref = p.indexed(p.read(US_CONTEXT/"eval/human_pages.csv"),lambda r:r["item_id"])
    raw_ref = p.indexed(p.read(US_CONTEXT/"annotation/annotations_FirstAuthor_all_2026-11-14_final.csv"),
                        lambda r:r["item_id"])
    screen = p.indexed(p.read(US_CONTEXT/"annotation/prescreen.csv"),lambda r:r["item_id"])
    eligible = [r for r in p.read(OUT/"combined_tz_identity.csv") if r["identity"]=="same" and r["M"]=="0"]
    p.require(len(eligible)==69 and len({r["query_id"] for r in eligible})==43, "Focused eligibility changed")
    queue = []
    for image in eligible:
        q,rank = p.slot(image)
        t = tz[q,rank]
        old = us.get((q,normal_url(t["source_page_url"])),[None])[0]
        old_id = f"{p.US}|{q}|{old['rank']}" if old else ""
        h = ref.get(old_id)
        a = raw_ref.get(old_id)
        row = dict(query_id=q,rank=rank,identity_item_id=image["item_id"],product=t["drug"],
                   tz_url=t["source_page_url"],tz_content_quality=t["content_quality"],
                   tz_page_has_image=t["page_has_image"],tz_html_path="",tz_html_sha256="",us_item_id=old_id,
                   us_html_sha256="",us_page_label=h["label"] if h else "",
                   us_prescreen=screen.get(old_id,{}).get("decision",""),
                   html_equal="",full_text_equal="",extracted_text_equal="",quote_count="",
                   quotes_grounded_both="",original_text_mode="",translated_or_image_dependent="",
                   prescreen_proposal="",reason="",action="")
        capture = archive(t,p.TZ)
        if capture is None:
            row.update(action="unavailable",reason=t["content_quality"])
            queue.append(row)
            continue
        tb, th, tt, te, path = capture
        row.update(tz_html_path=path,tz_html_sha256=hashlib.sha256(tb).hexdigest())
        proposed, why = propose(th,tt,t["drug"])
        row["prescreen_proposal"] = proposed
        prior = archive(old,p.US) if old else None
        if prior:
            ub, uh, ut, ue, _ = prior
            row.update(us_html_sha256=hashlib.sha256(ub).hexdigest(),html_equal=int(ub==tb),
                       full_text_equal=int(bool(tt) and ut==tt),extracted_text_equal=int(bool(te) and ue==te))
        if h and a and prior:
            quoted = [v for k,value in h.items() if k.endswith("_quotes")
                      for v in json.loads(value or "[]") if v.strip()]
            grounded = sum(ground(v,norm(ut))[0]=="grounded" and ground(v,norm(tt))[0]=="grounded" for v in quoted)
            sensitive = any(a[k]=="1" for k in ("translated_detected","name_only_in_picture")) or h["translated"]=="1"
            was_text = a["shown_as_text"]=="1" or row["us_prescreen"]=="text"
            signals = ("product_named","ingredient","strength","form","manufacturer")
            positive_supported = all(h[k]!="yes" or any(v.strip() for v in json.loads(h[k+"_quotes"] or "[]"))
                                     for k in signals)
            positive_supported &= h["W1"]!="yes" or bool(json.loads(h["warn_quotes"] or "[]"))
            row.update(quote_count=len(quoted),quotes_grounded_both=grounded,
                       original_text_mode=int(was_text),translated_or_image_dependent=int(sensitive))
            # Text-mode decisions can be transferred only when the complete text is identical,
            # the text evidence can be checked, and the same display mode is supported.
            if (not sensitive and was_text and proposed=="text" and a["complete"]=="1" and
                    ut==tt and ht_readable(h) and grounded==len(quoted) and positive_supported):
                row.update(action="verified_text_reuse", reason="Same query and normalised URL, identical complete text, same text mode and grounded supporting evidence.")
            elif proposed!="exclude" and (row["html_equal"] or row["full_text_equal"] or row["extracted_text_equal"]):
                row.update(action="check_reuse", reason="Matching archived content, original display or evidence requires side-by-side confirmation.")
        if not row["action"]:
            if proposed=="exclude":
                row.update(action="confirm_prescreen_exclusion",reason=why)
            else:
                row.update(action="annotate_if_prescreened",
                           reason="Archived equivalence or reusable human evidence not established.")
        queue.append(row)
    positive = {r["query_id"] for r in queue if r["action"]=="verified_text_reuse" and r["us_page_label"]=="product_information"}
    for r in queue:
        r["needed_for_product_yield"] = int(r["query_id"] not in positive and
                                          r["action"] not in {"unavailable","verified_text_reuse"})
    p.write(OUT/"focused_page_audit.csv",queue)
    priority = {"check_reuse": 0, "confirm_prescreen_exclusion": 1, "annotate_if_prescreened": 2}
    pending = sorted((r for r in queue if r["needed_for_product_yield"]),
                     key=lambda r: (priority[r["action"]], r["query_id"], r["rank"]))
    p.write(OUT/"focused_page_review_queue.csv", pending)
    seconds = statistics.median(float(r["seconds_active"]) for r in raw_ref.values() if r["seconds_active"])
    counts = Counter(r["action"] for r in queue)
    remaining = Counter(r["action"] for r in pending)
    summary = dict(eligible_pages=len(queue), eligible_products=43, actions=dict(counts),
                   remaining_actions=dict(remaining), verified_positive_products=len(positive),
                   human_review_queue_rows=len(pending), historical_median_seconds=seconds)
    (OUT / "focused_page_workload.json").write_text(json.dumps(summary, indent=2) + "\n",
                                                     encoding="utf-8")
    print(json.dumps(summary, indent=2))


def ht_readable(row):
    return row["R"]=="yes" and row["label"] in {"product_information","warning","insufficient"}


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("corrected_export",type=Path)
    export = args.parse_args().corrected_export
    check_corrections(export)
    p.evaluate(export)
    strata()
    eligibility_queue()

