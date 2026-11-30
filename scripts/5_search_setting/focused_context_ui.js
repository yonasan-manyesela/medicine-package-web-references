/* Focused workflow adapter. The original annotation card supplies the guide and marks. */
const focusKey = KEY + "_workflow";
let focusState = ls(focusKey);
focusState.decisions ||= {};
focusState.annotations ||= {};
const focusPanel = document.createElement("section");
focusPanel.id = "focus-panel";
focusPanel.setAttribute("translate", "no");
focusPanel.style.cssText = "margin:8px 14px;padding:10px 12px;background:#fff;border:1px solid #9bb3c8;border-radius:8px";
focusPanel.innerHTML = '<div id="fc-summary" style="font-weight:650"></div><div id="fc-progress" style="margin:4px 0"></div><div id="fc-instruction" style="margin:4px 0"></div>' +
 '<div id="fc-actions" style="display:flex;gap:6px;flex-wrap:wrap;align-items:center">' +
 '<label>Prescreen <select id="fc-mode"><option value="">Select…</option><option value="ok">Use saved page</option><option value="text">Use saved text</option><option value="exclude">Exclude</option></select></label>' +
 '<button id="fc-fresh">Save new annotation</button><button id="fc-exclude">Confirm exclusion</button>' +
 '<button id="fc-open">Compare with US archive</button><button id="fc-reuse">Verify and reuse US label</button>' +
 '<button id="fc-skip">Skip remaining pages for this product</button><button id="fc-reset">Reopen decision</button>' +
 '</div><input type="text" id="fc-note" style="width:min(560px,95%);margin-top:6px" placeholder="Reason required for reuse or exclusion" aria-label="Reason for reuse or exclusion">' +
 '<div id="fc-checks" style="margin-top:6px"><label><input type="checkbox" id="fc-content"> Same product-specific content and signal scope</label> ' +
 '<label><input type="checkbox" id="fc-evidence"> Supporting evidence and warning targets verified</label> ' +
 '<label><input type="checkbox" id="fc-presentation"> Display, translation and picture evidence checked</label></div>';
document.querySelector("header").after(focusPanel);
const focusDialog = document.createElement("dialog");
focusDialog.style.cssText = "width:min(1360px,94vw);max-height:90vh;border:1px solid #9bb3c8;border-radius:8px";
focusDialog.innerHTML = '<button id="fc-close">Close comparison</button> <button id="fc-compare-mode">Switch both views to text</button>' +
 '<div id="fc-prior" style="margin:8px 0;white-space:pre-wrap;max-height:23vh;overflow:auto"></div>' +
 '<div style="display:grid;grid-template-columns:1fr 1fr;gap:10px">' +
 '<section><b>US archive</b><iframe sandbox="" title="US archived page" id="fc-us" style="width:100%;height:50vh"></iframe><pre id="fc-us-text" style="white-space:pre-wrap;height:50vh;overflow:auto" hidden></pre></section>' +
 '<section><b>Tanzania archive</b><iframe sandbox="" title="Tanzania archived page" id="fc-tz" style="width:100%;height:50vh"></iframe><pre id="fc-tz-text" style="white-space:pre-wrap;height:50vh;overflow:auto" hidden></pre></section></div>';
document.body.append(focusDialog);
const focusChecks = ["content","evidence","presentation"];
const focusGrouped = new Map();
for (const item of items) {
    if (!focusGrouped.has(item.qid)) focusGrouped.set(item.qid, []);
    focusGrouped.get(item.qid).push(item);
}
const focusEntry = it => focusState.decisions[it.id] || {};
const focusDisposition = it => it.action === "unavailable" ? "unavailable" : focusEntry(it).status || "pending";
const focusLabels = {
    pending:"Pending", unavailable:"Unavailable", excluded:"Prescreen excluded",
    new:"New annotation", reuse:"Verified reuse", skipped:"Skipped after product success",
};
function focusPageLabel(l) {
    if (!complete(l)) return "";
    const v = vals(l);
    if (v.R === "no") return "not_evaluable";
    if (v.Wthis) return "warning";
    if (v.P1 === "yes" && [v.P2,v.P3,v.P4,v.P5].includes("yes")) return "product_information";
    return "insufficient";
}
function focusResolvedLabel(it) {
    const decision = focusEntry(it);
    if (decision.status === "reuse") return it.prior?.label || "";
    if (decision.status === "new") return focusPageLabel(focusState.annotations[it.id]);
    return "";
}
const focusPositive = qid => focusGrouped.get(qid).some(it => focusResolvedLabel(it) === "product_information");
const focusSettled = qid => focusPositive(qid) || focusGrouped.get(qid).every(it =>
    ["unavailable","excluded","new","reuse"].includes(focusDisposition(it)));
const focusNeeds = it => !focusPositive(it.qid) && ["pending","skipped"].includes(focusDisposition(it));
function focusProgress() {
    const pages = {new:0, reuse:0, excluded:0, skipped:0, unavailable:0, pending:0};
    let ready = 0;
    for (const it of items) {
        const status = focusDisposition(it);
        pages[status]++;
        if (status === "pending" && complete(L[it.id])) ready++;
    }
    const groups = [...focusGrouped.keys()];
    return {pages, ready, reviewed:pages.new + pages.reuse + pages.excluded,
            positive:groups.filter(focusPositive).length, resolved:groups.filter(focusSettled).length};
}
const focusSave = () => {ls(focusKey, focusState); store();};
let focusRenderedId = "";
let focusCompareText = false;
function focusDraw() {
    const it = items[i], entry = focusEntry(it), status = focusDisposition(it);
    const eligible = focusGrouped.get(it.qid);
    const pos = focusPositive(it.qid);
    const progress = focusProgress(), pages = progress.pages;
    const label = focusResolvedLabel(it);
    const ready = status === "pending" && complete(L[it.id]);
    const resolvedPages = items.length - pages.pending;
    $("prog").textContent = resolvedPages + "/" + items.length + " pages resolved";
    $("pfill").style.width = (100 * resolvedPages/items.length) + "%";
    $("status").textContent = "Page " + (i+1) + " of " + items.length + " · " +
        (ready ? "Card complete, awaiting save" : focusLabels[status]);
    $("fc-summary").textContent = it.qid + " · " + it.name + " · " + focusLabels[status] +
        (label ? " · " + label.replaceAll("_"," ") : "") + " · " + progress.resolved + "/" + focusGrouped.size +
        " products resolved (" + progress.positive + " qualify)";
    $("fc-progress").textContent = "Completed reviews: " + progress.reviewed + " (" + pages.new + " new, " +
        pages.reuse + " reused, " + pages.excluded + " excluded) · Skipped: " + pages.skipped +
        " · Unavailable: " + pages.unavailable + " · Pending: " + pages.pending +
        " (" + progress.ready + " completed cards awaiting save)";
    $("fc-instruction").textContent = (it.action === "unavailable" ? "Saved archive unavailable: " + it.quality :
        it.action === "check_reuse" ? "Possible reuse. Confirm the archive and evidence or use the annotation card." :
        it.proposal === "exclude" ? "Proposed exclusion: " + it.reason : "Confirm prescreen, then complete the annotation card.") +
        (ready ? " Save the completed card to count it." : "") +
        (pos ? " This product already qualifies." : focusSettled(it.qid) ? " This product is resolved without a qualifying page." : "");
    if (ready) {
        $("footmsg").innerHTML = '<div class="fin">Card complete <button id="fc-save-next">Save annotation and go to next required page</button></div>';
        $("fc-save-next").onclick = () => {if (focusCommit("new")) focusNext();};
    } else if (status !== "pending") {
        $("footmsg").textContent = focusLabels[status];
    }
    if (focusRenderedId !== it.id) {
        focusRenderedId = it.id;
        $("fc-note").value = entry.note || (it.proposal === "exclude" ? it.reason : "");
        $("fc-mode").value = entry.prescreen || it.proposal || "";
        focusChecks.forEach(k => {$("fc-"+k).checked = (entry.checks || []).includes(k);});
        focusDialog.close();
    }
    const open = status === "pending";
    $("fc-mode").disabled = !open;
    $("fc-note").disabled = !open;
    $("fc-fresh").hidden = !open;
    $("fc-exclude").hidden = !open;
    $("fc-open").hidden = !it.prior;
    $("fc-reuse").hidden = !open || !it.prior;
    $("fc-checks").hidden = !open || !it.prior;
    $("fc-skip").hidden = !pos || !eligible.some(p => focusDisposition(p) === "pending");
    $("fc-reset").hidden = open || status === "unavailable";
    $("unr").disabled = !open;
    $("qs").style.pointerEvents = open ? "" : "none";
}
const originalFocusRender = render;
render = function () {
    originalFocusRender();
    focusDraw();
};
const originalFocusShow = show;
show = function (keep) {
    const it=items[i], entry=focusEntry(it);
    const mode=entry.prescreen || it.proposal;
    it.html=mode === "text" ? "" : it.archivedHtml;
    originalFocusShow(keep);
};
$("fc-mode").onchange = () => {
    const it=items[i];
    focusState.decisions[it.id] = {...focusEntry(it),prescreen:$("fc-mode").value};
    focusSave();
    show();
};
function focusCommit(status) {
    const it=items[i];
    if (focusDisposition(it) !== "pending") return;
    const mode=status==="excluded" ? "exclude" : $("fc-mode").value;
    const note=$("fc-note").value.trim();
    const d={status,prescreen:mode,note,at:new Date().toISOString()};
    if (status==="excluded") {
        if(!note){toast("Enter a reason to confirm exclusion.");$("fc-note").focus();return;}
        $("fc-mode").value=mode;
    } else {
        if(!["ok","text"].includes(mode)){toast("Confirm how this page passed prescreen.");return;}
        if(status==="reuse"){
            const checks=focusChecks.filter(k=>$("fc-"+k).checked);
            if(!it.prior||checks.length!==3||!note){toast("Verify the three checks and record the evidence reviewed.");return;}
            d.prior_id=it.prior.id;d.checks=checks;
        } else {
            checkTr();
            if(!focusPageLabel(cur())){toast("Complete the source-context card before saving.");return;}
            focusState.annotations[it.id]=JSON.parse(JSON.stringify(cur()));
        }
    }
    focusState.decisions[it.id]=d;
    focusSave();render();
    toast("Saved: "+focusLabels[status]+(focusPositive(it.qid)?" · product qualifies":""));
    return true;
}
$("fc-fresh").onclick=()=>focusCommit("new");
$("fc-exclude").onclick=()=>focusCommit("excluded");
$("fc-reuse").onclick=()=>focusCommit("reuse");
$("fc-reset").onclick=()=>{
    const it=items[i];
    if (!confirm("Reopen this page? If it is the only qualifying page, any associated skips will reopen.")) return;
    delete focusState.decisions[it.id];
    delete focusState.annotations[it.id];
    if(!focusPositive(it.qid)) for(const a of focusGrouped.get(it.qid))
        if(focusDisposition(a)==="skipped") delete focusState.decisions[a.id];
    focusRenderedId="";focusSave();show();
};
$("fc-skip").onclick=()=>{
    const it=items[i];
    if(!focusPositive(it.qid)) return;
    for(const a of focusGrouped.get(it.qid)) if(focusDisposition(a)==="pending")
        focusState.decisions[a.id]={status:"skipped",note:"Product already has a verified qualifying page."};
    focusSave();focusNext();
};
function focusCompare(it, useText) {
    for(const [side, record] of [["us",it.prior],["tz",it]]){
        const f=$("fc-"+side), t=$("fc-"+side+"-text");
        f.hidden=useText;t.hidden=!useText;
        if(useText){f.removeAttribute("srcdoc");t.textContent=record.text;}else f.srcdoc=record.html||record.archivedHtml;
    }
    $("fc-compare-mode").textContent=useText?"Switch both views to saved pages":"Switch both views to text";
}
$("fc-open").onclick=()=>{
    const it=items[i], prior=it.prior;
    if(!prior)return;
    $("fc-prior").textContent="Prior annotation "+prior.id+" · "+prior.label.replaceAll("_"," ") +
        (prior.textMode?" · US text view":" · US page view")+(prior.sensitive?" · translation or picture evidence flagged":"") +
        "\n"+Object.entries(prior.signals).map(([k,v])=>k+": "+v).join(" · ") +
        "\n"+Object.entries(prior.evidence).filter(([,v])=>v.length).map(([k,v])=>k+": "+v.join(" | ")).join("\n") +
        (prior.warningDetails.length ? "\n"+prior.warningDetails.map(w=>w.quote+" [target: "+w.target+", official: "+w.official+"]").join("\n") : "");
    focusCompareText=prior.textMode;
    focusCompare(it,focusCompareText);focusDialog.showModal();
};
$("fc-compare-mode").onclick=()=>{focusCompareText=!focusCompareText;focusCompare(items[i],focusCompareText);};
$("fc-close").onclick=()=>focusDialog.close();
function focusNext(){
    for(let s=1;s<=items.length;s++){const k=(i+s)%items.length;if(focusNeeds(items[k])){go(k);return;}}
    render();toast("All product outcomes resolved. Download the focused review.",4500);
}
$("todo").textContent="Next required page";
$("todo").onclick=focusNext;
$("save").textContent="Download focused review";
$("save").onclick=()=>{
    checkTr();focusSave();
    const reviewer=$("ann").value.trim();
    if(!reviewer){toast("Enter your annotator code before downloading.");$("ann").focus();return;}
    const data={build:BUILD,guide:GUIDE,reviewer,...focusState,drafts:OWN};
    const blob=new Blob([JSON.stringify(data,null,2)],{type:"application/json"});
    const url=URL.createObjectURL(blob), link=document.createElement("a");
    link.href=url;link.download="focused_context_review_"+new Date().toISOString().slice(0,10)+".json";link.click();
    setTimeout(()=>URL.revokeObjectURL(url),1000);
};
$("load").accept=".json";
$("load").onchange=async e=>{
    const file=e.target.files[0];if(!file)return;
    try{
        const data=JSON.parse(await file.text()),ids=new Set(items.map(it=>it.id));
        if(data.build!==BUILD||data.guide!==GUIDE||!data.decisions||!data.annotations||
           [data.decisions,data.annotations,data.drafts||{}].some(o=>Object.keys(o).some(id=>!ids.has(id))))
            throw new Error("Export is from another build or has unknown IDs.");
        if(!confirm("Resume from this export? It will replace current drafts and decisions for this package."))return;
        focusState={decisions:data.decisions,annotations:data.annotations};
        OWN=data.drafts||{};L=OWN;$("ann").value=data.reviewer||"";focusRenderedId="";focusSave();focusNext();
    }catch(error){toast(error.message,4500);}
    finally{e.target.value="";}
};

