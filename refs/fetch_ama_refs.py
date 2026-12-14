"""Fetch PubMed metadata (esummary) for the cited PMIDs and format AMA-style references (first 3 authors + et al. when
more than 6 authors; NLM journal abbreviation; doi). Output: refs/ama_refs.json {pmid: reference}."""
import json
import sys
from pathlib import Path

pmids = sys.argv[1].split(",")
# download first with: curl -s "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=pubmed&retmode=json&id=<ids>"
# -o refs/esummary.json  (curl uses the system certificate store)
res = json.load(open(Path(__file__).parent / "esummary.json"))["result"]
out = {}
for p in pmids:
    r = res[p]
    au = [a["name"] for a in r["authors"] if a["authtype"] == "Author"]
    coll = [a["name"] for a in r["authors"] if a["authtype"] == "CollectiveName"]
    names = (au[:3] + ["et al"]) if len(au) > 6 else au
    if not au and coll:
        names = coll
    authors = ", ".join(names)
    title = r["title"].rstrip(".")
    year = r["pubdate"][:4]
    vol, iss, pg = r.get("volume", ""), r.get("issue", ""), r.get("pages", "")
    doi = next((i["value"] for i in r.get("articleids", []) if i["idtype"] == "doi"), "")
    loc = f"{year};{vol}" + (f"({iss})" if iss else "") + (f":{pg}" if pg else "")
    out[p] = {"authors": authors, "title": title, "journal": r["source"], "loc": loc, "doi": doi}
json.dump(out, open(Path(__file__).parent / "ama_refs.json", "w"), indent=1, ensure_ascii=False)
print(len(out), "references")
for p in pmids[:3]:
    print(out[p])
