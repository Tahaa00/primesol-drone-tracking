"""Fetch CC0 / public-domain landscape photos from Wikimedia Commons as backgrounds.

Usage:  python -m synth.fetch_backgrounds --out DIR --per-category 5

Writes DIR/<category>_<nn>.jpg, DIR/sources.json and DIR/SOURCES.md.
Only CC0 / public-domain files, jpg, width >= 1920, landscape. The 2400 px
scaled thumbnail is downloaded, not the original.
"""
from __future__ import annotations

import argparse
import html
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://commons.wikimedia.org/w/api.php"
UA = "primesol-synth-bg/0.1 (hackathon research script)"
MIN_W = 1920
MIN_RATIO = 1.3
THUMB_W = 2400
DELAY = 2.0

# licence markers we accept (matched against LicenseShortName, lowercase)
LICENCE_OK = re.compile(r"^(cc0|cc[- ]?zero|public domain|pd\b|pd-)", re.I)
# licence-category filters used inside Commons search
LIC_CATS = ["CC-Zero", "PD-self", "PD-USGov", "Public domain"]

CATEGORIES = {
    "forest": ["forest edge sky -night -stars", "tree line horizon sky", "trees daytime blue sky -night -stars", "pine forest skyline clouds", "treeline sunset sky", "forest hills clouds", "countryside trees blue sky", "woodland clouds horizon", "birch trees sky"],
    "city": ["city skyline", "skyline cityscape dusk", "downtown skyline"],
    "mountains": ["mountains landscape", "mountain range sky", "alpine peaks"],
    "overcast": ["overcast sky landscape", "cloudy sky field", "grey clouds landscape"],
    "sunset": ["sunset landscape", "dusk horizon", "sunrise landscape"],
    "snow": ["snowy landscape", "snow covered field", "winter landscape snow"],
}


def api_get(params: dict) -> dict:
    params = dict(params, format="json")
    url = API + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))
    return {}


def plain(text: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", text or "")).strip()


def search(query: str, limit: int = 50) -> list[dict]:
    data = api_get({
        "action": "query", "generator": "search", "gsrnamespace": 6,
        "gsrsearch": f"{query} filetype:bitmap", "gsrlimit": limit,
        "prop": "imageinfo", "iiprop": "url|size|mime|extmetadata",
        "iiurlwidth": THUMB_W,
    })
    return list(data.get("query", {}).get("pages", {}).values())


def candidate(page: dict) -> dict | None:
    infos = page.get("imageinfo") or []
    if not infos:
        return None
    ii = infos[0]
    w, h = ii.get("width", 0), ii.get("height", 0)
    if ii.get("mime") != "image/jpeg" or w < MIN_W or not h or w / h < MIN_RATIO:
        return None
    meta = ii.get("extmetadata", {})
    lic = plain(meta.get("LicenseShortName", {}).get("value", ""))
    if not LICENCE_OK.match(lic):
        return None
    return {
        "title": page.get("title", ""),
        "page_url": ii.get("descriptionurl", ""),
        "image_url": ii.get("thumburl") or ii.get("url", ""),
        "licence": lic,
        "artist": plain(meta.get("Artist", {}).get("value", "")) or "unknown",
        "width": ii.get("thumbwidth", w),
        "height": ii.get("thumbheight", h),
    }


def download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                dest.write_bytes(r.read())
            return
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == 3:
                raise
            time.sleep(15 * (attempt + 1))  # polite back-off on rate limit


def write_sources(out: Path, items: list[dict]) -> None:
    (out / "sources.json").write_text(json.dumps(items, indent=2, ensure_ascii=False), "utf-8")
    lines = ["# Background photo sources", "",
             "All files from Wikimedia Commons, CC0 / public domain only.", "",
             "| file | category | title | licence | artist | page |",
             "|---|---|---|---|---|---|"]
    for it in items:
        cell = lambda s: str(s).replace("|", "/").replace("\n", " ")
        lines.append(f"| {it['file']} | {it['category']} | {cell(it['title'])} | "
                     f"{cell(it['licence'])} | {cell(it['artist'])} | {it['page_url']} |")
    (out / "SOURCES.md").write_text("\n".join(lines) + "\n", "utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-category", type=int, default=5)
    ap.add_argument("--categories", nargs="*", default=list(CATEGORIES))
    ap.add_argument("--skip-titles", nargs="*", default=[],
                    help="file titles to ignore (e.g. rejected in quality pass)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    sj = out / "sources.json"
    items: list[dict] = json.loads(sj.read_text("utf-8")) if sj.exists() else []
    seen = {it["title"] for it in items} | set(a.skip_titles)
    rej = out / "rejected.txt"
    if rej.exists():
        seen |= set(rej.read_text("utf-8").splitlines())

    for cat in a.categories:
        have = [it for it in items if it["category"] == cat]
        idx = max([int(it["file"].rsplit("_", 1)[1].split(".")[0]) for it in have] + [0])
        need = a.per_category - len(have)
        for q in CATEGORIES[cat]:
            for lc in LIC_CATS:
                if need <= 0:
                    break
                time.sleep(DELAY)
                try:
                    pages = search(f'{q} incategory:"{lc}"')
                except Exception as e:  # network hiccup: move on
                    print("search failed:", q, lc, e)
                    continue
                for p in pages:
                    if need <= 0:
                        break
                    c = candidate(p)
                    if not c or c["title"] in seen:
                        continue
                    seen.add(c["title"])
                    idx += 1
                    name = f"{cat}_{idx:02d}.jpg"
                    time.sleep(DELAY)
                    try:
                        download(c["image_url"], out / name)
                    except Exception as e:
                        print("download failed:", c["title"], e)
                        idx -= 1
                        continue
                    items.append({"file": name, "category": cat, **c})
                    need -= 1
                    print(f"{name}  {c['licence']}  {c['title']}")
        write_sources(out, items)
    write_sources(out, items)
    print(f"done: {len(items)} photos in {out}")


if __name__ == "__main__":
    main()
