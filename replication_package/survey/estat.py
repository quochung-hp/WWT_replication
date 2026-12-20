"""Client of the e-Stat file service, used by the download scripts (not needed to replicate).
"""
import hashlib
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from html import unescape
from pathlib import Path

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) research-data-fetch"
ESTAT = "https://www.e-stat.go.jp"

_FACET = re.compile(
    r'data-key="(\w+)"\s+data-value="([\w]+)"[^>]*>\s*'
    r'<span class="stat-facet-list-item-title">([^<]*)</span>\s*'
    r'<span class="stat-facet-list-item-total">(\d+)</span>',
    re.S,
)
_ROW = re.compile(r'<article class="stat-dataset_list-item">(.*?)</article>', re.S)
_TAGS = re.compile(r"<[^>]+>")


def _text(fragment):
    return re.sub(r"\s+", " ", unescape(_TAGS.sub("", fragment))).strip()


def get(url, tries=3, headers=None):
    req = urllib.request.Request(url, headers={"User-Agent": UA, **(headers or {})})
    last = None
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read(), dict(r.headers)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise
            last = exc
            time.sleep(2 * (attempt + 1))
        except Exception as exc:
            last = exc
            time.sleep(2 * (attempt + 1))
    raise last


def get_html(url):
    body, _ = get(url)
    return body.decode("utf-8", "replace")


def facets(url):
    return [
        (k, v, _text(t), int(n))
        for k, v, t, n in _FACET.findall(get_html(url))
    ]


def facet_id(url, title_contains, key=None):
    hits = [
        f for f in facets(url)
        if title_contains in f[2] and (key is None or f[0] == key)
    ]
    if len(hits) != 1:
        raise LookupError(
            f"{len(hits)} facets match {title_contains!r} (key={key}) at {url}"
        )
    return hits[0][1]


def datasets(url):
    out = []
    for block in _ROW.findall(get_html(url)):
        infid = re.search(r'data-key="uid" data-value="(\d+)"', block)
        if not infid:
            continue
        title = re.search(
            r'data-key="uid"[^>]*>(.*?)</a>', block, re.S
        )
        items = re.findall(
            r'<li class="stat-dataset_list-detail-item[^"]*">(.*?)</li>', block, re.S
        )
        out.append({
            "stat_infid": infid.group(1),
            "title": _text(title.group(1)) if title else "",
            "table_no": _text(items[0]).replace("表番号", "").strip() if items else "",
            "updated": next(
                (_text(i) for i in items if re.search(r"\d{4}-\d{2}-\d{2}", _text(i))),
                "",
            ),
        })
    return out


def files_url(**params):
    return f"{ESTAT}/stat-search/files?" + urllib.parse.urlencode(
        {"page": 1, **params}
    )


def datalist_url(**params):
    return f"{ESTAT}/stat-search/files?" + urllib.parse.urlencode(
        {"page": 1, "layout": "datalist", "cycle": 0, **params}
    )


def download(url, dest_dir, filename=None, request_headers=None):
    body, headers = get(url, headers=request_headers)
    if filename is None:
        cd = headers.get("Content-Disposition", "")
        m = re.search(r"filename\*=UTF-8''([^;]+)", cd) or re.search(
            r'filename="?([^";]+)', cd
        )
        filename = urllib.parse.unquote(m.group(1)) if m else Path(url).name
    filename = re.sub(r'[<>:"/\|?*]', "_", filename).strip()
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / filename
    path.write_bytes(body)
    return path, hashlib.sha256(body).hexdigest(), len(body)


def estat_download(stat_infid, dest_dir, kinds=(4, 0)):
    last = None
    for kind in kinds:
        try:
            return download(
                f"{ESTAT}/stat-search/file-download"
                f"?statInfId={stat_infid}&fileKind={kind}",
                dest_dir,
            )
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                raise
            last = exc
    raise LookupError(f"no downloadable fileKind for statInfId={stat_infid}") from last
