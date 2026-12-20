"""Remove the document properties of the agency workbooks that name people or record their files and printers.

    python tools/clean_metadata.py clean FILE ...          clean each workbook in place; print what was removed
    python tools/clean_metadata.py compare ORIGINAL FILE   check that two workbooks hold the same sheets and cells

The workbooks of data/raw/ and data/sources/ were published by government agencies. Their document properties record who
saved them, the folders they were saved from and the printers they were printed on. "clean" removes those and nothing else:

  .xlsx  the creator and last-modified-by names (docProps/core.xml), the folder the file was saved from (absPath in
         xl/workbook.xml), a file-sharing user name, and the printer settings (xl/printerSettings/ and the references to them);
  .xls   the author, last-saved-by and manager names (SummaryInformation, DocumentSummaryInformation), the user names of the
         WRITEACCESS and FILESHARING records, the printer name, the printer-driver data and any text left after the paper-form
         name in the PLS records, and the folders of linked workbooks (SUPBOOK). Each is overwritten in place with blanks of the
         same length.

Sheets, cell values, formulas and formats are not touched; "compare" checks that against a fresh download of the original.
data/metadata_cleaning.csv gives the SHA-256 of each cleaned file as downloaded and as shipped.
"""
import io
import re
import struct
import sys
import zipfile
from pathlib import Path

# ---------------------------------------------------------------- .xls: the compound-file container


class Ole:
    """The streams of a compound file, with the file offset of every byte, so that a stream can be edited in place."""

    def __init__(self, mem):
        if mem[:8] != b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1":
            raise ValueError("not a compound file")
        self.mem = mem
        self.sec = 1 << struct.unpack_from("<H", mem, 30)[0]
        self.mini = 1 << struct.unpack_from("<H", mem, 32)[0]
        nfat, dir_start = struct.unpack_from("<Ii", mem, 44)
        self.cutoff, minifat_start, nminifat, difat_start, ndifat = struct.unpack_from("<IiIiI", mem, 56)
        difat = list(struct.unpack_from("<109i", mem, 76))
        s = difat_start
        for _ in range(ndifat):
            vals = struct.unpack_from(f"<{self.sec // 4}i", mem, self.off(s))
            difat += vals[:-1]
            s = vals[-1]
        self.fat = []
        for s in [x for x in difat if x >= 0][:nfat]:
            self.fat += struct.unpack_from(f"<{self.sec // 4}i", mem, self.off(s))
        raw = b"".join(mem[self.off(s):self.off(s) + self.sec] for s in self.chain(dir_start, self.fat))
        self.entries = []
        for i in range(len(raw) // 128):
            e = raw[128 * i:128 * (i + 1)]
            n = struct.unpack_from("<H", e, 64)[0]
            left, right, child = struct.unpack_from("<iii", e, 68)
            start, size = struct.unpack_from("<iI", e, 116)
            self.entries.append(dict(name=e[:max(n - 2, 0)].decode("utf-16-le"), type=e[66], left=left, right=right,
                                     child=child, start=start, size=size))
        self.minifat = []
        if minifat_start >= 0:
            for s in self.chain(minifat_start, self.fat):
                self.minifat += struct.unpack_from(f"<{self.sec // 4}i", mem, self.off(s))
        root = self.entries[0]
        self.ministream = self.chain(root["start"], self.fat) if root["start"] >= 0 else []

    def off(self, sector):
        return (sector + 1) * self.sec

    @staticmethod
    def chain(start, table):
        out, s = [], start
        while s >= 0:
            if len(out) > len(table):
                raise ValueError("sector chain loops")
            out.append(s)
            s = table[s]
        return out

    def top(self):
        """Names of the streams directly under the root storage."""
        out, todo = {}, [self.entries[0]["child"]]
        while todo:
            i = todo.pop()
            if i < 0:
                continue
            e = self.entries[i]
            if e["type"] == 2:
                out[e["name"]] = i
            todo += [e["left"], e["right"]]
        return out

    def stream(self, i):
        """The bytes of stream i and the file offset of each of them."""
        e = self.entries[i]
        offs = []
        if e["size"] < self.cutoff:
            for m in self.chain(e["start"], self.minifat):
                for k in range(self.mini):
                    pos = m * self.mini + k
                    offs.append(self.off(self.ministream[pos // self.sec]) + pos % self.sec)
        else:
            for s in self.chain(e["start"], self.fat):
                base = self.off(s)
                offs += range(base, base + self.sec)
        offs = offs[:e["size"]]
        return bytes(self.mem[o] for o in offs), offs


# ---------------------------------------------------------------- .xls: what is blanked

SI_PERSON = {4: "author", 7: "template", 8: "last saved by"}     # SummaryInformation property ids
DSI_PERSON = {14: "manager"}                                       # DocumentSummaryInformation, first section


def propset_edits(data, person):
    """Zero the string values of the given property ids in the first section of a property-set stream."""
    edits, found = [], set()
    off = struct.unpack_from("<I", data, 44)[0]
    nprops = struct.unpack_from("<I", data, off + 4)[0]
    for k in range(nprops):
        pid, poff = struct.unpack_from("<II", data, off + 8 + 8 * k)
        if pid not in person:
            continue
        p = off + poff
        vt, n = struct.unpack_from("<II", data, p)
        width = {0x1E: 1, 0x1F: 2}.get(vt & 0xFFFF)
        if width is None or n == 0:
            continue
        value = data[p + 8:p + 8 + n * width if width == 2 else p + 8 + n]
        if value.strip(b"\x00"):
            edits.append((p + 8, b"\x00" * len(value)))
            found.add(person[pid])
    return edits, found


def records(wb):
    pos = 0
    while pos + 4 <= len(wb):
        rt, ln = struct.unpack_from("<HH", wb, pos)
        yield rt, pos + 4, ln
        pos += 4 + ln


def blank_chars(payload, at, cch, high, keep=lambda ch: False, fill=" "):
    """Edit for cch characters of an XLUnicodeString body starting at payload offset at."""
    width = 2 if high else 1
    raw = payload[at:at + cch * width]
    chars = raw.decode("utf-16-le" if high else "latin-1")
    new = "".join(c if keep(c) else fill for c in chars)
    return at, new.encode("utf-16-le" if high else "latin-1")


def workbook_edits(wb):
    """Edits (stream offset, bytes) for the Workbook stream, and the kinds of information they remove."""
    edits, found = [], set()
    recs = list(records(wb))
    for k, (rt, start, ln) in enumerate(recs):
        d = wb[start:start + ln]
        if rt in (0x005C, 0x005B) and ln >= 3:                     # WRITEACCESS, FILESHARING: user name
            at = 0 if rt == 0x005C else 4
            if rt == 0x005B and ln < 7:
                continue
            cch, high = struct.unpack_from("<H", d, at)[0], d[at + 2] & 1
            if d[at + 2] in (0, 1) and at + 3 + cch * (2 if high else 1) <= ln:
                a, new = blank_chars(d, at + 3, cch, high)
                if new != d[a:a + len(new)]:
                    edits.append((start + a, new))
                    found.add("user name")
        elif rt == 0x004D and ln > 72:                              # PLS: printer name and printer-driver data
            segs = [(start, ln)]
            for rt2, s2, l2 in recs[k + 1:]:
                if rt2 != 0x003C:
                    break
                segs.append((s2, l2))
            flat = b"".join(wb[s:s + n] for s, n in segs)
            where = [s + i for s, n in segs for i in range(n)]
            dm = 2                                                   # DEVMODE after the reserved field
            size, extra = struct.unpack_from("<HH", flat, dm + 68)
            new = bytearray(flat)
            new[dm:dm + 64] = b"\x00" * 64                           # dmDeviceName
            if 72 <= size and dm + size <= len(flat):
                new[dm + size:] = b"\x00" * (len(flat) - dm - size)  # driver data
                new[dm + 70:dm + 72] = b"\x00\x00"                   # dmDriverExtra = 0
            else:
                new[dm + 64:] = b"\x00" * (len(flat) - dm - 64)
            if size >= 166 and dm + 166 <= len(flat):                # text a driver left after the paper-form name (dmFormName)
                for k in range(0, 64, 2):
                    if new[dm + 102 + k:dm + 104 + k] == b"\x00\x00":
                        new[dm + 102 + k:dm + 166] = b"\x00" * (64 - k)
                        break
            for i, (a, b) in enumerate(zip(flat, new)):
                if a != b:
                    edits.append((where[i], bytes([b])))
            if new != flat:
                found.add("printer settings")
        elif rt == 0x01AE and ln > 5:                                # SUPBOOK: folders of a linked workbook
            ctab, cch = struct.unpack_from("<HH", d, 0)
            if cch in (0x0401, 0x3A01) or 5 + cch * (2 if d[4] & 1 else 1) > ln:
                continue
            high = d[4] & 1
            path = d[5:5 + cch * (2 if high else 1)].decode("utf-16-le" if high else "latin-1")
            cut = max(path.rfind(c) for c in "\x01\x02\x03\x04\x05\x06\x07\x08")
            if cut <= 0:
                continue                                             # a bare file name: nothing to remove
            keep_after = cut + 1
            chars = [c if (c < " " or i >= keep_after) else "_" for i, c in enumerate(path)]
            new = "".join(chars).encode("utf-16-le" if high else "latin-1")
            old = d[5:5 + len(new)]
            if new != old:
                edits.append((start + 5, new))
                found.add("linked-file folders")
    return edits, found


def clean_xls(path):
    mem = bytearray(path.read_bytes())
    ole = Ole(bytes(mem))
    top = ole.top()
    found = set()
    for name, person in (("\x05SummaryInformation", SI_PERSON), ("\x05DocumentSummaryInformation", DSI_PERSON)):
        if name in top:
            data, offs = ole.stream(top[name])
            edits, f = propset_edits(data, person)
            if f:
                found.add("names")
            for at, new in edits:
                for i, b in enumerate(new):
                    mem[offs[at + i]] = b
    wbname = "Workbook" if "Workbook" in top else "Book"
    data, offs = ole.stream(top[wbname])
    edits, f = workbook_edits(data)
    found |= f
    for at, new in edits:
        for i, b in enumerate(new):
            mem[offs[at + i]] = b
    if bytes(mem) != path.read_bytes():
        path.write_bytes(bytes(mem))
    return found


# ---------------------------------------------------------------- .xlsx


def clean_xlsx(path):
    with zipfile.ZipFile(path) as z:
        infos = z.infolist()
        data = {i.filename: z.read(i.filename) for i in infos}
    found = set()
    new = dict(data)
    core = data.get("docProps/core.xml")
    if core:
        c = re.sub(rb"(<dc:creator>)[^<]+(</dc:creator>)", rb"\1\2", core)
        c = re.sub(rb"(<cp:lastModifiedBy>)[^<]+(</cp:lastModifiedBy>)", rb"\1\2", c)
        if c != core:
            new["docProps/core.xml"] = c
            found.add("names")
    wbx = data.get("xl/workbook.xml", b"")
    w = re.sub(rb'<mc:AlternateContent(?:(?!</mc:AlternateContent>).)*?<x15ac:absPath [^>]*/>\s*</mc:Choice>\s*</mc:AlternateContent>',
               b"", wbx, flags=re.S)
    if w != wbx:
        found.add("saved folder")
    w2 = re.sub(rb'(<fileSharing[^>]*\buserName=")[^"]*(")', rb"\1\2", w)
    if w2 != w:
        found.add("user name")
    if w2 != wbx:
        new["xl/workbook.xml"] = w2
    printers = [n for n in data if n.startswith("xl/printerSettings/")]
    if printers:
        found.add("printer settings")
        for n in printers:
            del new[n]
        for n in data:
            if re.fullmatch(r"xl/(worksheets|chartsheets|dialogsheets)/_rels/[^/]+\.xml\.rels", n):
                rels = data[n]
                ids = re.findall(rb'<Relationship [^>]*Id="([^"]+)"[^>]*Target="[^"]*printerSettings/[^"]+"[^>]*/>', rels)
                ids += re.findall(rb'<Relationship [^>]*Target="[^"]*printerSettings/[^"]+"[^>]*Id="([^"]+)"[^>]*/>', rels)
                if not ids:
                    continue
                new[n] = re.sub(rb'<Relationship [^>]*Target="[^"]*printerSettings/[^"]+"[^>]*/>', b"", rels)
                part = n.replace("/_rels/", "/").removesuffix(".rels")
                x = new[part]
                for rid in ids:
                    x = re.sub(rb'(<pageSetup\b[^>]*?)\s+r:id="' + re.escape(rid) + rb'"', rb"\1", x)
                new[part] = x
        ct = data["[Content_Types].xml"]
        new["[Content_Types].xml"] = re.sub(rb'<Override PartName="/xl/printerSettings/[^"]+"[^>]*/>', b"", ct)
    if new != data:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            for i in infos:
                if i.filename not in new:
                    continue
                zi = zipfile.ZipInfo(i.filename, date_time=i.date_time)
                zi.compress_type, zi.external_attr, zi.create_system = i.compress_type, i.external_attr, i.create_system
                z.writestr(zi, new[i.filename])
        path.write_bytes(buf.getvalue())
    return found


# ---------------------------------------------------------------- compare


def cells(path):
    """Sheets, cells and formats as the package reads them (xlrd for .xls, openpyxl for .xlsx)."""
    if path.suffix.lower() == ".xls":
        import xlrd
        out = []
        for fmt in (True, False):
            try:
                wb = xlrd.open_workbook(file_contents=path.read_bytes(), formatting_info=fmt)
            except NotImplementedError:
                continue
            for s in wb.sheets():
                out.append((fmt, s.name, s.nrows, s.ncols, sorted(s.merged_cells),
                            [[(s.cell_type(r, c), s.cell_value(r, c), s.cell_xf_index(r, c) if fmt else None)
                              for c in range(s.ncols)] for r in range(s.nrows)]))
            if fmt:
                out.append(("formats", len(wb.xf_list), len(wb.font_list),
                            sorted((k, f.format_str, f.type) for k, f in wb.format_map.items())))
        return out
    import openpyxl
    out = []
    for data_only in (False, True):
        wb = openpyxl.load_workbook(path, data_only=data_only)
        for ws in wb.worksheets:
            out.append((data_only, ws.title, ws.sheet_state, ws.max_row, ws.max_column,
                        sorted(str(r) for r in ws.merged_cells.ranges),
                        [[(c.value, c.number_format, c.data_type) for c in row] for row in ws.iter_rows()]))
        out.append((data_only, "defined names", sorted(str(v.attr_text) for v in wb.defined_names.values())))
        wb.close()
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if len(sys.argv) >= 3 and sys.argv[1] == "clean":
        for name in sys.argv[2:]:
            p = Path(name)
            found = clean_xls(p) if p.suffix.lower() == ".xls" else clean_xlsx(p) if p.suffix.lower() == ".xlsx" else set()
            print(f"{p.as_posix()}: {'; '.join(sorted(found)) if found else 'nothing to remove'}")
        return 0
    if len(sys.argv) == 4 and sys.argv[1] == "compare":
        same = cells(Path(sys.argv[2])) == cells(Path(sys.argv[3]))
        print("same sheets and cells" if same else "DIFFERENT")
        return 0 if same else 1
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
