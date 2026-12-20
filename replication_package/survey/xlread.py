"""Readers for the .xls and .xlsx workbooks of data/raw/.
"""
import openpyxl

AGES = ["年齢計", "～19歳", "20～24歳", "25～29歳", "30～34歳", "35～39歳",
        "40～44歳", "45～49歳", "50～54歳", "55～59歳", "60～64歳",
        "65～69歳", "70歳～"]

ZEN = str.maketrans("０１２３４５６７８９～", "0123456789~")


def sheets(path):
    if path.suffix == ".xls":
        import xlrd
        wb = xlrd.open_workbook(path)
        return [(s.name, [[s.cell_value(r, c) for c in range(s.ncols)]
                          for r in range(s.nrows)]) for s in wb.sheets()]
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    out = [(n, list(wb[n].iter_rows(values_only=True))) for n in wb.sheetnames]
    wb.close()
    return out


def num(v):
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    t = str(v).strip().replace(",", "")
    if t in ("", "-", "***", "X"):
        return None
    try:
        return float(t)
    except ValueError:
        return None


def norm_label(s):
    return "".join(str(s).split()).translate(ZEN)


NEW_AGES = {norm_label(a).replace("～", "~"): a for a in AGES}
