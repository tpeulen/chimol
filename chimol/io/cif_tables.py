"""Read the categories of a small CIF file as tables.

A reader for the CIF *files* chimol ships and exchanges -- a dye library, an
FLR (flrCIF) export -- not for structures: ``io/structure.py`` streams
``_atom_site`` itself, because a structure can hold millions of rows. These
files hold tens of rows per category, and what a caller wants from them is a
category as a list of dicts::

    tables = read_cif_tables(text)
    for row in tables["_flr_probe_list"]:
        row["chromophore_name"]

Dependency-free on purpose (it runs in a browser tab): no python-ihm, no gemmi.
It understands what the CIF 1.1 syntax uses in practice -- ``data_`` blocks,
``loop_`` tables, single ``_category.item value`` pairs, quoted values and
``;``-delimited text fields. ``.`` and ``?`` (not applicable, unknown) read as
``None``. The first data block is read; categories keep the case they were
written in, and item names are lower-cased so a reader can rely on them.
"""
from __future__ import annotations

__all__ = ["read_cif_tables", "tokens"]


def tokens(text: str):
    """The CIF tokens of *text*, a value never split however it is quoted.

    Yields ``(token, quoted)``: a quoted value or text field is data even when
    it reads like a keyword (``'loop_'``, ``'?'``).
    """
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith(";"):
            field = [line[1:]]
            i += 1
            while i < len(lines) and not lines[i].startswith(";"):
                field.append(lines[i])
                i += 1
            i += 1  # the closing ';'
            yield "\n".join(field).strip("\n"), True
            continue
        j, n = 0, len(line)
        while j < n:
            c = line[j]
            if c in " \t":
                j += 1
            elif c == "#":
                break
            elif c in "'\"":
                # A quote closes only when followed by whitespace or the line end.
                k = j + 1
                while k < n and not (line[k] == c and (k + 1 == n or line[k + 1] in " \t")):
                    k += 1
                yield line[j + 1:k], True
                j = k + 1
            else:
                k = j
                while k < n and line[k] not in " \t":
                    k += 1
                yield line[j:k], False
                j = k
        i += 1


def _value(token: str, quoted: bool):
    return None if (not quoted and token in (".", "?")) else token


def read_cif_tables(text: str) -> dict[str, list[dict]]:
    """Every category of the first data block of *text*, as a list of row dicts.

    Parameters
    ----------
    text : str
        CIF text.

    Returns
    -------
    dict
        ``{"_category": [{"item": value, ...}, ...]}`` -- a category written as
        single items is one row. Values are strings (or ``None`` for ``.`` and
        ``?``); converting them is the caller's business, since only it knows
        the item's type.
    """
    tables: dict[str, list[dict]] = {}
    stream = tokens(text)
    pending = None  # a token read ahead
    blocks = 0

    def take():
        nonlocal pending
        if pending is not None:
            tok, pending = pending, None
            return tok
        return next(stream, None)

    while True:
        tok = take()
        if tok is None:
            break
        word, quoted = tok
        low = word.lower()
        if not quoted and low.startswith("data_"):
            blocks += 1
            if blocks > 1:
                break
            continue
        if not quoted and low == "loop_":
            names: list[str] = []
            while True:
                tok = take()
                if tok is None or tok[1] or not tok[0].startswith("_"):
                    pending = tok
                    break
                names.append(tok[0])
            if not names:
                continue
            category = names[0].split(".", 1)[0]
            items = [n.split(".", 1)[1].lower() if "." in n else n for n in names]
            rows = tables.setdefault(category, [])
            row: list = []
            while True:
                tok = take()
                if tok is None:
                    break
                w, q = tok
                lw = w.lower()
                if not q and (w.startswith("_") or lw == "loop_" or lw.startswith("data_")
                              or lw.startswith("save_")):
                    pending = tok
                    break
                row.append(_value(w, q))
                if len(row) == len(items):
                    rows.append(dict(zip(items, row)))
                    row = []
            continue
        if not quoted and word.startswith("_") and "." in word:
            category, item = word.split(".", 1)
            tok = take()
            value = _value(*tok) if tok is not None else None
            rows = tables.setdefault(category, [])
            if not rows:
                rows.append({})
            rows[0][item.lower()] = value
    return tables
