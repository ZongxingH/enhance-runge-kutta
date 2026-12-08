"""将本稿已核对的 MathML 公式写为可编辑的 Word OMML。"""

from __future__ import annotations

import json
from pathlib import Path

from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from lxml import etree


MATHML = {
    item["tex"].strip(): item["mathml"]
    for item in json.loads((Path(__file__).parent / "公式MathML.json").read_text())
}


def element(name):
    return OxmlElement(f"m:{name}")


def children(node):
    return [child for child in node if isinstance(child.tag, str)]


def local_name(node):
    return etree.QName(node).localname


def math_run(value, normal=False):
    run = element("r")
    if normal:
        props = element("rPr")
        props.append(element("nor"))
        run.append(props)
    text = element("t")
    text.text = value
    if value[:1].isspace() or value[-1:].isspace():
        text.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    run.append(text)
    return run


def add_child(parent, node):
    kind = local_name(node)
    kids = children(node)
    if kind in {"math", "mrow", "mstyle", "mtd"}:
        for child in kids:
            add_child(parent, child)
        return
    if kind in {"mi", "mn", "mo", "mtext"}:
        value = "".join(node.itertext()).strip()
        if kind == "mi" and node.get("mathvariant") == "script" and value == "N":
            value = "𝒩"
        if value in {"\u2061", "\u2062"}:
            return
        if value:
            parent.append(math_run(value, kind != "mi" or node.get("mathvariant") == "normal"))
        return
    if kind == "mspace":
        parent.append(math_run(" ", normal=True))
        return
    if kind in {"msub", "msup", "msubsup"}:
        target = element({"msub": "sSub", "msup": "sSup", "msubsup": "sSubSup"}[kind])
        names = {"msub": ("e", "sub"), "msup": ("e", "sup"), "msubsup": ("e", "sub", "sup")}[kind]
        if len(kids) != len(names):
            raise ValueError(f"Unexpected {kind} arity: {len(kids)}")
        for name, child in zip(names, kids):
            box = element(name)
            add_child(box, child)
            target.append(box)
        parent.append(target)
        return
    if kind == "mfrac":
        target = element("f")
        for name, child in zip(("num", "den"), kids):
            box = element(name)
            add_child(box, child)
            target.append(box)
        parent.append(target)
        return
    if kind == "mover":
        target = element("acc")
        props = element("accPr")
        character = element("chr")
        character.set(qn("m:val"), "\u0302" if "^" in "".join(kids[1].itertext()) else "\u0304")
        props.append(character)
        target.append(props)
        base = element("e")
        add_child(base, kids[0])
        target.append(base)
        parent.append(target)
        return
    if kind in {"munder", "munderover"}:
        if kind == "munder" and any(local_name(item) == "mtext" for item in kids[1].iter() if isinstance(item.tag, str)):
            # The explanatory underbrace is stated in the surrounding prose.
            # MathJax wraps its body in a second munder whose lower child is ⏟.
            inner = children(kids[0])
            if len(inner) == 1 and local_name(inner[0]) == "munder":
                add_child(parent, children(inner[0])[0])
                return
        low = element("limLow")
        base = element("e")
        add_child(base, kids[0])
        lower = element("lim")
        add_child(lower, kids[1])
        low.extend((base, lower))
        if kind == "munder":
            parent.append(low)
        else:
            high = element("limUpp")
            box = element("e")
            box.append(low)
            upper = element("lim")
            add_child(upper, kids[2])
            high.extend((box, upper))
            parent.append(high)
        return
    if kind == "mtable":
        matrix = element("m")
        for row_node in kids:
            if local_name(row_node) != "mtr":
                raise ValueError(f"Unexpected matrix child {local_name(row_node)}")
            row = element("mr")
            for cell_node in children(row_node):
                cell = element("e")
                add_child(cell, cell_node)
                row.append(cell)
            matrix.append(row)
        parent.append(matrix)
        return
    raise ValueError(f"Unsupported MathML element: {kind}")


def word_math(tex):
    normalized = tex.strip()
    mathml = MATHML.get(normalized)
    if mathml is None:
        raise KeyError(f"MathML not available for: {tex!r}")
    root = etree.fromstring(mathml.encode())
    result = element("oMath")
    add_child(result, root)
    return result
