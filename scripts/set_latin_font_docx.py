from __future__ import annotations

import argparse
import shutil
import tempfile
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET


W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
W = f"{{{W_NS}}}"
ET.register_namespace("w", W_NS)


def _set_attr(el: ET.Element, local: str, value: str) -> None:
    el.set(f"{W}{local}", value)


def _patch_xml(data: bytes, font_name: str) -> tuple[bytes, int]:
    try:
        root = ET.fromstring(data)
    except ET.ParseError:
        return data, 0

    changed = 0

    # Existing run font declarations.
    for rfonts in root.iter(f"{W}rFonts"):
        before = dict(rfonts.attrib)
        # ascii / hAnsi cover Latin text in Word; cs covers complex script runs.
        _set_attr(rfonts, "ascii", font_name)
        _set_attr(rfonts, "hAnsi", font_name)
        _set_attr(rfonts, "cs", font_name)
        if before != dict(rfonts.attrib):
            changed += 1

    # Runs without rFonts inherit styles in most cases, but adding explicit Latin
    # font keeps mixed direct-formatting content predictable while leaving
    # East Asian font untouched.
    for rpr in root.iter(f"{W}rPr"):
        if rpr.find(f"{W}rFonts") is None:
            rfonts = ET.Element(f"{W}rFonts")
            _set_attr(rfonts, "ascii", font_name)
            _set_attr(rfonts, "hAnsi", font_name)
            _set_attr(rfonts, "cs", font_name)
            rpr.insert(0, rfonts)
            changed += 1

    if changed == 0:
        return data, 0
    return ET.tostring(root, encoding="utf-8", xml_declaration=True), changed


def patch_docx(input_path: Path, output_path: Path, font_name: str = "Times New Roman") -> int:
    xml_prefixes = (
        "word/document.xml",
        "word/styles.xml",
        "word/numbering.xml",
        "word/header",
        "word/footer",
        "word/footnotes.xml",
        "word/endnotes.xml",
        "word/comments.xml",
    )
    changed_total = 0
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "patched.docx"
        with zipfile.ZipFile(input_path, "r") as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                data = zin.read(item.filename)
                if item.filename.endswith(".xml") and item.filename.startswith(xml_prefixes):
                    data, changed = _patch_xml(data, font_name)
                    changed_total += changed
                zout.writestr(item, data)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(tmp, output_path)
    return changed_total


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--font", default="Times New Roman")
    parser.add_argument("--backup", action="store_true")
    args = parser.parse_args()

    if args.backup and args.input.resolve() == args.output.resolve():
        backup = args.input.with_suffix(args.input.suffix + ".bak")
        shutil.copy2(args.input, backup)
        print(f"backup={backup}")
    changed = patch_docx(args.input, args.output, args.font)
    print(f"changed_rfonts={changed}")
    print(f"output={args.output}")


if __name__ == "__main__":
    main()
