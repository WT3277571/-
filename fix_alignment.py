"""
html-to-doc 转换器不会给表格写居中属性，也不保证图片段落居中。
本脚本在 .docx 生成后直接修正 word/document.xml：
  1) 每个 <w:tblPr> 补 <w:jc w:val="center"/>
  2) 含 <w:drawing> 的段落强制 jc=center
其余内容原样保留。
"""
from __future__ import annotations

import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCX = ROOT / "深度学习课程设计报告.docx"


def main():
    with zipfile.ZipFile(DOCX) as zin:
        infos = zin.infolist()
        items = {i.filename: zin.read(i.filename) for i in infos}

    doc = items["word/document.xml"].decode("utf-8")
    cnt_tbl = 0
    cnt_fig = 0

    def tbl_fix(m):
        nonlocal cnt_tbl
        s = m.group(0)
        if "<w:jc" in s:
            return s
        cnt_tbl += 1
        return s.replace("</w:tblPr>", '<w:jc w:val="center"/></w:tblPr>')

    doc = re.sub(r"<w:tblPr>.*?</w:tblPr>", tbl_fix, doc, flags=re.S)

    def p_fix(m):
        nonlocal cnt_fig
        s = m.group(0)
        if "<w:drawing>" not in s:
            return s
        cnt_fig += 1
        if "<w:jc" in s:
            return re.sub(r"<w:jc[^>]*/>", '<w:jc w:val="center"/>', s)
        if "<w:pPr>" in s:
            return s.replace("<w:pPr>", '<w:pPr><w:jc w:val="center"/>', 1)
        return re.sub(r"(<w:p(?:\s[^>]*)?>)",
                      r'\1<w:pPr><w:jc w:val="center"/></w:pPr>', s, count=1)

    doc = re.sub(r"<w:p(?:\s[^>]*)?>.*?</w:p>", p_fix, doc, flags=re.S)
    items["word/document.xml"] = doc.encode("utf-8")

    # 让 Word 导出 PDF 时按 300 dpi 输出图像，不压缩文档内图片
    if "word/settings.xml" in items:
        s = items["word/settings.xml"].decode("utf-8")
        if "defaultImageDpi" not in s:
            s = s.replace("</w:settings>",
                          '<w:defaultImageDpi w:val="300"/>'
                          '<w:doNotCompressPicturesInFile/></w:settings>')
            items["word/settings.xml"] = s.encode("utf-8")

    tmp = DOCX.with_suffix(".tmp.docx")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for i in infos:
            zout.writestr(i, items[i.filename])
    tmp.replace(DOCX)
    print(f"alignment fixed: {cnt_tbl} tables, {cnt_fig} figure paragraphs")


if __name__ == "__main__":
    main()
