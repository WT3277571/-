"""
Word 导出 PDF 时固定把图像重采样到约 200 ppi。
本脚本把 PDF 内 6 个图像流替换回原始 300 dpi PNG 的高质量 JPEG 编码，
页面显示尺寸由 CTM 决定，替换像素不改变版式，只提升清晰度（约 500 ppi 有效）。
匹配方式：按图像宽高比与报告中的 6 张配图一一对应。
"""
from __future__ import annotations

import io
from pathlib import Path

import pikepdf
from pikepdf import Name
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "深度学习课程设计报告.pdf"
FIG = ROOT / "figures"

NAMES = [
    "fig8_flowchart.png",
    "fig1_training_curves.png",
    "fig4_ablation.png",
    "fig3_learning_curve.png",
    "fig6_confusion_perclass.png",
    "fig7_error_cases.png",
]


def main():
    pngs = [FIG / n for n in NAMES]
    ratios = []
    for p in pngs:
        with Image.open(p) as im:
            ratios.append(im.height / im.width)

    pdf = pikepdf.open(PDF)
    objs = [o for o in pdf.objects
            if isinstance(o, pikepdf.Stream) and o.get("/Subtype") == Name("/Image")]
    assert len(objs) == len(pngs), f"expected {len(pngs)} images, got {len(objs)}"

    used = set()
    for obj in objs:
        w, h = int(obj["/Width"]), int(obj["/Height"])
        r = h / w
        j = min((i for i in range(len(pngs)) if i not in used),
                key=lambda i: abs(ratios[i] - r))
        used.add(j)
        with Image.open(pngs[j]) as im:
            rgb = im.convert("RGB")
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=95, subsampling=0)
            data = buf.getvalue()
            nw, nh = rgb.size
        obj.write(data, filter=Name("/DCTDecode"))
        obj["/Width"] = nw
        obj["/Height"] = nh
        obj["/ColorSpace"] = Name("/DeviceRGB")
        obj["/BitsPerComponent"] = 8
        for k in ("/DecodeParms", "/Decode", "/SMask", "/Mask"):
            if k in obj:
                del obj[k]
        print(f"  {NAMES[j]:<32s} {w}x{h} -> {nw}x{nh}")

    tmp = PDF.with_suffix(".hi.pdf")
    pdf.save(tmp)
    pdf.close()
    tmp.replace(PDF)
    print("pdf images upscaled:", PDF)


if __name__ == "__main__":
    main()
