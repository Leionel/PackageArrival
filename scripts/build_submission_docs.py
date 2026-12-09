"""Build clean, spacious, publication-grade DOCX and PDF submissions with native Word OMML formulas."""
from __future__ import annotations

import shutil
import subprocess
import tempfile
import zipfile
from copy import deepcopy
from pathlib import Path

import docx
from lxml import etree
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_DOCX = ROOT / "作品说明单模板.docx"
AI_TEMPLATE_DOCX = ROOT / "AI协作记录模板.docx"
REPORT_DIR = ROOT / "report"
FIG_DIR = REPORT_DIR / "figures"

OUT_REPORT_DOCX = REPORT_DIR / "F4_方案文档_瘫坐眩晕看椅子爆炸.docx"
OUT_REPORT_PDF = REPORT_DIR / "F4_方案文档_瘫坐眩晕看椅子爆炸.pdf"
OUT_AI_DOCX = REPORT_DIR / "F4_AI协作记录_瘫坐眩晕看椅子爆炸.docx"
OUT_AI_PDF = REPORT_DIR / "F4_AI协作记录_瘫坐眩晕看椅子爆炸.pdf"

NAVY = RGBColor(0x1B, 0x36, 0x5D)
DARK = RGBColor(0x1E, 0x29, 0x3B)
MUTED = RGBColor(0x47, 0x55, 0x69)
FONT_ZH = "Microsoft YaHei"
MATH_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"


def compile_omml_equations(eq_latex: dict[str, str]) -> dict[str, etree._Element]:
    """Convert LaTeX equations to native Word OMML (<m:oMathPara>) nodes via pandoc."""
    keys = list(eq_latex.keys())
    md_lines = [f"$$\n{eq_latex[k]}\n$$\n" for k in keys]
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        md_file = td_path / "eqs.md"
        docx_file = td_path / "eqs.docx"
        md_file.write_text("\n".join(md_lines), encoding="utf-8")
        subprocess.run(
            ["pandoc", "-f", "markdown+tex_math_dollars", str(md_file), "-o", str(docx_file)],
            check=True,
        )
        with zipfile.ZipFile(docx_file) as zf:
            xml_bytes = zf.read("word/document.xml")
    root = etree.fromstring(xml_bytes)
    omath_paras = root.findall(f".//{{{MATH_NS}}}oMathPara")
    if len(omath_paras) != len(keys):
        raise RuntimeError(f"Expected {len(keys)} OMML equations, got {len(omath_paras)}")
    return {k: deepcopy(node) for k, node in zip(keys, omath_paras)}


def set_run_font(run, size_pt: float = 10.0, bold: bool = False, color: RGBColor = DARK, italic: bool = False) -> None:
    run.font.name = FONT_ZH
    run._element.rPr.rFonts.set(qn("w:eastAsia"), FONT_ZH)
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = color


def set_cell_text(
    cell,
    text: str,
    size_pt: float = 8.5,
    bold: bool = False,
    color: RGBColor = DARK,
    align=WD_ALIGN_PARAGRAPH.LEFT,
    space_after: float = 2.0,
    line_spacing: float = 1.18,
) -> None:
    cell.text = ""
    lines = text.split("\n")
    for idx, line in enumerate(lines):
        p = cell.paragraphs[0] if idx == 0 else cell.add_paragraph()
        p.alignment = align
        p.paragraph_format.space_before = Pt(0.5)
        p.paragraph_format.space_after = Pt(space_after if idx < len(lines) - 1 else 0.5)
        p.paragraph_format.line_spacing = line_spacing
        parts = line.split("**")
        for pi, part in enumerate(parts):
            if not part:
                continue
            r = p.add_run(part)
            set_run_font(r, size_pt=size_pt, bold=(bold or (pi % 2 == 1)), color=color)
    cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER


def set_cell_shading(cell, fill_hex: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def set_cell_margins(cell, top=55, bottom=55, left=85, right=85) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    for old in list(tcPr.findall(qn("w:tcMar"))):
        tcPr.remove(old)
    tcMar = OxmlElement("w:tcMar")
    for m, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table, border_color: str = "CBD5E1") -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="8" w:space="0" w:color="1B365D"/>'
        f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="1B365D"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def add_heading_1(doc: docx.Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14.0)
    p.paragraph_format.space_after = Pt(6.0)
    p.paragraph_format.keep_with_next = True
    pPr = p._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="8" w:space="3" w:color="1B365D"/></w:pBdr>'
    )
    pPr.append(pBdr)
    r = p.add_run(text)
    set_run_font(r, size_pt=13.0, bold=True, color=NAVY)


def add_heading_2(doc: docx.Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10.0)
    p.paragraph_format.space_after = Pt(4.0)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    set_run_font(r, size_pt=10.8, bold=True, color=NAVY)


def add_body(doc: docx.Document, text: str, space_after: float = 5.5, indent_left_cm: float = 0.0) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.32
    if indent_left_cm > 0:
        p.paragraph_format.left_indent = Cm(indent_left_cm)
    parts = text.split("**")
    for idx, part in enumerate(parts):
        if not part:
            continue
        r = p.add_run(part)
        set_run_font(r, size_pt=9.8, bold=(idx % 2 == 1), color=DARK)


def add_callout(doc: docx.Document, text: str) -> None:
    """Subtle left-bordered note block for key caveats and boundaries."""
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(3.0)
    p.paragraph_format.space_after = Pt(6.0)
    p.paragraph_format.line_spacing = 1.28
    p.paragraph_format.left_indent = Cm(0.35)
    p.paragraph_format.right_indent = Cm(0.25)
    pPr = p._p.get_or_add_pPr()
    pPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="F8FAFC"/>'))
    pPr.append(
        parse_xml(
            f'<w:pBdr {nsdecls("w")}><w:left w:val="single" w:sz="18" w:space="8" w:color="2B6CB0"/></w:pBdr>'
        )
    )
    parts = text.split("**")
    for idx, part in enumerate(parts):
        if not part:
            continue
        r = p.add_run(part)
        set_run_font(r, size_pt=9.2, bold=(idx % 2 == 1), color=DARK)


def add_omml_formula(doc: docx.Document, omath_para: etree._Element) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(5.0)
    p.paragraph_format.space_after = Pt(6.0)
    pPr = p._p.get_or_add_pPr()
    pPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="F8FAFC"/>'))
    p._p.append(deepcopy(omath_para))


def add_styled_table(
    doc: docx.Document,
    headers: list[str],
    rows: list[list[str]],
    col_widths_cm: list[float] | None = None,
    font_size: float = 8.4,
) -> None:
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_table_borders(table)

    hdr_row = table.rows[0]
    trPr = hdr_row._tr.get_or_add_trPr()
    trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
    trPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
    for ci, h in enumerate(headers):
        cell = hdr_row.cells[ci]
        set_cell_shading(cell, "1B365D")
        set_cell_margins(cell, top=62, bottom=62, left=75, right=75)
        set_cell_text(cell, h, size_pt=font_size, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF), line_spacing=1.15)
        for hp in cell.paragraphs:
            hp.paragraph_format.keep_with_next = True
        if col_widths_cm:
            cell.width = Cm(col_widths_cm[ci])

    for ri, rdata in enumerate(rows):
        row = table.rows[ri + 1]
        row._tr.get_or_add_trPr().append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
        fill = "F8FAFC" if ri % 2 == 1 else "FFFFFF"
        for ci, val in enumerate(rdata):
            cell = row.cells[ci]
            set_cell_shading(cell, fill)
            set_cell_margins(cell, top=52, bottom=52, left=75, right=75)
            set_cell_text(cell, val, size_pt=font_size, color=DARK, line_spacing=1.18)
            if col_widths_cm:
                cell.width = Cm(col_widths_cm[ci])

    p_sp = doc.add_paragraph()
    p_sp.paragraph_format.space_before = Pt(0)
    p_sp.paragraph_format.space_after = Pt(4.0)


def add_figure(doc: docx.Document, img_path: Path, caption: str, width_cm: float = 16.0) -> None:
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(5.0)
    p_img.paragraph_format.space_after = Pt(2.5)
    p_img.paragraph_format.keep_with_next = True
    run = p_img.add_run()
    run.add_picture(str(img_path), width=Cm(width_cm))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(7.0)
    r = p_cap.add_run(caption)
    set_run_font(r, size_pt=8.4, italic=True, color=MUTED)


def render_all_equations() -> dict[str, etree._Element]:
    return compile_omml_equations(
        {
            "eq_metric": r"A = \left|\frac{1}{N}\sum_{i=1}^{N} T_i - \frac{1}{N}\sum_{i=1}^{N} y_i\right| + 5\sum_{g \in G}\max\big(0,\ (0.90 - r_g)\times 100\big) + 5\sum_{g \in G}\max\big(0,\ (s_g - 0.03)\times 100\big)",
            "eq_blend": r"w^{(g)} = \arg\min_{w \in \Delta^{K-1}} \; \mathcal{L}_{\mathrm{pinball}, g}(P_g w) + \gamma \|w - w^{\mathrm{global}}\|_2^2 \quad (n_g \ge 500,\; \gamma = 0.05)",
            "eq_gpd": r"1 - \hat{F}_i(t) = 0.05\left(1 + \xi_g \frac{t - \hat{q}_{0.95, i}}{\hat{\sigma}_i}\right)^{-1/\xi_g}, \quad \hat{\sigma}_i = \max\!\left(\sigma_{\min},\; \frac{\xi_g(\hat{q}_{0.98, i} - \hat{q}_{0.95, i})}{(0.05/0.02)^{\xi_g} - 1}\right)",
            "eq_anchor": r"\tilde{r}_g(\Delta) = r_g^{\mathrm{emp}}(T_0) + \big(\hat{r}_g^{\mathrm{mod}}(T_0 + \Delta) - \hat{r}_g^{\mathrm{mod}}(T_0)\big), \quad \tilde{s}_g(\Delta) = s_g^{\mathrm{emp}}(T_0) + \big(\hat{s}_g^{\mathrm{mod}}(T_0 + \Delta) - \hat{s}_g^{\mathrm{mod}}(T_0)\big)",
            "eq_cold": r"\mathrm{cold\_floor}_i = \alpha\,\hat{q}_{0.97,\mathrm{local}} + (1 - \alpha)\,\hat{Q}_{0.97,\mathrm{route}} + \mathrm{clip}\!\left(\frac{24.0}{\sqrt{n_{\mathrm{cell}} + 1}},\ 4.0,\ 24.0\right), \quad T_i \leftarrow \max(T_i,\ \mathrm{cold\_floor}_i)",
        }
    )


def build_main_report_docx(eqs: dict[str, etree._Element]) -> None:
    shutil.copyfile(TEMPLATE_DOCX, OUT_REPORT_DOCX)
    doc = docx.Document(str(OUT_REPORT_DOCX))

    # Section 1 (Pages 1-2): Official Cover Sheet with balanced breathing room
    sec1 = doc.sections[0]
    sec1.top_margin = Cm(1.0)
    sec1.bottom_margin = Cm(1.0)
    sec1.left_margin = Cm(1.45)
    sec1.right_margin = Cm(1.45)

    t0_cell = doc.tables[0].cell(0, 0)
    set_cell_margins(t0_cell, top=42, bottom=42, left=90, right=90)
    for p in t0_cell.paragraphs:
        if "灰色小字是填写提示" in p.text:
            p.text = "放在方案报告 PDF 的第 1—2 页 · 队伍：瘫坐眩晕看椅子爆炸 · F4「包裹何时到？」"
            for r in p.runs:
                set_run_font(r, size_pt=8.0, color=RGBColor(0xCB, 0xD5, 0xE1))

    for p in doc.paragraphs:
        p.paragraph_format.space_before = Pt(2.0)
        p.paragraph_format.space_after = Pt(0.8)
        for br in list(p._p.findall(".//" + qn("w:br"))):
            if br.get(qn("w:type")) == "page":
                br.getparent().remove(br)
        pPr = p._p.find(qn("w:pPr"))
        if pPr is not None:
            pbb = pPr.find(qn("w:pageBreakBefore"))
            if pbb is not None:
                pPr.remove(pbb)

    if len(doc.paragraphs) > 11 and "详细的分工" in doc.paragraphs[11].text:
        doc.paragraphs[11].text = ""
        doc.paragraphs[11].paragraph_format.space_before = Pt(0)
        doc.paragraphs[11].paragraph_format.space_after = Pt(0)

    for ti in range(1, 10):
        tbl = doc.tables[ti]
        for row in tbl.rows:
            row._tr.get_or_add_trPr().append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
            for cell in row.cells:
                set_cell_margins(cell, top=16, bottom=16, left=60, right=60)

    # Start Page 2 cleanly at 06
    doc.paragraphs[7].paragraph_format.page_break_before = True

    # --- Fill Official Cover Sheet Tables 1..9 (Concise, natural Chinese, 7.8–8.5 pt) ---
    t1 = doc.tables[1]
    set_cell_text(t1.cell(0, 1), "瘫坐眩晕看椅子爆炸", size_pt=8.5, bold=True)
    set_cell_text(t1.cell(0, 3), "F4 包裹何时到？（跨境包裹送达时效承诺）", size_pt=8.5)
    set_cell_text(t1.cell(1, 1), "1 人（单人参赛）", size_pt=8.5)
    set_cell_text(
        t1.cell(2, 1),
        "肖圣鑫（队长/唯一成员）：负责业务与指标分析、历史特征与条件分布建模、分服务商校准与新线保护、跨工具防泄漏复核及文档撰写。",
        size_pt=8.2,
    )

    set_cell_text(
        doc.tables[2].cell(0, 0),
        "在订单入仓时，先估计包裹还要走多久，再按物流服务商的准时和严重超时风险，给出可兑现的送达承诺。",
        size_pt=8.6,
    )

    set_cell_text(
        doc.tables[3].cell(0, 0),
        "1. 报 P90 控不住严重超时：严格版要求每家服务商达到 90% 准时，且晚到一天以上（y−T>24h）不超过 3%。跨境履约右尾很长，多家服务商的 P97 比 P90 多出 50~144 小时，直接报 P90 会让严重超时率冲到 7%~15%。\n"
        "2. 等权计罚放大小服务商与新线风险：8 家件量差距很大（最大占 50.31%，最小仅 0.43%），但违约 1 个百分点都罚 5 小时。占比 0.43% 的 LSP_0008 全体多给 24 小时，全测试集平均承诺只多约 0.10 小时（不等于 ME 增加 0.10 小时）。另外，LSP_0001 在测试集有 55.75% 订单切到几乎无已签收记录的新航线。\n"
        "3. 本地验证要防乐观：训练集含 9 月 21 日后才签收的包裹，且 43 个环节有数万至数十万条时间倒挂，历史统计必须按实际可见时间截断。",
        size_pt=7.5, space_after=1.0, line_spacing=1.05,
    )

    set_cell_text(
        doc.tables[4].cell(0, 0),
        "整体分三步：先预测包裹还要走多久，再按服务商校准承诺，最后给新线路加保护。\n"
        "1. 特征与分布预测：用 Polars 分批处理 3.3 GB 数据，预测剩余时长再加回已知滞留时长；从 43 个环节提取仓内、头程、清关、尾程历史统计（各自按完成时间截断），配合省-市-邮编平滑与四段先验；用 p_obs≥0.96 过滤未成熟样本，由 8 组树模型输出 11 个分位数，并按服务商做 L2 收缩融合。\n"
        "2. 分商校准与新线保护：用 PCHIP+GPD 拼接右尾，以校准窗经验率为锚点，按风险划 4 桶（小商 1 桶）用 SLSQP 求带单调约束的偏移；生产端加保守经验安全线（准时≥90.5%、严重超时≤2.7%），对低支持度新线按全市场同物理路线 P97 设保护下界。AI 协助编码、核验脚本与初稿整理，红线和取舍由人工决定。",
        size_pt=7.4, space_after=1.0, line_spacing=1.05,
    )

    t5 = doc.tables[5]
    t5_rows = [
        [
            "**跨期开发验证 (严格版 A)**\nval_clean 校准→val_main 验分",
            "378.48 (历史P90)\n97.90 (零泄漏单族)\n83.81 (上一版五族)",
            "**81.13**\n(标准版 B=72.38)",
            "904,093 条 val_main 完整真值，tools/score.py：ME=72.38，准时罚分 0，严重超时罚分 8.75（最差 4.75%）；非实时/隐藏测试分",
        ],
        [
            "**严格实时删失回放**\n校准侧仅见当时已签收子集",
            "单代新模型：232.35/1074.98\n上一版(双种)：134.98/331.86\n(单种：126.75/274.72)",
            "**164.72** (<09-12)\n**345.86** (<09-03)",
            "比单代新模型稳，但两个实时窗**不及上一版**；这是主开发分与强删失窗之间的取舍（见第 3.3 节；台账 502–503 行）",
        ],
        [
            "**生产同窗校准 (离线样本内)**\nval_main 离线全真值重拟合",
            "上一版同窗：8/8 达标",
            "**8/8 达标**\n(离线样本内)",
            "准时率 94.5%~98.1%，严重超时 1.1%~2.7%；用 val_main 离线全签收真值（赛题允许测试用全量数据），非 09-21 实时可得",
        ],
        [
            "**正式测试集预测分布**\ntest_202609 (911,415 单)",
            "上一版均值：255.13h\n新线 51/0：322.2/305.3h",
            "承诺均值 **249.89h**\n新线 **355.4/359.6h**",
            "仅为**预测承诺均值**（非实际送达时长）；冷启动延长 2,444 单，折合全体约 +10 分钟；通过 8+1 提交核验（第 4.1 节）",
        ],
    ]
    for ri, rdata in enumerate(t5_rows):
        for ci, val in enumerate(rdata):
            set_cell_text(t5.cell(ri + 1, ci), val, size_pt=6.9, space_after=0.3, line_spacing=1.03)

    t6 = doc.tables[6]
    set_cell_text(
        t6.cell(0, 1),
        "Python 3.13（Windows 11 / Linux x86_64 实测通过）；锁版本依赖见 requirements.txt（polars 1.35.2、xgboost 3.4.1、catboost 1.2.10、lightgbm 4.6.0、torch≥2.4、scipy 1.16.3）；支持 GPU 与纯 CPU 自动切换。",
        size_pt=8.1, line_spacing=1.15,
    )
    set_cell_text(
        t6.cell(1, 1),
        "1) pip install -r requirements.txt    2) 19 项防泄漏与边界单测：python -m unittest discover -s tests -p \"test_*.py\"\n"
        "3) 全量重训、校准与 8+1 核验（种子 2026/2027，L4 GPU 约 2h）：python scripts/run_v5_s4_prod.py --config configs/default.yaml\n"
        "4) 晋升复验：python scripts/promote_v5_to_prod.py --promote --run-tests；评测统一调用 tools/score.py",
        size_pt=8.0, line_spacing=1.15,
    )
    set_cell_text(
        t6.cell(2, 1),
        "预测文件：submissions/pred_f4.csv（911,415 行，SHA256 23bee8f7...47ca9fb）；配置：configs/default.yaml、exp_v5_prod.yaml；实验台账：artifacts/experiments_log.csv；代码仓库：https://github.com/Leionel/PackageArrival（不含原始数据与权重）",
        size_pt=8.0, line_spacing=1.15,
    )
    set_cell_text(
        t6.cell(3, 1),
        "全量重训建议 24 GB 显存 GPU（如 Colab L4）；推理与核验在 52 GiB 内存 CPU 上约 18.6 分钟；纯本地官方数据离线复现，无外部数据。",
        size_pt=8.1, line_spacing=1.15,
    )

    set_cell_text(
        doc.tables[7].cell(0, 0),
        "• **业务洞察（第一章）**：说明为什么报 P90 控不住 3% 严重超时、小服务商等权计罚的高敏感度，以及 LSP_0001 在测试集 55.75% 的新航线切换。\n"
        "• **方案思路（第二章）**：不是简单拼现成模型，而是先用截断历史与分段信息估计剩余时效分布，再按服务商做经验锚定分桶校准，最后给新线加回退下界。\n"
        "• **证据与克制（第三章）**：引入第二个 AI 工具做交叉复核，作者修正 4 项泄漏/公式问题、作废旧成绩并固化 19 项单测；跨期开发分 378.48→81.13（准时罚分归零，严重超时显著缓解但未完全消除），如实列出实时删失窗不及上一版的取舍，回滚 13 项无跨窗增益的尝试。\n"
        "• **价值与边界（第四章 & 08）**：说明均值偏差 72.38h、冷启动约 +10 分钟影响、YAML 延展方式与离线校准口径。可进一步讨论：后置风险调整在强子阶段特征上略退（81.13→81.97）的原因，以及上线后如何结合日度签收做轻量在线校准。",
        size_pt=7.7, space_after=1.2, line_spacing=1.10,
    )

    set_cell_text(
        doc.tables[8].cell(0, 0),
        "1. 跨周突发干线或清关拥堵：跨期验证中 LSP_0007 仍有 8.75 严重超时罚分（4.75%）；生产安全线收紧到 2.70% 增加了缓冲，但遇到超出历史极值的停摆仍有穿线风险。\n"
        "2. 新线缺乏真实线上标签：LSP_0001 新线在 09-21 前缺已签收样本；遮蔽压测（模拟 −15% 低估）把严重超时率从 27.26% 降到 3.37%，明显缓解但仍略高于 3%。\n"
        "3. 离线口径与保守去偏：生产校准用到了赛题允许的全量离线训练数据（并非 09-21 当天实时可得），且关闭了右删失扣减，在平稳期可能略微拉高平均承诺。",
        size_pt=7.7, space_after=1.2, line_spacing=1.10,
    )

    t9 = doc.tables[9]
    while len(t9.rows) < 6:
        t9.add_row()
    t9_rows = [
        ["Google Antigravity（AGY，主力）", "文献检索、特征与多族建模编码、校准与核验脚本、Colab 调度及文档整理", "商业包月订阅 / 官方客户端"],
        ["OpenAI Codex（辅助）", "作为第二个 AI 工具对主代码做防泄漏交叉复核与局部脚本重构", "商业包月订阅 / 官方客户端"],
        ["Polars / PyArrow / NumPy / Pandas / SciPy / Scikit-learn", "526 万行流式特征聚合、Parquet 存储、GPD 拟合与 SLSQP 数值优化", "MIT / Apache-2.0 / BSD-3-Clause"],
        ["XGBoost / CatBoost / LightGBM / PyTorch", "多家族异构分位/均值/残差模型训练", "Apache-2.0 / MIT / BSD"],
        ["外部数据", "无（仅使用官方赛题训练集与测试集）", "官方赛题资料包"],
    ]
    for ri, rdata in enumerate(t9_rows):
        for ci, val in enumerate(rdata):
            cell = t9.cell(ri + 1, ci)
            set_cell_margins(cell, top=16, bottom=16, left=60, right=60)
            set_cell_text(cell, val, size_pt=7.5, space_after=0.3, line_spacing=1.06)

    # --- Section 2 (Starts cleanly on Page 3 with spacious margins & 9.8pt body) ---
    sec2 = doc.add_section(WD_SECTION.NEW_PAGE)
    sec2.top_margin = Cm(1.75)
    sec2.bottom_margin = Cm(1.75)
    sec2.left_margin = Cm(1.75)
    sec2.right_margin = Cm(1.75)

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(0)
    p_title.paragraph_format.space_after = Pt(10.0)
    r_t = p_title.add_run("2026 AI 创新挑战赛·全球智能履约赛道：F4「包裹何时到？」方案报告")
    set_run_font(r_t, size_pt=14.5, bold=True, color=NAVY)

    # === Chapter 1 ===
    add_heading_1(doc, "一、为什么报历史 P90 不够：业务约束与数据发现")
    add_heading_2(doc, "1.1 指标拆解与业务约束")
    add_body(
        doc,
        "本任务要求在订单刚流入仓库、仓内尚未作业的时点（issue_time），仅根据支付前的 21 维包裹属性与时间戳，为测试集 911,415 个美国包裹给出唯一承诺时效（从支付到签收的总小时数）。严格版排序公式如下：",
    )
    add_omml_formula(doc, eqs["eq_metric"])
    add_body(
        doc,
        "其中 r_g 是服务商 g 的准时率（实际时效不超过承诺的占比），s_g 是严重超时占比（实际比承诺晚 24 小时以上）。这三项对应业务里的三个要求：每家服务商守住九成准时率；控制“晚到一天以上”带来的客诉和赔付；主指标 ME 让整体承诺贴近实际、不系统性虚高，以免承诺太慢影响下单。从公式里能看出两个很关键的特点：",
    )
    add_body(
        doc,
        "1. **报 P90 控不住 3% 严重超时**：跨境履约普遍右尾很长，多家服务商的 P97 比 P90 多出 50~144 小时，远大于 24 小时。直接按条件 P90 承诺，即便准时率接近 90%，严重超时率也会落到 7%~15%。同口径静态历史 P90 基线在 val_main 上得分高达 **378.48**（准时罚分 144.61，严重超时罚分 185.06）。",
        indent_left_cm=0.35,
    )
    add_body(
        doc,
        "2. **按服务商等权计罚，小服务商很敏感**：最大服务商 LSP_0006 占测试集 50.31%，而 LSP_0008、LSP_0005、LSP_0001 只占 0.43%、0.74%、2.23%，但每家违约 1 个百分点都罚 5 小时。以占比 0.43% 的 LSP_0008 为例，全体多给 24 小时，全测试集平均承诺只增加约 **0.10 小时**（注意这不等于 ME 增加 0.10 小时），而严重超时超线 1 个百分点就要罚 5 小时。只要有一家小服务商出问题，大盘上省下来的时间就白费了。",
        indent_left_cm=0.35,
    )

    add_heading_2(doc, "1.2 526.7 万行数据的三项实证发现")
    add_body(
        doc,
        "我们对原始训练集（5,267,074 行，08-01~09-20 支付，最晚签收 11-05）和测试集（911,415 行，09-21~09-29 支付）做了只读统计，有三项发现直接决定了后面的做法：",
    )
    add_body(
        doc,
        "• **发现 1：物理边界干净，但 8 家服务商尾部差异很大。** 支付到入仓的已知滞留时长（pre_issue_hours）没有负值，均值 7.47h、最大 700.83h；剩余时效最小 10.66h，很适合拆成“已知滞留 + 待预测剩余时长”。在超 P90 尾部拟合广义帕累托分布（GPD），8 家服务商的尾指数 ξ 相差 **11 倍**（表 1、图 1a）：LSP_0006 接近轻尾（ξ=0.034），适合压低承诺；LSP_0007、LSP_0003、LSP_0004 重尾明显，需要单独防护。",
    )
    add_styled_table(
        doc,
        ["服务商", "测试集件数 (占比)", "训练 均值/P90/P97 (h)", "日间过离散", "GPD 尾指数 ξ / 尺度 σ", "尾部特征与角色"],
        [
            ["LSP_0006", "458,515 (50.31%)", "155.4 / 233.1 / 284.2", "25.5×", "**+0.034** / 42.4", "轻尾大盘，压低承诺主力"],
            ["LSP_0002", "160,892 (17.65%)", "197.8 / 282.2 / 355.1", "8.2×", "+0.258 / 48.5", "较强重尾，稳健防护"],
            ["LSP_0007", "156,860 (17.21%)", "171.1 / 243.9 / 308.4", "15.9×", "**+0.264** / 46.0", "重尾 + 跨周恶化主罚分源"],
            ["LSP_0003", "79,433 (8.72%)", "212.0 / 282.9 / 346.2", "10.2×", "+0.370 / 29.0", "重尾明显"],
            ["LSP_0004", "24,656 (2.71%)", "240.9 / 379.6 / 524.0", "4.9×", "+0.211 / 131.2", "超宽尺慢尾，右删失集中"],
            ["LSP_0001", "20,353 (2.23%)", "129.4 / 214.0 / 281.1", "4.5×", "+0.114 / 56.4", "**测试集 55.75% 新线切换**"],
            ["LSP_0005", "6,776 (0.74%)", "176.1 / 218.1 / 265.8", "5.0×", "+0.158 / 31.7", "波动较小的小服务商"],
            ["LSP_0008", "3,930 (0.43%)", "156.0 / 232.1 / 299.2", "10.0×", "+0.127 / 50.1", "日波动大 (日 SD 2.83%)"],
        ],
        col_widths_cm=[2.1, 2.9, 3.3, 1.8, 2.9, 4.4],
        font_size=8.2,
    )
    add_body(
        doc,
        "• **发现 2：跨周变慢主要发生在 LSP_0007。** 固定 val_clean 的 P97 作为阈值去看 val_main，LSP_0007 超阈值占比从 3.00% 升到 **5.15%**（慢渠道 CH_0069 占比从 3.09% 升到 12.09%，且组内头程干线和尾程派送的 P97 同步拉长了 27~38 小时），而 LSP_0006 反而略快（3.00% 降到 2.84%）。",
    )
    add_body(
        doc,
        "• **发现 3：LSP_0001 在测试集切了 55.75% 的新航线。** 对 val_main 到 test_202609 算协变量总变差距离（TV），其余 7 家新渠道占比只有 0.00%~0.35%，唯独 LSP_0001 件量放大 2.55 倍，渠道/方式 TV 达 **55.51%**：除旧业务 chnl=226（44.25%）外，新增跨国线 chnl=51（41.20%）和未知渠道 chnl=0（14.55%，训练集 0 单）。chnl=51 在训练集 09-17~20 只出现过 19 单，09-21 当天尚无已签收记录，离线全签收后的事后统计为均值 274.2h、P97 324.4h（注意这**不是测试标签**，仅用于离线诊断，未参与任何选型或调参）。",
    )
    add_figure(
        doc,
        FIG_DIR / "fig1_carrier_tail_and_coldstart.png",
        "图 1：(a) 8 家服务商测试集件量占比与超 P90 GPD 尾指数 ξ；(b) 早期多族、上一版与最终方案在常规大盘与 LSP_0001 新线上的测试集预测承诺均值对比。",
        width_cm=16.4,
    )

    # === Chapter 2 ===
    add_heading_1(doc, "二、从到货分布到分商承诺：特征、建模与校准")
    add_heading_2(doc, "2.1 按决策时点截断的历史特征与子阶段先验")
    add_body(
        doc,
        "所有主干模型统一预测剩余时长（总时长减去已知滞留时长），预测后再加回已知滞留并裁到物理区间 [pre_issue_hours + 1.0, 2160.0)。面对 3.3 GB 原始数据，我们用 Polars 分批流式处理，围绕 23 个决策前字段与 43 个履约环节构造了三类无未来泄漏特征：",
    )
    add_body(
        doc,
        "1. **202 维基础历史与负载特征**：包含包裹属性与时间周期（未见新类别映射为 <UNK>）、早于 issue_time 的分仓/分商 6h~7d 流入量、按 sign_time < issue_time 且 < cutoff 截断的多粒度全链路分位，以及从 43 列拆出的**仓内、头程、清关、尾程**四阶段历史分位。每个阶段各自绑定自己的实际完成时间（known_at < issue_time 且 < cutoff），让滞后短的上游环节能早几天反映拥堵。",
        indent_left_cm=0.35,
    )
    add_body(
        doc,
        "2. **按周滚动的地理与路线平滑（应对未见新渠道和新区域）**：去掉绝对日期指纹，按周滚动更新物理路由父先验（服务商 × 仓别 × 运输方式 × 操作类型）和省→市→邮编三层经验贝叶斯平滑，遇到新渠道或新邮编时优先向同物理路线和上级区域回退。",
        indent_left_cm=0.35,
    )
    add_body(
        doc,
        "3. **10 维四段子阶段历史先验**：分别对仓内出库、头程干线、尾程转运、末端派送四段按周块做严格时间截断的扩展拟合，输出各段均值、P90、分段 P90 之和及尾程占比。同一 xgb 主干的单变量消融显示，仅加入这 10 维先验，val_main 的 PB97 就从 5.11104 降到 5.09644（裸分 A 从 424.34 降到 382.04）。",
        indent_left_cm=0.35,
    )
    add_body(
        doc,
        "为减少切分点附近的右删失偏差，我们在早期完全成熟的队列上按服务商估计经验 CDF，只保留可观测概率 **p_obs ≥ 0.96** 的样本参与训练（并剔除异常日 08-31）。我们也试过直接利用未签收样本的 XGBoost-AFT，但融合没有正收益，最终未保留。",
    )

    add_heading_2(doc, "2.2 多族条件分布预测与服务商收缩融合")
    add_body(
        doc,
        "我们组合了 8 组树模型家族（覆盖原小时与对数空间的 XGBoost、CatBoost 对称树、LightGBM，以及大盘服务商 2 折 OOS 残差纠偏树，详见附录），统一输出均值和 11 个非交叉分位数（q50 到 q994）。多族融合把 val_main 的裸预测 PB97 压到 **4.8856**，优于任一单族。为了避免占 50.3% 件量的 LSP_0006 左右全局权重、导致重尾 LSP_0004 欠估，我们在融合层加入**服务商 L2 收缩**：",
    )
    add_omml_formula(doc, eqs["eq_blend"])

    add_heading_2(doc, "2.3 右尾拼接、分桶数值校准与新线保护")
    add_body(
        doc,
        "1. **PCHIP + POT-GPD 拼接连续右尾**：在 [floor, q95] 用保单调 PCHIP 插值，超过 q95 拼接广义帕累托分布（GPD），服务商尾指数向全局收缩，单票尺度由该票尾宽 (q98 − q95) 闭式算出：",
        indent_left_cm=0.35,
    )
    add_omml_formula(doc, eqs["eq_gpd"])
    add_body(
        doc,
        "在 val_main 校验显示，准时和严重超时边界的 Brier 分数分别为 0.0476 和 0.0262，但同时也看出纯模型概率在 LSP_0007 上偏乐观（预测准时率 94.79%，实际 90.71%）。",
        indent_left_cm=0.35,
    )
    add_body(
        doc,
        "2. **经验率锚定 + 带单调约束的分桶数值优化（SLSQP）**：针对纯模型概率偏乐观的问题，我们以经验校准基线 T0 为起点，按单票尾长风险把大服务商（样本量 ≥ 10,000）等频分成 4 桶（小商退化为 1 桶），**用校准窗真实经验率定基准，只用分布模型估计施加桶偏移 Δ ∈ [−24, +36] 后的概率变化**：",
        indent_left_cm=0.35,
    )
    add_omml_formula(doc, eqs["eq_anchor"])
    add_body(
        doc,
        "用 SLSQP 最小化期望绝对误差、双单侧软罚分与桶间平滑项（η=0.05），同时约束高风险桶的偏移不低于低风险桶。",
        indent_left_cm=0.35,
    )
    add_body(
        doc,
        "3. **同窗安全线与新线回退规则**：生产端在 val_main 重拟合后，因差分近似有微小误差，LSP_0006 和 LSP_0007 在校准窗的严重超时率略超 3%（3.36%、3.03%）。加上保守的同窗安全线（要求准时率 ≥ 90.5%、严重超时率 ≤ 2.7%），只需给 LSP_0006 补 +8.25h、LSP_0007 补 +6.41h，校准窗内 8 家全部达标（图 2）。对新线切换设了两道规则：① 协变量 TV > 0.20 时豁免去偏扣减，并把 debias_scale 锁为 0；② 单元格支持度 n_cell < 200 时，仅用 sign_time < 09-21 的已签收数据建 4 级全市场物理路线 P97 先验，按 α = n_cell/(n_cell+50) 融合并加保护下界：",
        indent_left_cm=0.35,
    )
    add_omml_formula(doc, eqs["eq_cold"])
    add_body(
        doc,
        "在渠道遮蔽反事实压测（模拟 −15% 低估）中，严重超时率从 27.26% 降到 **3.37%**——风险显著缓解，但仍略高于 3% 红线。",
        indent_left_cm=0.35,
    )
    add_figure(
        doc,
        FIG_DIR / "fig2_v5_calibration_offsets.png",
        "图 2：(a) 生产端分桶数值优化均移与同窗经验安全线补足拆解；(b) 校准期（val_main 离线同窗拟合）安全线前后 8 家服务商达标情况。",
        width_cm=16.4,
    )

    # === Chapter 3 ===
    add_heading_1(doc, "三、跨期开发对照、实时回放与防泄漏复核")
    add_heading_2(doc, "3.1 双口径验证与各窗实际拟合规模")
    add_body(
        doc,
        "对齐测试集的 9 天支付窗，我们划分了三个无重叠 9 天验证窗：val_early（08-25~09-02，79.7 万单）、val_clean（09-03~09-11，89.9 万单；截止 09-03 可见训练标签 2,860,353 行，成熟筛选后实际拟合 **2,588,629 行**）和 val_main（09-12~09-20，90.4 万单；截止 09-12 可见训练标签 3,650,935 行，成熟筛选后实际拟合 **3,395,919 行**）。验证真值保留 100% 完整包裹（含慢件），训练与特征侧只见 sign_time < cutoff。",
    )
    add_callout(
        doc,
        "**两套验证口径严格拆开**：① **跨期开发验证**：在 val_clean 完整标签上拟合校准参数，冻结后到 val_main 用 tools/score.py 验分，用于统一标尺下比较方法，不等同于严格实时或隐藏测试分；② **严格实时删失回放**：起报时校准侧也只见当时已签收的较早 OOF 子集（例如 09-12 时 val_clean 有 74.49% 还没签收）。",
    )

    add_heading_2(doc, "3.2 12 月 3 日跨工具交叉复核：作废旧成绩、固化 19 项单测")
    add_body(
        doc,
        "开发初期本地分曾降到 93.65，但提交前我们停下来引入第二个 AI 工具（Codex）逐行复核主代码和特征管道，再由作者逐项核验修正（详见 report/f4_red_team_audit_20261203.md），查出 4 个隐蔽 P0 问题并**作废了全部旧成绩**：① 空间画像做随机 K 折导致跨时间偷看未来（改为按周向前滚动快照）；② 阶段统计用出库代理打包、清关代理放行，而原始数据存在 72,215 行打包晚于出库、537,578 行放行晚于清关（改为各阶段绑定各自完成时间 known_at）；③ 验证扫参与假真值检查（改为双窗签名冻结，只认官方 tools/score.py）；④ 早期包络校准多加了 24h。修复后写死了 19 项回归单测，核心断言是**篡改未来任意环节时间戳，202 维基础特征最大误差必须严格等于 0.0**。",
    )

    add_heading_2(doc, "3.3 同口径跨期开发对照与三项关键取舍")
    add_styled_table(
        doc,
        ["方法阶段", "核心做法", "ME (h)", "pen_on", "pen_sev", "标准 B", "严格 A", "最差服务商 (准时/严重超时)"],
        [
            ["历史 P90 静态基线", "五级分层历史剩余时效 P90 (sign_time < cutoff)", "48.81", "144.61", "185.06", "193.42", "**378.48**", "LSP_0008 (77.97%/14.49%)"],
            ["单族零泄漏校准", "交叉复核重构后单族模型 + 对偶校准起跑线", "85.39", "0.00", "12.51", "85.39", "**97.90**", "LSP_0007 (90.39%/5.50%)"],
            ["五族分布 + 经验校准", "11 点分位网格 + 5 异构族 + 经验锚定校准", "80.94", "0.00", "9.74", "80.94", "**90.68**", "LSP_0007 (90.71%/4.99%)"],
            ["分商融合 + GPD 分桶", "服务商 L2 收缩融合 + PCHIP-GPD + 4 桶 SLSQP", "73.68", "0.00", "10.13", "73.68", "**83.81**", "LSP_0007 (91.62%/4.68%)"],
            ["**子阶段特征 + 跨期多族**", "**四段子阶段先验 + 跨期 8 族融合 + 分桶校准**", "**72.38**", "**0.00**", "**8.75**", "**72.38**", "**81.13**", "LSP_0007 (91.53%/4.75%)"],
        ],
        col_widths_cm=[3.0, 4.5, 1.2, 1.2, 1.3, 1.2, 1.3, 3.7],
        font_size=7.9,
    )
    add_figure(
        doc,
        FIG_DIR / "fig3_milestone_waterfall.png",
        "图 3：(a) val_main 90.4 万完整真值上的跨期开发比较（非严格实时或隐藏测试成绩）；(b) 校准后各阶段局部放大（97.90 → 81.13，仍有 8.75 严重超时罚分）。",
        width_cm=16.4,
    )
    add_body(
        doc,
        "有 3 项对照和回滚直接改变了最终架构（全部 13 项回滚明细记录在 artifacts/experiments_log.csv）：",
    )
    add_body(
        doc,
        "1. **跨期融合的收益与实时窗取舍**：只用含子阶段特征的单代模型时，两个实时删失窗得分偏高（232.35 和 1074.98）；加入上一版保留的 3 组树模型做跨期融合后，跨期主开发分降到 **81.13**（优于上一版 83.81），两个实时窗也降到 164.72 和 345.86。但对照同窗同规则的上一版五族方案（双种子 134.98 / 331.86，单种子 126.75 / 274.72），**新方案在这两个实时窗上不及上一版**——这是主开发分与强删失窗之间的取舍，不是所有口径全面提升。",
        indent_left_cm=0.35,
    )
    add_body(
        doc,
        "2. **经验率锚定优于纯模型约束和动态重加权**：去掉经验率锚定改纯模型约束，主窗退化 +0.19~+0.74；NEX-CRC、Day-Block 动态线和在途超龄率 PID 在实时删失窗全线反弹（+12~+118），全部按门禁回滚。",
        indent_left_cm=0.35,
    )
    add_body(
        doc,
        "3. **剔除离散生存网络与二次后置风控调整**：24 区间离散生存网络因 720h 封顶在 LSP_0004 超长尾上 6 窗崩退 +1479.33；后置残差风控调整加到含子阶段特征的最终底座后退化 +0.84（81.13→81.97），全部剔除。",
        indent_left_cm=0.35,
    )

    # === Chapter 4 ===
    add_heading_1(doc, "四、复跑交付、业务价值与复现索引")
    add_heading_2(doc, "4.1 正式提交核验、离线口径说明与测试集承诺分布")
    add_callout(
        doc,
        "**最终提交的离线口径说明**：原始训练表共 5,267,074 行（含 9 月 21 日后至 11 月初签收的离线标签）。按赛题第六节规定（“测试预测可以使用全部训练数据”），最终 submissions/pred_f4.csv 采用离线提交口径：全量重训用剔除异常日 08-31 后的 **5,223,914 行**离线训练表（特征侧仍严格按单票 known_at < issue_time 且测试集 cutoff = 2026-09-21 截断）；生产分桶校准与同窗安全线用 val_main 全部 **904,093 条**离线全签收真值重拟合；冷启动先验只用 sign_time < 09-21 的已签收样本。这套生产校准属于利用全量离线训练数据的竞赛提交口径，**不能说在 9 月 21 日当天就能实时跑出来**。",
    )
    add_body(
        doc,
        "提交文件已通过 artifacts/v5_prod/submission_audit.json 全部 8+1 项核验：表头 pkg_no,pred_hours、911,415 行键序与测试集一致、无缺失、全部有限正数（93.09h ~ 1146.08h）、全部满足 pre_issue_hours < pred_hours < 2160.0 且无盲剪裁；除触发 TV 豁免的 LSP_0001 外，其余 7 家跨集均值漂移均小于 4.8%。下表为测试集预测承诺分布（非实际送达时长）：",
    )
    add_styled_table(
        doc,
        ["测试分组", "件数 N", "最终方案 (Mean / P50 / P90 / P97)", "上一版备份 (Mean / P90 / P97)", "相对上一版变化"],
        [
            ["**全测试集 ALL**", "911,415", "**249.89** / 235.49 / 329.02 / 448.69", "255.13 / 338.51 / 486.97", "均值 −5.24h，P97 −38.28h"],
            ["LSP_0006 (轻尾大盘)", "458,515", "**197.06** / 199.59 / 250.95 / 285.42", "202.24 / 267.24 / 309.18", "均值 −5.18h，P97 −23.76h"],
            ["LSP_0007 (重尾主力)", "156,860", "**263.47** / 251.80 / 324.85 / 371.84", "275.98 / 341.14 / 400.74", "均值 −12.51h，P97 −28.90h"],
            ["LSP_0001_chnl_51 (新跨国)", "8,386", "**355.38** / 351.33 / 368.07 / 406.90", "322.22 / 352.47 / 369.85", "均值 +33.16h，抬高新线安全裕度"],
            ["LSP_0001_chnl_0 (未知渠道)", "2,961", "**359.57** / 357.31 / 371.70 / 380.64", "305.34 / 327.03 / 340.93", "均值 +54.23h，缓解无历史渠道风险"],
        ],
        col_widths_cm=[3.4, 1.6, 4.6, 3.8, 4.0],
        font_size=8.2,
    )

    add_heading_2(doc, "4.2 业务价值、实施成本与延展方式")
    add_styled_table(
        doc,
        ["维度", "评估与落地说明"],
        [
            ["业务价值", "在 90.4 万单跨期开发验证中，准时罚分归零，严格总分较同口径静态 P90 基线（378.48）下降 78.6%，但 LSP_0007 仍有 4.75% 严重超时（罚分 8.75），全局均值绝对偏差 72.38h。冷启动规则延长了 2,444 单的承诺，折合全测试集平均增加约 10 分钟，实际履约改善待官方评测验证。"],
            ["实施成本", "526.7 万行数据用 Polars 分批流式处理，全量重训在单张 L4 GPU 上约 2 小时；日常推理与分桶查表无需 GPU（设计目标毫秒级，尚未在线上网关压测）。"],
            ["配置驱动延展", "数据路径、切分日期、计罚阈值（0.90/0.03/24.0）与核验门禁全部放在 configs/default.yaml 和 exp_v5_prod.yaml 里；换延展数据或调整业务门槛，只改 YAML 就能重跑并自动切换 GPU/CPU。"],
        ],
        col_widths_cm=[2.8, 14.6],
        font_size=8.4,
    )

    add_heading_2(doc, "附录：内部版本代号与复现索引（对应 experiments_log.csv 503 条记录）")
    add_styled_table(
        doc,
        ["正文方法名", "仓库内部代号", "关键代码 / 配置文件", "experiments_log.csv 定位"],
        [
            ["历史 P90 静态基线", "V0_hier_p90", "src/baseline.py", "早期基线行 (val_main A = 378.4793)"],
            ["单族零泄漏校准", "V9_lagrange_causal", "src/calibrate.py, tests/test_no_leakage.py", "交叉复核重构起跑线 (97.9018)"],
            ["五族分布 + 经验校准", "V3-2c + v10_emp", "configs/exp_v3_prod.yaml", "90.6837"],
            ["分商融合 + GPD 分桶校准", "V4-2a/2b/2d (b4_slsqp_emp_e050)", "src/v4_blend.py, v4_tail_dist.py, v4_decision.py", "第 433 行 (83.8107)、第 434 行 (同窗 83.3357)"],
            ["子阶段特征 + 跨期多族最终版", "V5-3b / V5-4 (8 树家族)", "src/v5_stage_aux.py, v5_models.py, exp_v5_prod.yaml, scripts/run_v5_s4_prod.py", "第 496 行 (81.1326)、第 502–503 行 (实时回放)、第 504 行 (生产晋升)"],
        ],
        col_widths_cm=[3.4, 3.8, 5.6, 4.6],
        font_size=8.0,
    )

    doc.save(str(OUT_REPORT_DOCX))
    print("Saved DOCX:", OUT_REPORT_DOCX)


def build_ai_record_docx() -> None:
    shutil.copyfile(AI_TEMPLATE_DOCX, OUT_AI_DOCX)
    doc = docx.Document(str(OUT_AI_DOCX))

    for sec in doc.sections:
        sec.top_margin = Cm(1.4)
        sec.bottom_margin = Cm(1.4)
        sec.left_margin = Cm(1.4)
        sec.right_margin = Cm(1.4)

    # Clean banner Table 0
    t0_cell = doc.tables[0].cell(0, 0)
    set_cell_margins(t0_cell, top=55, bottom=55, left=100, right=100)
    for p in t0_cell.paragraphs:
        if "如实记录" in p.text or "灰色小字" in p.text:
            p.text = "队伍：瘫坐眩晕看椅子爆炸 · 所选赛题：F4「包裹何时到？」 · 成员：1 人（肖圣鑫）"
            for r in p.runs:
                set_run_font(r, size_pt=8.4, color=RGBColor(0xCB, 0xD5, 0xE1))

    # Remove draft helper paragraphs & any forced internal page breaks so no half-empty pages appear
    for p in doc.paragraphs:
        for br in list(p._p.findall(".//" + qn("w:br"))):
            if br.get(qn("w:type")) == "page":
                br.getparent().remove(br)
        pPr = p._p.find(qn("w:pPr"))
        if pPr is not None:
            pbb = pPr.find(qn("w:pageBreakBefore"))
            if pbb is not None:
                pPr.remove(pbb)
        if "填写要点" in p.text or "不够写可以复制表格行" in p.text:
            p.text = ""
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
        else:
            p.paragraph_format.space_before = Pt(6.0)
            p.paragraph_format.space_after = Pt(2.5)

    # Table 1 (4x4 -> keep header + 2 rows, remove trailing empty row)
    t1 = doc.tables[1]
    if len(t1.rows) > 3:
        t1._tbl.remove(t1.rows[3]._tr)
    t1_rows = [
        ["Google Antigravity（AGY，主力）", "文献检索、526 万行流式特征与多族分位建模编码、分桶校准与核验脚本、Colab 远程调度及文档整理", "队长（单人参赛）", "官方商业包月订阅额度（无额外按量计费；Colab 算力另计）"],
        ["OpenAI Codex（交叉复核）", "作为第二个 AI 工具对主代码做防泄漏交叉复核与局部脚本重构", "队长（单人参赛）", "官方商业包月订阅额度（无额外按量计费）"],
    ]
    for ri, rdata in enumerate(t1_rows):
        for ci, val in enumerate(rdata):
            set_cell_text(t1.cell(ri + 1, ci), val, size_pt=8.2, line_spacing=1.18)

    # Table 2 (5x4): 分工概览
    t2 = doc.tables[2]
    t2_rows = [
        ["拆解非对称计罚规则、定下工程红线（原始数据只读、零未来泄漏、防乐观切分、零伪造指标）、定夺风控取舍", "梳理时效承诺与极值分布文献、写 526 万行只读体检与协变量漂移诊断脚本", "对照官方赛题与 tools/score.py 原公式逐项核对；复查 8 家分布与 TV 统计，拍板 LSP_0001 新线保护与去偏回滚"],
        ["定目录与 YAML 规范、审时间截断边界、把关每阶段准入门禁与算力启停", "写流式 Polars 特征、四段子阶段先验、滚动空间画像、多族分位训练、PCHIP-GPD 与 SLSQP 分桶校准代码", "坚持单变量变更；逐行看时间截断条件（known_at < issue_time 且 < cutoff）与目标加回；查 Git 差异"],
        ["引入第二个 AI 工具做防泄漏交叉复核、定跨期开发 + 实时删失回放双口径门禁、拍板作废旧成绩与回滚无增益尝试", "写 19 项防泄漏与校准边界回归单测、封装 tools/score.py 子进程评测、执行 8+1 提交核验", "正式分数只认子进程调 tools/score.py 的输出；核对 experiments_log.csv 台账与 pred_f4.csv 行数、键序及 SHA256"],
        ["定评委视角叙事顺序、核对全部数字与口径边界（拆开跨期开发、实时回放、离线样本内校准与测试集均值）", "按仓库真实产物画 3 张图、整理《作品说明单》、方案正文与《AI 协作记录》", "逐条对照 experiments_log.csv、calibration_params_prod_applied.json 与 submission_audit.json 核验每个数字"],
    ]
    for ri, rdata in enumerate(t2_rows):
        for ci, val in enumerate(rdata):
            set_cell_text(t2.cell(ri + 1, ci + 1), val, size_pt=8.0, line_spacing=1.16)

    # Table 3 (2x4): 成本与时间
    t3 = doc.tables[3]
    t3_row = [
        "约 60 小时（单人参赛，2026-12-01 至 12-09）",
        "个人商业包月订阅制额度（AGY 与 Codex 均在固定月费内，无按 Token 计费）；远端算力用 Google Colab Pro+ 按需消耗（High-RAM CPU 约 0.26 CU/hr，期末余额 133.08 CU）",
        "粗估节省约 **120–160 小时**（按单人手写 526 万行流式特征工程、多族训练融合、19 项单测与 8+1 核验脚本的常规工作量估算）",
        "重度训练与全量特征提取通过 google-colab-cli 在远端 L4 / T4 / High-RAM CPU 运行，验收后导出日志并停机止损",
    ]
    for ci, val in enumerate(t3_row):
        set_cell_text(t3.cell(1, ci), val, size_pt=8.0, line_spacing=1.16)

    # Table 4 (7x7): 协作记录 (6 nodes)
    t4 = doc.tables[4]
    t4_rows = [
        ["1", "12-01~02", "搭防截尾验证、基线与初版校准", "赛题资料包、tools/score.py 与工程红线规范（AGENTS.md）", "产出流式预处理、历史 P90 基线（378.48）及初版多族校准（本地分一度降到 93.65）", "修改后采纳（后续作废）", "降分太快引起警惕，触发次日跨工具交叉复核"],
        ["2", "12-03", "**核心转折：第二个 AI 工具交叉复核，排查时间穿越**", "暂停冲分，用 Codex 逐行复核主代码特征可见性、验证选型与提交检查脚本", "定位 4 项 P0 缺陷；作者核验重构按周滚动快照与分环节完成时间截断，固化零泄漏单测", "**采纳并作废旧分**", "拍板作废 93.65 等复核前结果，建立零泄漏起跑线（97.90）"],
        ["3", "12-04", "多族分布升级 + 测试集协变量扫描", "升级多族条件分布，并对 8 家服务商做 val_main→test 协变量漂移与尾部诊断", "跨期分降到 90.68；TV 扫描首次发现 **LSP_0001 测试集 55.75% 新航线切换**与 11 倍 GPD 尾指数差", "采纳", "锁定分服务商解耦校准与冷启动新线回退保护两个方向"],
        ["4", "12-05", "决策层升级与多窗受控消融", "强制单变量变更，所有候选跨双种子×3 窗由 tools/score.py 统一裁决", "实现分商 L2 融合、PCHIP-GPD、经验锚定 4 桶 SLSQP（83.81）与新线保护；测试 8 项文献升级", "部分采纳、其余弃用", "8 项前沿升级全部回滚；低自由度经验锚定远稳于复杂动态重加权"],
        ["5", "12-06~08", "四段子阶段先验、跨期融合与离线重训", "按时间截断抽四段先验并做跨期 8 族融合，按赛题允许的全量离线数据重训并做 8+1 核验", "跨期开发分降到 **81.13**（标准版 72.38），两实时窗 164.72/345.86（稳于单代新模型，但如实记录不及上一版 134.98/331.86）；过 8+1 核验", "采纳并锁定提交", "测试集预测均值 249.89h，冷启动延长 2,444 单（折合全体平均约 +10 分钟）"],
        ["6", "12-08~09", "评委视角重构文档、核验口径与配图", "去掉版本号流水账，按业务主线与四大评审理念重构报告，核验离线校准队列并配图", "按官方模板生成方案与协作记录，画 3 张 300 DPI 图、换 Word 原生公式，修正三处易歧义术语", "修改后采纳", "所有数字与实验台账、JSON 参数及核验报告逐项一致"],
    ]
    for ri, rdata in enumerate(t4_rows):
        for ci, val in enumerate(rdata):
            set_cell_text(t4.cell(ri + 1, ci), val, size_pt=7.5, line_spacing=1.12)

    # Table 5 (4x6 -> add 3 rows for 6 items): 纠错记录
    t5 = doc.tables[5]
    while len(t5.rows) < 7:
        t5.add_row()
    t5_rows = [
        ["1", "空间画像隐性时间穿越：初版按总截止过滤后做随机 K 折，训练行看到决策后才签收的包裹；测试截止误设 None", "12 月 3 日引入第二个 AI 工具（Codex）逐行复核时间过滤逻辑时发现", "作者核验重构为按周向前滚动快照，测试集锁定 cutoff=09-21，**拍板作废全部旧成绩**", "把“篡改未来任意环节时间戳，202 维基础特征最大误差 == 0.0”写进必跑单测", "1, 2"],
        ["2", "阶段代理时钟错位：用出库代理打包、清关代理放行，忽略数万至数十万条原始记录倒挂", "交叉复核直接扫描 526 万行时间戳顺序，发现 72,215 行打包晚于出库、537,578 行放行晚于清关", "为每个阶段字段绑定各自实际完成时间 known_at，严格执行 known_at < issue_time 且 < cutoff", "新增跨阶段独立时钟篡改单测，覆盖 pack_time / fully_released_time 越界", "1, 2"],
        ["3", "包络校准 +24h 错位与假真值检查：早期校准多承诺 24h；提交检查脚本曾用 pred−20 造假真值", "交叉复核手推公式发现两代得分重合，并追查异常 A=20.0 日志来源", "修正公式为精确整数覆盖计数；删掉假真值逻辑，强制只认 val_main 真实真值", "建 calibration_params_prod_applied.json 完整指纹签名绑定配置与代码哈希", "1, 2"],
        ["4", "把 LSP_0001 新线换量误判为右删失并施加 −9.12h 扣减，加剧新渠道低估风险", "人工要求对 8 家做 val_main→test 协变量 TV 扫描，发现 LSP_0001 有 55.75% 切到新航线", "加 TV>0.20 豁免门禁，历史回放证实扣减损益后锁死 debias_scale=0.0，上线新线保护", "任何生产后处理规则必须先过历史真值回放并查目标窗协变量 TV 偏移", "3, 4"],
        ["5", "文献前沿升级在实时删失窗反噬：NEX-CRC、Day-Block、纯模型约束、离散生存网络、TabM AdaQR 跨窗退化", "强制跑齐跨期开发 + 双实时删失窗共 6 窗官方评分，暴露跨窗不稳定", "改用校准窗经验率锚定（6 窗均优于对照）；把上述复杂升级全部回滚", "固化“单变量 + 多窗删失防反弹”门禁，不拿单窗或单模 Pinball 当晋级依据", "4"],
        ["6", "风险调整初版覆盖锚点 + 文稿口径夸大：初版用绝对平移覆盖锚点；初稿混用“因果特征/凸优化/测试集 ME”", "实时护栏回放定位到 v5_risk_reshape.py；终审跨模型逐句挑刺发现术语与口径瑕疵", "改为相对增量并补零干预单测（后因无净增益整体剔除）；文稿修正三处术语并拆清四套口径", "二阶段修正模块必须过零干预恒等性单测；交付前独立核对口径边界", "5, 6"],
    ]
    for ri, rdata in enumerate(t5_rows):
        for ci, val in enumerate(rdata):
            set_cell_text(t5.cell(ri + 1, ci), val, size_pt=7.5, line_spacing=1.12)

    # Table 6 (3x2): 小结
    t6 = doc.tables[6]
    t6_vals = [
        "① 工程落地快：单人约 60 小时内完成了 526 万行流式聚合、多族分位训练、低内存适配与 19 项单测；② 原型验证与交叉复核：既能快速把 GPD 尾拼接、分桶 SLSQP 校准落成代码，也能用第二个 AI 工具逐行查主代码，很快暴露隐蔽的时间穿越和公式错误。",
        "① 隐蔽时序泄漏：AI 在多表关联和 OOF 构造里很容易写出“不报错但看到未来”的代码，必须由人定红线、做交叉复核并拍板作废旧成绩；② 偏爱复杂方法与单窗指标：AI 倾向保留复杂动态重加权或网络改动，必须由人守住多窗删失门禁和无增益即回滚；③ 业务排雷与结论克制：发现 LSP_0001 新线切换、如实并列实时窗取舍以及写清“未完全消除”，都离不开人工判断。",
        "① 第 1 天就把跨工具防泄漏复核和单测立好，先写“篡改未来时间戳零响应”测试再写特征；② 更早落盘标准 OOF 缓存，把底层训练和上层校准拆开，在本地 CPU 高频调决策层；③ 动笔前先按评委问题搭框架，直接围绕业务矛盾、方法依据、同口径证据和风险边界写，减少后期大改。",
    ]
    for ri, val in enumerate(t6_vals):
        set_cell_text(t6.cell(ri, 1), val, size_pt=8.1, line_spacing=1.18)

    # Clean table styling: cantSplit, repeat headers on Tables 1..5, uniform padding
    for ti in range(1, 7):
        tbl = doc.tables[ti]
        for ri, row in enumerate(tbl.rows):
            trPr = row._tr.get_or_add_trPr()
            trPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
            if ri == 0 and ti <= 5:
                trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
                for c in row.cells:
                    for hp in c.paragraphs:
                        hp.paragraph_format.keep_with_next = True
            for cell in row.cells:
                set_cell_margins(cell, top=36, bottom=36, left=60, right=60)

    doc.save(str(OUT_AI_DOCX))
    print("Saved AI DOCX (official template):", OUT_AI_DOCX)


def export_pdfs_via_word() -> None:
    import win32com.client  # type: ignore

    word = win32com.client.DispatchEx("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    try:
        for src_docx, dst_pdf in ((OUT_REPORT_DOCX, OUT_REPORT_PDF), (OUT_AI_DOCX, OUT_AI_PDF)):
            doc = word.Documents.Open(str(src_docx.resolve()), ReadOnly=True)
            doc.SaveAs(str(dst_pdf.resolve()), FileFormat=17)
            doc.Close(False)
            print("Exported PDF:", dst_pdf)
    finally:
        word.Quit()


if __name__ == "__main__":
    eqs = render_all_equations()
    build_main_report_docx(eqs)
    build_ai_record_docx()
    export_pdfs_via_word()
