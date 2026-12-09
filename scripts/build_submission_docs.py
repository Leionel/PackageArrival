"""Build submission-ready DOCX and PDF files with publication-grade LaTeX formulas."""
from __future__ import annotations

import shutil
import subprocess
import tempfile
import zipfile
from copy import deepcopy
from pathlib import Path

import docx
from lxml import etree
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_DOCX = ROOT / "作品说明单模板.docx"
REPORT_DIR = ROOT / "report"
FIG_DIR = REPORT_DIR / "figures"

OUT_REPORT_DOCX = REPORT_DIR / "F4_方案文档_万卷siu.docx"
OUT_REPORT_PDF = REPORT_DIR / "F4_方案文档_万卷siu.pdf"
OUT_AI_DOCX = REPORT_DIR / "F4_AI协作记录_万卷siu.docx"
OUT_AI_PDF = REPORT_DIR / "F4_AI协作记录_万卷siu.pdf"

NAVY = RGBColor(0x1B, 0x36, 0x5D)
DARK = RGBColor(0x1E, 0x29, 0x3B)
MUTED = RGBColor(0x47, 0x55, 0x69)
FONT_ZH = "Microsoft YaHei"
MATH_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"


def compile_omml_equations(eq_latex: dict[str, str]) -> dict[str, etree._Element]:
    """Convert LaTeX equations to native Word OMML (<m:oMathPara>) nodes via pandoc."""
    keys = list(eq_latex.keys())
    md_lines = []
    for k in keys:
        md_lines.append(f"$$\n{eq_latex[k]}\n$$\n")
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


def add_omml_formula(doc: docx.Document, omath_para: etree._Element) -> None:
    """Insert a native Word OMML equation paragraph with subtle academic shading."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(3.0)
    p.paragraph_format.space_after = Pt(3.5)
    pPr = p._p.get_or_add_pPr()
    pPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="F8FAFC"/>'))
    p._p.append(deepcopy(omath_para))


def set_run_font(run, size_pt: float = 9.0, bold: bool = False, color: RGBColor = DARK, italic: bool = False) -> None:
    run.font.name = FONT_ZH
    run._element.rPr.rFonts.set(qn("w:eastAsia"), FONT_ZH)
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = color


def set_cell_text(
    cell,
    text: str,
    size_pt: float = 8.2,
    bold: bool = False,
    color: RGBColor = DARK,
    align=WD_ALIGN_PARAGRAPH.LEFT,
    space_after: float = 1.0,
    line_spacing: float = 1.08,
) -> None:
    cell.text = ""
    lines = text.split("\n")
    for idx, line in enumerate(lines):
        p = cell.paragraphs[0] if idx == 0 else cell.add_paragraph()
        p.alignment = align
        p.paragraph_format.space_before = Pt(0.2)
        p.paragraph_format.space_after = Pt(space_after if idx < len(lines) - 1 else 0.2)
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


def set_cell_margins(cell, top=40, bottom=40, left=75, right=75) -> None:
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
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="1B365D"/>'
        f'<w:bottom w:val="single" w:sz="6" w:space="0" w:color="1B365D"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def add_heading_1(doc: docx.Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8.5)
    p.paragraph_format.space_after = Pt(3.0)
    p.paragraph_format.keep_with_next = True
    pPr = p._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="8" w:space="2" w:color="1B365D"/></w:pBdr>'
    )
    pPr.append(pBdr)
    r = p.add_run(text)
    set_run_font(r, size_pt=11.8, bold=True, color=NAVY)


def add_heading_2(doc: docx.Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(6.0)
    p.paragraph_format.space_after = Pt(2.0)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    set_run_font(r, size_pt=10.0, bold=True, color=NAVY)


def add_body(doc: docx.Document, text: str, space_after: float = 2.8, indent_left_cm: float = 0.0) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.16
    if indent_left_cm > 0:
        p.paragraph_format.left_indent = Cm(indent_left_cm)
    parts = text.split("**")
    for idx, part in enumerate(parts):
        if not part:
            continue
        r = p.add_run(part)
        set_run_font(r, size_pt=8.9, bold=(idx % 2 == 1), color=DARK)


def add_formula_img(doc: docx.Document, img_path: Path, width_cm: float = 13.8) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(2.5)
    p.paragraph_format.space_after = Pt(3.5)
    run = p.add_run()
    run.add_picture(str(img_path), width=Cm(width_cm))


def add_styled_table(
    doc: docx.Document,
    headers: list[str],
    rows: list[list[str]],
    col_widths_cm: list[float] | None = None,
    font_size: float = 7.8,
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
        set_cell_margins(cell, top=48, bottom=48, left=65, right=65)
        set_cell_text(cell, h, size_pt=font_size, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))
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
            set_cell_margins(cell, top=36, bottom=36, left=65, right=65)
            set_cell_text(cell, val, size_pt=font_size, color=DARK)
            if col_widths_cm:
                cell.width = Cm(col_widths_cm[ci])

    p_sp = doc.add_paragraph()
    p_sp.paragraph_format.space_before = Pt(0)
    p_sp.paragraph_format.space_after = Pt(1.5)


def add_figure(doc: docx.Document, img_path: Path, caption: str, width_cm: float = 15.8) -> None:
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(2.5)
    p_img.paragraph_format.space_after = Pt(1.5)
    p_img.paragraph_format.keep_with_next = True
    run = p_img.add_run()
    run.add_picture(str(img_path), width=Cm(width_cm))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(3.5)
    r = p_cap.add_run(caption)
    set_run_font(r, size_pt=7.9, italic=True, color=MUTED)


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

    # Compact margins so official cover sheet fits strictly on Pages 1-2
    for sec in doc.sections:
        sec.top_margin = Cm(1.05)
        sec.bottom_margin = Cm(1.05)
        sec.left_margin = Cm(1.45)
        sec.right_margin = Cm(1.45)

    # Clean banner Table 0
    t0_cell = doc.tables[0].cell(0, 0)
    set_cell_margins(t0_cell, top=55, bottom=55, left=100, right=100)
    for p in t0_cell.paragraphs:
        if "灰色小字是填写提示" in p.text:
            p.text = "放在方案报告 PDF 的第 1—2 页。万卷siu · F4「包裹何时到？」"
            for r in p.runs:
                set_run_font(r, size_pt=7.8, color=RGBColor(0xCB, 0xD5, 0xE1))

    # Remove template internal breaks & tighten section header spacing on Pages 1-2
    for p in doc.paragraphs:
        p.paragraph_format.space_before = Pt(2.2)
        p.paragraph_format.space_after = Pt(1.0)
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

    # Tighten cell padding on template tables 1..9
    for ti in range(1, 10):
        tbl = doc.tables[ti]
        for row in tbl.rows:
            row._tr.get_or_add_trPr().append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
            for cell in row.cells:
                set_cell_margins(cell, top=18, bottom=18, left=55, right=55)

    # Force Page 2 to start cleanly at 06 (01-05 on Page 1, 06-09 on Page 2)
    doc.paragraphs[7].paragraph_format.page_break_before = True

    # --- Fill Official Template Tables 1..9 ---
    t1 = doc.tables[1]
    set_cell_text(t1.cell(0, 1), "万卷siu", size_pt=8.0, bold=True)
    set_cell_text(t1.cell(0, 3), "F4 包裹何时到？（跨境包裹送达时效承诺）", size_pt=8.0)
    set_cell_text(t1.cell(1, 1), "1 人（单人参赛）", size_pt=8.0)
    set_cell_text(
        t1.cell(2, 1),
        "肖圣鑫（队长/唯一成员）：业务与指标拆解、无未来泄漏特征与多族条件分布建模、分商分布校准与冷启动保护、跨工具交叉复核、算力调度及方案撰写。",
        size_pt=7.7,
    )

    set_cell_text(
        doc.tables[2].cell(0, 0),
        "在订单入仓时，先估计包裹还要走多久，再按物流服务商的准时和严重超时风险，给出可兑现的送达承诺。",
        size_pt=8.0,
    )

    set_cell_text(
        doc.tables[3].cell(0, 0),
        "1. **报 P90 守不住 3% 严重超时**：严格版同时约束各商 ≥90% 准时与 ≤3% 晚到一天以上（y−T>24h）。跨境物流呈强右偏重尾（多商 P97−P90 达 50~144h），直接报 P90 严重超时率达 7%~15%，卡住重尾下界的往往是 3% 严重超时线。\n"
        "2. **等权计罚放大短板与新线风险**：8 家件量悬殊（LSP_0006 占 50.31%，LSP_0008 仅 0.43%），但每商违约 1pp 均罚 5h。占比 0.43% 的 LSP_0008 全体多给 24h 仅增全测试集平均承诺约 0.10h（不等同 ME+0.10h）；且 LSP_0001 测试集 55.75% 切换至几乎无已签收标签的新航线。\n"
        "3. **防乐观与防穿越**：训练集含 9 月 21 日后签收包裹，且 43 环节存在数万至数十万条记录倒挂，本地验证须按实际可见时间严格截断。",
        size_pt=7.4, space_after=0.5, line_spacing=1.04,
    )

    set_cell_text(
        doc.tables[4].cell(0, 0),
        "主线：**先预测包裹还要走多久（条件分布），再按服务商决定承诺多久（分商校准 + 新线保护）**：\n"
        "1. **截断历史特征与多族分布**：对 3.3 GB/527 万行采用 Polars 流式分批处理，预测剩余时效再加回已知滞留；从 43 列提炼仓内、头程、清关、尾程统计（按各自完成时间 known_at < issue_time & < cutoff 截断），结合省-市-邮编三层平滑与四段子阶段先验；p_obs≥0.96 筛选成熟样本，8 组异构树模型输出均值+11 点非交叉分位网格，并用服务商 L2 收缩融合解耦轻/重尾权重。\n"
        "2. **右尾拼接与分桶数值校准**：PCHIP+GPD 拼接极值右尾；以校准窗真实经验率为锚点，仅用分布模型估计偏移差分，按风险划 4 桶（小商 1 桶），用 SLSQP 求带单调与平滑约束的偏移；生产叠加保守经验安全线（r_g≥90.5%, s_g≤2.7%），对 TV>0.20 豁免扣减并对低支持度新线按全市场同物理路线 P97 设保护下界。AI 辅助编码/审计脚本/文档，红线与回滚由人工把关。",
        size_pt=7.3, space_after=0.5, line_spacing=1.04,
    )

    t5 = doc.tables[5]
    t5_rows = [
        [
            "**跨期开发验证（严格版 A）**\nval_clean 完整校准→val_main 冻结",
            "378.48 (历史P90)\n97.90 (零泄漏单族)\n83.81 (上一版五族)",
            "**81.13**\n(标准版 B=72.38)",
            "904,093 条 val_main 完整真值，tools/score.py：ME=72.38, pen_on=0, pen_sev=8.75（最差 LSP_0007 严重超时 4.75%）；非实时/隐藏测试分",
        ],
        [
            "**严格实时删失回放**\n校准侧仅见当时已签收子集",
            "单代新模型: 232.35/1074.98\n上一版(双种): 134.98/331.86\n(单种: 126.75/274.72)",
            "**164.72** (<09-12)\n**345.86** (<09-03)",
            "稳于单代新模型，但两实时删失窗**不及上一版**；属主开发分与强删失窗之间的取舍（第 3.3 节；台账 502–503 行）",
        ],
        [
            "**生产同窗校准（离线样本内）**\nval_main 离线全真值+安全线",
            "上一版同窗: 8/8 达标",
            "**8/8 达标**\n(离线样本内)",
            "r_g∈[94.5%,98.1%], s_g∈[1.1%,2.7%]；用 val_main 904,093 条离线全签收真值（赛题允许测试用全量数据），非 09-21 实时可得",
        ],
        [
            "**正式测试集预测分布**\ntest_202609 (911,415 单)",
            "上一版均值: 255.13h\n新线 51/0: 322.2/305.3h",
            "承诺均值 **249.89h**\n新线 **355.4/359.6h**",
            "仅为**预测承诺均值**（非实际送达时长）；冷启动延长 2,444 单，折合全体约 +10 分钟；通过 8+1 提交核验（第 4.1 节）",
        ],
    ]
    for ri, rdata in enumerate(t5_rows):
        for ci, val in enumerate(rdata):
            set_cell_text(t5.cell(ri + 1, ci), val, size_pt=6.8, space_after=0.3, line_spacing=1.03)

    t6 = doc.tables[6]
    set_cell_text(
        t6.cell(0, 1),
        "Python 3.13（Windows 11 / Linux x86_64 实测通过）；锁版本依赖见 requirements.txt（polars 1.35.2、xgboost 3.4.1、catboost 1.2.10、lightgbm 4.6.0、torch≥2.4、scipy 1.16.3）；支持 CUDA GPU 与纯 CPU 自动降级。",
        size_pt=7.6,
    )
    set_cell_text(
        t6.cell(1, 1),
        "1) pip install -r requirements.txt  2) 19 项防泄漏与边界单测：python -m unittest discover -s tests -p \"test_*.py\"\n"
        "3) 全量重训、校准与 8+1 核验（种子 2026/2027，L4 GPU 约 2h）：python scripts/run_v5_s4_prod.py --config configs/default.yaml\n"
        "4) 晋升复验：python scripts/promote_v5_to_prod.py --promote --run-tests；评分统一调用 tools/score.py",
        size_pt=7.5,
    )
    set_cell_text(
        t6.cell(2, 1),
        "预测文件：submissions/pred_f4.csv（911,415 行，SHA256 23bee8f7...47ca9fb）；配置：configs/default.yaml、exp_v5_prod.yaml；台账：artifacts/experiments_log.csv；代码仓库：https://github.com/Leionel/PackageArrival（不含原始数据与权重）",
        size_pt=7.5,
    )
    set_cell_text(
        t6.cell(3, 1),
        "全量重训建议 24 GB VRAM GPU（如 Colab L4）；推理与核验在 52 GiB RAM CPU 上约 18.6 分钟；纯本地官方数据离线复现，无外部数据。",
        size_pt=7.6,
    )

    set_cell_text(
        doc.tables[7].cell(0, 0),
        "• **业务洞察（第一章）**：揭示“报 P90 守不住 3% 严重超时”、等权计罚对小商的放大效应，以及 LSP_0001 测试集 55.75% 新线切换。\n"
        "• **方案与创新（第二章）**：非现成模型堆叠，而是“截断历史与分段分布 → 分商收缩融合 → 经验锚定分桶数值校准 → 新线回退保护”闭环。\n"
        "• **有效性证据（第三章）**：引入第二个 AI 工具交叉复核，作者修正 4 项 P0 缺陷、作废旧分并固化 19 项单测；跨期开发 378.48→81.13（准时罚分归零，严重超时显著缓解但未消除），如实并列实时回放取舍并回滚 13 项无增益尝试。\n"
        "• **价值与边界（第四章 & 08）**：说明均值偏差 72.38h 与冷启动约 +10 分钟影响、YAML 延展路径及离线校准口径；可追问：后置风险调整在强子阶段特征底座上略退（81.13→81.97）的归因，以及上线后日度签收在线校准。",
        size_pt=7.5, space_after=0.5, line_spacing=1.06,
    )

    set_cell_text(
        doc.tables[8].cell(0, 0),
        "1. **跨周突发干线/清关拥堵**：跨期验证 LSP_0007 仍有 8.75 严重超时罚分（4.75%）；生产安全线收紧至 2.70% 增加了缓冲，但面对超历史极值停摆仍有穿线风险。\n"
        "2. **冷启动新线缺线上标签**：LSP_0001 新线在 09-21 前缺已签收样本；遮蔽反事实压测（模拟 −15% 低估）将严重超时从 27.26% 压至 3.37%（显著缓解，但仍略高于 3%）。\n"
        "3. **离线口径与保守去偏**：生产校准使用赛题允许的全量离线训练数据（非 09-21 当天实时可得），且关闭右删失扣减（debias_scale=0.0），在平稳期可能略增平均承诺。",
        size_pt=7.5, space_after=0.5, line_spacing=1.06,
    )

    t9 = doc.tables[9]
    while len(t9.rows) < 6:
        t9.add_row()
    t9_rows = [
        ["Google Antigravity（AGY，主力）", "文献检索、特征与多族建模编码、校准与审计脚本、Colab 调度及文档整理", "商业包月订阅 / 官方客户端"],
        ["OpenAI Codex（辅助）", "跨工具防泄漏代码交叉复核与局部脚本重构", "商业包月订阅 / 官方客户端"],
        ["Polars / PyArrow / NumPy / Pandas / SciPy / Scikit-learn", "526 万行流式特征聚合、Parquet 存储、GPD 拟合与 SLSQP 数值优化", "MIT / Apache-2.0 / BSD-3-Clause"],
        ["XGBoost / CatBoost / LightGBM / PyTorch", "多家族异构分位/均值/残差模型训练", "Apache-2.0 / MIT / BSD"],
        ["外部数据", "无（仅使用官方 train_202608_0920.csv 与 test_202609.csv）", "官方赛题资料包"],
    ]
    for ri, rdata in enumerate(t9_rows):
        for ci, val in enumerate(rdata):
            cell = t9.cell(ri + 1, ci)
            set_cell_margins(cell, top=18, bottom=18, left=55, right=55)
            set_cell_text(cell, val, size_pt=7.3, space_after=0.3, line_spacing=1.04)

    # --- Page Break before Main Report (Starts strictly on Page 3) ---
    doc.add_page_break()

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(2)
    p_title.paragraph_format.space_after = Pt(5)
    r_t = p_title.add_run("2026 AI 创新挑战赛·全球智能履约赛道：F4「包裹何时到？」方案报告")
    set_run_font(r_t, size_pt=13.5, bold=True, color=NAVY)

    # === Chapter 1 ===
    add_heading_1(doc, "一、为什么报历史 P90 不够：业务约束与数据实证")
    add_heading_2(doc, "1.1 目标函数的非对称结构与业务含义")
    add_body(
        doc,
        "本任务要求在订单刚流入仓库、仓内尚未作业的决策时点（issue_time），仅用支付前的 21 维包裹属性与时间戳，为测试集 911,415 个发往美国的跨境包裹输出唯一承诺时效 T（从支付到签收的总小时数）。严格版排序指标为：",
    )
    add_omml_formula(doc, eqs["eq_metric"])
    add_body(
        doc,
        "其中 r_g 表示服务商 g 的准时率（实际时效 ≤ 承诺时效占比），s_g 表示严重超时占比（实际时效超出承诺 24 小时以上）。三项直接对应官网业务场景的三重约束：每家服务商守住 90% 准时率底线；控制“晚到一天以上”带来的客诉与赔付；主指标 ME 约束整体承诺贴近实际、不系统性虚高，避免承诺过慢损失下单意愿。边际分析揭示两个决定方案结构的事实：",
    )
    add_body(
        doc,
        "1. **两种风险并不同步——报 P90 守不住 3% 严重超时**：跨境物流呈强右偏重尾，多商 P97 与 P90 差值达 50~144h，远大于 24h。直接报条件 P90 时，严重超时率高达 7%~15%。实测同口径静态历史 P90 基线在 val_main 上得分高达 **378.48**（准时罚分 144.61、严重超时罚分 185.06）。",
        indent_left_cm=0.3,
    )
    add_body(
        doc,
        "2. **按服务商等权计罚对小商极度敏感**：最大服务商 LSP_0006 占测试集 **50.31%**，而 LSP_0008 / LSP_0005 / LSP_0001 仅占 **0.43% / 0.74% / 2.23%**，但每家违约 1 个百分点均罚 5h。以占比 0.43% 的 LSP_0008 为例，全体多给 24h，全测试集平均承诺仅增约 **0.10h**（注意不等于 ME 增加 0.10h），而严重超时穿线 1pp 即罚 5.0h——任何一家小商穿线都可能抵消在大盘省下的全部承诺时长。",
        indent_left_cm=0.3,
    )

    add_heading_2(doc, "1.2 全量 526.7 万行数据的三项关键发现")
    add_body(
        doc,
        "对原始训练集 train_202608_0920.csv（5,267,074 行，支付窗 08-01~09-20，最晚签收 11-05）与测试集 test_202609.csv（911,415 行，09-21~09-29）做只读诊断，三项发现直接塑造了方案设计：",
    )
    add_body(
        doc,
        "• **发现 1：物理边界清晰，8 家服务商尾部形态分化悬殊。** 决策前已耗时 pre_issue_hours = issue_time − pay_time 零倒挂（均值 7.47h，最大 700.83h），剩余时效最小值 10.66h > 0，天然适合拆为“已知滞留 + 待预测剩余时长”。超 P90 尾部 GPD 拟合显示，8 家服务商尾指数 ξ 跨度达 **11 倍**（表 1、图 1a）：LSP_0006 接近轻尾（ξ=0.034）是压缩承诺主力，LSP_0007/0003/0004 为强重尾，须单独防护。",
    )
    add_styled_table(
        doc,
        ["服务商", "测试集件数(占比)", "训练 均值/P90/P97 (h)", "日间过离散", "GPD 尾指数 ξ / 尺度 σ", "业务与决策定位"],
        [
            ["LSP_0006", "458,515 (50.31%)", "155.4 / 233.1 / 284.2", "**25.5×**", "**+0.034** / 42.4", "近轻尾大盘，压缩承诺主力"],
            ["LSP_0002", "160,892 (17.65%)", "197.8 / 282.2 / 355.1", "8.2×", "+0.258 / 48.5", "强重尾，稳健防护"],
            ["LSP_0007", "156,860 (17.21%)", "171.1 / 243.9 / 308.4", "**15.9×**", "**+0.264** / 46.0", "强重尾 + 跨周恶化主罚分源"],
            ["LSP_0003", "79,433 (8.72%)", "212.0 / 282.9 / 346.2", "10.2×", "**+0.370** / 29.0", "极强重尾"],
            ["LSP_0004", "24,656 (2.71%)", "240.9 / 379.6 / **524.0**", "4.9×", "+0.211 / **131.2**", "超宽尺慢尾，右删失重灾区"],
            ["LSP_0001", "**20,353 (2.23%)**", "129.4 / 214.0 / 281.1", "4.5×", "+0.114 / 56.4", "**测试集 55.75% 新航线切换**"],
            ["LSP_0005", "6,776 (0.74%)", "176.1 / 218.1 / 265.8", "5.0×", "+0.158 / 31.7", "低离散小服务商"],
            ["LSP_0008", "3,930 (0.43%)", "156.0 / 232.1 / 299.2", "10.0×", "+0.127 / 50.1", "高日波动小商(日 SD 2.83%)"],
        ],
        col_widths_cm=[2.0, 2.8, 3.2, 1.8, 2.8, 4.2],
        font_size=7.6,
    )
    add_body(
        doc,
        "• **发现 2：跨周尾部恶化集中于 LSP_0007。** 以 val_clean P97 为固定阈值追踪 val_main 长件率，LSP_0007 从 3.00% 升至 **5.15%**（慢渠道 CH_0069 占比由 3.09% 升至 12.09%，且组内头程干线与尾程派送 P97 同步拉长 27~38h），而 LSP_0006 稳中略快（3.00%→2.84%）。",
    )
    add_body(
        doc,
        "• **发现 3：LSP_0001 在测试集发生 55.75% 新航线冷启动切换。** 协变量总变差距离（TV）扫描显示，其余 7 家新渠道占比仅 0.00%~0.35%，唯独 LSP_0001 件量放大 2.55×，渠道/方式 TV 达 **55.51%**：除旧业务 chnl=226（44.25%）外，新增跨国线 chnl=51（41.20%）与未知渠道 chnl=0（14.55%，训练集 0 单）。其中 chnl=51 在原始训练集 09-17~20 仅出现 19 单（09-21 当天尚无合法已签收记录，仅在离线全签收后事后统计得均值 274.2h / P97 324.4h；该事后统计**并非测试标签**，仅用于离线诊断，未参与任何测试集选型或调参）。",
    )
    add_figure(
        doc,
        FIG_DIR / "fig1_carrier_tail_and_coldstart.png",
        "图 1：(a) 8 家服务商测试集件量占比与超 P90 GPD 尾指数 ξ；(b) 早期多族、上一版与最终方案在常规大盘与 LSP_0001 新线上的测试集预测承诺均值对比。",
        width_cm=16.0,
    )

    # === Chapter 2 ===
    add_heading_1(doc, "二、从到货分布到分商承诺：特征、建模与校准设计")
    add_heading_2(doc, "2.1 按决策时点严格截断的历史特征与四段子阶段先验")
    add_body(
        doc,
        "所有主干模型统一预测剩余时效（实际总时效减去已知滞留时长），推理后加回已知滞留时长并裁至物理边界 [pre_issue_hours + 1.0, 2160.0)。面向 3.3 GB 数据采用 Polars 流式分批处理，围绕 23 个决策前字段与 43 个历史环节构造三类无未来泄漏特征：",
    )
    add_body(
        doc,
        "1. **202 维基础历史与负载特征**：涵盖物理与周期属性（未知新类别统一映射 <UNK>）、严格早于 issue_time 的分仓/分商 6h~7d 流入负载、按 sign_time < issue_time & < cutoff 截断的多粒度全链路分位，以及 43 列拆分出的**仓内、头程、清关、尾程**四阶段历史分位（**各阶段独立绑定自身实际完成时间 known_at < issue_time & < cutoff**，让上游短滞后环节提前预警拥堵）。",
        indent_left_cm=0.3,
    )
    add_body(
        doc,
        "2. **按周前向滚动的零日期指纹空间画像（应对未见新渠道与新区域）**：剔除绝对日期指纹防过拟合时间切片，按周滚动刷新物理路由父先验（lgs × stk_cate × mode × op_type）与省→市→邮编三层嵌套经验贝叶斯平滑，使未见新渠道、新区域优先向同物理路线与上级地理先验回退。",
        indent_left_cm=0.3,
    )
    add_body(
        doc,
        "3. **10 维四段子阶段历史预测先验**：分别对仓内出库、头程干线、尾程转运、末端派送四个子阶段，按周块严格满足 clock < b_k & issue < b_k 做时间扩展拟合，输出各段均值、P90、分段 P90 之和及尾程风险占比。单变量消融（同一 xgb 主干）表明，仅合入这 10 维先验即把 val_main PB97 从 5.11104 降至 5.09644（裸分 A 从 424.34 降至 382.04）。",
        indent_left_cm=0.3,
    )
    add_body(
        doc,
        "针对切分点附近的右删失，我们在完全成熟的早期队列上按服务商估计经验 CDF，仅保留可观测概率 **p_obs ≥ 0.96** 的成熟样本入模以减轻尾部低估偏差（并剔除异常日 08-31）。我们也评估过显式利用未签收样本的 XGBoost-AFT 右删失族，但因融合中无正增益而未保留。",
    )

    add_heading_2(doc, "2.2 多族异构条件分布与服务商收缩融合")
    add_body(
        doc,
        "我们组合 8 组异构树模型家族（覆盖原小时与对数空间 XGBoost、CatBoost 对称树、LightGBM 及大盘分商 2 折 OOS 残差纠偏树，具体配方见附录），统一输出均值与 11 点非交叉分位网格 {0.50, 0.75, 0.85, 0.90, 0.93, 0.95, 0.965, 0.97, 0.98, 0.988, 0.994}。跨期多族融合将 val_main 裸预测 PB97 压至 **4.8856**（优于任一单族）。为避免占 50.3% 件量的 LSP_0006 主导全局融合权重、导致重尾 LSP_0004 欠估，我们引入**服务商 L2 收缩融合**：",
    )
    add_omml_formula(doc, eqs["eq_blend"])

    add_heading_2(doc, "2.3 右尾拼接、带单调约束的分桶数值校准与新线回退保护")
    add_body(
        doc,
        "1. **PCHIP + POT-GPD 连续右尾拼接**：在 [floor, q95] 用保单调 PCHIP 插值，在 t > q95 处拼接 GPD 极值右尾，服务商尾指数向全局收缩估计，单票尺度由尾宽闭式确定：",
        indent_left_cm=0.3,
    )
    add_omml_formula(doc, eqs["eq_gpd"])
    add_body(
        doc,
        "校验显示该分布层在 val_main 准时/严重超时边界 Brier 为 0.0476 / 0.0262，但也暴露出纯模型概率在 LSP_0007 上偏乐观（预测准时 94.79% vs 真实 90.71%）。",
        indent_left_cm=0.3,
    )
    add_body(
        doc,
        "2. **经验率锚定 + 带单调与平滑约束的分桶数值优化（SLSQP）**：以经验校准基线 T0 为起点，按单票尾长风险将大服务商（n_cal ≥ 10,000）等频划 4 桶（小商退化 1 桶），**用校准窗真实经验率锚定基准，仅用分布模型估计施加桶偏移 Δ ∈ [−24, +36] 后的概率差分**：",
        indent_left_cm=0.3,
    )
    add_omml_formula(doc, eqs["eq_anchor"])
    add_body(
        doc,
        "采用 SLSQP 最小化期望绝对误差 + 双单侧软罚分 + 桶间平滑项（η=0.05），并强制高风险桶偏移不低于低风险桶。",
        indent_left_cm=0.3,
    )
    add_body(
        doc,
        "3. **同窗经验安全线与冷启动新线回退保护**：生产端在 val_main 重拟合后，受差分近似误差影响，LSP_0006/0007 校准窗严重超时率略超 3%（3.36% / 3.03%）。叠加更保守的单侧经验安全线（准时率 ≥ 90.5%，严重超时率 ≤ 2.7%），仅对 LSP_0006 补 +8.25h、LSP_0007 补 +6.41h，使校准窗内 8 家达标（图 2）。对新线切换设两道护栏：① TV > 0.20 豁免扣减并锁定 debias_scale = 0.0；② 当单元格支持度 n_cell < 200 时，仅用 sign_time < 09-21 合法已签收数据构建 4 级全市场物理路线 P97 先验，按 α = n_cell/(n_cell+50) 融合并叠加保护下界：",
        indent_left_cm=0.3,
    )
    add_omml_formula(doc, eqs["eq_cold"])
    add_body(
        doc,
        "在渠道遮蔽反事实压测（模拟 −15% 冷启动低估）中，严重超时率由 27.26% 压至 **3.37%**（**显著缓解，但仍略高于 3% 阈值**）。",
        indent_left_cm=0.3,
    )
    add_figure(
        doc,
        FIG_DIR / "fig2_v5_calibration_offsets.png",
        "图 2：(a) 生产端分桶数值优化均移与同窗经验安全线补足拆解；(b) 校准期（val_main 离线同窗拟合）安全线前后 8 家服务商达标情况。",
        width_cm=16.0,
    )

    # === Chapter 3 ===
    add_heading_1(doc, "三、跨期开发对照、实时回放与防泄漏复核")
    add_heading_2(doc, "3.1 双口径验证拆解与各窗实际拟合规模")
    add_body(
        doc,
        "对齐测试集 9 天支付窗，在时间轴划分三个无重叠 9 天验证窗：val_early（08-25~09-02，79.7 万单）、val_clean（09-03~09-11，89.9 万单；截止 09-03 可见训练标签 2,860,353 行，成熟筛选后拟合 **2,588,629 行**）与 val_main（09-12~09-20，90.4 万单；截止 09-12 可见训练标签 3,650,935 行，成熟筛选后拟合 **3,395,919 行**）。所有验证真值保留 100% 完整包裹（含慢件），训练与特征严格仅见 sign_time < cutoff。两类口径严格拆开：① **跨期开发验证**：val_clean 完整标签拟合校准，冻结迁移至 val_main 用 tools/score.py 验分（作开发比较标尺，不等同严格实时或隐藏测试分）；② **严格实时删失回放**：起报时校准侧亦仅见当时已签收的较早 OOF 子集（如 09-12 时 val_clean 有 74.49% 尚未签收）。",
    )

    add_heading_2(doc, "3.2 12 月 3 日跨工具交叉复核：作废旧成绩、固化 19 项单测")
    add_body(
        doc,
        "开发初期本地分曾降至 93.65，但提交前我们主动暂停冲分，引入第二个 AI 工具（Codex）对主代码与特征管道逐行交叉复核，并由作者逐项核验修正（记录见 report/f4_red_team_audit_20261203.md），查出 4 项隐蔽 P0 缺陷并**全部作废历史成绩**：① 空间画像随机 K 折穿越（重构为按周向前滚动快照）；② 阶段代理时钟错位（原始数据存在 72,215 行打包晚于出库、537,578 行放行晚于清关，修复为各阶段绑定各自实际完成时间 known_at）；③ 验证扫参污染与假真值检查（修复为双窗签名冻结、全量只认官方 tools/score.py）；④ 早期包络校准 +24h 符号错位。此后固化 19 项自动化回归单测（核心断言：**篡改未来任意环节时间戳，202 维基础特征最大误差严格等于 0.0**）。",
    )

    add_heading_2(doc, "3.3 同口径跨期开发对照与 3 项改变架构的关键取舍")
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
        col_widths_cm=[2.8, 4.4, 1.15, 1.15, 1.25, 1.15, 1.25, 3.65],
        font_size=7.4,
    )
    add_figure(
        doc,
        FIG_DIR / "fig3_milestone_waterfall.png",
        "图 3：(a) val_main 90.4 万完整真值上的跨期开发比较（非严格实时或隐藏测试成绩）；(b) 校准后各阶段局部放大（97.90 → 81.13，仍有 8.75 严重超时罚分）。",
        width_cm=16.0,
    )
    add_body(
        doc,
        "除正向收益外，有 3 项直接改变最终架构的对照与回滚（全量 13 项回滚见 artifacts/experiments_log.csv）：\n"
        "1. **跨期融合的收益与实时回放取舍**：仅用新特征单代模型在两个实时删失窗得分偏高（232.35 / 1074.98）；与上一版 3 组树模型跨期融合后，跨期主开发分降至 81.13（优于上一版 83.81），两实时删失窗降至 164.72 / 345.86。但对照同窗同规则的上一版五族方案（双种子 134.98 / 331.86，单种子 126.75 / 274.72），**新方案在这两个实时窗上不及上一版**——这是主开发分改善与强删失窗表现之间的取舍，而非全面提升。\n"
        "2. **经验率锚定 vs 纯模型约束与动态重加权**：去掉经验率锚定改纯模型约束使主窗退化 +0.19~+0.74；NEX-CRC、Day-Block 动态线、在途超龄率 PID 在实时删失窗全线反弹（+12~+118），全部按门禁回滚。\n"
        "3. **剔除离散生存网络与二次后置风控调整**：24 区间离散生存网络因 720h 封顶在 LSP_0004 超长尾上 6 窗崩退 +1479.33；后置残差风控调整叠加到含子阶段特征的最终底座后退化 +0.84（81.13→81.97），果断剔除以保持决策层简洁。",
    )

    # === Chapter 4 ===
    add_heading_1(doc, "四、复跑交付、业务价值与复现索引")
    add_heading_2(doc, "4.1 正式提交核验、离线口径说明与测试集承诺分布")
    add_body(
        doc,
        "**最终提交的离线口径说明**：原始训练表共 5,267,074 行（含 9 月 21 日后至 11 月初签收的离线完整标签）。按赛题第六节规定（“测试预测可以使用全部训练数据”），最终提交 submissions/pred_f4.csv 采用离线提交口径：全量重训在剔除异常日 08-31 后的 **5,223,914 行**离线训练表上拟合（特征侧仍严格按单票 known_at < issue_time 且测试集 cutoff = 2026-09-21 截断）；生产分桶校准与同窗安全线使用 val_main 的全部 **904,093 条**离线完整签收真值（含 9 月 21 日后签收）重拟合；冷启动路线先验仅使用 sign_time < 2026-09-21 的已签收样本。需明确说明：这套生产校准属于利用全部离线训练数据的竞赛提交口径，**不能表述为 9 月 21 日当天即可实时跑出**。",
    )
    add_body(
        doc,
        "提交产物通过 artifacts/v5_prod/submission_audit.json 全部 8+1 项硬核验：精确表头 pkg_no,pred_hours、911,415 行键序一致、零缺失、全部有限正数（93.09h ~ 1146.08h）、100% 满足 pre_issue_hours < pred_hours < 2160.0 且无盲剪裁；除合法触发 TV 豁免的 LSP_0001 外，其余 7 家跨集均值漂移均 < 4.8%。下表为测试集预测承诺分布（非实际送达时长）：",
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
        col_widths_cm=[3.2, 1.5, 4.5, 3.7, 3.9],
        font_size=7.6,
    )

    add_heading_2(doc, "4.2 业务价值、实施成本与延展落地")
    add_styled_table(
        doc,
        ["维度", "评估与落地说明"],
        [
            ["**业务价值**", "90.4 万单跨期开发验证中，准时罚分归零，严格总分较同口径静态 P90 基线（378.48）下降 78.6%，但 LSP_0007 仍有 4.75% 严重超时（罚分 8.75），全局均值绝对偏差 72.38h。冷启动回退规则延长了 2,444 单的承诺，折合全测试集平均增加约 10 分钟，实际履约改善有待官方评测验证。"],
            ["**实施成本**", "526.7 万行数据采用 Polars 流式分批处理，全量重训在单张 L4 GPU 上约 2 小时；日常推理与分桶查表无需 GPU（设计目标毫秒级，尚未在线上网关压测）。"],
            ["**配置驱动延展**", "所有路径、切分日期、计罚阈值（0.90/0.03/24.0）与核验门禁统一由 configs/default.yaml 与 exp_v5_prod.yaml 控制；面对决赛延展数据或业务标准调整，仅改 YAML 即可重跑并自动在 GPU/CPU 间切换。"],
        ],
        col_widths_cm=[2.6, 14.2],
        font_size=7.8,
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
        col_widths_cm=[3.2, 3.6, 5.4, 4.6],
        font_size=7.4,
    )

    doc.save(str(OUT_REPORT_DOCX))
    print("Saved DOCX:", OUT_REPORT_DOCX)


def export_report_pdf_via_word() -> None:
    import win32com.client  # type: ignore

    word = win32com.client.DispatchEx("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    try:
        doc = word.Documents.Open(str(OUT_REPORT_DOCX.resolve()), ReadOnly=True)
        doc.SaveAs(str(OUT_REPORT_PDF.resolve()), FileFormat=17)
        doc.Close(False)
        print("Exported PDF:", OUT_REPORT_PDF)
    finally:
        word.Quit()


if __name__ == "__main__":
    eqs = render_all_equations()
    build_main_report_docx(eqs)
    export_report_pdf_via_word()
