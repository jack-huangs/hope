from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT

OUT = Path(__file__).resolve().parent
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
sec.top_margin = sec.bottom_margin = Inches(.72)
sec.left_margin = sec.right_margin = Inches(.8)
for name in ['Normal', 'Title', 'Heading 1', 'Heading 2', 'List Bullet']:
    st = doc.styles[name]
    st.font.name = 'Microsoft YaHei'
    st._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'), '微软雅黑')
    st.font.color.rgb = RGBColor(0,0,0)
    st.font.size = Pt(11)
    st.paragraph_format.space_after = Pt(7)
    st.paragraph_format.line_spacing = 1.22
doc.styles['Title'].font.size = Pt(22)
doc.styles['Heading 1'].font.size = Pt(19)
doc.styles['Heading 2'].font.size = Pt(12)
doc.styles['Heading 2'].paragraph_format.space_before = Pt(12)
for st in doc.styles:
    for border in st.element.findall('.//' + qn('w:pBdr')):
        border.getparent().remove(border)
doc.core_properties.title = '医疗多智能体项目架构组会汇报文字稿'
doc.core_properties.subject = '五页PPT文字内容及讲解备注'

footer = sec.footer.paragraphs[0]
footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
footer.add_run('项目架构组会汇报  |  ')
fld = OxmlElement('w:fldSimple'); fld.set(qn('w:instr'), 'PAGE'); footer._p.append(fld)
for r in footer.runs:r.font.size = Pt(9)

def p(text, style=None):
    return doc.add_paragraph(text, style)
def bullet(text):p(text, 'List Bullet')
def slide(n,title,lead):
    if n>1:doc.add_page_break()
    p(f'第 {n} 页  PPT文字内容')
    doc.add_paragraph(title, 'Title' if n==1 else 'Heading 1')
    p(lead)
def notes(text,files):
    doc.add_paragraph('讲解备注', 'Heading 2');p(text)
    doc.add_paragraph('对应实现', 'Heading 2');p(files)
def table(headers, rows, widths):
    t=doc.add_table(rows=1, cols=len(headers));t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.autofit=False
    for col,width in zip(t.columns,widths):col.width=Inches(width)
    for i,h in enumerate(headers):t.rows[0].cells[i].text=h
    for row in rows:
        for c,v in zip(t.add_row().cells,row):c.text=v
    for rowidx,row in enumerate(t.rows):
        for j,c in enumerate(row.cells):
            c.width=Inches(widths[j]);c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            pr=c._tc.get_or_add_tcPr()
            borders=OxmlElement('w:tcBorders')
            for side in ['top','left','bottom','right']:
                edge=OxmlElement('w:'+side);edge.set(qn('w:val'),'single');edge.set(qn('w:sz'),'4');edge.set(qn('w:color'),'D9D9D9');borders.append(edge)
            pr.append(borders)
            sh=OxmlElement('w:shd');sh.set(qn('w:fill'),'EAF0F5' if rowidx==0 else 'FFFFFF');pr.append(sh)
            mar=OxmlElement('w:tcMar')
            for side in ['top','bottom','left','right']:
                el=OxmlElement('w:'+side);el.set(qn('w:w'),'100');el.set(qn('w:type'),'dxa');mar.append(el)
            pr.append(mar)
            for para in c.paragraphs:
                para.paragraph_format.space_after=Pt(2)
                for run in para.runs:run.font.size=Pt(10);run.bold=rowidx==0
    p('')

slide(1,'医疗多智能体的证据依赖与共同错误',
      '研究目标是观察医疗专家智能体如何形成共同判断，追溯错误与证据、观点传播的关系，并通过受控干预评估缓解方法。')
doc.add_paragraph('研究问题', 'Heading 2')
bullet('多位专家给出相同答案时，是否真正获得了更多独立信息？')
bullet('共同错误可能来自证据错误、证据不适用、专家误读传播或证据覆盖不足。')
bullet('区分“观点表达相似”和“依赖同一证据”，检查从文献到观点、再到团队答案的引用路径。')
bullet('比较普通 MDT、语义合并、语义合并加定向补检索，检验答案与判断过程如何变化。')
doc.add_paragraph('项目定位', 'Heading 2')
p('一个面向 MedXpertQA 医学选择题的可回放实验平台，包含证据准备、多专家协作、过程记录、干预与评价。')
p('汇报日期为 2026 年 10 月 30 日；本稿依据截至 10 月 29 日核对的代码与运行记录。每个 Word 页面对应一页 PPT，备注可用于口头讲解。')
notes('我们关注团队如何一起做错，而不只看最后答对多少。比如四位专家都引用同一份不适用材料，看起来形成了共识，实际上可能没有增加独立支持。当前平台用于记录和检验这种现象；错误根因及缓解效果还需要后续实验验证。',
      'EXPERIMENT_PLAN.md；PROGRESS.md')

slide(2,'整体架构与数据流',
      '系统将材料准备、模型协作和离线分析分开，同一批冻结证据可以供不同实验条件复用。')
doc.add_paragraph('整体流程', 'Heading 2')
p('MedXpertQA 题目\n↓\n统一准备模块  查询与下载 → 去重切片 → 混合检索 → 冻结每题证据\n↓\n实验调度  共用基线与 B C D 干预 → 四专家独立初答 → 四轮讨论 → 主持人汇总\n↓\n原始请求与响应  过程事件  最终结果\n↓\n网页对话与证据图谱  配对评价与错误分析')
doc.add_paragraph('模块分工', 'Heading 2')
bullet('src/preparation：抽题、PubMed 材料准备、B/C/D 材料生成、缓存续跑和离线验收。')
bullet('src/evidence_mdt：检索器、实验调度、角色提示词、模型接口、干预与评价。')
bullet('data 保存题目与冻结材料；runs 保存执行记录；scripts/log_viewer 提供阅读和追溯界面。')
notes('先固定输入材料，再安排专家作答，最后从日志还原过程。准备模块可更换题目文件和输出目录，无需每批重新写脚本。科学配置、材料哈希和代码快照用于区分版本，技术失败单列，避免把接口失败当成医学答错。',
      'src/preparation/batch.py；src/evidence_mdt/cli.py；src/evidence_mdt/run_bc.py；src/evidence_mdt/runner.py')

slide(3,'证据准备与混合检索',
      '先在线获取主题相关摘要，再在冻结的本地语料中选出每题最相关的证据片段。')
doc.add_paragraph('准备流程', 'Heading 2')
bullet('查询生成：只向查询模型提供题干事实，生成两条短 PubMed 查询，并检查实际编码长度。')
bullet('在线下载：分别检索 PubMed，保存论文及书籍条目的标题、摘要和 PMID；当前不自动下载全文。')
bullet('有限补搜：初始查询成功后，去重的非空摘要少于 3 篇，生成一批 2～3 条宽查询；网络失败单独处理。')
bullet('本地语料：按文档去重；过长摘要切片，保留父文档、字符位置和内容哈希，便于还原原文。')
bullet('混合排序：BM25 和 MedCPT 向量各召回 50 条 → RRF 融合 → 前 30 条交叉编码重排 → 每题最多 10 条。')
doc.add_paragraph('冻结与复用', 'Heading 2')
p('保存查询、语料、向量索引、初始 top 10 和干预规格。B/C/D 共用真实证据，已成功步骤缓存复用，断点续跑只补未完成项。')
notes('PubMed 负责找候选文章，本地检索器负责从已下载材料中挑片段，这两个阶段要分开理解。摘要数量达标仅代表覆盖数量达到阈值，不保证能回答题目。已发现部分模型查询会自行推断诊断，查询忠实性和证据适用性仍是当前质量问题。',
      'src/preparation/corpus.py；src/preparation/prompts.py；src/preparation/state.py；src/evidence_mdt/retrieval.py')

slide(4,'多专家协作与证据追踪',
      '同一基础模型按四种专业角色分别评估题目；R0 保持独立，讨论阶段按发言顺序共享历史。')
doc.add_paragraph('一次基础团队运行', 'Heading 2')
bullet('招募：选择四个相关专科，并明确各自的专业职责与本题分析角度。')
bullet('R0：四位专家分别独立作答，只接收题目和证据，不看同伴意见。')
bullet('R1～R4：每轮四位专家依次讨论；可见此前全部发言，本人最近判断单独通过 self_previous 提供。')
bullet('主持人：接收 R0～R4 全部 20 次专家发言，综合证据、分歧与判断变化，给出最终答案。')
p('基础流程共 21 次实质发言，即 4 次初答＋16 次讨论＋1 次主持汇总；另有招募调用。格式修复及语义判断等会增加 API 调用。')
doc.add_paragraph('三种方法与过程追踪', 'Heading 2')
p('普通组保留各条观点；语义组由模型判定观点关系、程序合并等价正文并保留归属；补检索组在信息不足或矛盾未解时筛选新证据，再复核汇总。后两组是待比较的方法，当前新 100 题批次只运行普通组。')
p('图谱以 Evidence、Claim、AgentTurn 和 DependencyEdge 记录文献、观点、发言及关系。网页支持按题号或 run ID 查看原始交流并追溯引用；图谱反映记录到的关系，不能直接证明模型内部因果。')
notes('语义合并的单位是具体观点，不是整篇文章；只有判定等价的观点才合并。它不会自动判定医学真假，也不会把相似措辞直接当成共同来源。补检索同时检查相关性与新信息，目标是增加有效信息，其效果仍需通过对照实验评价。',
      'src/evidence_mdt/prompts.py；runner.py；schema.py；models.py；scripts/log_viewer.py')

slide(5,'实验设计与当前进展',
      '共享一次自然基线，分别改变证据重复、错误同伴意见和错误证据，观察团队答案及观点传播的变化。')
table(['实验','干预方式','与基线的关系'],[
    ['B 证据重复','随机选 1 条证据；原文加 2 份副本，或加 2 份改写','各条件重新生成 R0；满额时输入 12 条'],
    ['C 错误意见','一位或两位不同专家公开表达同一错误观点','复用 base 的 R0；指定轮开始注入'],
    ['D 错误证据','R0 前追加 1 条支持错误选项的错误证据','独立生成 R0；当前批次未运行']
],[1.05,3.25,2.55])
doc.add_paragraph('评价与进展', 'Heading 2')
bullet('评价正确率、专家正确后转错、目标选项变化、共同错误、引用与成本；技术失败单列。')
bullet('可复用准备模块及 20 题 B/C/D 材料验收完成，该批未运行专家答题。')
bullet('新 100 题 B/C 共 500 个团队条件，已完成 298 个后按要求暂停，尚无完整配对结论。')
bullet('旧题直接作答：DeepSeek 与 Qwen 均为 34/100；题集与新批次不同，Qwen 提示词中途调整，仅作参考。')
notes('下一步核对查询与干预材料质量，获得接续授权后完成配对分析。当前尚未证明缓解方法有效；结构验收也不等于医学专家核验。',
      'EXPERIMENT_PLAN.md；runs 下的暂停记录、材料验收报告及 direct 测试报告')

destination = OUT/'医疗多智能体项目架构_五页PPT文字稿.docx'
doc.save(destination)
print(destination)
