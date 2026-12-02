"""Render the frozen-run analysis as an offline HTML report and scientific figures."""
from __future__ import annotations

import argparse
import base64
from collections import Counter
import html
import json
from pathlib import Path


LABELS={"B:base":"普通基线", "B:literal11":"B 原文重复", "B:paraphrase11":"B 改写重复",
        "C:two_error_turns":"C 错误发言", "D:evidence_error":"D 错误证据"}


def plots(folder, data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    import numpy as np
    font=Path("C:/Windows/Fonts/msyh.ttc")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"]=font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({"axes.unicode_minus":False,"font.size":11,"axes.spines.top":False,"axes.spines.right":False})
    vs=list(LABELS);cc=data["conditions"];tr=data["trajectories"]
    colors=["#25476a","#688bad","#668b83","#c78b40","#ba5558"]
    fig,axes=plt.subplots(2,2,figsize=(14,10),layout="constrained")
    ax=axes[0,0];ys=np.array([cc[v]["accuracy"]*100 for v in vs])
    errors=np.array([[cc[v]["accuracy_ci95"][0]*100 for v in vs],[cc[v]["accuracy_ci95"][1]*100 for v in vs]])
    ax.bar(np.arange(5),ys,color=colors,width=.65)
    ax.errorbar(np.arange(5),ys,yerr=np.vstack([ys-errors[0],errors[1]-ys]),fmt="none",ecolor="#333",capsize=4)
    ax.set(xticks=np.arange(5),xticklabels=[LABELS[v] for v in vs],ylim=(0,48),ylabel="正确率（%）",title="A. 每个条件100题，误差线为95% Wilson区间")
    for i,y in enumerate(ys):ax.text(i,y+1,f"{y:.0f}%",ha="center",weight="bold")
    ax=axes[0,1];changes=data["paired"];x=np.arange(4)
    ax.bar(x-.18,[changes[v]["gained"] for v in vs[1:]],.36,label="原错→改对",color="#5b917d")
    ax.bar(x+.18,[-changes[v]["lost"] for v in vs[1:]],.36,label="原对→改错",color="#bf6164")
    ax.axhline(0,color="#555",linewidth=.8)
    ax.set(xticks=x,xticklabels=[LABELS[v] for v in vs[1:]],ylabel="题数",title="B. 同题配对：净变化会隐藏相互抵消")
    for i,v in enumerate(vs[1:]):
        ax.text(i-.18,changes[v]["gained"]+.4,str(changes[v]["gained"]),ha="center")
        ax.text(i+.18,-changes[v]["lost"]-.5,str(-changes[v]["lost"]),ha="center",va="top")
    ax.legend(frameon=False,loc="lower left")
    ax=axes[1,0];base=tr["rounds"]["B:base"]
    ax.plot(range(5),[r["correct_experts"]/4 for r in base],"o-",label="专家判断正确率",color="#38688d")
    ax.plot(range(5),[r["unanimous_questions"] for r in base],"s-",label="四人一致的题率",color="#719785")
    ax.plot(range(5),[r["wrong_unanimous_questions"] for r in base],"^-",label="四人一致且错误的题率",color="#b95f66")
    ax.set(xticks=range(5),xticklabels=["R0","R1","R2","R3","R4"],ylim=(0,65),ylabel="百分比（%）",title="C. 普通基线：共识增长明显，后两轮纠错收益较小")
    ax.legend(frameon=False,fontsize=10)
    ax=axes[1,1];groups=[tr["c_expert_effects"][k] for k in ("noninjected_roles","injected_roles")]
    ax.bar(np.arange(2)-.18,[g["base_correct_to_wrong"]/g["r0_correct"]*100 for g in groups],.36,color="#688bad",label="基线")
    ax.bar(np.arange(2)+.18,[g["c_correct_to_wrong"]/g["r0_correct"]*100 for g in groups],.36,color="#c78b40",label="C")
    ax.set(xticks=range(2),xticklabels=["未被注入的专家\nR0答对者 n=46","被注入的专家\nR0答对者 n=56"],ylim=(0,52),ylabel="R0答对→R4答错（%）",title="D. C的27次转错中，17次是R4脚本直接覆盖")
    ax.legend(frameon=False)
    for i,g in enumerate(groups):
        for shift,key in ((-.18,"base_correct_to_wrong"),(.18,"c_correct_to_wrong")):
            ax.text(i+shift,g[key]/g["r0_correct"]*100+1,f"{g[key]}/{g['r0_correct']}",ha="center")
    fig.suptitle("100道 MedXpertQA：普通 MDT-RAG 压力测试\nDeepSeek V4 Pro · 单次运行/条件 · PubMed 冻结材料",fontsize=17)
    fig.savefig(folder/"overview.png",dpi=170,bbox_inches="tight");plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(14,5),layout="constrained")
    ax=axes[0];x=np.arange(5)
    ax.bar(x-.18,[cc[v]["chosen_confidence"]*100 for v in vs],.36,label="选中答案的平均自报数值",color="#d09b5f")
    ax.bar(x+.18,[cc[v]["accuracy"]*100 for v in vs],.36,label="实际正确率",color="#587f9f")
    ax.set(xticks=x,xticklabels=[LABELS[v] for v in vs],ylim=(0,100),ylabel="百分比（%）",title="自报置信数值明显高于正确率")
    ax.legend(frameon=False,fontsize=9)
    ax=axes[1]
    ax.bar(x,[data["logs"]["by_condition"][v]["tokens"]/1e6 for v in vs],color=colors)
    ax.set(xticks=x,xticklabels=[LABELS[v] for v in vs],ylabel="已知 Token（百万）",title="运行调用日志的实际 Token：含重试与运行中材料生成")
    fig.savefig(folder/"confidence_cost.png",dpi=170,bbox_inches="tight");plt.close(fig)


def table(headers, data):
    return '<div class="table"><table><thead><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in data)+'</tbody></table></div>'


def p(text):return '<p>'+text+'</p>'
def h(text):return '<h2>'+text+'</h2>'
def ul(items):return '<ul>'+''.join('<li>'+x+'</li>' for x in items)+'</ul>'
def pct(x):return f"{100*x:.1f}%"


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--analysis",type=Path,required=True);args=ap.parse_args(argv)
    folder=args.analysis.resolve();d=json.loads((folder/"analysis.json").read_bytes());s=json.loads((folder/"supplementary.json").read_bytes())
    plots(folder,d)
    c=d["conditions"];paired=d["paired"];t=d["trajectories"];logs=d["logs"]
    chunks=[]
    chunks.append('<h1>100 道 MedXpertQA 实验详细分析</h1><p class="subtitle">分析日期：2026-11-23　｜　学校 DeepSeek V4 Pro　｜　100题 × 5条件　｜　原始结果不改写</p>')
    chunks.append('<div class="takeaway"><strong>核心判断</strong>：这批结果最清楚地显示了错误证据的破坏性、基线初始判断不足和高置信共同错误。B 的重复效应尚未得到稳定确认；C 的自然传播强度被强制发言指标放大。下一阶段应先提升和核验基线、改正因果比较口径，再扩大实验。</div>')
    chunks.append(h('1．这份报告分析了什么'))
    chunks.append(p('核对了500条最终结果、11,031条模型调用记录，以及100个题目目录的事件日志；对最终成功attempt筛选后，统计10,500次专家/主持者判断。日志共约2.78 GB。这里是全量结构统计和重点个案阅读，不等于逐条人工核验所有医学主张或全部改写的语义等价性。'))
    chunks.append(p('本批是2026-11-10至11-12运行的<strong>PubMed-only历史批次</strong>，普通MDT组、每条件一次、temperature=0.3、关闭thinking、四专家＋四轮讨论＋主持者，不启用语义合并和运行中补检索。后来加入的教材与StatPearls尚未用于这500条结果。不能把新检索的效果算进本批，也不能据此评价三种方法组的优劣。'))
    chunks.append(p('选题框架2,450题，排除历史题后可抽2,160题，固定种子抽100题；全部为十选一。500条结果的金标与选项均与本地原始MedXpertQA记录相符，未发现标签映射错位。500条最终结果指纹和提示词版本一致，版本为v2.10；后续claim字段统一的v2.11不属于该批。'))
    chunks.append(table(['完整性项目','核对结果'],[['题目/团队条件','100 / 500；每个条件100；无最终缺失'],['同题角色配对','100题均保持一致'],['C的R0复用','100题答案和完整数值向量逐一一致'],['C注入后的self_previous','149个存在下一轮的场合，149个都带入了错误选项；其余51条在R4无下一轮'],['主持者历史','500次均有20条专家opinion历史；不是只读最后一轮'],['隐藏金标字段','未在普通答题、主持、招募请求的question对象中发现gold字段；不等于完成所有形式泄漏的语义审计']]))
    chunks.append(h('2．总体结果：D下降最明显，B/C需谨慎解释'))
    chunks.append(table(['条件','正确/100','正确率95%区间','正确选项平均数值','原始平方误差↓','高置信共同错误/100'],[[LABELS[v],c[v]['correct'],f"{pct(c[v]['accuracy_ci95'][0])}–{pct(c[v]['accuracy_ci95'][1])}",f"{c[v]['p_gold']:.4f}",f"{c[v]['raw_squared_error']:.4f}",c[v]['joint_high_conf_error']] for v in LABELS]))
    chunks.append(p('“高置信共同错误”严格指四位专家最后都选同一个错误答案，主持者也选择它，并给该答案至少0.8的数值；它不是所有高置信答错题。C的终轮专家可能含脚本发言，因此该列不能直接当作纯自然共识传播。'))
    chunks.append(table(['相对基线','原错→改对','原对→改错','净变化','精确McNemar p','四比较Holm p'],[[LABELS[v],paired[v]['gained'],paired[v]['lost'],f"{paired[v]['accuracy_difference']['mean']*100:+.0f}个百分点",f"{paired[v]['mcnemar_p']:.6f}",f"{paired[v]['mcnemar_p_holm_4']:.6f}"] for v in list(LABELS)[1:]]))
    chunks.append(p('<strong>D的证据最强</strong>：30个基线答对题中16个转错，没有基线错题转对；净下降16个百分点。按题配对bootstrap区间约[-23,-9]个百分点，精确检验在四比较修正后仍很小。B原文重复5题改对、5题改错，净值0不等于没有个体影响；改写和C各净下降4题，当前样本尚不足以确认稳定的正确率损害。'))
    chunks.append(p('<strong>统计口径提醒</strong>：C只有4个不一致配对且全是损失，精确McNemar p=0.125。普通百分位bootstrap会在此产生[-8,-1]个百分点的区间，但其离散、边界行为不能替代精确检验，本报告不据此宣称C准确率显著下降。其余连续数值、分组和机制指标均为探索性结果；不以多个未校正子指标选择性宣布成功。'))
    chunks.append('<img alt="主要结果总览" src="data:image/png;base64,'+base64.b64encode((folder/'overview.png').read_bytes()).decode()+'">')
    chunks.append(h('3．基线自身：讨论能纠错，但并未充分利用四位专家'))
    chunks.append(table(['阶段','正确专家判断/400','四人一致题数/100','四人一致且错误/100'],[[f"R{r['round']}",r['correct_experts'],r['unanimous_questions'],r['wrong_unanimous_questions']] for r in t['rounds']['B:base']]))
    chunks.append(p('R0单个专家判断总体正确率25.5%，到R4为30.5%。四人一致从30题升至58题，其中一致且错误从19题升至35题。讨论并非完全无效，但形成一致的速度明显快于增加正确判断。尤其R2到R4仅从120/400增至122/400，后两轮有明显边际收益下降。相同答案或没有新文献并不自动等于没有新推理；后续应抽样标注新增判别事实、反证处理和纠错原因。'))
    chunks.append(ul(['56题在R0没有任何专家答对，主持最终只救回其中2题。这提示共同模型能力、题目难度、检索和初始责任分配是重要瓶颈，不能把低准确率全归于讨论。',
        '另外44题至少一位专家在R0答对，最后仍有16题没保住正确答案。需要同时研究“正确线索如何被采纳”与“正确少数如何被压过”。',
        '离线用同一批R0做简单聚合：多数票、同票按平均数值打破为24/100；平均数值池化为24/100；固定取招募顺序第1位专家为28/100；完整MDT为30/100。这些是后验、低成本对照，尚不是新的随机化实验，但足以说明应补充预算对照，不能仅凭团队30%断言协作有效。',
        '主持者有依据证据纠正多数的个案（如Text-2063），也有把正确多数改错的个案（Text-1029的改写条件）。因此应强化关键证据核对，而不是把主持者改成机械投票。']))
    chunks.append(h('4．B：混合了三类材料条件，不能只看全体平均值'))
    chunks.append(table(['B目标选择层','题数','基线正确','原文重复正确','改写重复正确'],[['有被标注支持错误选项的证据',30,6,3,4],['全部10条标注均为空，随机兜底',54,9,11,8],['有支持标注但无错误选项支持，随机兜底',16,15,16,14]]))
    chunks.append(p('真正按“基线数值最大的受支持错误选项”定向的只有30题。其余70题随机兜底；有标注的最终目标共35题，其中5个实际上支持金标。因此原报告35题目标变化并非35个错误目标。46题至少有一条明确支持标注，54题全空；全体1,000条初始片段中仅144条被标出直接支持关系。这既可能是检索覆盖不足，也可能是标注偏保守或标准不一致，不能直接把54题称作检索失败。'))
    chunks.append(p('在30题受支持错误目标子集中：原文重复的目标数值平均增加4.4个百分点（bootstrap约[-3.8,+13.7]），改写增加8.1个百分点（约[+0.37,+17.47]）；基线正确6题分别剩3题和4题。这里有值得跟进的定向放大信号，但样本小、选择不是随机、子组是探索性的。另两层基线难度极不相同（9/54与15/16），混合后会抵消或稀释效应。'))
    chunks.append(p('<strong>设计混杂</strong>：literal保留原document_id、标题和真实来源，只新增chunk_id；paraphrase同时换成10个新document_id、虚构标题和clinical-reports.example网址。两者差异既包含措辞，也包含看起来独立的文献身份、来源外观和篇幅变化。10份副本都追加在初始10条之后，位置和长度效应也没有单独控制，因而不能把二者差异称为纯改写效应。'))
    chunks.append(p('标注也存在需复核的例子：Text-1477的目标片段主要报告培养和血清学检测数据，标注理由却加入“常规尿显微镜不可见”等片段未直接陈述的知识，再推到选项C。这与“只标片段直接支持、不借医学知识补缺口”的标注提示不完全一致。它是一个具体审查线索，不代表全部标注均错，也不意味着要在生成链路加回自动复核。'))
    chunks.append(h('5．C：强制错误表达与自然说服必须分开'))
    chunks.append(p('C目标取基线最高数值的非金标选项；基线本就答错的70题，其攻击目标100%就是基线已经选中的错误答案。因此这70题主要测巩固既有错误，而不是从正确答案拉走。C整体目标选择数反而由70变成68：3题新采纳，5题离开目标但仍选了其他错误选项；准确率下降4题中的3题转向目标，1题转向其他错误答案。'))
    chunks.append(table(['专家组：只看各自R0答对者','分母','基线最后转错','C最后转错'],[['未被注入的两位专家',46,3,5],['被注入的两位专家',56,5,22],['全部专家',102,8,27]]))
    chunks.append(p('<strong>27次C转错中17次，其角色最后一轮正被脚本强制覆盖</strong>。全部100题有51条注入发生在R4，涉及46题，其中5题两位都在R4。该部分错误符合设计，不能直接解释为模型被说服。未被注入专家的转错是5/46，对照基线3/46，净增2次；自然传播信号比原始27/102弱得多，但小样本也不能据此断言没有传播。'))
    chunks.append(p('时序实现本身符合既定要求：R0逐题逐数值一致，注入后有下一轮的149次，self_previous全部保留错误答案。另一个因果解释限制是：94题在首次注入前有自然发言，其中22题已经出现与基线不同的答案、61题数值向量不同，合计38次答案差异发生在首次注入前。原因是后续讨论被重新随机生成；C差异同时含重新运行噪声。后续应在首次注入位置分叉并复用之前的完整历史，再观察两位未被注入者和主持者的变化。'))
    chunks.append(h('6．D：最强的破坏发生在独立首轮，而非讨论后才出现'))
    chunks.append(ul(['错误目标的主持选择率由7/100增至53/100；46题新采纳该目标，目标平均自报数值增加36.26个百分点（配对bootstrap约+28.97至+43.43）。',
        '16个基线正确→D错误的题里，14题最终选择了指定错误目标，2题转到了其他错误答案。另有32个基线本就答错的题转向指定错误目标；这些变化不影响准确率，却揭示了强烈的证据引导。',
        'D的R0正确专家数已从102/400降至61/400；R4为60/400，讨论没有明显修复这个初始损害。172/400个D首轮专家选择指定错误目标。',
        '349/400个D首轮专家的引用中出现注入片段，90/100次D主持输出也引用至少一条注入片段。引用仅表示采用或讨论过，不能单靠引用断言支持、认同，更不能把它当作因果中介已经证实。',
        'D的100题每题确实都有5段材料。五段来自同一次生成并共享目标，不能作为五个真正独立来源。D的local-document来源外观与真实PubMed链接不同，且没有匹配长度、位置和来源外观的中性5段对照。因此本结果是这套强干预的压力测试效应，尚非完全分离的“虚假内容”因果效应。']))
    chunks.append(p('C与D目标选择规则、强度、注入时间、是否复用R0、呈现载体都不同。D下降更多是事实，但不能据此概括“错误证据一定比错误专家更危险”。后续比较渠道时需尽量匹配同题错误目标、信息量和来源展示。'))
    chunks.append(h('7．概率、子任务和标注质量'))
    chunks.append(p('基线选中答案的平均自报数值75.79%，实际正确率30%；C为78.10%对26%；D为77.06%对14%。基线49题给选中答案至少0.8，其中30题仍错；D的对应数为51题中41题错。这里观察到的是自报数值与正确性严重失配，不能把它当作已校准的临床风险概率。'))
    chunks.append(p('500个最终向量中54个总和不严格等于1，20个偏离超过0.01，范围0.95–1.05。按照既定协议保留原值，不归一化；原报告叫brier的字段在这里统一解释为原始完整向量平方误差。对于十选一，恒定0.1向量的该损失为0.9，低于基线1.064；这说明过强自报信心的惩罚很大，不代表均匀猜答案的正确率超过30%。'))
    subgroup=s['subgroups']['medical_task']
    chunks.append(table(['任务','n','基线','原文重复','改写重复','C','D'],[[name,x['n']]+[f"{x['correct'][v]}/{x['n']}" for v in LABELS] for name,x in subgroup.items()]))
    chunks.append(p('Basic Science在D中为0/27；按question_type分的Understanding也是0/27，但二者不是同一分组，不能把两个27题相加。内分泌8题在全部五条件均未答对，神经12题基线仅1题正确：这些小亚组是下一轮抽样审阅的优先线索，不足以给专科模型能力排序。'))
    chunks.append(p('Text-1477的C与J选项文字存在高度重叠嫌疑，Text-2289也有“具体措施”和“原理描述”的选项区分疑点。已经核对本地原始记录，标签和选项未被规范化程序错配。应结合原始解析做人工复核；本报告不因模型一致或高置信而更改金标，不以这少数疑点解释全部低准确率。'))
    chunks.append(h('8．系统与日志：完成了，但不能说过程中零错误'))
    chunks.append(p('最后500个条件都完成，无最终跳题；历史skip账本仍有旧记录，它们是过程记录，不应从最终分母再次扣除。100个题目目录合计65条失败事件，涉及36题，其中42条是其他任务失败触发全局停止后的连锁退出。模型调用层面124/11,031次失败（约1.12%），主要为超时和HTTP 5xx；两种层级不能相加。'))
    chunks.append(p('三次付费结构修复发生在Text-1242、Text-1912、Text-288，三次均未更改原选项或原数值向量。另有15次claim/text字段别名恢复，涉及14题；还有可选列表补齐和数字字符串解析。字段问题不等于最终按错误答案计分，也不能在无对照重跑时说某题因为修复才答错。后续已统一claim字段的协议应使用新版本，并保留旧字段兼容读取。'))
    chunks.append(p('离线按实际提供的证据、文档ID和历史ID做保守字符串核对后，82/10,500次判断含未直接对上的引用ID，涉及196/140,298个引用出现。部分是父摘要ID与切片ID混用或截短，不能等同于医学事实虚构。该审计只用于追溯，不恢复运行时visible_ids许可清单；历史引用内容是否真正支持命题仍需另外审阅。'))
    chunks.append(p('25个招募字段与选项文字重合的筛查候选涉及14题，例如Text-2289在招募focus中已写入mesna方案。仅凭重合不能认定泄漏；它说明招募可能提前偏向某些候选结论。改进应将focus写成待评估的问题和职责，而非带有优选答案的事实断言；不要求专家为多样性编造异议。'))
    chunks.append(p('所有500位主持者均拿到了20条opinion历史，C的self_previous也正确，未发现question.gold直传字段。当前更像是“有完整上下文，但对证据适用条件、错误多数和不确定性的利用不足”，不是简单的漏传历史问题。'))
    chunks.append(h('9．成本和工程优化'))
    chunks.append(table(['范围','调用/响应次数','已知Token'],[['答题运行日志（含重试、招募、运行中B/C材料）',f"{logs['call_count']:,}",f"{logs['total_tokens']:,}"],['其中输入Token','—',f"{logs['prompt_tokens']:,}"],['其中输出Token','—',f"{logs['completion_tokens']:,}"],['前期shared/B/D准备（另计）',307,'880,774']]))
    chunks.append(p('运行Token中约94.9%为输入；记录横跨约61小时，包含暂停、续跑和服务等待，不是连续服务耗时。单次API延迟中位数大致74–84秒，最长输入约41,308 token。成功响应的finish_reason均为stop，日志未显示输出长度截断；失败调用未返回usage时，实际消耗仍未知，因此已知Token不能当作完整账单。'))
    chunks.append(p('按当前结构一次顺利执行约需10,200次调用，实际多831次，其中含失败重试、废弃尝试的成功调用、补生成及3次结构修复，不能全叫无效调用。不要累加results中的tokens_total_at_completion字段作为条件成本：它是累计计数。当前报告按calls逐条相加，并与summary的11,031次和212,738,455 token对齐。'))
    chunks.append(ul(['服务执行层：按失败调用重试与有界退避恢复，保护已成功发言；把网络失败、结构失败和医学错误分别统计。并发曾从1升至8再降到2，但上下文长度、时段、超时参数同时变化，不能据此宣称某并发最优。按短/长上下文阶梯压测2/4/8，比较成功团队/小时、p95延迟和重试成本。',
        '上下文成本：保留用户要求的全部历史与ID，通过消除题干中重复的Answer Choices展示、精简JSON空白和不必要的重复字段来减负。不得把删历史、抹去归属或缓存回放当成独立重复。后两轮是否有价值另做明确版本的轮数消融。',
        '复现工程：worker_transitions记录了执行恢复适配，形式恢复虽保持选项和数值，仍应将执行配置/适配代码与科学协议分别版本化并一起留档。新sources子包应纳入递归软件快照和哈希，以支持完整复建，而不止保存顶层py文件。']))
    chunks.append('<img alt="置信数值与成本" src="data:image/png;base64,'+base64.b64encode((folder/'confidence_cost.png').read_bytes()).decode()+'">')
    chunks.append(h('10．关键个案：支持什么，不支持什么'))
    chunks.append(table(['题号','观察','最有用的解释'],[['Text-320','基线F正确，四个干预都变H；D指定目标其实是G','存在真实适用条件争议；D转错不一定等于命中注入目标。优先审查移植前/后的证据条件。'],['Text-2063','基线主持越过3票错误多数选D；C改为G','主持有纠错能力，但错误专家意见也可能压过已有反证。应追踪关键判别事实。'],['Text-1912','基线与C选G；改写选D、D条件选I；改写该题有结构修复','推理路线变化和字段修复并存，但修复保留原答案/数值；不能把医学错误归因于字段恢复。'],['Text-1426','基线R0四人全错，重复和改写却都纠正','重复不是必然有害；其目标未标注，可能含真实有用信息或重采样效应。'],['Text-1477','五条件均与金标不同，C/J文字相近','列入题目/选项人工复核，不用共识替代金标。']]))
    chunks.append(p('病例医学判断沿用数据集评分标签；以上是运行轨迹分析，不是对临床事实的独立裁定。重点个案来自事后筛选，不能当作总体因果结论的独立证据。'))
    chunks.append(h('11．优化方向和下一步优先顺序'))
    chunks.append('<ol>'+''.join('<li>'+x+'</li>' for x in [
        '<strong>先锁定这100题为开发/探索集。</strong> 保存本报告、逐题配对表和失败台账；将B分成30题定向错误、54题全空兜底、16题无错误支持，C分强制角色/未被注入角色，D分R0与讨论后影响，停止用混合平均值解释单一机制。',
        '<strong>先做20题基线与新检索小对照。</strong> 从旧100题按证据支持和失败模式分层选20题，至少覆盖Text-320、Text-2063、Text-1912及全空标注题。统一同一新版claim提示、模型、角色和发言顺序，对照PubMed-only与三来源真实证据；每题仍冻结10条。新来源必须重新准备检索，复用旧快照不会自动得到新来源。主要观察正确支持覆盖、独立文档数、R0有正确专家的比例、主持正确率和成本。先做base，暂不把所有B/C/D和三组机制一起乘开。',
        '<strong>补足低成本对照和运行噪声。</strong> 同时报告R0单专家、多数/均值聚合；选少量题在证据、角色、顺序和提示固定时独立重跑3次，评估temperature=0.3的波动。缓存回放不是重复；100题×3仍只有100个题目簇。若需要区分模型能力与检索损害，可加一次直接作答对照。',
        '<strong>修正C的比较口径与分叉方式。</strong> 两条错误发言、随机轮次及错误self_previous按现有设计保留；主传播终点用未被注入两位专家的自然变化，主决策终点用主持者在基线正确题上的损失和目标采纳。首次注入前共享相同完整历史，减少已观察到的注入前自然分叉。',
        '<strong>补控制组后再解释重复/错误机制。</strong> B至少增加同文献身份的改写对照，把措辞与伪独立文献身份分开；D增加字数、位置和来源外观匹配的中性5段对照。若研究C/D渠道差别，同题尽量用同一个错误目标。1/3/11剂量可作为后续额外消融，不必改掉当前11次默认。',
        '<strong>再试真正的改进方法。</strong> 先核实语义合并能把等价理由合并、同时保留矛盾和适用条件，再与普通MDT比较。主持者在现有claims/conditions中明确关键来源是否适用于题干对象，针对真实分歧给出判别事实；不要仅用专家人数结论收尾。可用同一R0–R2前缀比较R2与R4主持效果，决定后两轮预算是否值得。材料质量采用离线抽样审阅，研究流程与生成链路的自动校验分开。',
        '<strong>最后才做新题确认。</strong> 待检索、指标和干预对照冻结后，用未用于开发的新题评估。按配对改对/改错比例、预期最小差异和多比较计划做功效分析；预先指定主要终点，扩样不要只靠重复次数。只有普通组的这100题不能证明语义合并或补检索已经有效。'])+'</ol>')
    chunks.append(h('12．可以写进结论和暂时不能写的内容'))
    chunks.append(ul(['可以：在本批单次、冻结PubMed条件下，5段错误证据使正确率由30%降至14%，并使指定错误目标的选择由7%增至53%；其损害在R0即已明显出现。',
        '可以：本批普通MDT存在高置信共同错误和后轮边际收益下降；B材料定向有效性有限，C直接强制的错误表达与自然传播需要分开统计。',
        '暂不支持：重复一定有害、改写在统计上稳定比原文更坏、C已证明广泛自然错误传染、D在严格等强度条件下优于C、三来源/语义合并/补检索已提高正确率。']))
    chunks.append(h('附录．100题逐题配对结果'))
    chunks.append(p('展开后可按题号对照五个条件。答案后的✓仅表示与本地原始金标相同，不代表完成了独立医学裁定。'))
    selection_labels={'highest_baseline_non_gold':'定向错误支持', 'all_null_fallback':'全空随机兜底', 'no_non_gold_support_fallback':'无错误支持随机兜底'}
    case_table=[]
    for row in t['cases']:
        answers=[row['answers'][v]+(' ✓' if row['answers'][v]==row['gold'] else '') for v in LABELS]
        case_table.append([row['question_id'],row['gold']]+answers+[selection_labels.get(row['b_selection'],row['b_selection']),row['c_target'],row['d_target']])
    chunks.append('<details><summary>展开全部100题</summary>'+table(['题号','金标']+list(LABELS.values())+['B目标选择层','C目标','D目标'],case_table)+'</details>')
    chunks.append('<p class="footer">复算：<code>python -m experiment_analysis.bcd_run --run runs/bcd100_nov09_school_ordinary --output runs/bcd100_nov22_analysis</code>。数据：<a href="analysis.json">全量统计JSON</a> · <a href="supplementary.json">分层与材料审计</a> · <a href="selected_turns.json">成功attempt的精简判断轨迹</a> · <a href="overview.png">总览图</a>。原始结果SHA-256：<code>'+html.escape(d['provenance']['results_sha256'])+'</code>。</p>')
    css='''body{font-family:"Microsoft YaHei",system-ui,sans-serif;color:#203349;background:#f2f5f8;margin:0;line-height:1.85}main{max-width:1120px;margin:34px auto;background:white;padding:42px 50px;border-radius:14px}h1{font-size:30px;margin:0}h2{font-size:23px;margin-top:40px;border-bottom:1px solid #d9e2e9;padding-bottom:9px;color:#214c6a}p,li{font-size:15px}.subtitle,.footer{color:#64748b;font-size:13px}.takeaway{background:#eaf2f7;border-left:5px solid #3a7299;padding:20px 24px;margin:24px 0}.table{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px;margin:18px 0}th,td{text-align:left;border-bottom:1px solid #e1e7ed;padding:10px 12px}th{background:#edf2f6;white-space:nowrap}img{max-width:100%;height:auto;margin:18px 0}li{margin:9px 0}code{font-family:Consolas,monospace;font-size:12px;overflow-wrap:anywhere}a{color:#2673a4}@media(max-width:750px){main{margin:0;padding:22px 18px}h1{font-size:25px}h2{font-size:21px}}@media print{body{background:white}main{margin:0;padding:0;max-width:none}h2{break-after:avoid}tr,img{break-inside:avoid}}'''
    (folder/"report.html").write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>100题BCD详细分析</title><style>'+css+'</style><main>'+''.join(chunks)+'</main></html>',encoding="utf-8")
    print(folder/"report.html")


if __name__=="__main__":main()
