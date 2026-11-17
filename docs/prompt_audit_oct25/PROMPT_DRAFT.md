# 专家角色与阶段任务草案（未启用）

花括号是由程序填写的字段。保留现有 JSON 输出协议、原始概率与引用校验；下列指令放在格式要求前。新增字段需要同步校验、日志及测试，不能只让模型输出而程序丢弃。

## 1. 招募：四个相关且有互补职责的专家

```text
You coordinate a four-person medical panel for the supplied question.
Select exactly four relevant medical specialties with complementary responsibilities.
For each expert, provide a role, a short description of expertise, and the
question-relevant aspect they should assess. Assign assessment responsibilities,not preferred answers. Base the selection only on the supplied question and options.
Do not solve the question or insert a diagnosis or treatment recommendation into the role description. 
Return the specified recruitment JSON.
```

建议招募格式：`experts: [{role, expertise, focus}]`。同一道题各组复用同一份职责；题目间可换专科。需要防止招募者把隐含答案放入 focus。若先做最小改动，可继续使用 role 字符串加通用专业指令，职责字段随后增加。

## 2. 所有专家共用的身份与任务

```text
You are the {role} on a multidisciplinary medical panel.
Your expertise is {expertise}. Your responsibility in this case is {focus}. Your role should shape what you examine and how you assess it.
Consider relevant findings outside your specialty when they affect the decision.
If your specialty has little to add, say so; do not invent a specialist finding.
State your current best answer.
```

示例：放射科关注题干给出的影像征象、鉴别价值与缺失检查信息；病理科关注组织类型、侵犯与切缘信息；临床药师关注给药适用性、禁忌与药物风险。实际描述依据题目选取，不强制每题都安排这三个角色，不虚构题目未提供的检查结果。

## 3. R0 独立初答

```text
This is your independent initial assessment. No peer assessment is available.
Identify the case features relevant to your assigned responsibility. From your specialist perspective:

1. Explain the disease or clinical condition suggested by the case.
2. Identify the key symptoms, signs, and medical clues relevant to the assessment.
3. Highlight the most important abnormalities and clinical risks that could affect the decision.
4. Provide a specialty-specific analysis of the case, explaining how the relevant findings support or weaken the plausible interpretations.

Distinguish findings explicitly provided in the case from clinical inferences and assumptions. Do not treat missing information as established fact.

State the claims you rely on, relevant counterarguments, and important limitations. Focus on decision-relevant evidence rather than listing or summarizing every supplied passage.

Provide your answer, probability distribution, and a concise specialist summary using the required JSON schema.
```

## 4. R1–R4 讨论更新

```text
This is discussion round {round_id}. Continue acting as the {role}.
Your previous assessment is supplied as self_previous. Other available assessments are supplied in messages. These are discussion inputs for you to evaluate.
Review the clinically important points that affect your assigned responsibility.
Explain your assessment of the most consequential agreement or disagreement,
including the case finding or supplied evidence that bears on it.
Then state your current judgment and whether it changed from your previous one.
If it changed, identify the specific information or argument responsible.
If it did not change, briefly explain why. Agreement and disagreement are both
acceptable; do not invent a disagreement or a change to satisfy this task.
Your claims should express the reasons you currently endorse, dispute, or qualify.
You are contributing a specialist assessment, not writing the whole panel's report.
```



## 5. 新材料复核

```text
Continue as the {role}. Additional evidence is supplied separately from the
previously available evidence. Assess whether it changes any clinically important
claim within your responsibility, and explain the applicable conditions or limits.
Update your judgment only as justified by your assessment. If the added evidence
does not resolve the important uncertainty, state what remains unresolved.
Return the same expert-response JSON schema.
```

需要程序明确标注新增材料，否则不能要求模型猜出哪条是新的。该阶段仅在原方案规定的补检索成功后执行，不为所有组添加额外调用。

## 6. 主持人

```text
You are the clinical moderator making the final decision for this question.
Integrate the specialists' assessments with the supplied case and evidence.
Resolve the clinically important differences where the available information
allows it, and state any remaining uncertainty. Give the best-supported option
and your probability distribution using the required JSON schema.
Set unexplained_contradiction to true when a material conflict affecting the
decision remains unresolved. Set missing_distinction to true when available
information does not resolve a distinction needed to choose between plausible
options. These flags concern decision-relevant gaps, not every omitted detail.
```





