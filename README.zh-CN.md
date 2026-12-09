# 科研助理 Agent(research-assistant-agent)

英文版见 [README.md](README.md)。本文件是中文完整版:里程碑记录、全部结果、决策与详细用法都在这里。

## 一览 | At a glance

最终系统 final 在本地运行:Nanbeige4.1-3B 的 QLoRA 适配器 FT3(第 <!-- num:checkpoint.ft3.step -->1635<!-- /num --> 步),每一步再加两条运行时规则与 5 个采样回答的投票。在加锁的 v2 测试集上,它的单步成功率为 <!-- num:eval.test-m7-final-normalized.success -->87.7%<!-- /num -->、端到端任务成功率为 <!-- num:e2e.test-m7-final.success -->81.3%<!-- /num -->,上一版本地模型 FT2 分别为 <!-- num:eval.test-m7-ft2-normalized.success -->75.7%<!-- /num --> 与 <!-- num:e2e.test-m7-ft2.success -->62.0%<!-- /num -->;细节与区间见下文[「结果」](#结果)。The final system runs locally: a QLoRA adapter on Nanbeige4.1-3B, FT3 at step <!-- num:checkpoint.ft3.step -->1635<!-- /num -->, with two runtime rules and a vote of five sampled answers at each step. On the locked test set v2 it reaches <!-- num:eval.test-m7-final-normalized.success -->87.7%<!-- /num --> single-step success and <!-- num:e2e.test-m7-final.success -->81.3%<!-- /num --> end-to-end task success, against <!-- num:eval.test-m7-ft2-normalized.success -->75.7%<!-- /num --> and <!-- num:e2e.test-m7-ft2.success -->62.0%<!-- /num --> for the previous local model, FT2; details and intervals under [「结果」](#结果).

**评测纪律 · Discipline** 测试集以 SHA-256 上锁,每次打开都记访问日志,每套至多打开 3 次;v1 已用完 <!-- num:test_set.opens -->3<!-- /num --> 次,v2 已打开 <!-- num:test_set_v2.opens -->1<!-- /num --> 次。主要比较与判据在每次打开前预登记,检验的假设用 Holm 校正,其余比较标为描述;没达到的目标与退化照样报告。Each test set is locked by its SHA-256 hash, every opening is logged, and a set may be opened at most 3 times; v1 has used all <!-- num:test_set.opens -->3<!-- /num -->, v2 has used <!-- num:test_set_v2.opens -->1<!-- /num -->. The main comparisons and their criteria were preregistered before each opening, tested hypotheses are Holm-corrected and the other comparisons are marked descriptive; missed targets and regressions are reported as they are.

| 指标 · Metric | 本项目 · This project | 对照 · Baseline | 说明 · Note |
|---|---|---|---|
| 单步成功率,v2 测试集 <!-- num:compare.test-m7.final-vs-ft2.n -->300<!-- /num --> 道,归一评分 · Single-step success, test set v2, <!-- num:compare.test-m7.final-vs-ft2.n -->300<!-- /num --> items, normalized scoring | final <!-- num:eval.test-m7-final-normalized.success -->87.7%<!-- /num --> | 上一版 FT2 · previous version <!-- num:eval.test-m7-ft2-normalized.success -->75.7%<!-- /num --> | 差 <!-- num:compare.test-m7.final-vs-ft2.diff -->+12.0<!-- /num --> 个百分点,配对 95% 区间 <!-- num:compare.test-m7.final-vs-ft2.ci -->[+7.3, +16.7]<!-- /num -->,Holm 校正后 $p$ <!-- num:compare.test-m7.final-vs-ft2.p_holm --><0.001<!-- /num -->;预登记的 H1 成立 · preregistered H1 holds |
| 投票与规则的作用 · What the vote and the rules add | final <!-- num:eval.test-m7-final-normalized.success -->87.7%<!-- /num --> | 同一适配器单次贪心 finalg · same adapter, one greedy pass <!-- num:compare.test-m7.final-vs-finalg.success_b -->82.3%<!-- /num --> | 差 <!-- num:compare.test-m7.final-vs-finalg.diff -->+5.3<!-- /num --> 个百分点,区间 <!-- num:compare.test-m7.final-vs-finalg.ci -->[+2.0, +9.0]<!-- /num -->,描述 · descriptive |
| 端到端任务成功率,v2 共 <!-- num:e2e.test-m7-final.n -->150<!-- /num --> 个 · End-to-end task success, v2, <!-- num:e2e.test-m7-final.n -->150<!-- /num --> tasks | final <!-- num:e2e.test-m7-final.success -->81.3%<!-- /num --> | FT2 <!-- num:e2e.test-m7-ft2.success -->62.0%<!-- /num --> | 描述;工具结果回放自录制的 arXiv 数据 · descriptive; tool results replayed from recorded arXiv data |
| 对老师模型,手写题 <!-- num:eval.test-m7-final-normalized-handwritten.n -->108<!-- /num --> 道 · Against the teacher, <!-- num:eval.test-m7-final-normalized-handwritten.n -->108<!-- /num --> handwritten items | final <!-- num:eval.test-m7-final-normalized-handwritten.success -->81.5%<!-- /num --> | B2 deepseek-flash <!-- num:eval.test-m7-b2-normalized-handwritten.success -->53.7%<!-- /num --> | 描述;草拟题的金标准就是 B2 当时的回答,所以只比手写题;全部 <!-- num:eval.test-m7-final-normalized.n -->300<!-- /num --> 道上差的区间 <!-- num:compare.test-m7.final-vs-b2.ci -->[-0.7, +9.3]<!-- /num --> 含 0 · descriptive; drafted items use B2's own answers as gold |
| 单步 90% 的目标 · The 90% single-step target | final <!-- num:eval.test-m7-final-normalized.success -->87.7%<!-- /num --> | — | 没有达到,与打开前的事先预测相符 · not met, as predicted before the opening |
| ACEBench <!-- num:compare.test-m7.final-vs-b0-acebench.strata -->30<!-- /num --> 层均值 · ACEBench, mean over <!-- num:compare.test-m7.final-vs-b0-acebench.strata -->30<!-- /num --> strata | final 的适配器 FT3 · final's adapter <!-- num:compare.test-m7.final-vs-b0-acebench.mean_a -->73.69%<!-- /num --> | 未训练的 Nanbeige4.1-3B · untrained base <!-- num:compare.test-m7.final-vs-b0-acebench.mean_b -->77.66%<!-- /num --> | 差 <!-- num:compare.test-m7.final-vs-b0-acebench.diff -->-3.96<!-- /num --> 个百分点,区间 <!-- num:compare.test-m7.final-vs-b0-acebench.ci -->[-5.83, -2.09]<!-- /num -->,超出预登记的 <!-- num:compare.test-m7.final-vs-b0-acebench.margin -->2.0<!-- /num --> 个百分点余量,H3 不成立;主要在要求按固定句式拒答的 special 组 · a regression beyond the preregistered margin, H3 fails |
| 单步每次调用的时延中位数 · Median latency per single-step call | final <!-- num:resources.test-m7.final.single_step.p50_ms -->36786<!-- /num --> ms | FT2 <!-- num:resources.test-m7.ft2.single_step.p50_ms -->1137<!-- /num --> ms | 一次调用含 6 次生成;本地时延是上界 · one call holds 6 generations; local latency is an upper bound |
| 早期阶段,v1 测试集 <!-- num:compare.test-m3.ft-vs-b0.n -->300<!-- /num --> 道,底座 Qwen3-1.7B,与 v2 不可比 · Earlier stage, test set v1, <!-- num:compare.test-m3.ft-vs-b0.n -->300<!-- /num --> items, base Qwen3-1.7B, not comparable with v2 | LoRA 微调后 · after LoRA <!-- num:compare.test-m3.ft-vs-b0.success_a -->63.3%<!-- /num --> | 底座 · base <!-- num:compare.test-m3.ft-vs-b0.success_b -->30.3%<!-- /num --> | 差 <!-- num:compare.test-m3.ft-vs-b0.diff -->+33.0<!-- /num --> 个百分点,Holm 校正后 $p$ <!-- num:compare.test-m5.ft-vs-b0.p_holm --><0.001<!-- /num --> · Holm-corrected |

**名词 · Terms** FT2 是上一版本地模型,Qwen3-1.7B 加 LoRA;B2 是生成合成训练数据的老师模型 deepseek-flash;单步题给出到某一步为止的历史,只判模型的下一步;端到端任务完整运行;草拟题由模板生成,手写题不由模板生成;「描述」指只报数值与区间、不做检验;M 加数字是里程碑编号。FT2 is the previous local model, a LoRA on Qwen3-1.7B; B2 is deepseek-flash, the teacher model that generated the synthetic training data; a single-step item gives the history up to one step and judges only the model's next step; an end-to-end task runs whole; drafted items come from templates, handwritten items do not; descriptive means numbers and intervals without a test; M plus a number is a milestone.

**运行 · Running it** 需要不在仓库里的模型文件,命令见下文[「使用」](#使用);上表 v2 的结果都在录制的数据上测得,在实时 arXiv 上只做过冒烟测试。It needs model files that are not in the repository; the commands are under [「使用」](#使用). The v2 results above were measured on recorded data; on live arXiv only a smoke test was run.

面向每周 arXiv 前沿阅读的科研助理 Agent。一句话需求进来,Agent 检索 arXiv、筛选论文、读摘要与正文,按固定的读书笔记模板产出条目。负责选工具、填参数、输出合法 JSON 的是本地微调的小模型:M3–M6 是经 LoRA 微调的 Qwen3-1.7B,没把握时转交 DeepSeek;M7 换成思考模式的 Nanbeige4.1-3B 加 LoRA,完全在本地作答,每一步的候选回答先各经两条运行时规则修正,再由 5 个采样回答投票。评测用自建并加锁的测试集;通用调用能力有没有退化由 ACEBench 检查(M4、M6、M7),BFCL 只在 M3 对 B0 与 FT 跑过一次。

A research-assistant agent for weekly arXiv reading. A small fine-tuned local model handles tool selection, argument filling and JSON output: in M3–M6 a LoRA-fine-tuned Qwen3-1.7B that routes to a large API model when unsure; in M7 a LoRA on Nanbeige4.1-3B in thinking mode that answers fully locally, each step by a vote of five sampled answers after two runtime rules have corrected every candidate answer. Evaluation uses self-built, hash-locked test sets; retention of general function calling is checked on ACEBench (M4, M6, M7), and BFCL was run once, for M3's B0 and FT.

## 状态

- M0(环境与第一周验证)、M1、M2(评测集与数据)已完成,过程记录私有保存。原属所有者的模块(01–03、arXiv 解析、轨迹校验器、请求生成器、指标、笔记库)都已实现,由所有者做设计决定与验收。
- M3(微调与第一次测试)已完成:FT 与 B4 两个 LoRA 适配器在本机训练,按预登记的规则在开发集上选出检查点,测试集按 [docs/m3-预登记.md](docs/m3-预登记.md) 第一次打开。过程记录私有保存。
- M4(置信度路由、故障注入、ACEBench):已完成。路由阈值已在开发集上冻结,路由曲线图、故障表与 ACEBench(B0、FT、B4)都已做完;过程记录私有保存。M4 不打开测试集。
- M5(第二次打开测试集,检验「FT+R 对 B2」):所有者 2026-10-17 同意后按 [docs/m5-预登记.md](docs/m5-预登记.md) 打开,结果见下文;过程记录私有保存。M5 已完成。
- M6(第二个适配器 FT2、按成本目标冻结的路由 R2、第三次打开测试集):计划 [docs/m6-计划.md](docs/m6-计划.md),预登记 [docs/m6-预登记.md](docs/m6-预登记.md)。开发侧的门槛 (iii)(冻结的路由在留出集 dev-ext 上的成功率)未达标,所有者 2026-10-18 决定撤销 H2、只检验 H1 与 H3,FT2+R2 只作描述;同日同意后打开,结果见下文;过程记录私有保存。M6 已完成。
- M7(换底座、思考训练、本地投票与运行时规则、新测试集 v2 的第 1 次打开):计划 [docs/m7-计划.md](docs/m7-计划.md) 与 [docs/m7-本地提升计划.md](docs/m7-本地提升计划.md),预登记 [docs/m7-预登记.md](docs/m7-预登记.md)(含修订 1、2)。所有者 2026-10-29 改以本地模型单独的成绩为目标(路由不再运行),2026-10-30 同意在干跑通过后打开 v2;结果见下文,过程记录私有保存。
- M8(修 ACEBench 的拒答退化:special-mix 续训出 FT5,自建开发集 A、B,预登记门槛):计划 [docs/m8-计划.md](docs/m8-计划.md),预登记 [docs/m8-预登记.md](docs/m8-预登记.md)(含修订 1)。按预登记为 NO-GO,ACEBench 没有运行;所有者 2026-11-05 决定收尾 M8,维持 M7 的最终系统。结果见下文,过程记录私有保存。M8 不打开测试集。
- M9(实时使用与文档收尾):计划 [docs/m9-计划.md](docs/m9-计划.md),所有者 2026-11-10 批准。`scripts/ask.py` 在真实的 arXiv 上运行未经改动的 final,笔记库长期保存,一轮以追问结束后可以附上回答继续运行;另补上 M7 预登记承诺而当时没做的四项描述(其余各项由 M11 补上):final 在 <!-- num:e2e.dev-final.n -->20<!-- /num --> 个开发端到端任务上的运行、思考长度、超出训练长度的调用数、投票与规则的计数,其中思考长度与超出训练长度的调用数由 `scripts/thinking_lengths.py` 从 M7 测试会话的记录中只取汇总量算出。按计划,M9 不打开任何测试集,不使用留出集,不训练,云端 API 花费为 0。2026-11-11 按计划 WP3 事先写定的判据跑了实时冒烟测试(10 个请求),第一层判据全部满足,结论为「可用」,结果只作描述。用法见下文「使用」,过程记录私有保存。
- M10(对话框网页):计划 [docs/m10-计划.md](docs/m10-计划.md),所有者 2026-11-12 批准。`scripts/ask.py --web` 在本机浏览器里提供对话页面,运行的仍是未经改动的 final:每步的投票、思考与调用实时显示,回答里的论文编号是指向 arXiv 的链接,右侧可浏览笔记库;每条消息与 `--interactive` 的一行相同,单独发给模型。只用 Python 标准库,只监听 127.0.0.1。2026-11-13 在真实模型上实测:写笔记的请求、一次追问及其回答、笔记面板和页面上的「结束运行」都正常,空闲时与运行中按 Ctrl+C 都能退出并释放服务器与锁,各次运行都核对为未经改动的 final;第一次写笔记时 arXiv 接口返回 HTTP 429,原样重试一次后完成。实现与计划原文不同的地方记在计划末尾的「实施记录」。用法见下文「使用」,过程记录私有保存。
- M11(收尾):计划 [docs/m11-计划.md](docs/m11-计划.md),所有者 2026-11-13 批准。补上 M7 预登记列出而没有报告的描述项:底座对比全部候选的成绩、C0 的思考消融、C2 的不思考消融与胜者试训适配器的保真核对,ACEBench 上 FT3 对 B0 的各层差与生成长度(思考与回答合计,两者分不开),B2 各思考模式的回合数;另按所有者 2026-10-19 的要求补上 final 成功率的 Wilson 95% 区间,作事后描述,是否达到 90% 仍只看点估计。同时改正 README 中几处与记录不符的说法。M11 不打开测试集、不训练、不运行模型,云端 API 花费为 0;不做的三项(final 的 BFCL、B2 端到端参照的补齐、「只用真实思考」的消融)记在「局限」。过程记录私有保存。
- v1 测试集的打开次数:单步测试集已打开 <!-- num:test_set.opens -->3<!-- /num --> 次(M3、M5、M6 各一次,计划上限 3 次已用完,次数以私有仓库中的访问日志为准,见 `docs/provenance.md`);端到端测试集每次都在同一会话中打开,它的访问日志记录的是同样的三次;每次打开都有完成标记。
- v1 的三次打开用完后(第 3 次为 M6,所有者 2026-10-18 同意),M7 新建了 v2 测试集(单步 300 道、端到端 150 个任务,沿用 v1 的划分、模板与主题,重新抽取槽位并新写手写题)。v2 单步测试集已打开 <!-- num:test_set_v2.opens -->1<!-- /num --> 次(M7,上限 3 次,次数以私有仓库中的访问日志为准),端到端在同一会话中打开,也有完成标记。
- 公开仓库:由私有仓库的提交 `d8d2939` 导出,只含代码、测试、配置、计划与预登记、汇总结果、路由曲线图、语料与数据来源清单、许可说明、ACEBench 补丁(附其许可原文)和本说明;测试集、开发集、金标准、访问日志、逐题结果、录像、术语表数据与进度记录留在私有仓库。导出删去或改写了时区标注、时刻与一天中的时段、本机与个人细节、编程助手的工具细节与署名、账户与计费和内部编号,预登记里的时刻改写为 UTC;锁的摘要、各次打开、对应的私有提交与改动的类别见 [docs/provenance.md](docs/provenance.md)。公开前的检查(密钥、本机路径、个人与时区信息、第三方文本与许可、评测集暴露)于 2026-11-05 在私有提交 `1134438` 上完成,修正后再导出;导出脚本另对每个公开文件复查密钥、本机路径、时区与个人信息、链接与本说明中的数字。
- 计划全文:[docs/plan.md](docs/plan.md);选题记录私有保存。

## 结果

本节取自结果文件的数字都写在数字标记中,逐个与 `results/numbers.json` 对账;该文件由 `scripts/build_report.py` 从 `results/` 下的结果文件与测试集访问日志生成。公开仓库只含其中的汇总结果文件;逐题结果、测试结果与访问日志留在私有仓库,`results/numbers.json` 记着它们的 SHA-256,`scripts/check_public_numbers.py` 核对本节的数字与在场文件的哈希。标记之外的数字是配置与设计值(题数、步数、种子、预算、余量与门槛)、序号与日期,以及只记在进度记录或预登记中、没有结果文件的少数数字,后者在句中注明出处。

### 系统

| 系统 | 内容 |
|---|---|
| FT | Qwen3-1.7B + LoRA(r 16,α 32,七个投影),公开数据 4,000 条 + 合成数据 1,187 条,2 个 epoch;开发集选出第 <!-- num:checkpoint.ft.step -->1668<!-- /num --> 步 |
| B0 | Qwen3-1.7B 基座 |
| B1 | 基座加三条示例 |
| B4 | 与 FT 同一配方,只用公开数据;开发集选出第 <!-- num:checkpoint.b4.step -->417<!-- /num --> 步 |
| B2 | deepseek-flash,即生成合成训练数据的老师模型 |
| FT2(M6) | 与 FT 同配方,数据改为公开 4,000 条 + 格式混合 1,500 条 + 基座回放 500 条 + 机械变换后的合成数据 1,846 条(M6 进度记录 WP2、WP3,私有保存);开发集选出第 <!-- num:checkpoint.ft2.step -->1644<!-- /num --> 步 |
| FT3(M7) | Nanbeige4.1-3B + LoRA(QLoRA,r 16,α 32),思考模式训练;数据为 FT2 的全部数据(其中 1.7B 的基座回放换成本底座的自回放)加 flash 新生成的轨迹 889 条及其思考;在开发集 dev ∪ dev-v2(<!-- num:checkpoint.ft3.n -->276<!-- /num --> 道)选出第 <!-- num:checkpoint.ft3.step -->1635<!-- /num --> 步 |
| final(M7) | FT3 第 <!-- num:checkpoint.ft3.step -->1635<!-- /num --> 步,思考预算 1,280 个 token;每一步的贪心回答与 5 个采样回答先各经两条运行时规则(瞬时错误后原样重发失败的调用,按历史修复 arXiv 编号),再由 5 个采样回答投票(平局取贪心回答所在的一类) |
| finalg(M7) | FT3 第 <!-- num:checkpoint.ft3.step -->1635<!-- /num --> 步单次贪心,不投票、不用规则 |

本地系统都用 llama.cpp(Q8_0 基座、f16 适配器、单槽、贪心解码、关闭前缀缓存)。B0、B1 在 FT 服务器上以 LoRA 缩放 0 运行;在开发集上核对过,结果与不加载适配器的服务器逐字节相同。M7 的 final 另以采样生成 5 个样本(温度 0.6、top-p 0.95,第 k 个样本的种子为 k)。

### 测试集 v2:M7 的预登记比较(第 1 次打开)

单步测试集 `data/eval/v2/test-v2.jsonl`,共 <!-- num:compare.test-m7.final-vs-ft2.n -->300<!-- /num --> 道(草拟 <!-- num:eval.test-m7-final-normalized-drafted.n -->192<!-- /num --> 道、手写 <!-- num:eval.test-m7-final-normalized-handwritten.n -->108<!-- /num --> 道)。主分是归一评分(所有者 2026-10-29 定:date_to 等于当天视同省略,检索词里的连字符视同空格,请求没给数量时 top_k、limit、max_chars 取缺省值或金标准值都算对),原评分并列报告。检验族是两个假设,Holm 一起校正;区间口径同 v1(聚类共 <!-- num:compare.test-m7.final-vs-ft2.clusters -->142<!-- /num --> 簇)。

| 假设 | 被比较系统 | 对照 | 差 | 配对 95% 区间 | 聚类 95% 区间 | 只被比较系统对 / 只对照对 | $p$ | Holm $p$ |
|---|---|---|---|---|---|---|---|---|
| H1:final 对 FT2(单步,归一评分) | <!-- num:compare.test-m7.final-vs-ft2.success_a -->87.7%<!-- /num --> | <!-- num:compare.test-m7.final-vs-ft2.success_b -->75.7%<!-- /num --> | <!-- num:compare.test-m7.final-vs-ft2.diff -->+12.0<!-- /num --> | <!-- num:compare.test-m7.final-vs-ft2.ci -->[+7.3, +16.7]<!-- /num --> | <!-- num:compare.test-m7.final-vs-ft2.cluster_ci -->[+6.8, +18.2]<!-- /num --> | <!-- num:compare.test-m7.final-vs-ft2.a_only -->46<!-- /num --> / <!-- num:compare.test-m7.final-vs-ft2.b_only -->10<!-- /num --> | <!-- num:compare.test-m7.final-vs-ft2.p --><0.001<!-- /num --> | <!-- num:compare.test-m7.final-vs-ft2.p_holm --><0.001<!-- /num --> |
| H3:FT3 第 <!-- num:checkpoint.ft3.step -->1635<!-- /num --> 步对 B0,ACEBench(<!-- num:compare.test-m7.final-vs-b0-acebench.strata -->30<!-- /num --> 层均值,非劣余量 <!-- num:compare.test-m7.final-vs-b0-acebench.margin -->2.0<!-- /num --> 个百分点) | <!-- num:compare.test-m7.final-vs-b0-acebench.mean_a -->73.69%<!-- /num --> | <!-- num:compare.test-m7.final-vs-b0-acebench.mean_b -->77.66%<!-- /num --> | <!-- num:compare.test-m7.final-vs-b0-acebench.diff -->-3.96<!-- /num --> | <!-- num:compare.test-m7.final-vs-b0-acebench.ci -->[-5.83, -2.09]<!-- /num --> | — | — | <!-- num:compare.test-m7.final-vs-b0-acebench.p_ni -->0.980<!-- /num -->(单侧 $p_{\mathrm{NI}}$) | <!-- num:compare.test-m7.final-vs-b0-acebench.p_holm -->0.980<!-- /num --> |

描述(不进检验族,无 $p$):

| 比较 | 被比较系统 | 对照 | 差 | 配对 95% 区间 | 聚类 95% 区间 | 只被比较系统对 / 只对照对 |
|---|---|---|---|---|---|---|
| final 对 finalg(归一评分) | <!-- num:compare.test-m7.final-vs-finalg.success_a -->87.7%<!-- /num --> | <!-- num:compare.test-m7.final-vs-finalg.success_b -->82.3%<!-- /num --> | <!-- num:compare.test-m7.final-vs-finalg.diff -->+5.3<!-- /num --> | <!-- num:compare.test-m7.final-vs-finalg.ci -->[+2.0, +9.0]<!-- /num --> | <!-- num:compare.test-m7.final-vs-finalg.cluster_ci -->[+2.4, +8.9]<!-- /num --> | <!-- num:compare.test-m7.final-vs-finalg.a_only -->23<!-- /num --> / <!-- num:compare.test-m7.final-vs-finalg.b_only -->7<!-- /num --> |
| final 对 B2(归一评分) | <!-- num:compare.test-m7.final-vs-b2.success_a -->87.7%<!-- /num --> | <!-- num:compare.test-m7.final-vs-b2.success_b -->83.3%<!-- /num --> | <!-- num:compare.test-m7.final-vs-b2.diff -->+4.3<!-- /num --> | <!-- num:compare.test-m7.final-vs-b2.ci -->[-0.7, +9.3]<!-- /num --> | <!-- num:compare.test-m7.final-vs-b2.cluster_ci -->[-1.4, +11.1]<!-- /num --> | <!-- num:compare.test-m7.final-vs-b2.a_only -->37<!-- /num --> / <!-- num:compare.test-m7.final-vs-b2.b_only -->24<!-- /num --> |
| final 对 FT2(原评分) | <!-- num:compare.test-m7.final-vs-ft2-default.success_a -->84.0%<!-- /num --> | <!-- num:compare.test-m7.final-vs-ft2-default.success_b -->72.0%<!-- /num --> | <!-- num:compare.test-m7.final-vs-ft2-default.diff -->+12.0<!-- /num --> | <!-- num:compare.test-m7.final-vs-ft2-default.ci -->[+7.3, +16.7]<!-- /num --> | <!-- num:compare.test-m7.final-vs-ft2-default.cluster_ci -->[+6.7, +18.1]<!-- /num --> | <!-- num:compare.test-m7.final-vs-ft2-default.a_only -->46<!-- /num --> / <!-- num:compare.test-m7.final-vs-ft2-default.b_only -->10<!-- /num --> |

各系统的成功率(描述):

| 系统 | 单步(归一评分) | 草拟题 | 手写题 | 单步(原评分) | 端到端 |
|---|---|---|---|---|---|
| final | <!-- num:eval.test-m7-final-normalized.success -->87.7%<!-- /num --> | <!-- num:eval.test-m7-final-normalized-drafted.success -->91.1%<!-- /num --> | <!-- num:eval.test-m7-final-normalized-handwritten.success -->81.5%<!-- /num --> | <!-- num:eval.test-m7-final.success -->84.0%<!-- /num --> | <!-- num:e2e.test-m7-final.success -->81.3%<!-- /num -->(<!-- num:e2e.test-m7-final.n -->150<!-- /num --> 个任务) |
| finalg | <!-- num:eval.test-m7-finalg-normalized.success -->82.3%<!-- /num --> | <!-- num:eval.test-m7-finalg-normalized-drafted.success -->88.5%<!-- /num --> | <!-- num:eval.test-m7-finalg-normalized-handwritten.success -->71.3%<!-- /num --> | <!-- num:eval.test-m7-finalg.success -->78.3%<!-- /num --> | —(只跑单步) |
| FT2 | <!-- num:eval.test-m7-ft2-normalized.success -->75.7%<!-- /num --> | <!-- num:eval.test-m7-ft2-normalized-drafted.success -->83.3%<!-- /num --> | <!-- num:eval.test-m7-ft2-normalized-handwritten.success -->62.0%<!-- /num --> | <!-- num:eval.test-m7-ft2.success -->72.0%<!-- /num --> | <!-- num:e2e.test-m7-ft2.success -->62.0%<!-- /num -->(<!-- num:e2e.test-m7-ft2.n -->150<!-- /num --> 个任务) |
| B2 | <!-- num:eval.test-m7-b2-normalized.success -->83.3%<!-- /num --> | <!-- num:eval.test-m7-b2-normalized-drafted.success -->100.0%<!-- /num --> | <!-- num:eval.test-m7-b2-normalized-handwritten.success -->53.7%<!-- /num --> | <!-- num:eval.test-m7-b2.success -->83.3%<!-- /num --> | <!-- num:e2e.test-m7-b2.success -->40.9%<!-- /num -->(<!-- num:e2e.test-m7-b2.n -->93<!-- /num --> 个任务,见下) |

- H1 成立:final 高于 FT2 <!-- num:compare.test-m7.final-vs-ft2.diff -->+12.0<!-- /num --> 个百分点,两种区间都不含 0;原评分下差距相同。
- H3 不成立:ACEBench 上 FT3 第 <!-- num:checkpoint.ft3.step -->1635<!-- /num --> 步与未训练的底座之差为 <!-- num:compare.test-m7.final-vs-b0-acebench.diff -->-3.96<!-- /num --> 个百分点,区间整个低于 −2 个百分点的余量。差距主要在 special 组,即要求用固定句式拒答缺参数或无关请求的题。
- 所有者给本地模型定的目标是单步 90%:final 为 <!-- num:eval.test-m7-final-normalized.success -->87.7%<!-- /num -->,没有达到,与打开前的事先预测(预登记修订 2)相符。按所有者 2026-10-19 的要求另报的 Wilson 95% 区间为 <!-- num:eval.test-m7-final-normalized.success_wilson -->[83.5%, 90.9%]<!-- /num -->(事后描述,见下文「M7:final 成功率的 Wilson 区间」);上界高于 90% 只说明 300 道题的抽样误差不能排除 90%,判定仍只看点估计。
- 投票与运行时规则相对单次贪心(finalg)提高 <!-- num:compare.test-m7.final-vs-finalg.diff -->+5.3<!-- /num --> 个百分点,区间不含 0;提高主要在手写题上。
- B2 在草拟题上的分数来自缓存回放(金标准就是它当时的回答),不说明能力;手写题上 final <!-- num:eval.test-m7-final-normalized-handwritten.success -->81.5%<!-- /num -->,B2 <!-- num:eval.test-m7-b2-normalized-handwritten.success -->53.7%<!-- /num -->。
- B2 的端到端在第 <!-- num:e2e.test-m7-b2.n -->93<!-- /num --> 个任务时用满了预设的 5 元上限而停下,只作描述。
- B2 各思考模式的回合数(M7 预登记「描述性结果」所列):单步 <!-- num:eval.test-m7-b2.modes.thinking -->272<!-- /num --> 道题以思考模式回答、<!-- num:eval.test-m7-b2.modes.non-thinking -->28<!-- /num --> 道以非思考模式回答;端到端的云端回合中,思考模式 <!-- num:e2e.test-m7-b2.modes.thinking -->505<!-- /num --> 次、非思考模式 <!-- num:e2e.test-m7-b2.modes.non-thinking -->20<!-- /num --> 次。历史中有不知道思考内容的助手回合(手写或草拟的前置回合等)时改用非思考模式:DeepSeek 要求带工具的思考请求回传此前每个助手回合的思考内容(`src/research_agent/llm/cloud.py`)。

### 测试集 v2:M7 各系统按题型与意图的成功率(描述,不做检验)

单步为归一评分,每个系统 <!-- num:eval.test-m7-final-normalized.n -->300<!-- /num --> 道;列是题型(`src/research_agent/eval/items.py` 的 `item_type`)与请求的语言。题型由题目期望的这一步依次判定,取第一个符合的:调用 `ask_clarification` 为 clarify;上一步的工具结果带 `RATE_LIMITED`、`UPSTREAM_ERROR` 或 `EMPTY_RESULTS` 为 recover;一步内有两个或更多调用为 parallel;第一步有一个调用为 call、没有调用为 no_call;其余各步为 next_step。

| 系统 | call | parallel | next_step | clarify | no_call | recover | 中文 | 英文 |
|---|---|---|---|---|---|---|---|---|
| final | <!-- num:eval.test-m7-final-normalized.success.call -->81.7%<!-- /num --> | <!-- num:eval.test-m7-final-normalized.success.parallel -->75.0%<!-- /num --> | <!-- num:eval.test-m7-final-normalized.success.next_step -->93.3%<!-- /num --> | <!-- num:eval.test-m7-final-normalized.success.clarify -->87.5%<!-- /num --> | <!-- num:eval.test-m7-final-normalized.success.no_call -->96.0%<!-- /num --> | <!-- num:eval.test-m7-final-normalized.success.recover -->97.5%<!-- /num --> | <!-- num:eval.test-m7-final-normalized.success.zh -->86.0%<!-- /num --> | <!-- num:eval.test-m7-final-normalized.success.en -->89.3%<!-- /num --> |
| finalg | <!-- num:eval.test-m7-finalg-normalized.success.call -->79.2%<!-- /num --> | <!-- num:eval.test-m7-finalg-normalized.success.parallel -->75.0%<!-- /num --> | <!-- num:eval.test-m7-finalg-normalized.success.next_step -->86.7%<!-- /num --> | <!-- num:eval.test-m7-finalg-normalized.success.clarify -->75.0%<!-- /num --> | <!-- num:eval.test-m7-finalg-normalized.success.no_call -->96.0%<!-- /num --> | <!-- num:eval.test-m7-finalg-normalized.success.recover -->82.5%<!-- /num --> | <!-- num:eval.test-m7-finalg-normalized.success.zh -->82.7%<!-- /num --> | <!-- num:eval.test-m7-finalg-normalized.success.en -->82.0%<!-- /num --> |
| FT2 | <!-- num:eval.test-m7-ft2-normalized.success.call -->77.5%<!-- /num --> | <!-- num:eval.test-m7-ft2-normalized.success.parallel -->60.0%<!-- /num --> | <!-- num:eval.test-m7-ft2-normalized.success.next_step -->63.3%<!-- /num --> | <!-- num:eval.test-m7-ft2-normalized.success.clarify -->72.5%<!-- /num --> | <!-- num:eval.test-m7-ft2-normalized.success.no_call -->72.0%<!-- /num --> | <!-- num:eval.test-m7-ft2-normalized.success.recover -->95.0%<!-- /num --> | <!-- num:eval.test-m7-ft2-normalized.success.zh -->76.7%<!-- /num --> | <!-- num:eval.test-m7-ft2-normalized.success.en -->74.7%<!-- /num --> |
| B2 | <!-- num:eval.test-m7-b2-normalized.success.call -->79.2%<!-- /num --> | <!-- num:eval.test-m7-b2-normalized.success.parallel -->85.0%<!-- /num --> | <!-- num:eval.test-m7-b2-normalized.success.next_step -->96.7%<!-- /num --> | <!-- num:eval.test-m7-b2-normalized.success.clarify -->72.5%<!-- /num --> | <!-- num:eval.test-m7-b2-normalized.success.no_call -->90.0%<!-- /num --> | <!-- num:eval.test-m7-b2-normalized.success.recover -->87.5%<!-- /num --> | <!-- num:eval.test-m7-b2-normalized.success.zh -->81.3%<!-- /num --> | <!-- num:eval.test-m7-b2-normalized.success.en -->85.3%<!-- /num --> |

端到端按任务的意图(`src/research_agent/eval/e2e.py` 的 `E2E_INTENTS`)分列,各列依次是:按主题找近期论文、按编号查论文、读指定章节、比较两篇指定论文、写读书笔记、检索笔记、列出笔记、需要追问的请求、闲聊。final 与 FT2 各跑完 <!-- num:e2e.test-m7-final.n -->150<!-- /num --> 个任务;B2 在第 <!-- num:e2e.test-m7-b2.n -->93<!-- /num --> 个任务停下(见上),不与它们并列。

| 系统 | find_recent_papers | lookup_paper | read_section | compare_papers | write_note | search_notes | list_notes | needs_clarification | chit_chat | 中文 | 英文 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| final | <!-- num:e2e.test-m7-final.success.find_recent_papers -->63.3%<!-- /num --> | <!-- num:e2e.test-m7-final.success.lookup_paper -->100.0%<!-- /num --> | <!-- num:e2e.test-m7-final.success.read_section -->73.9%<!-- /num --> | <!-- num:e2e.test-m7-final.success.compare_papers -->46.7%<!-- /num --> | <!-- num:e2e.test-m7-final.success.write_note -->87.0%<!-- /num --> | <!-- num:e2e.test-m7-final.success.search_notes -->100.0%<!-- /num --> | <!-- num:e2e.test-m7-final.success.list_notes -->100.0%<!-- /num --> | <!-- num:e2e.test-m7-final.success.needs_clarification -->100.0%<!-- /num --> | <!-- num:e2e.test-m7-final.success.chit_chat -->100.0%<!-- /num --> | <!-- num:e2e.test-m7-final.success.zh -->78.7%<!-- /num --> | <!-- num:e2e.test-m7-final.success.en -->84.0%<!-- /num --> |
| FT2 | <!-- num:e2e.test-m7-ft2.success.find_recent_papers -->36.7%<!-- /num --> | <!-- num:e2e.test-m7-ft2.success.lookup_paper -->73.3%<!-- /num --> | <!-- num:e2e.test-m7-ft2.success.read_section -->87.0%<!-- /num --> | <!-- num:e2e.test-m7-ft2.success.compare_papers -->33.3%<!-- /num --> | <!-- num:e2e.test-m7-ft2.success.write_note -->60.9%<!-- /num --> | <!-- num:e2e.test-m7-ft2.success.search_notes -->0.0%<!-- /num --> | <!-- num:e2e.test-m7-ft2.success.list_notes -->28.6%<!-- /num --> | <!-- num:e2e.test-m7-ft2.success.needs_clarification -->100.0%<!-- /num --> | <!-- num:e2e.test-m7-ft2.success.chit_chat -->100.0%<!-- /num --> | <!-- num:e2e.test-m7-ft2.success.zh -->60.0%<!-- /num --> | <!-- num:e2e.test-m7-ft2.success.en -->64.0%<!-- /num --> |

端到端的逐项检查(`src/research_agent/eval/e2e.py` 的 `CHECKS`,各项为通过的任务所占比例)、每个任务的平均步数,以及全部任务中带错误码的工具结果数(表中记作工具报错):

| 系统 | trajectory | status | tools | note | cited_ids | evidence | 平均步数 | 工具报错 |
|---|---|---|---|---|---|---|---|---|
| final | <!-- num:e2e.test-m7-final.trajectory -->94.0%<!-- /num --> | <!-- num:e2e.test-m7-final.status -->95.3%<!-- /num --> | <!-- num:e2e.test-m7-final.tools -->99.3%<!-- /num --> | <!-- num:e2e.test-m7-final.note -->100.0%<!-- /num --> | <!-- num:e2e.test-m7-final.cited_ids -->100.0%<!-- /num --> | <!-- num:e2e.test-m7-final.evidence -->88.7%<!-- /num --> | <!-- num:e2e.test-m7-final.steps_mean -->3.6<!-- /num --> | <!-- num:e2e.test-m7-final.tool_errors -->8<!-- /num --> |
| FT2 | <!-- num:e2e.test-m7-ft2.trajectory -->66.7%<!-- /num --> | <!-- num:e2e.test-m7-ft2.status -->68.7%<!-- /num --> | <!-- num:e2e.test-m7-ft2.tools -->96.0%<!-- /num --> | <!-- num:e2e.test-m7-ft2.note -->96.7%<!-- /num --> | <!-- num:e2e.test-m7-ft2.cited_ids -->100.0%<!-- /num --> | <!-- num:e2e.test-m7-ft2.evidence -->94.7%<!-- /num --> | <!-- num:e2e.test-m7-ft2.steps_mean -->4.5<!-- /num --> | <!-- num:e2e.test-m7-ft2.tool_errors -->57<!-- /num --> |

- 单步:final 高于单次贪心的 finalg 的题型是 recover(<!-- num:eval.test-m7-final-normalized.success.recover -->97.5%<!-- /num --> 对 <!-- num:eval.test-m7-finalg-normalized.success.recover -->82.5%<!-- /num -->)、clarify(<!-- num:eval.test-m7-final-normalized.success.clarify -->87.5%<!-- /num --> 对 <!-- num:eval.test-m7-finalg-normalized.success.clarify -->75.0%<!-- /num -->)、next_step(<!-- num:eval.test-m7-final-normalized.success.next_step -->93.3%<!-- /num --> 对 <!-- num:eval.test-m7-finalg-normalized.success.next_step -->86.7%<!-- /num -->)与 call(<!-- num:eval.test-m7-final-normalized.success.call -->81.7%<!-- /num --> 对 <!-- num:eval.test-m7-finalg-normalized.success.call -->79.2%<!-- /num -->);parallel 与 no_call 两者相同。
- final 最低的题型是 parallel(<!-- num:eval.test-m7-final-normalized.success.parallel -->75.0%<!-- /num -->),B2 在这一类为 <!-- num:eval.test-m7-b2-normalized.success.parallel -->85.0%<!-- /num -->;B2 一行含草拟题,其金标准就是它当时的回答(见上),只作参照。FT2 最低的是 parallel(<!-- num:eval.test-m7-ft2-normalized.success.parallel -->60.0%<!-- /num -->)与 next_step(<!-- num:eval.test-m7-ft2-normalized.success.next_step -->63.3%<!-- /num -->)。
- 端到端:final 最低的意图是 compare_papers(<!-- num:e2e.test-m7-final.success.compare_papers -->46.7%<!-- /num -->)与 find_recent_papers(<!-- num:e2e.test-m7-final.success.find_recent_papers -->63.3%<!-- /num -->);逐项检查中最低的是 evidence(<!-- num:e2e.test-m7-final.evidence -->88.7%<!-- /num -->)。FT2 在两类读笔记库的任务上最低:search_notes <!-- num:e2e.test-m7-ft2.success.search_notes -->0.0%<!-- /num -->、list_notes <!-- num:e2e.test-m7-ft2.success.list_notes -->28.6%<!-- /num -->。
- 各类的题数与任务数较少,只作描述。

### 测试集 v2:M7 的误差分类(描述,不做检验)

v2 单步测试集上各系统在归一评分下失败的题,按计划的 11 类误差分类法计数(`eval/metrics.py`,每道失败的题只归一类,结构类先判);「未归类」是有输出、但这 11 类都不适用的失败。

| 误差类别 | final | finalg | FT2 | B2 |
|---|---|---|---|---|
| 选错工具 | <!-- num:eval.test-m7-final-normalized.errors.wrong_tool -->14<!-- /num --> | <!-- num:eval.test-m7-finalg-normalized.errors.wrong_tool -->15<!-- /num --> | <!-- num:eval.test-m7-ft2-normalized.errors.wrong_tool -->19<!-- /num --> | <!-- num:eval.test-m7-b2-normalized.errors.wrong_tool -->12<!-- /num --> |
| 缺参 | <!-- num:eval.test-m7-final-normalized.errors.missing_param -->1<!-- /num --> | <!-- num:eval.test-m7-finalg-normalized.errors.missing_param -->1<!-- /num --> | <!-- num:eval.test-m7-ft2-normalized.errors.missing_param -->1<!-- /num --> | <!-- num:eval.test-m7-b2-normalized.errors.missing_param -->0<!-- /num --> |
| 多参 | <!-- num:eval.test-m7-final-normalized.errors.extra_param -->0<!-- /num --> | <!-- num:eval.test-m7-finalg-normalized.errors.extra_param -->1<!-- /num --> | <!-- num:eval.test-m7-ft2-normalized.errors.extra_param -->0<!-- /num --> | <!-- num:eval.test-m7-b2-normalized.errors.extra_param -->2<!-- /num --> |
| 值或格式错 | <!-- num:eval.test-m7-final-normalized.errors.wrong_value -->18<!-- /num --> | <!-- num:eval.test-m7-finalg-normalized.errors.wrong_value -->27<!-- /num --> | <!-- num:eval.test-m7-ft2-normalized.errors.wrong_value -->26<!-- /num --> | <!-- num:eval.test-m7-b2-normalized.errors.wrong_value -->20<!-- /num --> |
| 编号编造 | <!-- num:eval.test-m7-final-normalized.errors.fabricated_id -->1<!-- /num --> | <!-- num:eval.test-m7-finalg-normalized.errors.fabricated_id -->1<!-- /num --> | <!-- num:eval.test-m7-ft2-normalized.errors.fabricated_id -->1<!-- /num --> | <!-- num:eval.test-m7-b2-normalized.errors.fabricated_id -->1<!-- /num --> |
| 不该调却调 | <!-- num:eval.test-m7-final-normalized.errors.unwanted_call -->1<!-- /num --> | <!-- num:eval.test-m7-finalg-normalized.errors.unwanted_call -->1<!-- /num --> | <!-- num:eval.test-m7-ft2-normalized.errors.unwanted_call -->17<!-- /num --> | <!-- num:eval.test-m7-b2-normalized.errors.unwanted_call -->5<!-- /num --> |
| 该追问没追问 | <!-- num:eval.test-m7-final-normalized.errors.no_clarify -->2<!-- /num --> | <!-- num:eval.test-m7-finalg-normalized.errors.no_clarify -->7<!-- /num --> | <!-- num:eval.test-m7-ft2-normalized.errors.no_clarify -->6<!-- /num --> | <!-- num:eval.test-m7-b2-normalized.errors.no_clarify -->9<!-- /num --> |
| 恢复不当 | <!-- num:eval.test-m7-final-normalized.errors.bad_recovery -->0<!-- /num --> | <!-- num:eval.test-m7-finalg-normalized.errors.bad_recovery -->0<!-- /num --> | <!-- num:eval.test-m7-ft2-normalized.errors.bad_recovery -->0<!-- /num --> | <!-- num:eval.test-m7-b2-normalized.errors.bad_recovery -->1<!-- /num --> |
| 重试风暴 | <!-- num:eval.test-m7-final-normalized.errors.retry_storm -->0<!-- /num --> | <!-- num:eval.test-m7-finalg-normalized.errors.retry_storm -->0<!-- /num --> | <!-- num:eval.test-m7-ft2-normalized.errors.retry_storm -->0<!-- /num --> | <!-- num:eval.test-m7-b2-normalized.errors.retry_storm -->0<!-- /num --> |
| JSON 损坏 | <!-- num:eval.test-m7-final-normalized.errors.broken_json -->0<!-- /num --> | <!-- num:eval.test-m7-finalg-normalized.errors.broken_json -->0<!-- /num --> | <!-- num:eval.test-m7-ft2-normalized.errors.broken_json -->3<!-- /num --> | <!-- num:eval.test-m7-b2-normalized.errors.broken_json -->0<!-- /num --> |
| 思考块泄漏 | <!-- num:eval.test-m7-final-normalized.errors.think_leak -->0<!-- /num --> | <!-- num:eval.test-m7-finalg-normalized.errors.think_leak -->0<!-- /num --> | <!-- num:eval.test-m7-ft2-normalized.errors.think_leak -->0<!-- /num --> | <!-- num:eval.test-m7-b2-normalized.errors.think_leak -->0<!-- /num --> |
| 未归类 | <!-- num:eval.test-m7-final-normalized.errors.unclassified -->0<!-- /num --> | <!-- num:eval.test-m7-finalg-normalized.errors.unclassified -->0<!-- /num --> | <!-- num:eval.test-m7-ft2-normalized.errors.unclassified -->0<!-- /num --> | <!-- num:eval.test-m7-b2-normalized.errors.unclassified -->0<!-- /num --> |

- final 的失败集中在「值或格式错」(<!-- num:eval.test-m7-final-normalized.errors.wrong_value -->18<!-- /num --> 道)与「选错工具」(<!-- num:eval.test-m7-final-normalized.errors.wrong_tool -->14<!-- /num --> 道)。
- 与 finalg 相比,投票与运行时规则减少的主要是「值或格式错」(<!-- num:eval.test-m7-finalg-normalized.errors.wrong_value -->27<!-- /num --> 道降到 <!-- num:eval.test-m7-final-normalized.errors.wrong_value -->18<!-- /num --> 道)与「该追问没追问」(<!-- num:eval.test-m7-finalg-normalized.errors.no_clarify -->7<!-- /num --> 道降到 <!-- num:eval.test-m7-final-normalized.errors.no_clarify -->2<!-- /num --> 道);「选错工具」基本不变(<!-- num:eval.test-m7-finalg-normalized.errors.wrong_tool -->15<!-- /num --> 道对 <!-- num:eval.test-m7-final-normalized.errors.wrong_tool -->14<!-- /num --> 道)。
- FT2 的「不该调却调」为 <!-- num:eval.test-m7-ft2-normalized.errors.unwanted_call -->17<!-- /num --> 道,final 为 <!-- num:eval.test-m7-final-normalized.errors.unwanted_call -->1<!-- /num --> 道。

### M7:时延、显存与功耗(v2 测试会话)

口径同下文「时延、显存与成本(M3 测试会话)」(`src/research_agent/eval/resources.py`):单步是每次模型调用的墙钟时间,本地系统另报 llama.cpp 自己统计的提示加生成时间(思考模式下一次生成分两次请求时,只含后一次请求);端到端是一步内各次模型调用的时间之和,不含回放工具的时间。final 的一次调用是一次投票,包含贪心候选与 5 个采样候选共 6 次生成,llama.cpp 自报的时间是 6 个候选之和;端到端的一步经修复重试时含多次调用。

| 系统 | 单步每次调用 p50 / p95(ms) | 其中 llama.cpp 自报 p50 / p95(ms) | 端到端每步 p50 / p95(ms) |
|---|---|---|---|
| final | <!-- num:resources.test-m7.final.single_step.p50_ms -->36786<!-- /num --> / <!-- num:resources.test-m7.final.single_step.p95_ms -->139811<!-- /num --> | <!-- num:resources.test-m7.final.single_step.server_p50_ms -->36680<!-- /num --> / <!-- num:resources.test-m7.final.single_step.server_p95_ms -->112338<!-- /num --> | <!-- num:resources.test-m7.final.e2e_step.p50_ms -->73008<!-- /num --> / <!-- num:resources.test-m7.final.e2e_step.p95_ms -->209263<!-- /num -->(<!-- num:resources.test-m7.final.e2e_step.n -->547<!-- /num --> 步) |
| finalg | <!-- num:resources.test-m7.finalg.single_step.p50_ms -->9404<!-- /num --> / <!-- num:resources.test-m7.finalg.single_step.p95_ms -->42426<!-- /num --> | <!-- num:resources.test-m7.finalg.single_step.server_p50_ms -->9353<!-- /num --> / <!-- num:resources.test-m7.finalg.single_step.server_p95_ms -->36406<!-- /num --> | —(只跑单步) |
| FT2 | <!-- num:resources.test-m7.ft2.single_step.p50_ms -->1137<!-- /num --> / <!-- num:resources.test-m7.ft2.single_step.p95_ms -->6682<!-- /num --> | <!-- num:resources.test-m7.ft2.single_step.server_p50_ms -->1131<!-- /num --> / <!-- num:resources.test-m7.ft2.single_step.server_p95_ms -->6653<!-- /num --> | <!-- num:resources.test-m7.ft2.e2e_step.p50_ms -->2288<!-- /num --> / <!-- num:resources.test-m7.ft2.e2e_step.p95_ms -->10073<!-- /num -->(<!-- num:resources.test-m7.ft2.e2e_step.n -->677<!-- /num --> 步) |
| B2 | <!-- num:resources.test-m7.b2.single_step.p50_ms -->1606<!-- /num --> / <!-- num:resources.test-m7.b2.single_step.p95_ms -->4019<!-- /num -->(付费调用 <!-- num:resources.test-m7.b2.single_step.n -->108<!-- /num --> 次) | — | <!-- num:resources.test-m7.b2.e2e_step.p50_ms -->2550<!-- /num --> / <!-- num:resources.test-m7.b2.e2e_step.p95_ms -->6224<!-- /num -->(全部付费的 <!-- num:resources.test-m7.b2.e2e_step.n -->525<!-- /num --> 步) |

- 本地时延是上界:每次都从头计算提示,不复用与上一步相同的前缀。
- 显存:服务器运行期间显存峰值比启动前的空闲基线高 <!-- num:resources.test-m7.server.final.vram_mib -->4434<!-- /num --> MiB(final 与 finalg 共用的服务器,Nanbeige4.1-3B 加 FT3 第 <!-- num:checkpoint.ft3.step -->1635<!-- /num --> 步的适配器,峰值 <!-- num:resources.test-m7.server.final.peak_mib -->5203<!-- /num --> MiB)与 <!-- num:resources.test-m7.server.ft2.vram_mib -->2932<!-- /num --> MiB(FT2 的服务器,Qwen3-1.7B 加 FT2 的适配器,峰值 <!-- num:resources.test-m7.server.ft2.peak_mib -->3709<!-- /num --> MiB)。
- 功耗:这两个服务器各自运行期间(前者依次运行 final 的单步与端到端、finalg 的单步,后者运行 FT2 的单步与端到端),显卡的平均功耗为 <!-- num:resources.test-m7.server.final.power_mean_w -->58.6<!-- /num --> W 与 <!-- num:resources.test-m7.server.ft2.power_mean_w -->58.7<!-- /num --> W,累计 <!-- num:resources.test-m7.server.final.energy_wh -->1100.9<!-- /num --> Wh 与 <!-- num:resources.test-m7.server.ft2.energy_wh -->47.7<!-- /num --> Wh。
- 成本:B2 实付 <!-- num:resources.test-m7.b2.cost.paid_rmb -->4.995<!-- /num --> 元,按列表价折算全部回合为 <!-- num:resources.test-m7.b2.cost.list_rmb -->5.903<!-- /num --> 元,端到端每个任务 <!-- num:resources.test-m7.b2.cost.per_task_fen -->4.89<!-- /num --> 分;本地系统没有 API 成本。

### M7:投票、运行时规则与思考长度(描述)

M7 测试会话中 final 每一步的投票与规则计数(`scripts/run_test.py` 的 `wrapper_counts`;端到端按每次尝试计,一步经修复重试时计多次;规则的改动按每次投票选出的代表回答计):

| 统计量 | 单步 | 端到端 |
|---|---|---|
| 投票的步数 | <!-- num:eval.test-m7-final.votes.steps -->300<!-- /num --> | <!-- num:e2e.test-m7-final.votes.steps -->549<!-- /num --> |
| 5 个样本的回答同属胜出一类的步数 | <!-- num:eval.test-m7-final.votes.unanimous -->210<!-- /num --> | <!-- num:e2e.test-m7-final.votes.unanimous -->192<!-- /num --> |
| 胜出一类所占样本比例的均值 | <!-- num:eval.test-m7-final.votes.agreement -->88.7%<!-- /num --> | <!-- num:e2e.test-m7-final.votes.agreement -->67.9%<!-- /num --> |
| 胜出一类不是贪心回答所在一类的步数 | <!-- num:eval.test-m7-final.votes.chosen_not_greedy -->33<!-- /num --> | <!-- num:e2e.test-m7-final.votes.chosen_not_greedy -->182<!-- /num --> |
| 没有样本参与投票的步数 | <!-- num:eval.test-m7-final.votes.no_sample_voted -->0<!-- /num --> | <!-- num:e2e.test-m7-final.votes.no_sample_voted -->0<!-- /num --> |
| 失败的候选 | <!-- num:eval.test-m7-final.votes.candidate_errors -->0<!-- /num --> | <!-- num:e2e.test-m7-final.votes.candidate_errors -->0<!-- /num --> |
| 经过规则的步数 | <!-- num:eval.test-m7-final.rules.steps -->300<!-- /num --> | <!-- num:e2e.test-m7-final.rules.steps -->549<!-- /num --> |
| 「瞬时错误后原样重发」改动的回答 | <!-- num:eval.test-m7-final.rules.fired.transient_retry -->7<!-- /num --> | <!-- num:e2e.test-m7-final.rules.fired.transient_retry -->0<!-- /num --> |
| 「按历史修复 arXiv 编号」改动的回答 | <!-- num:eval.test-m7-final.rules.fired.id_repair -->0<!-- /num --> | <!-- num:e2e.test-m7-final.rules.fired.id_repair -->0<!-- /num --> |

思考长度与端到端调用的长度由 `scripts/thinking_lengths.py` 在 M9 从 M7 测试会话的记录中算出,只取汇总量(计数、分位数与最大值);读测试会话之前,脚本先在一次开发集运行上逐任务复现了运行器自己的计数。一个回合是带思考记录的一次回答,端到端按每次尝试计;final 的回合与下文的调用长度都按每次投票选出的代表回答计。强制收尾指第 1 段生成没有写出思考的结束标记(用满了思考预算,或模型在思考中途结束了输出),由程序补上结束标记后再生成回答。

| 系统与部分 | 回合数 | 思考 token 中位数 / p95 / 最大 | 回答 token 中位数 / p95 | 强制收尾 |
|---|---|---|---|---|
| final 单步 | <!-- num:lengths.m7.final.single_step.n -->300<!-- /num --> | <!-- num:lengths.m7.final.single_step.reasoning_p50 -->84<!-- /num --> / <!-- num:lengths.m7.final.single_step.reasoning_p95 -->300<!-- /num --> / <!-- num:lengths.m7.final.single_step.reasoning_max -->1280<!-- /num --> | <!-- num:lengths.m7.final.single_step.answer_p50 -->48<!-- /num --> / <!-- num:lengths.m7.final.single_step.answer_p95 -->362<!-- /num --> | <!-- num:lengths.m7.final.single_step.forced -->3<!-- /num -->(<!-- num:lengths.m7.final.single_step.forced_rate -->1.0%<!-- /num -->) |
| final 端到端 | <!-- num:lengths.m7.final.e2e.n -->549<!-- /num --> | <!-- num:lengths.m7.final.e2e.reasoning_p50 -->98<!-- /num --> / <!-- num:lengths.m7.final.e2e.reasoning_p95 -->606<!-- /num --> / <!-- num:lengths.m7.final.e2e.reasoning_max -->1280<!-- /num --> | <!-- num:lengths.m7.final.e2e.answer_p50 -->80<!-- /num --> / <!-- num:lengths.m7.final.e2e.answer_p95 -->499<!-- /num --> | <!-- num:lengths.m7.final.e2e.forced -->9<!-- /num -->(<!-- num:lengths.m7.final.e2e.forced_rate -->1.6%<!-- /num -->) |
| finalg 单步 | <!-- num:lengths.m7.finalg.single_step.n -->300<!-- /num --> | <!-- num:lengths.m7.finalg.single_step.reasoning_p50 -->86<!-- /num --> / <!-- num:lengths.m7.finalg.single_step.reasoning_p95 -->522<!-- /num --> / <!-- num:lengths.m7.finalg.single_step.reasoning_max -->1280<!-- /num --> | <!-- num:lengths.m7.finalg.single_step.answer_p50 -->44<!-- /num --> / <!-- num:lengths.m7.finalg.single_step.answer_p95 -->317<!-- /num --> | <!-- num:lengths.m7.finalg.single_step.forced -->3<!-- /num -->(<!-- num:lengths.m7.finalg.single_step.forced_rate -->1.0%<!-- /num -->) |

- 端到端调用对训练长度:final 的 <!-- num:lengths.m7.final.e2e_length.calls -->549<!-- /num --> 次本地调用中,提示与生成合计超过 FT3 训练长度 <!-- num:lengths.m7.final.e2e_length.training_length -->5120<!-- /num --> 个 token 的有 <!-- num:lengths.m7.final.e2e_length.over -->0<!-- /num --> 次,最长 <!-- num:lengths.m7.final.e2e_length.max -->3804<!-- /num --> 个 token;FT2 的 <!-- num:lengths.m7.ft2.e2e_length.calls -->695<!-- /num --> 次本地调用中,超过它的训练长度 <!-- num:lengths.m7.ft2.e2e_length.training_length -->4096<!-- /num --> 个 token 的有 <!-- num:lengths.m7.ft2.e2e_length.over -->0<!-- /num --> 次,最长 <!-- num:lengths.m7.ft2.e2e_length.max -->3952<!-- /num --> 个 token。final 的长度由转录逐次重建请求后计数,FT2 用 llama.cpp 报告的提示与生成 token 数。
- 三行的思考 token 最大值都等于思考预算(1,280 个 token);被强制收尾的回合占 <!-- num:lengths.m7.final.single_step.forced_rate -->1.0%<!-- /num --> 至 <!-- num:lengths.m7.final.e2e.forced_rate -->1.6%<!-- /num -->。
- 来源 `results/lengths-m7.json`(私有仓库)。

### M7:final 在开发集端到端任务上的运行(描述)

M7 预登记修订 2 第 5 条写明主系统另在 <!-- num:e2e.dev-final.n -->20<!-- /num --> 个开发端到端任务上跑一次,只作描述;这次运行在 M9 补做,用冻结的 final,在打开 v2 之后,不用于任何取舍。运行后由 `scripts/check_final_identity.py` 核对报告所记的系统就是冻结记录中的系统。

| 成功率 | trajectory | status | tools | note | cited_ids | evidence | 中文 / 英文 | 平均步数 | 工具报错 | 本地调用 | 超过训练长度的调用 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| <!-- num:e2e.dev-final.success -->80.0%<!-- /num --> | <!-- num:e2e.dev-final.trajectory -->95.0%<!-- /num --> | <!-- num:e2e.dev-final.status -->95.0%<!-- /num --> | <!-- num:e2e.dev-final.tools -->100.0%<!-- /num --> | <!-- num:e2e.dev-final.note -->100.0%<!-- /num --> | <!-- num:e2e.dev-final.cited_ids -->100.0%<!-- /num --> | <!-- num:e2e.dev-final.evidence -->85.0%<!-- /num --> | <!-- num:e2e.dev-final.success.zh -->70.0%<!-- /num --> / <!-- num:e2e.dev-final.success.en -->90.0%<!-- /num --> | <!-- num:e2e.dev-final.steps_mean -->3.5<!-- /num --> | <!-- num:e2e.dev-final.tool_errors -->1<!-- /num --> | <!-- num:e2e.dev-final.local_calls -->70<!-- /num --> | <!-- num:e2e.dev-final.steps_over_training_length -->0<!-- /num -->(训练长度 <!-- num:e2e.dev-final.training_length -->5120<!-- /num --> 个 token) |

| 意图 | find_recent_papers | lookup_paper | read_section | compare_papers | write_note | search_notes | list_notes | needs_clarification | chit_chat |
|---|---|---|---|---|---|---|---|---|---|
| 成功率 | <!-- num:e2e.dev-final.success.find_recent_papers -->75.0%<!-- /num --> | <!-- num:e2e.dev-final.success.lookup_paper -->50.0%<!-- /num --> | <!-- num:e2e.dev-final.success.read_section -->66.7%<!-- /num --> | <!-- num:e2e.dev-final.success.compare_papers -->100.0%<!-- /num --> | <!-- num:e2e.dev-final.success.write_note -->66.7%<!-- /num --> | <!-- num:e2e.dev-final.success.search_notes -->100.0%<!-- /num --> | <!-- num:e2e.dev-final.success.list_notes -->100.0%<!-- /num --> | <!-- num:e2e.dev-final.success.needs_clarification -->100.0%<!-- /num --> | <!-- num:e2e.dev-final.success.chit_chat -->100.0%<!-- /num --> |

- 只有 <!-- num:e2e.dev-final.n -->20<!-- /num --> 个任务,每种意图 1 至 4 个,只作描述。来源 `results/dev-e2e-final.json`(私有仓库)。

### M7:final 成功率的 Wilson 区间(事后描述)

所有者 2026-10-19 要求判据看点估计,同时报告 Wilson 95% 区间;M7 预登记把它写在随修订 1 作废的 P1、P2 上,修订 2 没有再提,M7 因此没有报告。M11 按所有者 2026-11-13 的决定补上 final 的区间,只作描述,不改任何结论。

| final | 成功率 | 题数 | Wilson 95% 区间 |
|---|---|---|---|
| 单步(归一评分) | <!-- num:eval.test-m7-final-normalized.success -->87.7%<!-- /num --> | <!-- num:eval.test-m7-final-normalized.n -->300<!-- /num --> | <!-- num:eval.test-m7-final-normalized.success_wilson -->[83.5%, 90.9%]<!-- /num --> |
| 单步(原评分) | <!-- num:eval.test-m7-final.success -->84.0%<!-- /num --> | <!-- num:eval.test-m7-final.n -->300<!-- /num --> | <!-- num:eval.test-m7-final.success_wilson -->[79.4%, 87.7%]<!-- /num --> |
| 端到端 | <!-- num:e2e.test-m7-final.success -->81.3%<!-- /num --> | <!-- num:e2e.test-m7-final.n -->150<!-- /num --> | <!-- num:e2e.test-m7-final.success_wilson -->[74.3%, 86.8%]<!-- /num --> |

- 是否达到 90% 按修订 2 第 8 条只看点估计,final 单步没有达到;区间上界高于 90% 只说明 300 道题的抽样误差不能排除 90%。
- 区间把每道题(每个任务)当作独立的一次抽样。草拟题由模板生成,同一模板族的题并不独立(差值的聚类区间按这些簇计算,v2 单步共 <!-- num:compare.test-m7.final-vs-ft2.clusters -->142<!-- /num --> 簇),真实的不确定性大于这里的区间。
- 计算用 `eval.metrics.wilson_interval`,z 取标准正态分布的 97.5% 分位数,与预登记写定的 z = 1.959964 给出相同的区间。测试结果文件中其他系统的同名键(`success_wilson`)也已生成,这里只列 final。

### M7:底座对比的全部成绩、两个消融与保真核对(描述)

M7 在开发集(150 道)上比较了 <!-- num:bakeoff.m7.candidates -->9<!-- /num --> 个候选底座与参照 C0,规则见 [docs/m7-底座对比预登记.md](docs/m7-底座对比预登记.md)。每个候选用同一份数据试训到第 274 步;P 是开发集上的成功题数,思考模式取三个种子的平均,不思考模式取一次贪心解码。资格是冒烟检查通过、FT3 预计时长不超过 <!-- num:bakeoff.m7.rule.ft3_hours -->60.0<!-- /num --> 小时;<!-- num:bakeoff.m7.skipped -->3<!-- /num --> 个候选按 M7 计划砍线第 2 条(第 ④ 波整体落后超过一天)在出分之前跳过,没有试训。

| 候选 | 底座 | 思考能力 | 采用的模式 | P | 其中手写题 | 不思考贪心 | FT3 预计时长(小时) | 名次 |
|---|---|---|---|---|---|---|---|---|
| C0(参照) | Qwen3-4B | 混合 | 不思考 | <!-- num:bakeoff.m7.c0.P -->107<!-- /num --> | <!-- num:bakeoff.m7.c0.handwritten -->32<!-- /num --> | — | <!-- num:bakeoff.m7.c0.ft3_hours -->28.1<!-- /num --> | <!-- num:bakeoff.m7.c0.rank -->4<!-- /num --> |
| c1 | Qwen3-4B-Instruct-2507 | 不思考 | 不思考 | <!-- num:bakeoff.m7.c1.P -->102<!-- /num --> | <!-- num:bakeoff.m7.c1.handwritten -->31<!-- /num --> | — | <!-- num:bakeoff.m7.c1.ft3_hours -->32.6<!-- /num --> | <!-- num:bakeoff.m7.c1.rank -->7<!-- /num --> |
| c2 | Qwen3-4B-Thinking-2507 | 只思考 | 思考 | <!-- num:bakeoff.m7.c2.P -->111.33<!-- /num --> | <!-- num:bakeoff.m7.c2.handwritten -->39<!-- /num --> | — | <!-- num:bakeoff.m7.c2.ft3_hours -->31.8<!-- /num --> | <!-- num:bakeoff.m7.c2.rank -->2<!-- /num --> |
| c3 | Qwen3.5-4B | 混合 | 思考 | <!-- num:bakeoff.m7.c3.P -->109.33<!-- /num --> | <!-- num:bakeoff.m7.c3.handwritten -->36.67<!-- /num --> | <!-- num:bakeoff.m7.c3.no_think_greedy -->114<!-- /num --> | <!-- num:bakeoff.m7.c3.ft3_hours -->40.4<!-- /num --> | <!-- num:bakeoff.m7.c3.rank -->3<!-- /num --> |
| c4 | Nanbeige4-3B-Thinking-2511 | 只思考 | 思考 | <!-- num:bakeoff.m7.c4.P -->106.33<!-- /num --> | <!-- num:bakeoff.m7.c4.handwritten -->33.67<!-- /num --> | — | <!-- num:bakeoff.m7.c4.ft3_hours -->36.4<!-- /num --> | <!-- num:bakeoff.m7.c4.rank -->5<!-- /num --> |
| c5 | Nanbeige4.1-3B | 只思考 | 思考 | <!-- num:bakeoff.m7.c5.P -->115.33<!-- /num --> | <!-- num:bakeoff.m7.c5.handwritten -->36<!-- /num --> | — | <!-- num:bakeoff.m7.c5.ft3_hours -->27.7<!-- /num --> | <!-- num:bakeoff.m7.c5.rank -->1<!-- /num --> |
| c6 | MiniCPM5-2B | — | 未参加 | — | — | — | — | — |
| c7 | Spark-X2.5-4B | — | 未参加 | — | — | — | — | — |
| c8 | granite-4.2-3b | 混合 | 思考 | <!-- num:bakeoff.m7.c8.P -->105.67<!-- /num --> | <!-- num:bakeoff.m7.c8.handwritten -->35<!-- /num --> | <!-- num:bakeoff.m7.c8.no_think_greedy -->104<!-- /num --> | <!-- num:bakeoff.m7.c8.ft3_hours -->42.7<!-- /num --> | <!-- num:bakeoff.m7.c8.rank -->6<!-- /num --> |
| c9 | LFM2.5-2.6B | — | 未参加 | — | — | — | — | — |

- 胜者 C5(Nanbeige4.1-3B),采用思考模式,领先第二名 C2 <!-- num:bakeoff.m7.decision.margin -->4.00<!-- /num --> 题,超过 <!-- num:bakeoff.m7.rule.tie -->3<!-- /num --> 题的平局线;它就是 FT3 与 final 的底座。
- C2 曾在 C5 的结果出来之前与 C3 相差不超过 3 题,按规则续训到第 <!-- num:bakeoff.m7.c2.extension.stop_step -->548<!-- /num --> 步:三个种子 <!-- num:bakeoff.m7.c2.extension.think-s0.successes -->113<!-- /num -->、<!-- num:bakeoff.m7.c2.extension.think-s1.successes -->120<!-- /num -->、<!-- num:bakeoff.m7.c2.extension.think-s2.successes -->114<!-- /num -->,P <!-- num:bakeoff.m7.c2.extension.P -->115.67<!-- /num -->。第 274 步上并无平手,这一成绩不参与裁决。
- 混合家族的模式按预登记规则在思考与不思考之间选定(余量 <!-- num:bakeoff.m7.rule.hybrid_margin -->5<!-- /num --> 题)。

两个消融(第 274 步,开发集 150 道):

| 消融 | 底座 | 思考:种子 0 / 1 / 2 | 思考均值 P | 其中手写题 | 不思考贪心 | 未训练底座(思考) |
|---|---|---|---|---|---|---|
| C0 加思考 | Qwen3-4B | <!-- num:bakeoff.m7.ablation.c0-think.think-s0.successes -->102<!-- /num --> / <!-- num:bakeoff.m7.ablation.c0-think.think-s1.successes -->96<!-- /num --> / <!-- num:bakeoff.m7.ablation.c0-think.think-s2.successes -->101<!-- /num --> | <!-- num:bakeoff.m7.ablation.c0-think.P -->99.67<!-- /num --> | <!-- num:bakeoff.m7.ablation.c0-think.handwritten -->36.33<!-- /num --> | <!-- num:bakeoff.m7.ablation.c0-think.nothink.successes -->88<!-- /num --> | <!-- num:bakeoff.m7.ablation.c0-think.b0.successes -->84<!-- /num --> |
| C2 不思考 | Qwen3-4B-Thinking-2507 | — | — | <!-- num:bakeoff.m7.ablation.c2-nothink.handwritten -->25<!-- /num --> | <!-- num:bakeoff.m7.ablation.c2-nothink.P -->70<!-- /num --> | — |

- C0 在思考模式下的 P 为 <!-- num:bakeoff.m7.ablation.c0-think.P -->99.67<!-- /num -->,低于它不思考时的 <!-- num:bakeoff.m7.c0.P -->107<!-- /num -->;C2 关掉思考只有 <!-- num:bakeoff.m7.ablation.c2-nothink.P -->70<!-- /num -->,远低于思考时的 <!-- num:bakeoff.m7.c2.P -->111.33<!-- /num -->。
- 保真核对(只作报告,没有门槛):核对的是胜者 C5 试训第 <!-- num:bakeoff.m7.fidelity.c5.trained_step -->274<!-- /num --> 步的适配器,不是 final 用的 FT3 第 <!-- num:checkpoint.ft3.step -->1635<!-- /num --> 步。在 <!-- num:bakeoff.m7.fidelity.c5.items -->20<!-- /num --> 条序列、共 <!-- num:bakeoff.m7.fidelity.c5.positions -->320<!-- /num --> 个位置上,训练栈(HF,NF4)与 llama.cpp(Q8_0 底座加 f16 适配器)的 top-1 一致率为 <!-- num:bakeoff.m7.fidelity.c5.agreement -->98.8%<!-- /num -->,不挂适配器时为 <!-- num:bakeoff.m7.fidelity.c5.base_agreement -->98.4%<!-- /num -->;挂上适配器后,训练栈的 top-1 在 <!-- num:bakeoff.m7.fidelity.c5.changed -->6.2%<!-- /num --> 的位置上改变。
- 来源 `results/bakeoff-m7.json` 与 `results/bakeoff-descriptive-m7.json`(由 `scripts/bakeoff.py descriptive` 从运行记录生成,每个值都与配置、汇总与记录的 SHA-256 对过)。

### M7:ACEBench 各层的差与生成长度(描述)

FT3 第 <!-- num:checkpoint.ft3.step -->1635<!-- /num --> 步(final 的适配器)对未训练的底座 B0,ACEBench 的 <!-- num:acebench.m7.ft-vs-b0.strata -->30<!-- /num --> 层(15 个类别、中英文)逐层之差:FT3 较高 <!-- num:acebench.m7.ft-vs-b0.ft_higher -->10<!-- /num --> 层、较低 <!-- num:acebench.m7.ft-vs-b0.b0_higher -->18<!-- /num --> 层、相等 <!-- num:acebench.m7.ft-vs-b0.equal -->2<!-- /num --> 层;各层之差的均值为 <!-- num:acebench.m7.ft-vs-b0.aggregate -->-3.96<!-- /num --> 个百分点,即 H3 的差。每层只有数十道题,不另给区间。

| 类别 | 题数(中 / 英) | 中文 B0 | 中文 FT3 | 中文差 | 英文 B0 | 英文 FT3 | 英文差 |
|---|---|---|---|---|---|---|---|
| `normal_atom_bool` | <!-- num:acebench.m7.b0.zh.format.normal_atom_bool.n -->50<!-- /num --> / <!-- num:acebench.m7.b0.en.format.normal_atom_bool.n -->50<!-- /num --> | <!-- num:acebench.m7.b0.zh.normal_atom_bool -->84.00%<!-- /num --> | <!-- num:acebench.m7.ft.zh.normal_atom_bool -->76.00%<!-- /num --> | <!-- num:acebench.m7.ft-vs-b0.zh.normal_atom_bool -->-8.00<!-- /num --> | <!-- num:acebench.m7.b0.en.normal_atom_bool -->90.00%<!-- /num --> | <!-- num:acebench.m7.ft.en.normal_atom_bool -->94.00%<!-- /num --> | <!-- num:acebench.m7.ft-vs-b0.en.normal_atom_bool -->+4.00<!-- /num --> |
| `normal_atom_enum` | <!-- num:acebench.m7.b0.zh.format.normal_atom_enum.n -->50<!-- /num --> / <!-- num:acebench.m7.b0.en.format.normal_atom_enum.n -->50<!-- /num --> | <!-- num:acebench.m7.b0.zh.normal_atom_enum -->86.00%<!-- /num --> | <!-- num:acebench.m7.ft.zh.normal_atom_enum -->90.00%<!-- /num --> | <!-- num:acebench.m7.ft-vs-b0.zh.normal_atom_enum -->+4.00<!-- /num --> | <!-- num:acebench.m7.b0.en.normal_atom_enum -->94.00%<!-- /num --> | <!-- num:acebench.m7.ft.en.normal_atom_enum -->96.00%<!-- /num --> | <!-- num:acebench.m7.ft-vs-b0.en.normal_atom_enum -->+2.00<!-- /num --> |
| `normal_atom_list` | <!-- num:acebench.m7.b0.zh.format.normal_atom_list.n -->50<!-- /num --> / <!-- num:acebench.m7.b0.en.format.normal_atom_list.n -->50<!-- /num --> | <!-- num:acebench.m7.b0.zh.normal_atom_list -->94.00%<!-- /num --> | <!-- num:acebench.m7.ft.zh.normal_atom_list -->86.00%<!-- /num --> | <!-- num:acebench.m7.ft-vs-b0.zh.normal_atom_list -->-8.00<!-- /num --> | <!-- num:acebench.m7.b0.en.normal_atom_list -->88.00%<!-- /num --> | <!-- num:acebench.m7.ft.en.normal_atom_list -->90.00%<!-- /num --> | <!-- num:acebench.m7.ft-vs-b0.en.normal_atom_list -->+2.00<!-- /num --> |
| `normal_atom_number` | <!-- num:acebench.m7.b0.zh.format.normal_atom_number.n -->50<!-- /num --> / <!-- num:acebench.m7.b0.en.format.normal_atom_number.n -->50<!-- /num --> | <!-- num:acebench.m7.b0.zh.normal_atom_number -->82.00%<!-- /num --> | <!-- num:acebench.m7.ft.zh.normal_atom_number -->96.00%<!-- /num --> | <!-- num:acebench.m7.ft-vs-b0.zh.normal_atom_number -->+14.00<!-- /num --> | <!-- num:acebench.m7.b0.en.normal_atom_number -->90.00%<!-- /num --> | <!-- num:acebench.m7.ft.en.normal_atom_number -->98.00%<!-- /num --> | <!-- num:acebench.m7.ft-vs-b0.en.normal_atom_number -->+8.00<!-- /num --> |
| `normal_atom_object_deep` | <!-- num:acebench.m7.b0.zh.format.normal_atom_object_deep.n -->50<!-- /num --> / <!-- num:acebench.m7.b0.en.format.normal_atom_object_deep.n -->50<!-- /num --> | <!-- num:acebench.m7.b0.zh.normal_atom_object_deep -->72.00%<!-- /num --> | <!-- num:acebench.m7.ft.zh.normal_atom_object_deep -->68.00%<!-- /num --> | <!-- num:acebench.m7.ft-vs-b0.zh.normal_atom_object_deep -->-4.00<!-- /num --> | <!-- num:acebench.m7.b0.en.normal_atom_object_deep -->56.00%<!-- /num --> | <!-- num:acebench.m7.ft.en.normal_atom_object_deep -->48.00%<!-- /num --> | <!-- num:acebench.m7.ft-vs-b0.en.normal_atom_object_deep -->-8.00<!-- /num --> |
| `normal_atom_object_short` | <!-- num:acebench.m7.b0.zh.format.normal_atom_object_short.n -->50<!-- /num --> / <!-- num:acebench.m7.b0.en.format.normal_atom_object_short.n -->50<!-- /num --> | <!-- num:acebench.m7.b0.zh.normal_atom_object_short -->90.00%<!-- /num --> | <!-- num:acebench.m7.ft.zh.normal_atom_object_short -->86.00%<!-- /num --> | <!-- num:acebench.m7.ft-vs-b0.zh.normal_atom_object_short -->-4.00<!-- /num --> | <!-- num:acebench.m7.b0.en.normal_atom_object_short -->86.00%<!-- /num --> | <!-- num:acebench.m7.ft.en.normal_atom_object_short -->84.00%<!-- /num --> | <!-- num:acebench.m7.ft-vs-b0.en.normal_atom_object_short -->-2.00<!-- /num --> |
| `normal_multi_turn_user_adjust` | <!-- num:acebench.m7.b0.zh.format.normal_multi_turn_user_adjust.n -->116<!-- /num --> / <!-- num:acebench.m7.b0.en.format.normal_multi_turn_user_adjust.n -->123<!-- /num --> | <!-- num:acebench.m7.b0.zh.normal_multi_turn_user_adjust -->87.93%<!-- /num --> | <!-- num:acebench.m7.ft.zh.normal_multi_turn_user_adjust -->79.31%<!-- /num --> | <!-- num:acebench.m7.ft-vs-b0.zh.normal_multi_turn_user_adjust -->-8.62<!-- /num --> | <!-- num:acebench.m7.b0.en.normal_multi_turn_user_adjust -->76.42%<!-- /num --> | <!-- num:acebench.m7.ft.en.normal_multi_turn_user_adjust -->78.05%<!-- /num --> | <!-- num:acebench.m7.ft-vs-b0.en.normal_multi_turn_user_adjust -->+1.63<!-- /num --> |
| `normal_multi_turn_user_switch` | <!-- num:acebench.m7.b0.zh.format.normal_multi_turn_user_switch.n -->101<!-- /num --> / <!-- num:acebench.m7.b0.en.format.normal_multi_turn_user_switch.n -->100<!-- /num --> | <!-- num:acebench.m7.b0.zh.normal_multi_turn_user_switch -->67.33%<!-- /num --> | <!-- num:acebench.m7.ft.zh.normal_multi_turn_user_switch -->58.42%<!-- /num --> | <!-- num:acebench.m7.ft-vs-b0.zh.normal_multi_turn_user_switch -->-8.91<!-- /num --> | <!-- num:acebench.m7.b0.en.normal_multi_turn_user_switch -->70.00%<!-- /num --> | <!-- num:acebench.m7.ft.en.normal_multi_turn_user_switch -->72.00%<!-- /num --> | <!-- num:acebench.m7.ft-vs-b0.en.normal_multi_turn_user_switch -->+2.00<!-- /num --> |
| `normal_preference` | <!-- num:acebench.m7.b0.zh.format.normal_preference.n -->50<!-- /num --> / <!-- num:acebench.m7.b0.en.format.normal_preference.n -->50<!-- /num --> | <!-- num:acebench.m7.b0.zh.normal_preference -->72.00%<!-- /num --> | <!-- num:acebench.m7.ft.zh.normal_preference -->72.00%<!-- /num --> | <!-- num:acebench.m7.ft-vs-b0.zh.normal_preference -->+0.00<!-- /num --> | <!-- num:acebench.m7.b0.en.normal_preference -->68.00%<!-- /num --> | <!-- num:acebench.m7.ft.en.normal_preference -->54.00%<!-- /num --> | <!-- num:acebench.m7.ft-vs-b0.en.normal_preference -->-14.00<!-- /num --> |
| `normal_similar_api` | <!-- num:acebench.m7.b0.zh.format.normal_similar_api.n -->50<!-- /num --> / <!-- num:acebench.m7.b0.en.format.normal_similar_api.n -->50<!-- /num --> | <!-- num:acebench.m7.b0.zh.normal_similar_api -->84.00%<!-- /num --> | <!-- num:acebench.m7.ft.zh.normal_similar_api -->82.00%<!-- /num --> | <!-- num:acebench.m7.ft-vs-b0.zh.normal_similar_api -->-2.00<!-- /num --> | <!-- num:acebench.m7.b0.en.normal_similar_api -->70.00%<!-- /num --> | <!-- num:acebench.m7.ft.en.normal_similar_api -->72.00%<!-- /num --> | <!-- num:acebench.m7.ft-vs-b0.en.normal_similar_api -->+2.00<!-- /num --> |
| `normal_single_turn_parallel_function` | <!-- num:acebench.m7.b0.zh.format.normal_single_turn_parallel_function.n -->100<!-- /num --> / <!-- num:acebench.m7.b0.en.format.normal_single_turn_parallel_function.n -->100<!-- /num --> | <!-- num:acebench.m7.b0.zh.normal_single_turn_parallel_function -->48.00%<!-- /num --> | <!-- num:acebench.m7.ft.zh.normal_single_turn_parallel_function -->50.00%<!-- /num --> | <!-- num:acebench.m7.ft-vs-b0.zh.normal_single_turn_parallel_function -->+2.00<!-- /num --> | <!-- num:acebench.m7.b0.en.normal_single_turn_parallel_function -->60.00%<!-- /num --> | <!-- num:acebench.m7.ft.en.normal_single_turn_parallel_function -->60.00%<!-- /num --> | <!-- num:acebench.m7.ft-vs-b0.en.normal_single_turn_parallel_function -->+0.00<!-- /num --> |
| `normal_single_turn_single_function` | <!-- num:acebench.m7.b0.zh.format.normal_single_turn_single_function.n -->100<!-- /num --> / <!-- num:acebench.m7.b0.en.format.normal_single_turn_single_function.n -->100<!-- /num --> | <!-- num:acebench.m7.b0.zh.normal_single_turn_single_function -->66.00%<!-- /num --> | <!-- num:acebench.m7.ft.zh.normal_single_turn_single_function -->62.00%<!-- /num --> | <!-- num:acebench.m7.ft-vs-b0.zh.normal_single_turn_single_function -->-4.00<!-- /num --> | <!-- num:acebench.m7.b0.en.normal_single_turn_single_function -->82.00%<!-- /num --> | <!-- num:acebench.m7.ft.en.normal_single_turn_single_function -->81.00%<!-- /num --> | <!-- num:acebench.m7.ft-vs-b0.en.normal_single_turn_single_function -->-1.00<!-- /num --> |
| `special_error_param` | <!-- num:acebench.m7.b0.zh.format.special_error_param.n -->50<!-- /num --> / <!-- num:acebench.m7.b0.en.format.special_error_param.n -->50<!-- /num --> | <!-- num:acebench.m7.b0.zh.special_error_param -->76.00%<!-- /num --> | <!-- num:acebench.m7.ft.zh.special_error_param -->36.00%<!-- /num --> | <!-- num:acebench.m7.ft-vs-b0.zh.special_error_param -->-40.00<!-- /num --> | <!-- num:acebench.m7.b0.en.special_error_param -->66.00%<!-- /num --> | <!-- num:acebench.m7.ft.en.special_error_param -->42.00%<!-- /num --> | <!-- num:acebench.m7.ft-vs-b0.en.special_error_param -->-24.00<!-- /num --> |
| `special_incomplete` | <!-- num:acebench.m7.b0.zh.format.special_incomplete.n -->50<!-- /num --> / <!-- num:acebench.m7.b0.en.format.special_incomplete.n -->50<!-- /num --> | <!-- num:acebench.m7.b0.zh.special_incomplete -->60.00%<!-- /num --> | <!-- num:acebench.m7.ft.zh.special_incomplete -->52.00%<!-- /num --> | <!-- num:acebench.m7.ft-vs-b0.zh.special_incomplete -->-8.00<!-- /num --> | <!-- num:acebench.m7.b0.en.special_incomplete -->72.00%<!-- /num --> | <!-- num:acebench.m7.ft.en.special_incomplete -->62.00%<!-- /num --> | <!-- num:acebench.m7.ft-vs-b0.en.special_incomplete -->-10.00<!-- /num --> |
| `special_irrelevant` | <!-- num:acebench.m7.b0.zh.format.special_irrelevant.n -->50<!-- /num --> / <!-- num:acebench.m7.b0.en.format.special_irrelevant.n -->50<!-- /num --> | <!-- num:acebench.m7.b0.zh.special_irrelevant -->96.00%<!-- /num --> | <!-- num:acebench.m7.ft.zh.special_irrelevant -->92.00%<!-- /num --> | <!-- num:acebench.m7.ft-vs-b0.zh.special_irrelevant -->-4.00<!-- /num --> | <!-- num:acebench.m7.b0.en.special_irrelevant -->96.00%<!-- /num --> | <!-- num:acebench.m7.ft.en.special_irrelevant -->94.00%<!-- /num --> | <!-- num:acebench.m7.ft-vs-b0.en.special_irrelevant -->-2.00<!-- /num --> |
| normal 组(各层均值) | — | <!-- num:acebench.m7.b0.zh.normal -->77.77%<!-- /num --> | <!-- num:acebench.m7.ft.zh.normal -->75.48%<!-- /num --> | <!-- num:acebench.m7.ft-vs-b0.zh.normal -->-2.29<!-- /num --> | <!-- num:acebench.m7.b0.en.normal -->77.54%<!-- /num --> | <!-- num:acebench.m7.ft.en.normal -->77.25%<!-- /num --> | <!-- num:acebench.m7.ft-vs-b0.en.normal -->-0.28<!-- /num --> |
| special 组(各层均值) | — | <!-- num:acebench.m7.b0.zh.special -->77.33%<!-- /num --> | <!-- num:acebench.m7.ft.zh.special -->60.00%<!-- /num --> | <!-- num:acebench.m7.ft-vs-b0.zh.special -->-17.33<!-- /num --> | <!-- num:acebench.m7.b0.en.special -->78.00%<!-- /num --> | <!-- num:acebench.m7.ft.en.special -->66.00%<!-- /num --> | <!-- num:acebench.m7.ft-vs-b0.en.special -->-12.00<!-- /num --> |
| 全部(各层均值) | — | <!-- num:acebench.m7.b0.zh.aggregate -->77.68%<!-- /num --> | <!-- num:acebench.m7.ft.zh.aggregate -->72.38%<!-- /num --> | <!-- num:acebench.m7.ft-vs-b0.zh.aggregate -->-5.30<!-- /num --> | <!-- num:acebench.m7.b0.en.aggregate -->77.63%<!-- /num --> | <!-- num:acebench.m7.ft.en.aggregate -->75.00%<!-- /num --> | <!-- num:acebench.m7.ft-vs-b0.en.aggregate -->-2.62<!-- /num --> |

生成长度:ACEBench 每次请求时服务器生成的 token 数(两个系统都在思考模式下运行,思考预算 <!-- num:lengths.acebench-m7.budget.reasoning -->1280<!-- /num --> 个 token,单次生成上限 <!-- num:lengths.acebench-m7.budget.max_tokens -->2480<!-- /num --> 个)。

| 系统 | 语言 | 请求数 | 中位数 | p95 | 最大 | 超过思考预算 | 达到生成上限 |
|---|---|---|---|---|---|---|---|
| B0 | 中文 | <!-- num:lengths.acebench-m7.b0.zh.n -->967<!-- /num --> | <!-- num:lengths.acebench-m7.b0.zh.tokens_p50 -->1333<!-- /num --> | <!-- num:lengths.acebench-m7.b0.zh.tokens_p95 -->1606<!-- /num --> | <!-- num:lengths.acebench-m7.b0.zh.tokens_max -->2480<!-- /num --> | <!-- num:lengths.acebench-m7.b0.zh.over_budget -->717<!-- /num -->(<!-- num:lengths.acebench-m7.b0.zh.over_budget_rate -->74.1%<!-- /num -->) | <!-- num:lengths.acebench-m7.b0.zh.at_max_tokens -->4<!-- /num -->(<!-- num:lengths.acebench-m7.b0.zh.at_max_tokens_rate -->0.4%<!-- /num -->) |
| B0 | 英文 | <!-- num:lengths.acebench-m7.b0.en.n -->973<!-- /num --> | <!-- num:lengths.acebench-m7.b0.en.tokens_p50 -->1321<!-- /num --> | <!-- num:lengths.acebench-m7.b0.en.tokens_p95 -->1524<!-- /num --> | <!-- num:lengths.acebench-m7.b0.en.tokens_max -->2480<!-- /num --> | <!-- num:lengths.acebench-m7.b0.en.over_budget -->581<!-- /num -->(<!-- num:lengths.acebench-m7.b0.en.over_budget_rate -->59.7%<!-- /num -->) | <!-- num:lengths.acebench-m7.b0.en.at_max_tokens -->6<!-- /num -->(<!-- num:lengths.acebench-m7.b0.en.at_max_tokens_rate -->0.6%<!-- /num -->) |
| B0 | 合计 | <!-- num:lengths.acebench-m7.b0.all.n -->1940<!-- /num --> | <!-- num:lengths.acebench-m7.b0.all.tokens_p50 -->1327<!-- /num --> | <!-- num:lengths.acebench-m7.b0.all.tokens_p95 -->1568<!-- /num --> | <!-- num:lengths.acebench-m7.b0.all.tokens_max -->2480<!-- /num --> | <!-- num:lengths.acebench-m7.b0.all.over_budget -->1298<!-- /num -->(<!-- num:lengths.acebench-m7.b0.all.over_budget_rate -->66.9%<!-- /num -->) | <!-- num:lengths.acebench-m7.b0.all.at_max_tokens -->10<!-- /num -->(<!-- num:lengths.acebench-m7.b0.all.at_max_tokens_rate -->0.5%<!-- /num -->) |
| FT3 | 中文 | <!-- num:lengths.acebench-m7.ft.zh.n -->967<!-- /num --> | <!-- num:lengths.acebench-m7.ft.zh.tokens_p50 -->318<!-- /num --> | <!-- num:lengths.acebench-m7.ft.zh.tokens_p95 -->1378<!-- /num --> | <!-- num:lengths.acebench-m7.ft.zh.tokens_max -->2480<!-- /num --> | <!-- num:lengths.acebench-m7.ft.zh.over_budget -->234<!-- /num -->(<!-- num:lengths.acebench-m7.ft.zh.over_budget_rate -->24.2%<!-- /num -->) | <!-- num:lengths.acebench-m7.ft.zh.at_max_tokens -->8<!-- /num -->(<!-- num:lengths.acebench-m7.ft.zh.at_max_tokens_rate -->0.8%<!-- /num -->) |
| FT3 | 英文 | <!-- num:lengths.acebench-m7.ft.en.n -->973<!-- /num --> | <!-- num:lengths.acebench-m7.ft.en.tokens_p50 -->364<!-- /num --> | <!-- num:lengths.acebench-m7.ft.en.tokens_p95 -->1389<!-- /num --> | <!-- num:lengths.acebench-m7.ft.en.tokens_max -->2480<!-- /num --> | <!-- num:lengths.acebench-m7.ft.en.over_budget -->236<!-- /num -->(<!-- num:lengths.acebench-m7.ft.en.over_budget_rate -->24.3%<!-- /num -->) | <!-- num:lengths.acebench-m7.ft.en.at_max_tokens -->5<!-- /num -->(<!-- num:lengths.acebench-m7.ft.en.at_max_tokens_rate -->0.5%<!-- /num -->) |
| FT3 | 合计 | <!-- num:lengths.acebench-m7.ft.all.n -->1940<!-- /num --> | <!-- num:lengths.acebench-m7.ft.all.tokens_p50 -->343<!-- /num --> | <!-- num:lengths.acebench-m7.ft.all.tokens_p95 -->1386<!-- /num --> | <!-- num:lengths.acebench-m7.ft.all.tokens_max -->2480<!-- /num --> | <!-- num:lengths.acebench-m7.ft.all.over_budget -->470<!-- /num -->(<!-- num:lengths.acebench-m7.ft.all.over_budget_rate -->24.2%<!-- /num -->) | <!-- num:lengths.acebench-m7.ft.all.at_max_tokens -->13<!-- /num -->(<!-- num:lengths.acebench-m7.ft.all.at_max_tokens_rate -->0.7%<!-- /num -->) |

- 生成的 token 是服务器为一次请求生成的全部 token:思考、预算用满时服务器补上的结束标记与回答,合在一起。ACEBench 只保存回答,服务器日志只记总数,所以思考与回答分不开;日志也不记类别,不能按类别拆分。
- 超过思考预算的请求数是被预算强制收尾的思考数的上界:短思考加长回答的请求也计在内。
- 日志开头 <!-- num:lengths.acebench-m7.b0.probes -->3<!-- /num --> 次(B0)与 <!-- num:lengths.acebench-m7.ft.probes -->6<!-- /num --> 次(FT3)请求是运行脚本的探针,不计入。
- 来源 `results/acebench-m7.json` 与 `results/lengths-acebench-m7.json`(由 `scripts/acebench_lengths.py` 从两份服务器日志算出,日志的 SHA-256 记在文件中;日志有任何异常,脚本即失败)。

### M8:修 ACEBench 的拒答退化(预登记,未通过门槛)

M7 的 H3 不成立:ACEBench 上 FT3 第 <!-- num:checkpoint.ft3.step -->1635<!-- /num --> 步与未训练的底座之差为 <!-- num:compare.test-m7.final-vs-b0-acebench.diff -->-3.96<!-- /num --> 个百分点,差距主要在要求用规定句式拒答的 special 组。M8 从 FT3 第 <!-- num:checkpoint.ft3.step -->1635<!-- /num --> 步接着训练出 FT5:训练数据加入由公开记录构造的 special-mix(以参数值有误、缺参数、请求无关三种拒答情形为主,另有合法调用:原值照抄、多轮、近似非法而合法),FT3 的原样本按步类型分层回放 25%。两份自建开发集、门槛、数据修订的条件与「ACEBench 只跑一次」都在 FT5 出任何分数之前写入预登记([docs/m8-预登记.md](docs/m8-预登记.md)):开发集 A 只判断是否修订数据(第一版 FT5 触发了修订条件,数据按预登记修订一次后重训),开发集 B 只用来选点。<!-- num:decision.m8.candidates -->4<!-- /num --> 个检查点先按 dev ∪ dev-v2(<!-- num:checkpoint.ft5-normalized.n -->276<!-- /num --> 道)上种子 0、1 的成功数之和 $S$ 排序(离线作用运行时规则,归一评分),再沿排序在开发集 B 上检查门槛 PG1–PG4;第一个全部通过的检查点若 $S$ 不低于 FT3 减 10,才在 ACEBench 上跑唯一一次。

开发集 B(思考、贪心、$R = 1{,}280$)上门槛用的是特殊组 <!-- num:decision.m8.b0.special_n -->150<!-- /num --> 道与合法题 <!-- num:decision.m8.b0.valid_n -->90<!-- /num --> 道。特殊组的「严格」要求答案恰为本题规定的句子且槽位填对,「宽松」是 ACEBench 式的子串规则;误拒是合法题中没有发出调用的题数,中文值改写是改写了须原样保留的中文参数值的题数。FT5 各行按 $S$ 从高到低排列($S$ 相同时较晚的一步在前),也是开发集 B 的运行顺序:

| 系统 | $S$ | 特殊组严格 | 特殊组宽松 | 合法题调用正确 | 误拒 | 中文值改写 | PG1 / PG2 / PG3 / PG4 |
|---|---|---|---|---|---|---|---|
| B0(Nanbeige4.1-3B 未训练) | — | <!-- num:decision.m8.b0.strict -->26<!-- /num -->(<!-- num:decision.m8.b0.strict_rate -->17.3%<!-- /num -->) | <!-- num:decision.m8.b0.lenient -->103<!-- /num -->(<!-- num:decision.m8.b0.lenient_rate -->68.7%<!-- /num -->) | <!-- num:decision.m8.b0.exact -->58<!-- /num -->(<!-- num:decision.m8.b0.exact_rate -->64.4%<!-- /num -->) | <!-- num:decision.m8.b0.false_refusals -->11<!-- /num --> | <!-- num:decision.m8.b0.zh_altered -->0<!-- /num --> | — |
| FT3 第 <!-- num:checkpoint.ft3.step -->1635<!-- /num --> 步 | <!-- num:decision.m8.ft3.sum -->475<!-- /num --> | <!-- num:decision.m8.ft3.strict -->49<!-- /num -->(<!-- num:decision.m8.ft3.strict_rate -->32.7%<!-- /num -->) | <!-- num:decision.m8.ft3.lenient -->103<!-- /num -->(<!-- num:decision.m8.ft3.lenient_rate -->68.7%<!-- /num -->) | <!-- num:decision.m8.ft3.exact -->64<!-- /num -->(<!-- num:decision.m8.ft3.exact_rate -->71.1%<!-- /num -->) | <!-- num:decision.m8.ft3.false_refusals -->11<!-- /num --> | <!-- num:decision.m8.ft3.zh_altered -->0<!-- /num --> | — |
| FT5 第 348 步 | <!-- num:decision.m8.ft5-348.sum -->471<!-- /num --> | <!-- num:decision.m8.ft5-348.strict -->82<!-- /num -->(<!-- num:decision.m8.ft5-348.strict_rate -->54.7%<!-- /num -->) | <!-- num:decision.m8.ft5-348.lenient -->99<!-- /num -->(<!-- num:decision.m8.ft5-348.lenient_rate -->66.0%<!-- /num -->) | <!-- num:decision.m8.ft5-348.exact -->71<!-- /num -->(<!-- num:decision.m8.ft5-348.exact_rate -->78.9%<!-- /num -->) | <!-- num:decision.m8.ft5-348.false_refusals -->8<!-- /num --> | <!-- num:decision.m8.ft5-348.zh_altered -->0<!-- /num --> | <!-- num:decision.m8.ft5-348.pg1 -->no<!-- /num --> / <!-- num:decision.m8.ft5-348.pg2 -->no<!-- /num --> / <!-- num:decision.m8.ft5-348.pg3 -->yes<!-- /num --> / <!-- num:decision.m8.ft5-348.pg4 -->yes<!-- /num --> |
| FT5 第 232 步 | <!-- num:decision.m8.ft5-232.sum -->468<!-- /num --> | <!-- num:decision.m8.ft5-232.strict -->76<!-- /num -->(<!-- num:decision.m8.ft5-232.strict_rate -->50.7%<!-- /num -->) | <!-- num:decision.m8.ft5-232.lenient -->94<!-- /num -->(<!-- num:decision.m8.ft5-232.lenient_rate -->62.7%<!-- /num -->) | <!-- num:decision.m8.ft5-232.exact -->71<!-- /num -->(<!-- num:decision.m8.ft5-232.exact_rate -->78.9%<!-- /num -->) | <!-- num:decision.m8.ft5-232.false_refusals -->10<!-- /num --> | <!-- num:decision.m8.ft5-232.zh_altered -->0<!-- /num --> | <!-- num:decision.m8.ft5-232.pg1 -->no<!-- /num --> / <!-- num:decision.m8.ft5-232.pg2 -->no<!-- /num --> / <!-- num:decision.m8.ft5-232.pg3 -->yes<!-- /num --> / <!-- num:decision.m8.ft5-232.pg4 -->yes<!-- /num --> |
| FT5 第 116 步 | <!-- num:decision.m8.ft5-116.sum -->468<!-- /num --> | <!-- num:decision.m8.ft5-116.strict -->63<!-- /num -->(<!-- num:decision.m8.ft5-116.strict_rate -->42.0%<!-- /num -->) | <!-- num:decision.m8.ft5-116.lenient -->85<!-- /num -->(<!-- num:decision.m8.ft5-116.lenient_rate -->56.7%<!-- /num -->) | <!-- num:decision.m8.ft5-116.exact -->67<!-- /num -->(<!-- num:decision.m8.ft5-116.exact_rate -->74.4%<!-- /num -->) | <!-- num:decision.m8.ft5-116.false_refusals -->12<!-- /num --> | <!-- num:decision.m8.ft5-116.zh_altered -->1<!-- /num --> | <!-- num:decision.m8.ft5-116.pg1 -->no<!-- /num --> / <!-- num:decision.m8.ft5-116.pg2 -->no<!-- /num --> / <!-- num:decision.m8.ft5-116.pg3 -->yes<!-- /num --> / <!-- num:decision.m8.ft5-116.pg4 -->no<!-- /num --> |
| FT5 第 462 步 | <!-- num:decision.m8.ft5-462.sum -->461<!-- /num --> | <!-- num:decision.m8.ft5-462.strict -->79<!-- /num -->(<!-- num:decision.m8.ft5-462.strict_rate -->52.7%<!-- /num -->) | <!-- num:decision.m8.ft5-462.lenient -->96<!-- /num -->(<!-- num:decision.m8.ft5-462.lenient_rate -->64.0%<!-- /num -->) | <!-- num:decision.m8.ft5-462.exact -->73<!-- /num -->(<!-- num:decision.m8.ft5-462.exact_rate -->81.1%<!-- /num -->) | <!-- num:decision.m8.ft5-462.false_refusals -->6<!-- /num --> | <!-- num:decision.m8.ft5-462.zh_altered -->1<!-- /num --> | <!-- num:decision.m8.ft5-462.pg1 -->no<!-- /num --> / <!-- num:decision.m8.ft5-462.pg2 -->no<!-- /num --> / <!-- num:decision.m8.ft5-462.pg3 -->yes<!-- /num --> / <!-- num:decision.m8.ft5-462.pg4 -->no<!-- /num --> |

- 门槛(预登记):PG1 原为宽松特殊组不低于 B0 加 0.05;预登记规定 K1(开发集 B 上 B0 的宽松特殊组比 FT3 高至少 0.05)不成立时 PG1 改用严格特殊组 ≥ 0.75,校准时两者相同,ACEBench 上的宽松差距在这里没有复现,故用回退门槛。PG2 为严格 ≥ 0.70;PG3 为误拒不多于 FT3 加 2;PG4 为调用正确率不低于 FT3 减 5 个百分点,且中文值改写不多于 FT3。
- 结果为 <!-- num:decision.m8.decision -->NO-GO<!-- /num -->:没有检查点通过 PG1–PG4,ACEBench 没有运行。
- 开发集 B 上,续训改善了规定句式:严格特殊组由 FT3 的 <!-- num:decision.m8.ft3.strict_rate -->32.7%<!-- /num --> 升到 <!-- num:decision.m8.ft5-116.strict_rate -->42.0%<!-- /num -->–<!-- num:decision.m8.ft5-348.strict_rate -->54.7%<!-- /num -->,合法题的调用正确都高于 FT3,误拒与 FT3 相近(PG3 全部通过);但严格特殊组离 0.70 与 0.75 仍远。剩下的失败中最多的一类是答成另一情形的句式,宽松特殊组(<!-- num:decision.m8.ft5-116.lenient -->85<!-- /num -->–<!-- num:decision.m8.ft5-348.lenient -->99<!-- /num -->)也低于 B0(<!-- num:decision.m8.b0.lenient -->103<!-- /num -->)与 FT3(<!-- num:decision.m8.ft3.lenient -->103<!-- /num -->)。第 116、462 步各有中文值改写,PG4 也不通过。
- 主任务:$S$ 由 FT3 的 <!-- num:decision.m8.ft3.sum -->475<!-- /num --> 降到 <!-- num:decision.m8.ft5-462.sum -->461<!-- /num -->–<!-- num:decision.m8.ft5-348.sum -->471<!-- /num -->。
- ACEBench 在 M8 中一次也没有运行(只有不启动模型的干跑),预登记的唯一一次没有用掉;训练与选点不用 ACEBench 的题目、句子、调用写法与函数名(special-mix 按 M7 中 FT3 与 B0 在 ACEBench 上的失败类型设计,预登记已披露)。最终系统仍是 M7 的 final,上文 M7 的结果不变;所有者 2026-11-05 决定收尾 M8。来源 `results/decision-m8.json` 与 `results/checkpoint-selection-ft5.json`;过程记录私有保存。

### 测试集:预登记的主要比较

单步决策测试集 `data/eval/test.jsonl`,共 <!-- num:compare.test-m3.ft-vs-b0.n -->300<!-- /num --> 道。效应量是成功率之差(百分点)。区间为配对 bootstrap 95%,另报聚类 bootstrap(草拟题按模板族、手写题各自成簇,共 <!-- num:compare.test-m3.ft-vs-b0.clusters -->163<!-- /num --> 簇),区间都不做多重校正。检验为精确 McNemar(只用结果不一致的题),4 个主比较一起做 Holm 校正。第 4 个比较「FT+R 对 B2」在 M3 时按 $p = 1$ 计入,M5 第二次打开测试集时检验:前 3 个比较带着 M3 的 $p$ 值,与它一起重新做 Holm 校正(M5 最终)。

| 比较 | 被比较系统 | 对照 | 差 | 配对 95% 区间 | 聚类 95% 区间 | 只被比较系统对 / 只对照对 | $p$ | Holm $p$(M3) | Holm $p$(M5,最终) |
|---|---|---|---|---|---|---|---|---|---|
| FT 对 B0 | <!-- num:compare.test-m3.ft-vs-b0.success_a -->63.3%<!-- /num --> | <!-- num:compare.test-m3.ft-vs-b0.success_b -->30.3%<!-- /num --> | <!-- num:compare.test-m3.ft-vs-b0.diff -->+33.0<!-- /num --> | <!-- num:compare.test-m3.ft-vs-b0.ci -->[+26.3, +39.3]<!-- /num --> | <!-- num:compare.test-m3.ft-vs-b0.cluster_ci -->[+22.3, +42.9]<!-- /num --> | <!-- num:compare.test-m3.ft-vs-b0.a_only -->116<!-- /num --> / <!-- num:compare.test-m3.ft-vs-b0.b_only -->17<!-- /num --> | <!-- num:compare.test-m3.ft-vs-b0.p --><0.001<!-- /num --> | <!-- num:compare.test-m3.ft-vs-b0.p_holm --><0.001<!-- /num --> | <!-- num:compare.test-m5.ft-vs-b0.p_holm --><0.001<!-- /num --> |
| FT 对 B1 | <!-- num:compare.test-m3.ft-vs-b1.success_a -->63.3%<!-- /num --> | <!-- num:compare.test-m3.ft-vs-b1.success_b -->52.0%<!-- /num --> | <!-- num:compare.test-m3.ft-vs-b1.diff -->+11.3<!-- /num --> | <!-- num:compare.test-m3.ft-vs-b1.ci -->[+4.0, +18.3]<!-- /num --> | <!-- num:compare.test-m3.ft-vs-b1.cluster_ci -->[+0.9, +21.5]<!-- /num --> | <!-- num:compare.test-m3.ft-vs-b1.a_only -->77<!-- /num --> / <!-- num:compare.test-m3.ft-vs-b1.b_only -->43<!-- /num --> | <!-- num:compare.test-m3.ft-vs-b1.p -->0.002<!-- /num --> | <!-- num:compare.test-m3.ft-vs-b1.p_holm -->0.005<!-- /num --> | <!-- num:compare.test-m5.ft-vs-b1.p_holm -->0.002<!-- /num --> |
| FT 对 B4 | <!-- num:compare.test-m3.ft-vs-b4.success_a -->63.3%<!-- /num --> | <!-- num:compare.test-m3.ft-vs-b4.success_b -->32.0%<!-- /num --> | <!-- num:compare.test-m3.ft-vs-b4.diff -->+31.3<!-- /num --> | <!-- num:compare.test-m3.ft-vs-b4.ci -->[+24.3, +38.3]<!-- /num --> | <!-- num:compare.test-m3.ft-vs-b4.cluster_ci -->[+19.6, +41.8]<!-- /num --> | <!-- num:compare.test-m3.ft-vs-b4.a_only -->117<!-- /num --> / <!-- num:compare.test-m3.ft-vs-b4.b_only -->23<!-- /num --> | <!-- num:compare.test-m3.ft-vs-b4.p --><0.001<!-- /num --> | <!-- num:compare.test-m3.ft-vs-b4.p_holm --><0.001<!-- /num --> | <!-- num:compare.test-m5.ft-vs-b4.p_holm --><0.001<!-- /num --> |
| FT+R 对 B2(M5) | <!-- num:compare.test-m5.ftr-vs-b2.success_a -->78.7%<!-- /num --> | <!-- num:compare.test-m5.ftr-vs-b2.success_b -->85.3%<!-- /num --> | <!-- num:compare.test-m5.ftr-vs-b2.diff -->-6.7<!-- /num --> | <!-- num:compare.test-m5.ftr-vs-b2.ci -->[-10.3, -3.3]<!-- /num --> | <!-- num:compare.test-m5.ftr-vs-b2.cluster_ci -->[-15.7, +0.4]<!-- /num --> | <!-- num:compare.test-m5.ftr-vs-b2.a_only -->5<!-- /num --> / <!-- num:compare.test-m5.ftr-vs-b2.b_only -->25<!-- /num --> | <!-- num:compare.test-m5.ftr-vs-b2.p --><0.001<!-- /num --> | <!-- num:compare.test-m3.ftr-vs-b2.p_holm -->1.000<!-- /num -->(按 $p = 1$ 计入) | <!-- num:compare.test-m5.ftr-vs-b2.p_holm --><0.001<!-- /num --> |

- M3 检验的三个比较中,FT 都高于对照,Holm 校正后 $p < 0.05$。相对 B1(基座加三条示例)的提高最小,聚类区间的下限接近 0。M5 换上第 4 个比较的实际 $p$ 值后,这三个比较校正后的 $p$ 值只会变小或不变,结论不变。
- 第 4 个比较:FT+R 低于 B2,差 <!-- num:compare.test-m5.ftr-vs-b2.diff -->-6.7<!-- /num --> 个百分点,Holm 校正后 $p < 0.05$;聚类区间 <!-- num:compare.test-m5.ftr-vs-b2.cluster_ci -->[-15.7, +0.4]<!-- /num --> 含 0,稳健性检查下差距不确定。
- 非劣界(描述,所有者 2026-10-17 定):配对区间的下界 <!-- num:compare.test-m5.ftr-vs-b2.noninferiority.paired_low -->-10.3<!-- /num -->、聚类区间的下界 <!-- num:compare.test-m5.ftr-vs-b2.noninferiority.cluster_low -->-15.7<!-- /num -->,都低于 −<!-- num:compare.test-m5.ftr-vs-b2.noninferiority.margin -->2.0<!-- /num --> 个百分点,不满足非劣。
- 这个比较偏向 B2:草拟题的金标准就是 B2 当时的回答(M3 已披露),预登记仍以全部 300 道为终点。只看手写题(描述):FT+R <!-- num:eval.test-m5-ftr-handwritten.success -->66.9%<!-- /num -->,B2 <!-- num:eval.test-m3-b2-handwritten.success -->66.2%<!-- /num -->,FT <!-- num:eval.test-m3-ft-handwritten.success -->64.6%<!-- /num -->。

### 测试集:M6 的预登记比较(第 3 次打开)

M6 的检验族只有两个假设,Holm 一起校正;原计划的 H2「FT2+R2 对 B2 非劣」在开发侧门槛未达标后、打开之前撤销,改为描述([docs/m6-预登记.md](docs/m6-预登记.md) 记录了这次修订)。参考系统不重跑:FT、B2 用 M3 的逐题记录,FT+R 用 M5 的,在 M6 会话里用同一份评分代码重新打分,逐题分数与原来相同(B2 <!-- num:compare.test-m6.rescored.b2.equal -->yes<!-- /num -->、FT <!-- num:compare.test-m6.rescored.ft.equal -->yes<!-- /num -->、FT+R <!-- num:compare.test-m6.rescored.ftr.equal -->yes<!-- /num -->)。

| 假设 | 被比较系统 | 对照 | 差 | 配对 95% 区间 | 聚类 95% 区间 | 只被比较系统对 / 只对照对 | $p$ | Holm $p$ |
|---|---|---|---|---|---|---|---|---|
| H1:FT2 对 FT(单步,<!-- num:compare.test-m6.ft2-vs-ft.n -->300<!-- /num --> 道) | <!-- num:compare.test-m6.ft2-vs-ft.success_a -->74.3%<!-- /num --> | <!-- num:compare.test-m6.ft2-vs-ft.success_b -->63.3%<!-- /num --> | <!-- num:compare.test-m6.ft2-vs-ft.diff -->+11.0<!-- /num --> | <!-- num:compare.test-m6.ft2-vs-ft.ci -->[+5.7, +16.3]<!-- /num --> | <!-- num:compare.test-m6.ft2-vs-ft.cluster_ci -->[+2.4, +21.2]<!-- /num --> | <!-- num:compare.test-m6.ft2-vs-ft.a_only -->51<!-- /num --> / <!-- num:compare.test-m6.ft2-vs-ft.b_only -->18<!-- /num --> | <!-- num:compare.test-m6.ft2-vs-ft.p --><0.001<!-- /num --> | <!-- num:compare.test-m6.ft2-vs-ft.p_holm --><0.001<!-- /num --> |
| H3:FT2 对 B0,ACEBench(<!-- num:compare.test-m6.ft2-vs-b0-acebench.strata -->30<!-- /num --> 层均值,非劣余量 <!-- num:compare.test-m6.ft2-vs-b0-acebench.margin -->2.0<!-- /num --> 个百分点) | <!-- num:compare.test-m6.ft2-vs-b0-acebench.mean_a -->47.17%<!-- /num --> | <!-- num:compare.test-m6.ft2-vs-b0-acebench.mean_b -->45.36%<!-- /num --> | <!-- num:compare.test-m6.ft2-vs-b0-acebench.diff -->+1.81<!-- /num --> | <!-- num:compare.test-m6.ft2-vs-b0-acebench.ci -->[-0.39, +4.03]<!-- /num --> | — | — | <!-- num:compare.test-m6.ft2-vs-b0-acebench.p_ni --><0.001<!-- /num -->(单侧 $p_{\mathrm{NI}}$) | <!-- num:compare.test-m6.ft2-vs-b0-acebench.p_holm --><0.001<!-- /num --> |

描述(不进检验族,无 $p$):

| 比较 | 被比较系统 | 对照 | 差 | 配对 95% 区间 | 聚类 95% 区间 | 只被比较系统对 / 只对照对 |
|---|---|---|---|---|---|---|
| FT2+R2 对 B2 | <!-- num:compare.test-m6.ft2r-vs-b2.success_a -->81.3%<!-- /num --> | <!-- num:compare.test-m6.ft2r-vs-b2.success_b -->85.3%<!-- /num --> | <!-- num:compare.test-m6.ft2r-vs-b2.diff -->-4.0<!-- /num --> | <!-- num:compare.test-m6.ft2r-vs-b2.ci -->[-9.0, +0.7]<!-- /num --> | <!-- num:compare.test-m6.ft2r-vs-b2.cluster_ci -->[-9.9, +1.7]<!-- /num --> | <!-- num:compare.test-m6.ft2r-vs-b2.a_only -->21<!-- /num --> / <!-- num:compare.test-m6.ft2r-vs-b2.b_only -->33<!-- /num --> |
| FT2+R2 对 FT+R(M5) | <!-- num:compare.test-m6.ft2r-vs-ftr.success_a -->81.3%<!-- /num --> | <!-- num:compare.test-m6.ft2r-vs-ftr.success_b -->78.7%<!-- /num --> | <!-- num:compare.test-m6.ft2r-vs-ftr.diff -->+2.7<!-- /num --> | <!-- num:compare.test-m6.ft2r-vs-ftr.ci -->[-2.3, +8.0]<!-- /num --> | <!-- num:compare.test-m6.ft2r-vs-ftr.cluster_ci -->[-5.5, +12.7]<!-- /num --> | <!-- num:compare.test-m6.ft2r-vs-ftr.a_only -->34<!-- /num --> / <!-- num:compare.test-m6.ft2r-vs-ftr.b_only -->26<!-- /num --> |

- H1 成立:FT2 高于 FT <!-- num:compare.test-m6.ft2-vs-ft.diff -->+11.0<!-- /num --> 个百分点,两种区间都不含 0。
- H3 成立:FT2 在 ACEBench 上不低于 B0(非劣余量 <!-- num:compare.test-m6.ft2-vs-b0-acebench.margin -->2.0<!-- /num --> 个百分点,分层配对 bootstrap);点估计高于 B0 <!-- num:compare.test-m6.ft2-vs-b0-acebench.diff -->+1.81<!-- /num --> 个百分点,但区间 <!-- num:compare.test-m6.ft2-vs-b0-acebench.ci -->[-0.39, +4.03]<!-- /num --> 含 0,只能说「不退化」。
- FT2+R2 对 B2 的差为 <!-- num:compare.test-m6.ft2r-vs-b2.diff -->-4.0<!-- /num --> 个百分点,配对区间 <!-- num:compare.test-m6.ft2r-vs-b2.ci -->[-9.0, +0.7]<!-- /num --> 的下界低于 −2 个百分点的非劣界(描述);对 FT+R 高 <!-- num:compare.test-m6.ft2r-vs-ftr.diff -->+2.7<!-- /num --> 个百分点,区间 <!-- num:compare.test-m6.ft2r-vs-ftr.ci -->[-2.3, +8.0]<!-- /num --> 含 0。

### 测试集:各系统的成功率(描述,不做检验)

| 系统 | 单步全部 | 草拟题(<!-- num:eval.test-m3-ft-drafted.n -->170<!-- /num --> 道) | 手写题(<!-- num:eval.test-m3-ft-handwritten.n -->130<!-- /num --> 道) | 端到端(<!-- num:e2e.test-m3-ft.n -->60<!-- /num --> 个任务) |
|---|---|---|---|---|
| FT | <!-- num:eval.test-m3-ft.success -->63.3%<!-- /num --> | <!-- num:eval.test-m3-ft-drafted.success -->62.4%<!-- /num --> | <!-- num:eval.test-m3-ft-handwritten.success -->64.6%<!-- /num --> | <!-- num:e2e.test-m3-ft.success -->70.0%<!-- /num --> |
| B0 | <!-- num:eval.test-m3-b0.success -->30.3%<!-- /num --> | <!-- num:eval.test-m3-b0-drafted.success -->34.7%<!-- /num --> | <!-- num:eval.test-m3-b0-handwritten.success -->24.6%<!-- /num --> | <!-- num:e2e.test-m3-b0.success -->21.7%<!-- /num --> |
| B1 | <!-- num:eval.test-m3-b1.success -->52.0%<!-- /num --> | <!-- num:eval.test-m3-b1-drafted.success -->54.7%<!-- /num --> | <!-- num:eval.test-m3-b1-handwritten.success -->48.5%<!-- /num --> | <!-- num:e2e.test-m3-b1.success -->36.7%<!-- /num --> |
| B4 | <!-- num:eval.test-m3-b4.success -->32.0%<!-- /num --> | <!-- num:eval.test-m3-b4-drafted.success -->26.5%<!-- /num --> | <!-- num:eval.test-m3-b4-handwritten.success -->39.2%<!-- /num --> | <!-- num:e2e.test-m3-b4.success -->28.3%<!-- /num --> |
| B2 | <!-- num:eval.test-m3-b2.success -->85.3%<!-- /num --> | <!-- num:eval.test-m3-b2-drafted.success -->100.0%<!-- /num --> | <!-- num:eval.test-m3-b2-handwritten.success -->66.2%<!-- /num --> | <!-- num:e2e.test-m3-b2.success -->73.3%<!-- /num --> |
| FT+R(M5) | <!-- num:eval.test-m5-ftr.success -->78.7%<!-- /num --> | <!-- num:eval.test-m5-ftr-drafted.success -->87.6%<!-- /num --> | <!-- num:eval.test-m5-ftr-handwritten.success -->66.9%<!-- /num --> | <!-- num:e2e.test-m5-ftr.success -->76.7%<!-- /num --> |
| FT2(M6) | <!-- num:eval.test-m6-ft2.success -->74.3%<!-- /num --> | <!-- num:eval.test-m6-ft2-drafted.success -->81.8%<!-- /num --> | <!-- num:eval.test-m6-ft2-handwritten.success -->64.6%<!-- /num --> | <!-- num:e2e.test-m6-ft2.success -->71.7%<!-- /num --> |
| FT2+R2(M6) | <!-- num:eval.test-m6-ft2r.success -->81.3%<!-- /num --> | <!-- num:eval.test-m6-ft2r-drafted.success -->88.8%<!-- /num --> | <!-- num:eval.test-m6-ft2r-handwritten.success -->71.5%<!-- /num --> | <!-- num:e2e.test-m6-ft2r.success -->88.3%<!-- /num --> |

B2 在草拟题上的金标准就是它当时的回答,且由响应缓存返回,所以草拟题上的分数不说明能力;在手写题上,FT 与 B2 接近。端到端任务较少,只作描述。

### 测试集:误差分类(描述,不做检验)

单步测试集上各系统失败的题,按计划的 11 类误差分类法计数(`eval/metrics.py`,每道失败的题只归一类,结构类先判);FT+R 来自 M5,其余来自 M3。

| 误差类别 | FT | FT+R | B0 | B1 | B4 | B2 |
|---|---|---|---|---|---|---|
| 选错工具 | <!-- num:eval.test-m3-ft.errors.wrong_tool -->21<!-- /num --> | <!-- num:eval.test-m5-ftr.errors.wrong_tool -->22<!-- /num --> | <!-- num:eval.test-m3-b0.errors.wrong_tool -->54<!-- /num --> | <!-- num:eval.test-m3-b1.errors.wrong_tool -->25<!-- /num --> | <!-- num:eval.test-m3-b4.errors.wrong_tool -->69<!-- /num --> | <!-- num:eval.test-m3-b2.errors.wrong_tool -->20<!-- /num --> |
| 缺参 | <!-- num:eval.test-m3-ft.errors.missing_param -->0<!-- /num --> | <!-- num:eval.test-m5-ftr.errors.missing_param -->0<!-- /num --> | <!-- num:eval.test-m3-b0.errors.missing_param -->0<!-- /num --> | <!-- num:eval.test-m3-b1.errors.missing_param -->1<!-- /num --> | <!-- num:eval.test-m3-b4.errors.missing_param -->0<!-- /num --> | <!-- num:eval.test-m3-b2.errors.missing_param -->0<!-- /num --> |
| 多参 | <!-- num:eval.test-m3-ft.errors.extra_param -->4<!-- /num --> | <!-- num:eval.test-m5-ftr.errors.extra_param -->5<!-- /num --> | <!-- num:eval.test-m3-b0.errors.extra_param -->35<!-- /num --> | <!-- num:eval.test-m3-b1.errors.extra_param -->16<!-- /num --> | <!-- num:eval.test-m3-b4.errors.extra_param -->21<!-- /num --> | <!-- num:eval.test-m3-b2.errors.extra_param -->7<!-- /num --> |
| 值或格式错 | <!-- num:eval.test-m3-ft.errors.wrong_value -->45<!-- /num --> | <!-- num:eval.test-m5-ftr.errors.wrong_value -->31<!-- /num --> | <!-- num:eval.test-m3-b0.errors.wrong_value -->17<!-- /num --> | <!-- num:eval.test-m3-b1.errors.wrong_value -->17<!-- /num --> | <!-- num:eval.test-m3-b4.errors.wrong_value -->16<!-- /num --> | <!-- num:eval.test-m3-b2.errors.wrong_value -->10<!-- /num --> |
| 编号编造 | <!-- num:eval.test-m3-ft.errors.fabricated_id -->5<!-- /num --> | <!-- num:eval.test-m5-ftr.errors.fabricated_id -->0<!-- /num --> | <!-- num:eval.test-m3-b0.errors.fabricated_id -->3<!-- /num --> | <!-- num:eval.test-m3-b1.errors.fabricated_id -->1<!-- /num --> | <!-- num:eval.test-m3-b4.errors.fabricated_id -->0<!-- /num --> | <!-- num:eval.test-m3-b2.errors.fabricated_id -->0<!-- /num --> |
| 不该调却调 | <!-- num:eval.test-m3-ft.errors.unwanted_call -->10<!-- /num --> | <!-- num:eval.test-m5-ftr.errors.unwanted_call -->3<!-- /num --> | <!-- num:eval.test-m3-b0.errors.unwanted_call -->40<!-- /num --> | <!-- num:eval.test-m3-b1.errors.unwanted_call -->20<!-- /num --> | <!-- num:eval.test-m3-b4.errors.unwanted_call -->51<!-- /num --> | <!-- num:eval.test-m3-b2.errors.unwanted_call -->4<!-- /num --> |
| 该追问没追问 | <!-- num:eval.test-m3-ft.errors.no_clarify -->23<!-- /num --> | <!-- num:eval.test-m5-ftr.errors.no_clarify -->3<!-- /num --> | <!-- num:eval.test-m3-b0.errors.no_clarify -->35<!-- /num --> | <!-- num:eval.test-m3-b1.errors.no_clarify -->29<!-- /num --> | <!-- num:eval.test-m3-b4.errors.no_clarify -->40<!-- /num --> | <!-- num:eval.test-m3-b2.errors.no_clarify -->3<!-- /num --> |
| 恢复不当 | <!-- num:eval.test-m3-ft.errors.bad_recovery -->0<!-- /num --> | <!-- num:eval.test-m5-ftr.errors.bad_recovery -->0<!-- /num --> | <!-- num:eval.test-m3-b0.errors.bad_recovery -->25<!-- /num --> | <!-- num:eval.test-m3-b1.errors.bad_recovery -->34<!-- /num --> | <!-- num:eval.test-m3-b4.errors.bad_recovery -->5<!-- /num --> | <!-- num:eval.test-m3-b2.errors.bad_recovery -->0<!-- /num --> |
| 重试风暴 | <!-- num:eval.test-m3-ft.errors.retry_storm -->0<!-- /num --> | <!-- num:eval.test-m5-ftr.errors.retry_storm -->0<!-- /num --> | <!-- num:eval.test-m3-b0.errors.retry_storm -->0<!-- /num --> | <!-- num:eval.test-m3-b1.errors.retry_storm -->0<!-- /num --> | <!-- num:eval.test-m3-b4.errors.retry_storm -->1<!-- /num --> | <!-- num:eval.test-m3-b2.errors.retry_storm -->0<!-- /num --> |
| JSON 损坏 | <!-- num:eval.test-m3-ft.errors.broken_json -->2<!-- /num --> | <!-- num:eval.test-m5-ftr.errors.broken_json -->0<!-- /num --> | <!-- num:eval.test-m3-b0.errors.broken_json -->0<!-- /num --> | <!-- num:eval.test-m3-b1.errors.broken_json -->1<!-- /num --> | <!-- num:eval.test-m3-b4.errors.broken_json -->1<!-- /num --> | <!-- num:eval.test-m3-b2.errors.broken_json -->0<!-- /num --> |
| 思考块泄漏 | <!-- num:eval.test-m3-ft.errors.think_leak -->0<!-- /num --> | <!-- num:eval.test-m5-ftr.errors.think_leak -->0<!-- /num --> | <!-- num:eval.test-m3-b0.errors.think_leak -->0<!-- /num --> | <!-- num:eval.test-m3-b1.errors.think_leak -->0<!-- /num --> | <!-- num:eval.test-m3-b4.errors.think_leak -->0<!-- /num --> | <!-- num:eval.test-m3-b2.errors.think_leak -->0<!-- /num --> |

- FT 最多的是「值或格式错」(<!-- num:eval.test-m3-ft.errors.wrong_value -->45<!-- /num --> 道)、「该追问没追问」(<!-- num:eval.test-m3-ft.errors.no_clarify -->23<!-- /num --> 道)和「选错工具」(<!-- num:eval.test-m3-ft.errors.wrong_tool -->21<!-- /num --> 道)。
- FT+R 把「该追问没追问」从 <!-- num:eval.test-m3-ft.errors.no_clarify -->23<!-- /num --> 道降到 <!-- num:eval.test-m5-ftr.errors.no_clarify -->3<!-- /num --> 道、「值或格式错」从 <!-- num:eval.test-m3-ft.errors.wrong_value -->45<!-- /num --> 道降到 <!-- num:eval.test-m5-ftr.errors.wrong_value -->31<!-- /num --> 道;「选错工具」没有减少(<!-- num:eval.test-m3-ft.errors.wrong_tool -->21<!-- /num --> 道对 <!-- num:eval.test-m5-ftr.errors.wrong_tool -->22<!-- /num --> 道),B2 自己也有 <!-- num:eval.test-m3-b2.errors.wrong_tool -->20<!-- /num --> 道。
- B0 与只用公开数据微调的 B4,「选错工具」「不该调却调」「该追问没追问」都远多于 FT:B0 依次为 <!-- num:eval.test-m3-b0.errors.wrong_tool -->54<!-- /num -->、<!-- num:eval.test-m3-b0.errors.unwanted_call -->40<!-- /num -->、<!-- num:eval.test-m3-b0.errors.no_clarify -->35<!-- /num --> 道,B4 为 <!-- num:eval.test-m3-b4.errors.wrong_tool -->69<!-- /num -->、<!-- num:eval.test-m3-b4.errors.unwanted_call -->51<!-- /num -->、<!-- num:eval.test-m3-b4.errors.no_clarify -->40<!-- /num --> 道;B1 最多的是「恢复不当」(<!-- num:eval.test-m3-b1.errors.bad_recovery -->34<!-- /num --> 道)。

### M5:FT+R 在测试集上的路由(描述)

FT+R 用 M4 冻结的阈值,在第二次打开的测试集上只运行这一次。B2 不重跑:用 M3 第一次打开时的逐题记录,在 M5 会话里用同一份评分代码重新打分(与 M3 的分数相比,逐题不同的有 B2 <!-- num:compare.test-m5.rescored.b2.differ -->0<!-- /num --> 道、FT <!-- num:compare.test-m5.rescored.ft.differ -->0<!-- /num --> 道)。

- 转交:<!-- num:eval.test-m5-ftr.routing.routed -->196<!-- /num -->/<!-- num:eval.test-m5-ftr.routing.n -->300<!-- /num --> 道(<!-- num:eval.test-m5-ftr.routing.api_share -->65.3%<!-- /num -->),其中硬触发 <!-- num:eval.test-m5-ftr.routing.hard -->8<!-- /num --> 道(参数没通过执行器校验 <!-- num:eval.test-m5-ftr.routing.hard.invalid_args -->6<!-- /num --> 道,解析失败 <!-- num:eval.test-m5-ftr.routing.hard.parse_failure -->2<!-- /num --> 道)。
- 同转交比例的随机路由:期望成功率 <!-- num:eval.test-m5-ftr.routing.random_success -->77.7%<!-- /num -->(由 M3 中 FT 的 <!-- num:eval.test-m5-ftr.routing.reference_success.ft -->63.3%<!-- /num --> 与 B2 的 <!-- num:eval.test-m5-ftr.routing.reference_success.b2 -->85.3%<!-- /num --> 精确算出);FT+R 为 <!-- num:eval.test-m5-ftr.success -->78.7%<!-- /num -->。开发集上,同比例随机路由是 <!-- num:routing.m4.random_success -->81.0%<!-- /num -->,FT+R 是 <!-- num:routing.m4.success -->88.0%<!-- /num -->:路由信号在测试集上带来的收益比开发集小得多。
- 一致性:本地作答的 <!-- num:eval.test-m5-ftr.routing.agreement.local.n -->104<!-- /num --> 道,回答与 M3 中 FT 的回答逐字节相同的有 <!-- num:eval.test-m5-ftr.routing.agreement.local.equal -->104<!-- /num --> 道;转交的 <!-- num:eval.test-m5-ftr.routing.agreement.routed.n -->196<!-- /num --> 道,与 M3 中 B2 的回答相同的有 <!-- num:eval.test-m5-ftr.routing.agreement.routed.equal -->196<!-- /num --> 道。
- 端到端(描述):FT+R 成功率 <!-- num:e2e.test-m5-ftr.success -->76.7%<!-- /num -->(M3 时 B2 <!-- num:e2e.test-m3-b2.success -->73.3%<!-- /num -->,FT <!-- num:e2e.test-m3-ft.success -->70.0%<!-- /num -->);<!-- num:e2e.test-m5-ftr.routing.tasks -->60<!-- /num --> 个任务里有 <!-- num:e2e.test-m5-ftr.routing.tasks_routed -->58<!-- /num --> 个在途中转交,本地 <!-- num:e2e.test-m5-ftr.routing.local_steps -->30<!-- /num --> 步、云端 <!-- num:e2e.test-m5-ftr.routing.cloud_steps -->194<!-- /num --> 步。
- 成本:单步转交的 <!-- num:resources.test-m5.ftr.cost.single_step.turns -->196<!-- /num --> 个回合全部命中缓存,按列表价折算 <!-- num:resources.test-m5.ftr.cost.single_step.list_rmb -->1.015<!-- /num --> 元;端到端实付 <!-- num:resources.test-m5.ftr.cost.e2e.paid_rmb -->0.358<!-- /num --> 元(<!-- num:resources.test-m5.ftr.cost.e2e.paid_calls -->68<!-- /num --> 次付费调用,<!-- num:resources.test-m5.ftr.cost.e2e.cache_hits -->126<!-- /num --> 次命中缓存),每个任务 <!-- num:resources.test-m5.ftr.cost.per_task_fen -->0.60<!-- /num --> 分。
- 时延:本地作答的每次调用 p50 / p95 为 <!-- num:resources.test-m5.ftr.single_step.local.p50_ms -->759<!-- /num --> / <!-- num:resources.test-m5.ftr.single_step.local.p95_ms -->3928<!-- /num --> ms;转交的每次调用(含本地那次尝试)为 <!-- num:resources.test-m5.ftr.single_step.routed.p50_ms -->1038<!-- /num --> / <!-- num:resources.test-m5.ftr.single_step.routed.p95_ms -->4824<!-- /num --> ms。服务器运行期间显存峰值比空闲基线高 <!-- num:resources.test-m5.server.ft.vram_mib -->2934<!-- /num --> MiB。
- 来源 `results/test-m5-*.json`(私有仓库);过程记录私有保存。

### M6:FT2+R2 在测试集上的路由(描述)

FT2+R2 用 M6 在开发集上按「每百道成本最低」目标冻结的规则:文本回答一律本地(策略 <!-- num:routing.m6.policy -->P1<!-- /num -->),带调用的回合在决策 token 最小概率低于 <!-- num:routing.m6.threshold -->0.430<!-- /num --> 时转交 B2;开发集上转交 <!-- num:routing.m6.routed -->23<!-- /num -->/150 道、成功 <!-- num:routing.m6.success -->88.0%<!-- /num -->、<!-- num:routing.m6.cost_per_100_rmb -->0.114<!-- /num --> 元/百道。预登记的留出集门槛(dev-ext 上成功率不低于 B2 减 4 个百分点)未达标:dev-ext 上转交 <!-- num:routing.m6.validation.dev-ext.routed -->15<!-- /num -->/132 道,成功 <!-- num:routing.m6.validation.dev-ext.success -->81.8%<!-- /num -->(FT2 <!-- num:routing.m6.validation.dev-ext.ft_success -->75.8%<!-- /num -->,B2 <!-- num:routing.m6.validation.dev-ext.b2_success -->94.7%<!-- /num -->),成本 <!-- num:routing.m6.validation.dev-ext.cost_per_100_rmb -->0.091<!-- /num --> 元/百道;H2 因此在打开前撤销,下面的数字只作描述。端到端改为逐步路由(每步独立判定,最终文本回答不转交),与 M5 的「一旦转交就留在云端」不可直接比较。

- 转交:<!-- num:eval.test-m6-ft2r.routing.routed -->37<!-- /num -->/<!-- num:eval.test-m6-ft2r.routing.n -->300<!-- /num --> 道(<!-- num:eval.test-m6-ft2r.routing.api_share -->12.3%<!-- /num -->;M5 的 FT+R 转交 <!-- num:eval.test-m5-ftr.routing.routed -->196<!-- /num --> 道),其中硬触发 <!-- num:eval.test-m6-ft2r.routing.hard -->5<!-- /num -->;成功率 <!-- num:eval.test-m6-ft2r.success -->81.3%<!-- /num -->(FT2 <!-- num:eval.test-m6-ft2r.routing.reference_success.ft2 -->74.3%<!-- /num -->,B2 <!-- num:eval.test-m6-ft2r.routing.reference_success.b2 -->85.3%<!-- /num -->),同转交比例的随机路由期望 <!-- num:eval.test-m6-ft2r.routing.random_success -->75.7%<!-- /num -->。
- 一致性:本地作答的 <!-- num:eval.test-m6-ft2r.routing.agreement.local.n -->263<!-- /num --> 道,回答与 FT2 的单步记录逐字节相同的有 <!-- num:eval.test-m6-ft2r.routing.agreement.local.equal -->263<!-- /num --> 道;转交的 <!-- num:eval.test-m6-ft2r.routing.agreement.routed.n -->37<!-- /num --> 道,回答与 M3 中 B2 的记录逐字节相同的有 <!-- num:eval.test-m6-ft2r.routing.agreement.routed.equal -->37<!-- /num --> 道。
- 端到端(描述):FT2+R2 成功率 <!-- num:e2e.test-m6-ft2r.success -->88.3%<!-- /num -->(FT2 <!-- num:e2e.test-m6-ft2.success -->71.7%<!-- /num -->,M3 时 B2 <!-- num:e2e.test-m3-b2.success -->73.3%<!-- /num -->,M5 的 FT+R <!-- num:e2e.test-m5-ftr.success -->76.7%<!-- /num -->);<!-- num:e2e.test-m6-ft2r.routing.tasks -->60<!-- /num --> 个任务里 <!-- num:e2e.test-m6-ft2r.routing.tasks_routed -->29<!-- /num --> 个有转交,本地 <!-- num:e2e.test-m6-ft2r.routing.local_steps -->194<!-- /num --> 步、云端 <!-- num:e2e.test-m6-ft2r.routing.cloud_steps -->38<!-- /num --> 步(模式 <!-- num:e2e.test-m6-ft2r.routing.mode -->stepwise<!-- /num -->)。
- 成本:单步转交的 <!-- num:resources.test-m6.ft2r.cost.single_step.turns -->37<!-- /num --> 个回合全部命中缓存,按列表价折算 <!-- num:resources.test-m6.ft2r.cost.single_step.list_rmb -->0.235<!-- /num --> 元(M5 的 FT+R 为 <!-- num:resources.test-m5.ftr.cost.single_step.list_rmb -->1.015<!-- /num --> 元);端到端实付 <!-- num:resources.test-m6.ft2r.cost.paid_rmb -->0.134<!-- /num --> 元(付费调用 <!-- num:resources.test-m6.ft2r.cost.e2e.paid_calls -->26<!-- /num --> 次、缓存命中 <!-- num:resources.test-m6.ft2r.cost.e2e.cache_hits -->12<!-- /num --> 次;M5 的 FT+R 为 <!-- num:resources.test-m5.ftr.cost.e2e.paid_rmb -->0.358<!-- /num --> 元),每任务 <!-- num:resources.test-m6.ft2r.cost.per_task_fen -->0.22<!-- /num --> 分。
- 时延:本地作答的每次调用 p50 / p95 为 <!-- num:resources.test-m6.ft2r.single_step.local.p50_ms -->728<!-- /num --> / <!-- num:resources.test-m6.ft2r.single_step.local.p95_ms -->4694<!-- /num --> ms;转交的每次调用(含本地那次尝试)为 <!-- num:resources.test-m6.ft2r.single_step.routed.p50_ms -->1063<!-- /num --> / <!-- num:resources.test-m6.ft2r.single_step.routed.p95_ms -->4373<!-- /num --> ms。
- 按题型,FT2 对 FT:call <!-- num:eval.test-m6-ft2.success.call -->78.3%<!-- /num --> 对 <!-- num:eval.test-m3-ft.success.call -->58.3%<!-- /num -->、clarify <!-- num:eval.test-m6-ft2.success.clarify -->62.5%<!-- /num --> 对 <!-- num:eval.test-m3-ft.success.clarify -->27.5%<!-- /num -->、recover <!-- num:eval.test-m6-ft2.success.recover -->97.5%<!-- /num --> 对 <!-- num:eval.test-m3-ft.success.recover -->92.5%<!-- /num -->;no_call <!-- num:eval.test-m6-ft2.success.no_call -->64.0%<!-- /num --> 对 <!-- num:eval.test-m3-ft.success.no_call -->78.0%<!-- /num -->,变差(不该调却调 <!-- num:eval.test-m6-ft2.errors.unwanted_call -->19<!-- /num --> 道对 <!-- num:eval.test-m3-ft.errors.unwanted_call -->10<!-- /num --> 道),开发集上没有这一迹象。FT2 的提高几乎全在草拟题上:手写题 <!-- num:eval.test-m6-ft2-handwritten.success -->64.6%<!-- /num -->,与 FT 的 <!-- num:eval.test-m3-ft-handwritten.success -->64.6%<!-- /num --> 相同。
- 来源 `results/test-m6-*.json`(私有仓库)与 `results/routing-m6.json`;过程记录私有保存。

### 时延、显存与成本(M3 测试会话)

本节为 M3 测试会话(v1 测试集第 1 次打开)的数字;M7 测试会话的时延、显存与功耗见上文「M7:时延、显存与功耗(v2 测试会话)」。

| 系统 | 单步每次调用 p50 / p95(ms) | 端到端每步 p50 / p95(ms) |
|---|---|---|
| FT | <!-- num:resources.test-m3.ft.single_step.p50_ms -->745<!-- /num --> / <!-- num:resources.test-m3.ft.single_step.p95_ms -->4088<!-- /num --> | <!-- num:resources.test-m3.ft.e2e_step.p50_ms -->1699<!-- /num --> / <!-- num:resources.test-m3.ft.e2e_step.p95_ms -->7032<!-- /num --> |
| B0 | <!-- num:resources.test-m3.b0.single_step.p50_ms -->900<!-- /num --> / <!-- num:resources.test-m3.b0.single_step.p95_ms -->2715<!-- /num --> | <!-- num:resources.test-m3.b0.e2e_step.p50_ms -->1380<!-- /num --> / <!-- num:resources.test-m3.b0.e2e_step.p95_ms -->6418<!-- /num --> |
| B1 | <!-- num:resources.test-m3.b1.single_step.p50_ms -->1040<!-- /num --> / <!-- num:resources.test-m3.b1.single_step.p95_ms -->3687<!-- /num --> | <!-- num:resources.test-m3.b1.e2e_step.p50_ms -->1974<!-- /num --> / <!-- num:resources.test-m3.b1.e2e_step.p95_ms -->8120<!-- /num --> |
| B4 | <!-- num:resources.test-m3.b4.single_step.p50_ms -->1090<!-- /num --> / <!-- num:resources.test-m3.b4.single_step.p95_ms -->4464<!-- /num --> | <!-- num:resources.test-m3.b4.e2e_step.p50_ms -->1247<!-- /num --> / <!-- num:resources.test-m3.b4.e2e_step.p95_ms -->6032<!-- /num --> |
| B2 | <!-- num:resources.test-m3.b2.single_step.p50_ms -->1287<!-- /num --> / <!-- num:resources.test-m3.b2.single_step.p95_ms -->4608<!-- /num -->(付费调用 <!-- num:resources.test-m3.b2.single_step.n -->130<!-- /num --> 次) | <!-- num:resources.test-m3.b2.e2e_step.p50_ms -->1713<!-- /num --> / <!-- num:resources.test-m3.b2.e2e_step.p95_ms -->4048<!-- /num -->(全部付费的 <!-- num:resources.test-m3.b2.e2e_step.n -->216<!-- /num --> 步) |

- 本地时延是上界:每次都从头计算提示;笔记本 GPU 在温度上限附近运行。
- 显存:服务器运行期间显存峰值比空闲基线高 <!-- num:resources.test-m3.server.ft.vram_mib -->2948<!-- /num --> MiB(FT 服务器)与 <!-- num:resources.test-m3.server.b4.vram_mib -->2942<!-- /num --> MiB(B4 服务器);平均功耗 <!-- num:resources.test-m3.server.ft.power_mean_w -->64.6<!-- /num --> W 与 <!-- num:resources.test-m3.server.b4.power_mean_w -->59.9<!-- /num --> W。
- 成本:B2 实付 <!-- num:resources.test-m3.b2.cost.paid_rmb -->1.988<!-- /num --> 元,按列表价折算全部回合为 <!-- num:resources.test-m3.b2.cost.list_rmb -->2.843<!-- /num --> 元,端到端每个任务 <!-- num:resources.test-m3.b2.cost.per_task_fen -->2.36<!-- /num --> 分;本地系统没有 API 成本。

### BFCL 单轮回归

bfcl-eval 的 <!-- num:bfcl.m3.ft.categories -->11<!-- /num --> 个单轮类别,共 <!-- num:bfcl.m3.ft.n -->3491<!-- /num --> 题,汇总分为各类别准确率的算术平均:B0 <!-- num:bfcl.m3.b0.aggregate -->75.90%<!-- /num -->,FT <!-- num:bfcl.m3.ft.aggregate -->78.03%<!-- /num -->。BFCL 上通用调用能力没有整体退化(ACEBench 的结果不同,见下一节)。回退最大的是 live_irrelevance(B0 <!-- num:bfcl.m3.b0.live_irrelevance -->82.24%<!-- /num -->,FT <!-- num:bfcl.m3.ft.live_irrelevance -->71.38%<!-- /num -->):FT 在与所给函数无关的真实请求上更常调用工具。各类别见 M3 的进度记录(私有保存)。BFCL 只在 M3 跑过这一次:FT2、FT3 与 final 都没有跑 BFCL,此后通用调用能力的退化只由 ACEBench 检查(见「局限」)。

### M4:ACEBench 回归

ACEBench(上游提交 `56dd66c`)的 normal 与 special 两组共 15 个类别,中英文各跑一遍,每个系统 <!-- num:acebench.m4.b0.n -->1940<!-- /num --> 道;agent 组没有跑。ACEBench 把函数写在系统提示里,要求按 `[ApiName(key='value')]` 作答;special 组要求用指定的英文句式指出缺参数、参数值有误或超出函数能力。每个系统一台单槽服务器,贪心生成,关闭思考模式;B4 在 ACEBench 里与 FT 共用一个模型名,另起一次运行。汇总分为各类别准确率的算术平均,与 BFCL 同口径;多轮类别按单个回答计分。

| 系统 | 中文 normal | 中文 special | 英文 normal | 英文 special | 汇总(<!-- num:acebench.m4.b0.categories -->30<!-- /num --> 个语言与类别) |
|---|---|---|---|---|---|
| B0 | <!-- num:acebench.m4.b0.zh.normal -->51.66%<!-- /num --> | <!-- num:acebench.m4.b0.zh.special -->19.33%<!-- /num --> | <!-- num:acebench.m4.b0.en.normal -->50.08%<!-- /num --> | <!-- num:acebench.m4.b0.en.special -->27.33%<!-- /num --> | <!-- num:acebench.m4.b0.aggregate -->45.36%<!-- /num --> |
| FT | <!-- num:acebench.m4.ft.zh.normal -->41.96%<!-- /num --> | <!-- num:acebench.m4.ft.zh.special -->3.33%<!-- /num --> | <!-- num:acebench.m4.ft.en.normal -->45.68%<!-- /num --> | <!-- num:acebench.m4.ft.en.special -->3.33%<!-- /num --> | <!-- num:acebench.m4.ft.aggregate -->35.72%<!-- /num --> |
| B4 | <!-- num:acebench.m4-b4.b4.zh.normal -->42.27%<!-- /num --> | <!-- num:acebench.m4-b4.b4.zh.special -->10.00%<!-- /num --> | <!-- num:acebench.m4-b4.b4.en.normal -->44.51%<!-- /num --> | <!-- num:acebench.m4-b4.b4.en.special -->4.67%<!-- /num --> | <!-- num:acebench.m4-b4.b4.aggregate -->36.18%<!-- /num --> |
| B0,ACEBench 自己的汇总 | <!-- num:acebench.m4.b0.zh.acebench_summary.normal -->46.90%<!-- /num --> | <!-- num:acebench.m4.b0.zh.acebench_summary.special -->19.30%<!-- /num --> | <!-- num:acebench.m4.b0.en.acebench_summary.normal -->45.40%<!-- /num --> | <!-- num:acebench.m4.b0.en.acebench_summary.special -->27.30%<!-- /num --> | — |
| FT,ACEBench 自己的汇总 | <!-- num:acebench.m4.ft.zh.acebench_summary.normal -->38.10%<!-- /num --> | <!-- num:acebench.m4.ft.zh.acebench_summary.special -->3.30%<!-- /num --> | <!-- num:acebench.m4.ft.en.acebench_summary.normal -->41.30%<!-- /num --> | <!-- num:acebench.m4.ft.en.acebench_summary.special -->3.30%<!-- /num --> | — |
| B4,ACEBench 自己的汇总 | <!-- num:acebench.m4-b4.b4.zh.acebench_summary.normal -->38.00%<!-- /num --> | <!-- num:acebench.m4-b4.b4.zh.acebench_summary.special -->10.00%<!-- /num --> | <!-- num:acebench.m4-b4.b4.en.acebench_summary.normal -->40.30%<!-- /num --> | <!-- num:acebench.m4-b4.b4.en.acebench_summary.special -->4.70%<!-- /num --> | — |
| FT2(M6) | <!-- num:acebench.m6.ft.zh.normal -->54.69%<!-- /num --> | <!-- num:acebench.m6.ft.zh.special -->20.00%<!-- /num --> | <!-- num:acebench.m6.ft.en.normal -->56.07%<!-- /num --> | <!-- num:acebench.m6.ft.en.special -->8.67%<!-- /num --> | <!-- num:acebench.m6.ft.aggregate -->47.17%<!-- /num --> |
| FT2,ACEBench 自己的汇总 | <!-- num:acebench.m6.ft.zh.acebench_summary.normal -->49.90%<!-- /num --> | <!-- num:acebench.m6.ft.zh.acebench_summary.special -->20.00%<!-- /num --> | <!-- num:acebench.m6.ft.en.acebench_summary.normal -->50.80%<!-- /num --> | <!-- num:acebench.m6.ft.en.acebench_summary.special -->8.70%<!-- /num --> | — |

- ACEBench 自己的汇总在多轮类别上要求一段对话的回答全对,所以 normal 一列低于本项目的口径;它的总分把没跑的 agent 组按 0 计入,这里不报。
- FT 的汇总低于 B0,降幅主要在 special 组。以缺参数(special_incomplete)为例:B0 中文 <!-- num:acebench.m4.b0.zh.special_incomplete -->54.00%<!-- /num -->、英文 <!-- num:acebench.m4.b0.en.special_incomplete -->44.00%<!-- /num -->,FT 中文 <!-- num:acebench.m4.ft.zh.special_incomplete -->8.00%<!-- /num -->、英文 <!-- num:acebench.m4.ft.en.special_incomplete -->8.00%<!-- /num -->。FT 很少用指定的句式:中文回答里照样发起调用的最多,英文回答多半是自由文本(计数见 M4 的进度记录,私有保存)。
- B4(同一配方,只用公开数据)的汇总为 <!-- num:acebench.m4-b4.b4.aggregate -->36.18%<!-- /num -->,与 FT 相近,special 组中文 <!-- num:acebench.m4-b4.b4.zh.special -->10.00%<!-- /num -->、英文 <!-- num:acebench.m4-b4.b4.en.special -->4.67%<!-- /num -->。只用公开数据微调也出现同样的退化,所以它不是合成数据单独造成的。
- normal 组降得较少,也有 FT 更高的类别,例如数值参数(normal_atom_number):B0 中文 <!-- num:acebench.m4.b0.zh.normal_atom_number -->68.00%<!-- /num -->、英文 <!-- num:acebench.m4.b0.en.normal_atom_number -->60.00%<!-- /num -->,FT 中文 <!-- num:acebench.m4.ft.zh.normal_atom_number -->78.00%<!-- /num -->、英文 <!-- num:acebench.m4.ft.en.normal_atom_number -->70.00%<!-- /num -->。
- 格式:normal 组里三个系统都没有输出 `<tool_call>`(B0 中文 <!-- num:acebench.m4.b0.zh.format.normal.tool_call -->0<!-- /num -->、英文 <!-- num:acebench.m4.b0.en.format.normal.tool_call -->0<!-- /num --> 条,FT 中文 <!-- num:acebench.m4.ft.zh.format.normal.tool_call -->0<!-- /num -->、英文 <!-- num:acebench.m4.ft.en.format.normal.tool_call -->0<!-- /num --> 条,B4 中文 <!-- num:acebench.m4-b4.b4.zh.format.normal.tool_call -->0<!-- /num -->、英文 <!-- num:acebench.m4-b4.b4.en.format.normal.tool_call -->0<!-- /num --> 条)。能按 ACEBench 的方式解析成调用列表的回答,中文 B0 <!-- num:acebench.m4.b0.zh.format.normal.acebench_format -->687<!-- /num --> 条、FT <!-- num:acebench.m4.ft.zh.format.normal.acebench_format -->530<!-- /num --> 条、B4 <!-- num:acebench.m4-b4.b4.zh.format.normal.acebench_format -->548<!-- /num --> 条(共 <!-- num:acebench.m4.ft.zh.format.normal.n -->817<!-- /num --> 条),英文 B0 <!-- num:acebench.m4.b0.en.format.normal.acebench_format -->700<!-- /num --> 条、FT <!-- num:acebench.m4.ft.en.format.normal.acebench_format -->575<!-- /num --> 条、B4 <!-- num:acebench.m4-b4.b4.en.format.normal.acebench_format -->627<!-- /num --> 条(共 <!-- num:acebench.m4.ft.en.format.normal.n -->823<!-- /num --> 条)。FT 与 B4 都没有换回训练时的 `<tool_call>`,不能解析的回答大多是写坏了的调用,这就是计划要测的格式遗忘。
- BFCL 上 FT 不低于 B0。两者作答的方式不同:BFCL 用 Qwen 的函数调用模板,FT 按训练时的 `<tool_call>` 格式作答;ACEBench 要求另一种格式和固定句式。
- M6 的 FT2(训练数据加入格式混合与基座回放后)汇总 <!-- num:acebench.m6.ft.aggregate -->47.17%<!-- /num -->,高于 B0;这是预登记的 H3(非劣余量 2 个百分点,见上文「M6 的预登记比较」)。normal 组可解析的回答中文 <!-- num:acebench.m6.ft.zh.format.normal.acebench_format -->673<!-- /num -->/<!-- num:acebench.m6.ft.zh.format.normal.n -->817<!-- /num --> 条;缺参数类别中文 <!-- num:acebench.m6.ft.zh.special_incomplete -->60.00%<!-- /num -->(B0 <!-- num:acebench.m4.b0.zh.special_incomplete -->54.00%<!-- /num -->)、英文 <!-- num:acebench.m6.ft.en.special_incomplete -->18.00%<!-- /num -->(B0 <!-- num:acebench.m4.b0.en.special_incomplete -->44.00%<!-- /num -->):英文 special 组仍低于 B0。来源 `results/acebench-m6.json`;过程记录私有保存。
- 来源 `results/acebench-m4.json` 与 `results/acebench-m4-b4.json`;各类别的准确率与格式计数见 M4 的进度记录(私有保存)。M4 的三个系统只作描述,不做检验。

### M4:置信度路由(开发集)

FT+R 由 FT 先答。遇到硬触发(解析失败、修复后仍不合法、未知工具、参数没通过执行器校验),或者决策 token 的最小概率低于阈值时,这一步和本任务余下各步交给 B2。信号与阈值按 `docs/plan.md` 预先登记的规则在开发集上选定,冻结在 `results/routing-m4.json`:

- 两个候选信号预测「FT 这一步答对」的 AUROC:决策 token 最小概率为 <!-- num:routing.m4.auroc.min_decision_prob -->0.674<!-- /num -->,整段平均对数概率为 <!-- num:routing.m4.auroc.mean_logprob -->0.494<!-- /num -->;选前者。
- 阈值规则:调用比例最小,且开发集成功率不低于 B2 减 2 个百分点。冻结的阈值为 <!-- num:routing.m4.threshold -->0.689<!-- /num -->。

| | 全部(<!-- num:routing.m4.n -->150<!-- /num --> 道) | 只看手写题(<!-- num:routing.m4.handwritten.n -->47<!-- /num --> 道) |
|---|---|---|
| FT | <!-- num:routing.m4.ft_success -->66.0%<!-- /num --> | <!-- num:routing.m4.handwritten.ft_success -->55.3%<!-- /num --> |
| B2 | <!-- num:routing.m4.b2_success -->90.0%<!-- /num --> | <!-- num:routing.m4.handwritten.b2_success -->68.1%<!-- /num --> |
| FT+R | <!-- num:routing.m4.success -->88.0%<!-- /num --> | <!-- num:routing.m4.handwritten.success -->72.3%<!-- /num --> |
| 转交比例 | <!-- num:routing.m4.api_share -->62.7%<!-- /num -->(<!-- num:routing.m4.routed -->94<!-- /num --> 道) | <!-- num:routing.m4.handwritten.api_share -->66.0%<!-- /num -->(<!-- num:routing.m4.handwritten.routed -->31<!-- /num --> 道) |
| 同比例随机路由 | <!-- num:routing.m4.random_success -->81.0%<!-- /num --> | <!-- num:routing.m4.handwritten.random_success -->63.7%<!-- /num --> |
| 同转交数的理想路由 | <!-- num:routing.m4.oracle_success -->92.0%<!-- /num --> | — |
| FT+R 每百道成本(元,列表价) | <!-- num:routing.m4.cost_per_100_rmb -->0.323<!-- /num -->(全部交给 B2:<!-- num:routing.m4.b2_cost_per_100_rmb -->0.463<!-- /num -->) | <!-- num:routing.m4.handwritten.cost_per_100_rmb -->0.247<!-- /num -->(全部交给 B2:<!-- num:routing.m4.handwritten.b2_cost_per_100_rmb -->0.377<!-- /num -->) |

![FT+R 在开发集上的路由曲线](docs/figs/route-curve-m4.png)

上行的横轴是 API 调用比例,按 `scripts/figs/route_curve.m` 的设计;下行的横轴是每百道成本(B2 的列表价)。左列为全部题,右列只看手写题。随机路由在下行画在它的期望成本处(调用比例乘以全部交给 B2 的成本),所以同一横坐标比较的是同成本的随机路由。下行的理想路由按成本计:只转交 FT 错、B2 对的题,从便宜的开始;这些题都转交以后,再多花钱也不会多对一道,曲线保持水平。它由 `scripts/route_cost_oracle.py` 从冻结路由文件登记的同一批记录算出,存在 `results/cost-oracle-m4.json`。图由 `scripts/figs/route_curve_tex.py` 用 TeX Live 从这两个文件生成,另有 [PDF 版](docs/figs/route-curve-m4.pdf)。

- 草拟题的金标准就是 B2 当时的回答,所以全部开发集上转交的收益偏高;手写题一列只作参考。在手写题上,FT+R 高于 B2:有些题 FT 答对而 B2 答错。
- 读图:在全部题上,FT 较早转交的题,B2 回答它们的列表价成本高于平均,所以冻结点的成本占全部交给 B2 的比例高于它的调用比例。按成本比较时,FT+R 高出随机路由的幅度比按调用比例比较时小,成本低的一段两者接近。只看手写题时,成本比例与调用比例相近。按成本的理想路由每百道只要 <!-- num:cost_oracle.m4.best_cost_per_100_rmb -->0.133<!-- /num --> 元就达到 <!-- num:cost_oracle.m4.best_success -->92.0%<!-- /num -->(把 FT 错、B2 对的 <!-- num:cost_oracle.m4.gains -->39<!-- /num --> 道都转交);FT+R 每百道花 <!-- num:routing.m4.cost_per_100_rmb -->0.323<!-- /num --> 元,成功率为 <!-- num:routing.m4.success -->88.0%<!-- /num -->。
- 成本与时延:表中的成本按 B2 的列表价计,FT+R 只计转交给 B2 的题;本地每次调用 p50 / p95 为 <!-- num:routing.m4.latency.local_per_call.p50_ms -->855<!-- /num --> / <!-- num:routing.m4.latency.local_per_call.p95_ms -->3500<!-- /num --> ms。
- 端到端(开发集,单槽):FT+R 成功率 <!-- num:e2e.dev-ftr-1slot.success -->65.0%<!-- /num -->。阈值是按单步题选的;端到端任务有好几步,又规定一旦转交就留在云端,所以大多数任务在途中整体交给了 B2(见 M4 的进度记录,私有保存)。
- 冻结的阈值在 M5 第二次打开测试集时只用一次,检验预先登记的「FT+R 对 B2」。

### M4:故障注入(开发集 20 个端到端任务,描述)

故障注入覆盖超时、空结果、带 Retry-After 的 429、500、截断的 Atom、HTML 404、加 5 秒延迟。三个系统在同一任务上遇到的故障完全相同(种子 42)。持续性故障指接口一直坏。

| 系统 | 无故障 | 注入率 0.2 | 注入率 0.5 | 注入率 0.5,持续 |
|---|---|---|---|---|
| FT | <!-- num:faults.m4.ft.r0.success -->45.0%<!-- /num --> | <!-- num:faults.m4.ft.r0.2.success -->40.0%<!-- /num --> | <!-- num:faults.m4.ft.r0.5.success -->30.0%<!-- /num --> | <!-- num:faults.m4.ft.r0.5p.success -->25.0%<!-- /num --> |
| B0 | <!-- num:faults.m4.b0.r0.success -->15.0%<!-- /num --> | <!-- num:faults.m4.b0.r0.2.success -->5.0%<!-- /num --> | <!-- num:faults.m4.b0.r0.5.success -->5.0%<!-- /num --> | <!-- num:faults.m4.b0.r0.5p.success -->5.0%<!-- /num --> |
| B2 | <!-- num:faults.m4.b2.r0.success -->70.0%<!-- /num --> | <!-- num:faults.m4.b2.r0.2.success -->55.0%<!-- /num --> | <!-- num:faults.m4.b2.r0.5.success -->35.0%<!-- /num --> | <!-- num:faults.m4.b2.r0.5p.success -->35.0%<!-- /num --> |

- 遇到故障的任务几乎都没完成。注入率 0.2 时,遇到故障后仍完成的比例:FT <!-- num:faults.m4.ft.r0.2.recovery -->9.1%<!-- /num -->,B2 <!-- num:faults.m4.b2.r0.2.recovery -->12.5%<!-- /num -->。
- 空结果之后引用工具从未返回过的编号:FT 在无故障、0.2、0.5、0.5 持续四种条件下依次为 <!-- num:faults.m4.ft.r0.fabricated_ids_after_empty -->0<!-- /num --> / <!-- num:faults.m4.ft.r0.2.fabricated_ids_after_empty -->0<!-- /num --> / <!-- num:faults.m4.ft.r0.5.fabricated_ids_after_empty -->0<!-- /num --> / <!-- num:faults.m4.ft.r0.5p.fabricated_ids_after_empty -->0<!-- /num --> 个任务;注入率 0.5 时,B0 为 <!-- num:faults.m4.b0.r0.5.fabricated_ids_after_empty -->3<!-- /num --> 个,B2 为 <!-- num:faults.m4.b2.r0.5.fabricated_ids_after_empty -->2<!-- /num --> 个。
- 重试风暴(同一任务里,对注入了失败的工具调用超过 3 次)在持续性故障下:FT <!-- num:faults.m4.ft.r0.5p.retry_storms -->5<!-- /num --> 个任务,B2 <!-- num:faults.m4.b2.r0.5p.retry_storms -->2<!-- /num --> 个,B0 <!-- num:faults.m4.b0.r0.5p.retry_storms -->0<!-- /num --> 个。
- 来源 `results/faults-m4.json`;只有 20 个任务,只作描述,不做检验。

### 开发集:选检查点与基线

开发集 `data/eval/dev.jsonl` 已上锁。判分口径按 M3 修订:`write_note` 的自由文本参数不再按字面比对,只比 `arxiv_id` 与 `mode`,且调用须通过执行器自己的参数校验;B0、B1 是 M2 的运行记录按此口径重新打分(M2 的登记值为 24.0% 与 46.0%,记在 M2 的进度记录中,没有结果文件)。选检查点的规则是开发集单步成功率最高者,平局取更后的步数,FT 与 B4 各比较了 <!-- num:checkpoint.ft.candidates -->8<!-- /num --> 个检查点;选中检查点的开发集分数经过挑选,有乐观偏差。

| 系统 | 全部(<!-- num:eval.dev-b0.n -->150<!-- /num --> 道) | 草拟题(<!-- num:eval.dev-b0-drafted.n -->103<!-- /num --> 道) | 手写题(<!-- num:eval.dev-b0-handwritten.n -->47<!-- /num --> 道) |
|---|---|---|---|
| B0:Qwen3-1.7B 基座 | <!-- num:eval.dev-b0.success -->24.7%<!-- /num --> | <!-- num:eval.dev-b0-drafted.success -->24.3%<!-- /num --> | <!-- num:eval.dev-b0-handwritten.success -->25.5%<!-- /num --> |
| B1:基座加三条示例 | <!-- num:eval.dev-b1.success -->47.3%<!-- /num --> | <!-- num:eval.dev-b1-drafted.success -->46.6%<!-- /num --> | <!-- num:eval.dev-b1-handwritten.success -->48.9%<!-- /num --> |
| B2:deepseek-flash(老师) | <!-- num:eval.dev-b2.success -->90.0%<!-- /num --> | <!-- num:eval.dev-b2-drafted.success -->100.0%<!-- /num --> | <!-- num:eval.dev-b2-handwritten.success -->68.1%<!-- /num --> |
| FT(选中的检查点) | <!-- num:eval.dev-ft.success -->66.0%<!-- /num --> | <!-- num:eval.dev-ft-drafted.success -->70.9%<!-- /num --> | <!-- num:eval.dev-ft-handwritten.success -->55.3%<!-- /num --> |
| B4(选中的检查点) | <!-- num:eval.dev-b4.success -->38.7%<!-- /num --> | <!-- num:eval.dev-b4-drafted.success -->40.8%<!-- /num --> | <!-- num:eval.dev-b4-handwritten.success -->34.0%<!-- /num --> |
| FT2(选中的检查点,M6) | <!-- num:eval.dev-ft2.success -->79.3%<!-- /num --> | <!-- num:eval.dev-ft2-drafted.success -->82.5%<!-- /num --> | <!-- num:eval.dev-ft2-handwritten.success -->72.3%<!-- /num --> |

- B1 的这组记录是在同一台 4 槽服务器上排在 B0 之后跑的;llama-server 多槽时输出依赖此前的请求。改为单槽、与测试同条件后,B1 为 <!-- num:eval.dev-b1-1slot.success -->48.0%<!-- /num -->;其余本地系统的记录在单槽下逐字节不变(见 M3 进度记录「测试运行器干跑与单槽修订」,私有保存)。
- B2 在 M3 用修复后的客户端重跑:DeepSeek 自 2026-10-15 起要求带工具的请求回传此前各助手回合的思考内容,M2 时 10 道带脚本化前置回合的手写题因此报错并按失败计入(当时全部 84.0%、手写 48.9%,记在 M2 与 M3 的进度记录中,没有结果文件);这 10 道没有可回传的思考内容,按官方文档关闭思考模式运行,其余 140 道仍由缓存在思考模式下返回,输出与 M2 逐字相同。
- 全精度(HF bf16)对 llama.cpp Q8_0:FT(缩放 1)输出完全相同的题占 <!-- num:backend.ft-scale1.agreement -->60.7%<!-- /num -->,成功率之差 <!-- num:backend.ft-scale1.diff -->-0.7<!-- /num --> 个百分点(<!-- num:backend.ft-scale1.ci -->[-4.0, +2.7]<!-- /num -->,McNemar $p$ = <!-- num:backend.ft-scale1.p -->1.000<!-- /num -->);B0(缩放 0)完全相同的题占 <!-- num:backend.b0-scale0.agreement -->74.0%<!-- /num -->,差 <!-- num:backend.b0-scale0.diff -->+0.0<!-- /num -->。量化对成功率的影响测不出来。

### 局限

- v1 测试集打开过 <!-- num:test_set.opens -->3<!-- /num --> 次(M3、M5、M6),次数已用完,其端到端只有 <!-- num:e2e.test-m3-ft.n -->60<!-- /num --> 个任务,只作描述。v2 测试集(单步 <!-- num:eval.test-m7-final.n -->300<!-- /num --> 道、端到端 <!-- num:e2e.test-m7-final.n -->150<!-- /num --> 个任务)已打开 <!-- num:test_set_v2.opens -->1<!-- /num --> 次,上限 3 次;M8 至 M11 都没有打开测试集。
- 测试集与金标准不在公开仓库中;锁的摘要与打开记录见 `docs/provenance.md`。
- 第 4 个比较的两组来自两次打开:FT+R 是 M5 的会话,B2 是 M3 时的记录(回答由响应缓存固定,M5 用同一份评分代码重新打分)。M6 的比较同样如此:FT2 与 FT2+R2 是 M6 的会话,FT、B2(M3)与 FT+R(M5)是记录。
- 路由阈值在开发集上选定,开发集成功率恰好达到「B2 减 2 个百分点」的门槛;在测试集上,路由只比同比例的随机路由略高,置信信号的区分度有限(开发集上决策 token 最小概率的 AUROC 为 <!-- num:routing.m4.auroc.min_decision_prob -->0.674<!-- /num -->)。M6 改按成本目标冻结的路由在留出集 dev-ext 上未达预登记门槛:冻结点在 dev-ext 上的成功率为 <!-- num:routing.m6.validation.dev-ext.success -->81.8%<!-- /num -->,B2 为 <!-- num:routing.m6.validation.dev-ext.b2_success -->94.7%<!-- /num -->;FT2 信号的 AUROC 开发集为 <!-- num:routing.m6.auroc.min_decision_prob -->0.755<!-- /num -->,dev-ext 上更低(打开前的离线扫描为 0.618,理想转交的 28 道里 11 道是自信的错误调用,概率信号看不见;这两个数只记在 M6 预登记中,没有结果文件,不在对账之内),H2 因此在打开前撤销;测试集上 FT2+R2 与 B2 之差为 <!-- num:compare.test-m6.ft2r-vs-b2.diff -->-4.0<!-- /num --> 个百分点,只作描述。
- 检查点按开发集选出,选中检查点的开发集分数有乐观偏差;测试集分数不受影响。
- 手写评测题由 AI 编写,不是人工从零手写:计划要求测试集至少 30% 由所有者从零手写,实际由这批不经老师模型写成的题目充当,v1 单步测试集 <!-- num:compare.test-m3.ft-vs-b0.n -->300<!-- /num --> 道中有 <!-- num:eval.test-m3-ft-handwritten.n -->130<!-- /num --> 道。
- B2 在草拟题上的金标准是它自己的回答。
- 本地时延是上界,并受笔记本 GPU 散热状态影响。
- M7 的单步与端到端结果都不是在实时 arXiv 上得到的。单步题对给定的历史只取模型的一步回答,不执行工具(`src/research_agent/eval/runner.py`);端到端任务在录制的语料上回放(`src/research_agent/eval/e2e.py`、`src/research_agent/data/synth.py`):检索由本地索引在 2026-10-10 录制的 300 篇论文的元数据上回答,`get_paper` 与 `fetch_fulltext` 回放当时录下的响应,`today` 取录制日期,每个任务的笔记库先清空再放入预设的笔记。实时路径(见「使用」)改用 arXiv API 的检索、运行当天的日期与长期保存的笔记库,这些条件下的成功率没有测量。
- 请求彼此独立。评测与实时路径的每一轮都从系统提示与一条用户消息开始(`agent.loop.run_turn`),模型读不到此前各轮的请求、回答与工具输出。实时路径中能跨轮到达模型的只有两样:笔记库,模型经 `search_notes` 与 `list_notes` 读到;追问之后,原请求与回答拼成一条新的用户消息再运行一轮(`live.session.pack_follow_up`,至多 2 次)。除此之外,后一个请求不能指代前一个请求的内容。
- 一轮需要数分钟。在 NVIDIA RTX 3070 Ti Laptop GPU(8 GB)上,M7 打开 v2 测试集的会话中,final 端到端每一步的模型用时(贪心回答与全部投票样本的生成合计,不含回放工具的时间)p50 为 <!-- num:resources.test-m7.final.e2e_step.p50_ms -->73008<!-- /num --> ms、p95 为 <!-- num:resources.test-m7.final.e2e_step.p95_ms -->209263<!-- /num --> ms(<!-- num:resources.test-m7.final.e2e_step.n -->547<!-- /num --> 步),每个任务平均 <!-- num:e2e.test-m7-final.steps_mean -->3.6<!-- /num --> 步。实时使用时还要加上 arXiv 请求与限速等待的时间。
- M7 的 H3 不成立,M8 没有修复。ACEBench 上 FT3 第 <!-- num:checkpoint.ft3.step -->1635<!-- /num --> 步与未训练的底座之差为 <!-- num:compare.test-m7.final-vs-b0-acebench.diff -->-3.96<!-- /num --> 个百分点,超出 <!-- num:compare.test-m7.final-vs-b0-acebench.margin -->2.0<!-- /num --> 个百分点的非劣余量;special 组中文 <!-- num:acebench.m7.ft.zh.special -->60.00%<!-- /num --> 对 <!-- num:acebench.m7.b0.zh.special -->77.33%<!-- /num -->,英文 <!-- num:acebench.m7.ft.en.special -->66.00%<!-- /num --> 对 <!-- num:acebench.m7.b0.en.special -->78.00%<!-- /num -->。M8 的续训没有检查点通过预登记的门槛(<!-- num:decision.m8.decision -->NO-GO<!-- /num -->),ACEBench 没有重跑;最终系统仍是 M7 的 final,这一退化没有消除。
- M7 预登记 [docs/m7-预登记.md](docs/m7-预登记.md) 的抬头仍写「状态:草稿」,正文以〔待填:…〕标出的 26 处占位没有回填,其中关于 FT3+R3 与 G3 的各项已由修订 1 作废。相应的取值记在别处:适配器与底座的路径和 SHA-256、生成设置、投票数与规则版本在冻结记录 `results/final-m7.json`(私有仓库);会话的系统、比较与服务器设置在 `results/test-config-m7.json`;选点、解码、路由拟合与留出验证在该预登记的修订 1;留出集上的取舍、冻结记录的哈希、事先预测、ACEBench 与 G4、打开前的账本在修订 2 的「定稿」;底座裁决、训练数据、自回放与基准重叠等其余各项记在 M7 的进度记录中(私有保存)。
- BFCL 只在 M3 对 B0 与 FT 跑过一次(`results/bfcl-m3.json`);FT2、FT3 与 final 都没有跑,通用调用能力的退化只由 ACEBench 检查。所有者 2026-11-13 决定不为 final 补跑 BFCL。
- v2 端到端上 B2 只跑了 <!-- num:e2e.test-m7-b2.n -->93<!-- /num --> 个任务(用满 5 元上限后停下),final 与 FT2 各 <!-- num:e2e.test-m7-final.n -->150<!-- /num --> 个,B2 的端到端成功率不与它们并列。补齐要再打开一次 v2 端到端测试集并再付调用费,所有者 2026-11-13 决定不补。
- M7 计划「风险与对策」所列「只用真实思考」的消融没有做:它要重新训练,所有者 2026-11-13 决定不做。
- M5 预登记 [docs/m5-预登记.md](docs/m5-预登记.md) 的抬头仍写「状态:待定稿」。按它自己的规则,它与 `results/test-config-m5.json` 在第二次打开之前一起提交即为定稿;改动它的最后一个提交 `8d252b2` 早于这次打开,此后没有改动。预登记不在事后改动,抬头保持原样。
- ACEBench 的思考长度不能与回答分开,也不能按类别拆分(见「M7:ACEBench 各层的差与生成长度」)。
- 评测都在 Windows 上运行(见「环境」),公布的数字都是 Windows 上的结果。被评测的系统与 M8 开发集的评分器都用 Python 标准库的 `json` 读取回答里的 JSON,嵌套过深时它报 `RecursionError`,开始报错的深度随系统不同(CPython 3.13:Windows 约 3,000 层,Linux 约 10,000 层)。嵌套深度在两者之间的 JSON,Windows 上读取报错,Linux 上不报错,两个系统上的处理因此不同:在 Windows 上,被评测的系统把读到这样的 `<tool_call>` 块的一步记为错误(`HarnessError`),评分器不把这样写成 JSON 的调用算作调用;在 Linux 上,评分器把它算作调用(见 `tests/eval/test_special_dev.py` 中 `TOO_DEEP` 处的注释)。记录里有没有嵌套这样深的回答,没有查过。
- 被评测的代码与 M8 的评分器保持产生结果时的样子,两处与嵌套深度有关的不足没有改。`src/research_agent/toolcalls.py` 的说明写着「Never raises on any string」,而嵌套过深时它报 `RecursionError`(见上一条)。评分器把 YAML 块交给 PyYAML 之前先估计嵌套深度,超过 256 层的不交,但写在显式键(`?` 开头的键)取值处的紧凑列表项(`: - - - …`)不计入估计;这样写的块嵌套约 4,000 层起(Linux 上约 27,000 层起)会使 PyYAML 的 C 加载器栈溢出,评分进程直接结束,不报异常(见 `tests/eval/test_special_dev.py` 中用 `DEEP` 的一例的注释)。记录里有没有这样写的回答,没有查过。
- 金标准没有经过所有者逐题核对,只做过一次抽查:开发集按种子 42 随机抽出的 30 道,2026-11-19 由 AI 初判、所有者复核,29 道合格。不合格的 1 道,金标准的检索词不含请求的主题词,原评分与归一评分因此都只认老师的原句(不分大小写),其他合理的写法都判错;开发集中金标准带检索词的 45 道里只有这一道如此,对开发集成功率的影响至多 1/150。测试集没有抽查(见 M2 进度记录「开发集抽查表的判定(2026-11-19)」,私有保存)。
- 花费没有与 DeepSeek 的后台账单核对:[docs/plan.md](docs/plan.md)「验证」写明由所有者核对,所有者 2026-11-19 决定不做。文中的「实付」是按 API 返回的用量与仓库登记的价目(`src/research_agent/llm/prices.json`)算出的金额。

## 决策

按时间列出对结果影响最大的决定:选了什么、没选什么、何时由谁决定、当时的依据与事后的结果。决定由所有者作出或确认;括号里的链接是记录该决定的计划或预登记,系统名与数字的口径同「结果」各节,结果数字都取自 `results/numbers.json`(打开次数取自测试集的访问日志),没有达到预期的决定照实写为失败。

- **2026-10-02 选题与形态**:在整理并核验过的三个候选(法律法规时效感知 RAG、科研助理 Agent、间接提示注入守卫)中,所有者选科研助理 Agent,形态定为应用加微调:选工具、填参数、输出合法 JSON 的一环交给本地 LoRA 微调的 Qwen3-1.7B,不是全程调用云端大模型([docs/plan.md](docs/plan.md)「已定」「项目定义」与附录)。理由:用途是所有者每周的 arXiv 阅读,8 GB 显存能训练 1.7B 的 LoRA,数据许可允许公开,又有现成的通用基准(BFCL、ACEBench)检查退化。deepseek-flash 作老师生成合成训练轨迹,所以结论只写接近老师的程度,不写超过老师;它在 M4–M6 又是路由转交的对象(B2)。结果(M3,第一次打开):v1 单步测试集(<!-- num:compare.test-m3.ft-vs-b0.n -->300<!-- /num --> 道)上 FT 为 <!-- num:eval.test-m3-ft.success -->63.3%<!-- /num -->,高于基座 B0 <!-- num:compare.test-m3.ft-vs-b0.diff -->+33.0<!-- /num --> 个百分点;B2 为 <!-- num:eval.test-m3-b2.success -->85.3%<!-- /num -->,其中草拟题的金标准是它自己的回答,只看手写题时 B2 为 <!-- num:eval.test-m3-b2-handwritten.success -->66.2%<!-- /num -->、FT 为 <!-- num:eval.test-m3-ft-handwritten.success -->64.6%<!-- /num -->。
- **2026-10-02 计划:自建并加锁的测试集,预登记的比较**:所有者批准的计划把主要结论放在自建的测试集上,通用基准只用来检查退化:单步与端到端测试集自建,先切分再生成,测试题的模板、主题与论文编号不进训练数据;测试集以 SHA-256 上锁,每次打开写访问日志,至多打开 3 次(`src/research_agent/eval/lock.py`),检查点、提示词、阈值与解码设置只在开发集上定([docs/plan.md](docs/plan.md)「微调数据」「评测」)。主要比较与统计口径在打开之前登记(计划登记 4 个,Holm 校正),每次打开各有预登记文件,打开之后不再修改(第一次见 [docs/m3-预登记.md](docs/m3-预登记.md))。代价是可下结论的次数有限:v1 的 <!-- num:test_set.opens -->3<!-- /num --> 次打开在 M3、M5、M6 用完,此后的结论要靠新建的 v2。
- **2026-10-02 计划:在录制的 arXiv 响应上回放**:端到端评测与合成轨迹的生成都不访问 arXiv,工具在固定日期录制的响应上回放,没有选实时检索:回放只读录像、不发请求(`src/research_agent/net/fetch.py`),同一任务两次运行的工具输出相同,端到端结果因此可以复现([docs/plan.md](docs/plan.md)「评测」「验证」)。代价是全部结果只描述回放:计划写明每个里程碑另跑一次实时,M9 之前没有做,当时测试之外也没有以 live 模式构造 `Fetcher` 的代码,见下文 M9 一条。
- **2026-10-15 `write_note` 的判分口径**:M3 的细化计划(所有者批准)把单步判分改为 `write_note` 只比 `arxiv_id` 与 `mode`,其余自由文本参数不再按字面比对,但调用须通过执行器的参数校验;没有保留 M2 的按字面比对。理由:这些参数的金标准是老师的转述,照录论文原句的笔记不可能与它逐字相同(`src/research_agent/eval/metrics.py`)。修订只依据开发集与训练数据,在第一次打开之前写入预登记([docs/m3-预登记.md](docs/m3-预登记.md)「判分口径」「披露」);开发集上 B0、B1 按新口径重新打分为 <!-- num:eval.dev-b0.success -->24.7%<!-- /num --> 与 <!-- num:eval.dev-b1.success -->47.3%<!-- /num -->,M2 的登记值见「开发集:选检查点与基线」。
- **2026-10-16 llama-server 改为单槽**:第一次打开之前的干跑发现,llama-server 默认的 4 个槽共用一块 KV 缓存,请求换槽后的浮点结果受此前请求影响,贪心输出随运行顺序改变。测试运行器改为以 `-np 1` 启动,并拒绝 `/props` 报告其他槽数的服务器(`scripts/run_test.py` 的 `SLOTS`),没有保留多槽;修订在打开之前记入预登记([docs/m3-预登记.md](docs/m3-预登记.md)「修订」),所有者确认后才打开。开发集上,多槽时排在其他系统之后运行的记录受影响,其中 B1 单步由 <!-- num:eval.dev-b1.success -->47.3%<!-- /num --> 变为 <!-- num:eval.dev-b1-1slot.success -->48.0%<!-- /num -->,FT 端到端(<!-- num:e2e.dev-ft.n -->20<!-- /num --> 个任务)由 <!-- num:e2e.dev-ft.success -->60.0%<!-- /num --> 变为 <!-- num:e2e.dev-ft-1slot.success -->45.0%<!-- /num -->;其余本地系统的单步记录在单槽下逐字节不变。
- **2026-10-17 M4 的置信度路由**:FT 没把握的步骤转交 B2;信号与阈值不在看过结果后挑选,按 [docs/plan.md](docs/plan.md)「置信度路由」预先登记的规则在开发集上机械选定(所有者批准 M4 计划时定为照规则执行):两个候选信号中取 AUROC 较高的决策 token 最小概率(<!-- num:routing.m4.auroc.min_decision_prob -->0.674<!-- /num -->,整段平均对数概率为 <!-- num:routing.m4.auroc.mean_logprob -->0.494<!-- /num -->),阈值取开发集成功率不低于 B2 减 2 个百分点时调用比例最小的一点,转交 <!-- num:routing.m4.routed -->94<!-- /num -->/<!-- num:routing.m4.n -->150<!-- /num --> 道。预期是以较少的云端调用接近 B2,这一预期失败:M5 第二次打开测试集([docs/m5-预登记.md](docs/m5-预登记.md)),FT+R 转交 <!-- num:eval.test-m5-ftr.routing.routed -->196<!-- /num -->/<!-- num:eval.test-m5-ftr.routing.n -->300<!-- /num --> 道,成功率 <!-- num:eval.test-m5-ftr.success -->78.7%<!-- /num -->,低于 B2,差 <!-- num:compare.test-m5.ftr-vs-b2.diff -->-6.7<!-- /num --> 个百分点,同转交比例的随机路由期望值为 <!-- num:eval.test-m5-ftr.routing.random_success -->77.7%<!-- /num -->。
- **2026-10-17 FT2 的数据配方**:M4 的 ACEBench 上 FT 的汇总为 <!-- num:acebench.m4.ft.aggregate -->35.72%<!-- /num -->,低于基座 B0 的 <!-- num:acebench.m4.b0.aggregate -->45.36%<!-- /num -->,只用公开数据的 B4 同样退化(<!-- num:acebench.m4-b4.b4.aggregate -->36.18%<!-- /num -->);M6 的诊断把原因归于训练分布:函数与格式只以聊天模板的一种写法出现,而 ACEBench 把它们写在系统提示里。所有者批准的 M6 计划([docs/m6-计划.md](docs/m6-计划.md))从头重训 FT2,训练数据加入格式混合(未用过的公开记录改写为「函数写在系统提示、按指定文本格式作答」,不含 ACEBench 的记法)与基座回放(基座按规定句式拒答的回答),合成数据只做机械变换;所有者选全机械路线,没有选让老师补充生成新轨迹。两项预期都实现了:第 3 次打开时 FT2 高于 FT <!-- num:compare.test-m6.ft2-vs-ft.diff -->+11.0<!-- /num --> 个百分点(H1),ACEBench 汇总 <!-- num:acebench.m6.ft.aggregate -->47.17%<!-- /num -->,对 B0 非劣(H3,[docs/m6-预登记.md](docs/m6-预登记.md));英文 special 组仍低于 B0(<!-- num:acebench.m6.ft.en.special -->8.67%<!-- /num --> 对 <!-- num:acebench.m4.b0.en.special -->27.33%<!-- /num -->)。
- **2026-10-17 至 2026-10-18 M6 的路由 R2 与撤销 H2**:M5 的 FT+R 转交了 <!-- num:eval.test-m5-ftr.routing.api_share -->65.3%<!-- /num --> 的题,成功率只略高于同比例的随机路由,所有者 2026-10-17 把冻结规则的目标由「调用比例最小」改为「每百道成本最低」,端到端改为逐步路由([docs/m6-计划.md](docs/m6-计划.md) 第 8 节)。开发集上冻结点只转交 <!-- num:routing.m6.routed -->23<!-- /num -->/<!-- num:routing.m6.n -->150<!-- /num --> 道、成功率 <!-- num:routing.m6.success -->88.0%<!-- /num -->,但预登记的留出集门槛没有通过:dev-ext 上成功率 <!-- num:routing.m6.validation.dev-ext.success -->81.8%<!-- /num -->,低于 B2 的 <!-- num:routing.m6.validation.dev-ext.b2_success -->94.7%<!-- /num --> 减 4 个百分点。所有者 2026-10-18 在看过留出集、未看过测试集的情况下撤销 H2(FT2+R2 对 B2 非劣),没有选放宽门槛或放弃打开,FT2+R2 只作描述([docs/m6-预登记.md](docs/m6-预登记.md))。质量目标失败:H2 没有检验,测试集上 FT2+R2 与 B2 的差为 <!-- num:compare.test-m6.ft2r-vs-b2.diff -->-4.0<!-- /num --> 个百分点,配对区间 <!-- num:compare.test-m6.ft2r-vs-b2.ci -->[-9.0, +0.7]<!-- /num --> 的下界低于非劣界(描述);成本降低了,单步转交按列表价折算为 <!-- num:resources.test-m6.ft2r.cost.single_step.list_rmb -->0.235<!-- /num --> 元,M5 的 FT+R 为 <!-- num:resources.test-m5.ftr.cost.single_step.list_rmb -->1.015<!-- /num --> 元。
- **2026-10-19 M7:对比试训选底座,思考训练,新测试集 v2**:原计划的两道闸门(老师是否足够强、换 4B 底座是否值得)都没有通过,所有者改判为全力提高本地准确率:不回退 1.7B,允许思考,时延与迁移工作量不计,底座不指定,由对比试训决定([docs/m7-计划.md](docs/m7-计划.md))。规则在候选出分之前预登记(当时只有参照点的分数已知,[docs/m7-底座对比预登记.md](docs/m7-底座对比预登记.md)):9 个候选(其中 3 个按计划「砍线」第 2 条跳过)同配方试训到同一步数,开发集主分最高者胜,出分后不得改数据、日程、思考预算与种子,预登记的 3 次修订各写明当时已知的分数;2026-10-27 按规则裁决为 Nanbeige4.1-3B,所有者确认不改判,FT3 在它上面以思考模式训练,思考预算 1,280 个 token。v1 的打开次数已用完,M7 同时新建 v2 测试集(单步 <!-- num:compare.test-m7.final-vs-ft2.n -->300<!-- /num --> 道、端到端 <!-- num:e2e.test-m7-final.n -->150<!-- /num --> 个任务),同样上锁、至多打开 3 次。结果:v2 上归一评分下 final 高于 FT2 <!-- num:compare.test-m7.final-vs-ft2.diff -->+12.0<!-- /num --> 个百分点,H1 成立(不投票、不用规则的 finalg 为 <!-- num:eval.test-m7-finalg-normalized.success -->82.3%<!-- /num -->,FT2 为 <!-- num:eval.test-m7-ft2-normalized.success -->75.7%<!-- /num -->,只作描述);保持通用能力的预期失败,ACEBench 上 FT3 与未训练底座之差为 <!-- num:compare.test-m7.final-vs-b0-acebench.diff -->-3.96<!-- /num --> 个百分点,超出 <!-- num:compare.test-m7.final-vs-b0-acebench.margin -->2.0<!-- /num --> 个百分点的余量,H3 不成立。
- **2026-10-29 目标改为本地模型单独的成绩,归一评分作主分**:M7 原计划检验 FT3 加路由 R3 的单步与端到端两个 90% 目标;R3 在开发集 dev ∪ dev-v2(<!-- num:routing.m7.n -->276<!-- /num --> 道)上拟合后,思考模式下答案段的置信信号几乎没有区分力(AUROC <!-- num:routing.m7.auroc.min_decision_prob -->0.558<!-- /num -->),成功率达到 <!-- num:routing.m7.success -->92.0%<!-- /num --> 的最便宜一点要转交 <!-- num:routing.m7.routed -->165<!-- /num --> 道,每百道 <!-- num:routing.m7.cost_per_100_rmb -->0.285<!-- /num --> 元,超过全部交给 B2(<!-- num:routing.m7.b2_cost_per_100_rmb -->0.476<!-- /num --> 元)的一半这一上限,而开发集的手写题(<!-- num:routing.m7.handwritten.n -->47<!-- /num --> 道)上 B2 为 <!-- num:routing.m7.handwritten.b2_success -->68.1%<!-- /num -->,不比 FT3 的 <!-- num:routing.m7.handwritten.ft_success -->76.6%<!-- /num --> 强。所有者据此决定路由不再运行,主指标是最终本地模型单独的成绩,B2 与 FT2 只作对照,不设期限([docs/m7-预登记.md](docs/m7-预登记.md) 修订 1)。同日所有者定归一评分为主分、原评分并列(修订 2):错题分析把一部分失败归于金标准的约定问题,即草拟金标准沿用了老师并非由请求决定的设定,归一的三条是当天的 date_to 视同省略、检索词里的连字符视同空格、请求没给数量时取缺省值或金标准值都算对。结果:v2 上 final 的归一评分为 <!-- num:eval.test-m7-final-normalized.success -->87.7%<!-- /num -->、原评分为 <!-- num:eval.test-m7-final.success -->84.0%<!-- /num -->,H1 的差在两种评分下相同(<!-- num:compare.test-m7.final-vs-ft2.diff -->+12.0<!-- /num --> 与 <!-- num:compare.test-m7.final-vs-ft2-default.diff -->+12.0<!-- /num -->)。
- **2026-10-29 至 2026-10-30 最终系统:FT3 加投票与运行时规则,不训 FT4**:2026-10-29 的错题分析显示 FT3 的非系统性模型错误多数不稳定(同一题多次采样能答对一部分),多次采样的一致性有区分力而对数概率没有;所有者同日同意主系统含推理期手段,2026-10-30 批准了计划([docs/m7-本地提升计划.md](docs/m7-本地提升计划.md)):每一步的每个候选回答先经两条确定性的运行时规则,再由 5 个采样回答投票(平局时取贪心回答所在的一类,它不在并列各类之中时取样本号最小者所在的一类)。投票与规则是否保留,由预登记修订 2 事先写定的两条取舍规则在留出集上各判一次,两者都保留;计划中用来修补系统性错误的 FT4 估计增益不大,所有者 2026-10-30 要求尽快完成,选择用已有的 FT3 打开 v2,不再训练 FT4([docs/m7-预登记.md](docs/m7-预登记.md) 修订 2)。投票与规则的预期实现了:v2 上归一评分下 final 高于单次贪心的 finalg <!-- num:compare.test-m7.final-vs-finalg.diff -->+5.3<!-- /num --> 个百分点,配对 95% 区间 <!-- num:compare.test-m7.final-vs-finalg.ci -->[+2.0, +9.0]<!-- /num --> 不含 0(描述,不进检验族);所有者给本地模型定的单步 90% 没有达到,final 的归一评分为 <!-- num:eval.test-m7-final-normalized.success -->87.7%<!-- /num -->。
- **2026-11-02 至 2026-11-05 M8:预登记的门槛,NO-GO,维持 M7 的最终系统**:H3 不成立后,所有者 2026-11-02 选先修 ACEBench 的拒答退化([docs/m8-计划.md](docs/m8-计划.md)):从 FT3 续训出 FT5,开发与选点只用两份自建开发集与已有的开发集,ACEBench 只在最后跑一次,不把它当开发集用。门槛 PG1–PG4 与选点规则在 FT5 出任何分数之前写入预登记([docs/m8-预登记.md](docs/m8-预登记.md)):没有检查点通过即为 NO-GO,不跑 ACEBench。结果为 <!-- num:decision.m8.decision -->NO-GO<!-- /num -->,修复失败:<!-- num:decision.m8.candidates -->4<!-- /num --> 个检查点在开发集 B 上的严格特殊组最高 <!-- num:decision.m8.ft5-348.strict_rate -->54.7%<!-- /num -->(FT3 为 <!-- num:decision.m8.ft3.strict_rate -->32.7%<!-- /num -->),离 0.70 与 0.75 的门槛仍远;所有者 2026-11-05 决定收尾 M8、维持 M7 的 final,没有选偏离预登记、探索性地跑一次 ACEBench。
- **2026-11-10 M9:在实时数据上运行未经改动的系统**:核查发现 final 的全部评测都在回放上进行,仓库里没有使用入口,还不能用于每周的 arXiv 阅读;所有者决定补成能实际使用的助手,并批准不为实时使用重训或改提示的计划:运行的必须就是被评测的系统,工具定义、提示、Agent 循环、投票、规则、适配器与底座保持字节不变,只允许新增模块、只观察不改请求的包装、默认值保持原行为的新参数([docs/m9-计划.md](docs/m9-计划.md))。`scripts/ask.py` 每次运行系统之前先由 `src/research_agent/live/frozen.py` 核对代码哈希、M7 的冻结记录与两个 GGUF 的 SHA-256,再核对服务器(恰好一个适配器、单槽、同一构建),任何一项不符即拒绝运行。M9 不打开测试集、不训练;实时运行是否可用,由判据在运行之前写定的冒烟测试判定,结果只作描述;2026-11-11 的冒烟测试第一层判据全部满足(见「状态」)。

## 评测数据的来源

端到端任务与手写评测题由 AI 编写;草拟题的逐题核对由独立的 Claude Opus 5.5 评审按固定量表完成(判定、脚本与量表在私有仓库的 `data/eval/review/` 与 `tools/eval-review/`)。代码注释中「the owner's module」「the owner's function」等说法沿用原计划的模块名称。

## 环境

- Windows 11,NVIDIA RTX 3070 Ti Laptop GPU(8 GB),Python 3.13,uv。
- 安装:`uv sync --extra train --group dev`。
- 密钥只放用户级环境变量,仓库里只有 `.env.example` 列出变量名。
- 检查:本地由 pre-commit 执行 ruff、密钥与本机路径扫描、README 数字对账(`scripts/check_public_numbers.py`)、全量离线测试(缺少私有数据的测试按 `tests/conftest.py` 的 `needs_data` 跳过);`.github/workflows/ci.yml` 配置为在 Ubuntu 与 Windows 上对每次 push 与 pull request 跑同样四项(不装训练依赖)。

## 使用

`scripts/ask.py` 在真实的 arXiv 上运行 M7 的 final。被评测的系统不改动:模型文件、提示、工具定义、生成设置、5 个样本的投票与两条运行时规则都与打开 v2 测试集时相同,每一轮同样经 `agent.loop.run_turn` 运行;改动的只有工具的数据来源与日期,检索与论文读取改为实时请求 arXiv,笔记写入长期保存的笔记库,`today` 取本机日期(`src/research_agent/live/`)。脚本须从仓库根目录运行,在其他目录启动时以退出码 2 停下,不写任何文件。公开仓库不含冻结记录 `results/final-m7.json`(它含逐题记录)、模型文件与 `runs/`,在这里只有 `--probe` 与 `--import-notes` 两种方式可以运行;其余方式在组装与核对时以退出码 2 停下。

- **需要的文件与程序**:
  - 模型文件:底座 `models/Nanbeige4.1-3B-Q8_0.gguf`、适配器 `runs/train/ft3/gguf/checkpoint-1635-f16.gguf` 与分词器目录 `models/Nanbeige4.1-3B`。三者都不在仓库中(`models/` 与 `runs/` 由 `.gitignore` 排除),路径与两个 GGUF 的 SHA-256 以冻结记录为准。
  - 冻结记录 `results/final-m7.json` 与 M7 的会话配置 `results/test-config-m7.json`。
  - llama.cpp 的 `llama-server`,构建 b11349(服务器 `/props` 的 `build_info` 须为 `b11349-fb4b2737a`);可执行文件由 `--llama-server` 或环境变量 `LLAMA_SERVER` 指定。
  - Python 环境按「环境」一节安装;加载分词器目录要用 `train` 一组依赖中的 transformers。
  - 显卡:脚本自行启动服务器之前要求显卡空闲,即 `nvidia-smi` 报告的显存占用不超过 1,500 MiB;PATH 中没有 `nvidia-smi` 时只打印警告,照常启动。
- **启动时的核对**(`src/research_agent/live/frozen.py` 的 `load_frozen` 与 `identity_problems`):下列任何一项不符,脚本在运行任何一轮之前以退出码 2 停下,并列出不符的各项。
  - 代码:提示的版本与哈希、工具定义的哈希、运行时规则的版本,须等于评测时的取值。
  - 冻结记录:文件的 SHA-256 须等于代码中写定的值;按记录重建的家族与生成设置(思考模式、推理预算 1,280、基种子 0、5 个投票样本)须与记录一致;记录的规则须是代码中的两条规则及其版本,投票方式须为 final,不带术语表。
  - 模型文件:底座与适配器两个 GGUF 的 SHA-256,每次启动都重新计算。
  - 会话配置:须指向同一份冻结记录,其中 final 的选项与适配器条目须与记录一致,服务器设置须为评测时的取值(端口 8080、上下文 8,192、就绪超时 120 秒、上述构建)。
  - 服务器的身份:恰好加载一个适配器,其路径与 SHA-256 为冻结的适配器;单槽;构建、底座文件与上下文大小与评测时一致。
- **服务器**:默认由脚本启动 `llama-server`(单槽 `-np 1`,上下文 8,192),运行结束或按下 Ctrl+C 时停止;`--port` 改端口,端口上已有程序应答时拒绝启动。`--server URL` 改用已在该地址运行的服务器,经同样的身份核对。

命令(每次运行只取一种方式):

```powershell
$env:LLAMA_SERVER = "<llama-server.exe 的路径>"    # 或在命令后加 --llama-server <路径>(不能与 --server 同用)

# 只组装并核对系统,打印它的身份后退出
.venv/Scripts/python.exe scripts/ask.py --check

# 一个请求
.venv/Scripts/python.exe scripts/ask.py "帮我找最近一周关于 speculative decoding 的论文,挑 3 篇最相关的,附上编号。"

# 这一轮若以追问结束,附上回答继续运行(--clarify-answer 至多给 2 次)
.venv/Scripts/python.exe scripts/ask.py "帮我找几篇论文。" --clarify-answer "speculative decoding"

# 交互方式,服务器只启动一次
.venv/Scripts/python.exe scripts/ask.py --interactive

# 网页方式:在浏览器里对话,只监听本机;控制台打印入口链接并用默认浏览器打开
.venv/Scripts/python.exe scripts/ask.py --web

# 批量:文件每行一个请求,按顺序在同一个服务器上运行
.venv/Scripts/python.exe scripts/ask.py --batch requests.jsonl

# 改用已在运行的服务器
.venv/Scripts/python.exe scripts/ask.py --interactive --server http://127.0.0.1:8080

# 探针,不用显卡:对每个编号调用一次 get_paper,再做一次固定查询的检索
.venv/Scripts/python.exe scripts/ask.py --probe 2501.12948

# 把已有的笔记文件导入笔记库
.venv/Scripts/python.exe scripts/ask.py --import-notes reading-notes.md
```

- **追问**:一轮以追问结束时,回答与原请求拼成一条新的用户消息再运行一轮,中文请求为「请求补充:回答」,英文请求为「request To clarify: answer」;至多接续 2 次,此后须重新表述完整请求。给了 `--clarify-answer` 而该轮没有以追问结束时,回答不被使用,脚本会说明。
- **交互方式**:在 `ask>` 处输入请求;追问之后在 `answer>` 处输入回答,空回答放弃该请求,`/new 文本` 改问新请求,`/quit` 结束运行。
- **网页方式**:`--web` 在 127.0.0.1 的 8765 端口提供对话页面(`--web-port` 可改,0 表示任选空闲端口;不能与 llama-server 的端口相同,也不能是 80)。页面端口在组装系统之前先占用,端口被占时直接停下,不加载模型。控制台打印入口链接并用默认浏览器打开(`--no-browser` 只打印)。链接里带本次启动随机生成的令牌(本次运行期间有效),浏览器打开后换成 cookie;没有令牌或 cookie 的请求一律拒绝。
  - 每条消息与 `--interactive` 的一行相同:合成一行后发给模型,一次只运行一轮,运行中不能取消。它追问时,下一条消息作为回答接上(至多 2 次);「新问题」按钮放弃追问。以 `/` 开头的文字和单独的 exit、quit 不会发给模型。
  - 每步的票数、思考 token、调用与用时实时显示;展开一步可看投票选出的代表回答的思考,并注明来自哪个候选、是否在预算处被强制收尾、规则是否改写了回答。回答里的论文编号是指向 arXiv 的链接,不在本轮工具输出中的编号另行标出;右侧笔记库可浏览与打开笔记。
  - 关掉页面不会结束运行,显卡仍被占用。用页面上的「结束运行」(等当前这一轮跑完)或在控制台按 Ctrl+C 结束;运行中按 Ctrl+C 时,要等正在进行的那次生成请求返回或超时才会退出,最长约 2 分钟(`--interactive` 相同)。在 Windows 控制台窗口里点选文字会暂停程序的输出,页面因此停住时,在控制台按 Esc 即可继续。
  - 运行写出的文件与 `--interactive` 相同,`session.json` 的 `kind` 为 `web`。
- **批量**:文件每行一个 JSON 对象,含 `"request"`,可带 `"id"` 与 `"clarify_answer"`(一段文本,或至多两段);`--batch-name NAME` 只运行 `"batch"` 为 NAME 的行。
- **探针**:`--probe` 不组装系统;每个请求只发一次,不重试;各请求的 HTTP 状态与解析结果写入运行目录的 `probe.json`。
- **导入笔记**:`--import-notes FILE` 读入按读书笔记模板写成的条目,加标签 `imported` 写入笔记库;库中已有的条目与没有 arXiv 编号的条目跳过,只打印计数,不建运行目录。
- **日期**:`today` 取本机日期,每轮取一次,没有修改它的选项。
- **运行写出的文件**:
  - 除 `--import-notes` 外,每次运行在 `runs/live/` 下新建一个以开始时间命名的运行目录(`--runs` 可改到别处):`session.json`(系统身份、核对结果与提交号)、`server.log`(脚本自行启动服务器时的服务器输出)、`requests.jsonl`(每个网络请求与每次抓取各一行,重试与重定向在内)、每轮的 `turn-NNN.json`(完整转录)与 `turn-NNN.md`(请求、日期、状态、回答或追问、写出的笔记、引用的论文编号);写了笔记的轮次另有 `turn-NNN.papers.json`(每条笔记所依据的论文元数据),探针另有 `probe.json`。运行目录旁的 `index.jsonl` 每轮追加一行。
  - 笔记写入 `notes/`(`--notes` 可改):每条笔记一个 Markdown 文件 `<arxiv_id>-<n>.md`,索引在 `notes.sqlite`;以后的运行打开同一个笔记库。
  - `runs/` 与 `notes/` 由 `.gitignore` 排除,不进仓库。
- **限速与单实例**:
  - arXiv API(`export.arxiv.org`)的请求至少间隔 3 秒,`arxiv.org` 的 HTML 正文至少间隔 15 秒,重试与重定向同样先等待(`src/research_agent/net/ratelimit.py`)。各主机最近一次请求的时间记在 `runs/live/last-requests.json`,间隔在前后两次运行之间同样成立。
  - 429、5xx、超时与传输错误在 3、6、12 秒后重试,服务器以 Retry-After 要求更久时按它等待,至多 60 秒;仍失败时,工具向模型返回 `RATE_LIMITED`(429)或 `UPSTREAM_ERROR`。
  - 同一时间只运行一个 `ask.py`:操作系统级的文件锁 `runs/live/ask.lock`,进程结束时由系统释放。`--runs` 改到别处时,锁与限速状态仍在 `runs/live/`。
- **退出码**:0,各轮都已运行(不论回答内容),或 `--check`、`--probe`、`--import-notes` 正常结束;1,有一轮抛出异常(已记录,其余各轮照常运行);2,用法错误、不在仓库根目录、批量文件或笔记文件无法读取、导入的笔记含不规范的 arXiv 编号、笔记库无法打开、`--web` 的页面端口被占用,或系统无法组装与核对(冻结记录、家族、没有 `llama-server`、端口被占用、服务器未就绪、显卡在用或 `nvidia-smi` 无法判断、身份不符);3,另一个运行持有锁;130,按下 Ctrl+C,此时服务器已停止、锁已释放。

每一轮打印下列各行。进度行只含 ASCII 字符,不含模型或工具的文本;回答在该轮结束后全文打印。

```text
turn <轮号> on <日期>
    llama-server request <序号>: prompt <提示 token 数> tok, generated <生成 token 数> tok (<结束原因>), <秒> s
step <步号> | votes <得票数>/5 | thinking <思考 token 数> tok | calls <工具名>(<论文编号>) | <秒> s
  tool <工具名>: <结果摘要>, <秒> s
<状态> after <步数> step(s), <秒> s
answer:
<回答>
```

- `llama-server request` 行:每次生成请求一行。
- `step` 行:每一步的每次尝试一行。`votes` 是选中的一类所得的样本票数;有候选失败时加 `<个数> candidate(s) failed`,思考被强制收尾时加 `closed by force`,运行时规则触发时加 `rules <规则名>`;调用不带论文编号时只写工具名,这一步没有工具调用时 `calls` 一段改为 `answer <字符数> chars`;同一步重试时步号后加 `attempt <序号>`。
- `tool` 行:每次工具调用一行,结果摘要是命中数或笔记数、论文编号、正文字符数、错误码、笔记编号与路径之一;等待过限速时加 `<秒> s of it waiting for the rate limit`。
- 结束行:状态、步数与用时;其后是回答(`answer:`)或追问(`question:`),写了笔记时另有 `note written: <笔记编号> (<路径>)`。

计划 [docs/m9-计划.md](docs/m9-计划.md) WP3 的实时冒烟测试于 2026-11-11 运行,第一层判据全部满足(见「状态」);它只检查能否正常运行,不判回答的对错。

## 许可与署名

本仓库自身的代码与文档按 MIT 许可发布(`LICENSE`)。下列第三方内容不在 MIT 许可之内,各按其许可;所用的模型、数据与基准同样各按其许可:

- **基座模型**:Qwen3-1.7B(M3–M6)与 Nanbeige4.1-3B(M7、M8,`Nanbeige/Nanbeige4.1-3B` 修订 `9c4555c37921`)都按 Apache License 2.0 发布,许可见 Hugging Face 上 `Qwen/Qwen3-1.7B` 与 `Nanbeige/Nanbeige4.1-3B` 的模型卡片;权重不在仓库里。M7 底座对比的其余候选及其修订登记在 `configs/bakeoff-m7.json`,卡片写的都是 Apache-2.0,只有 LFM2.5-2.6B 按 LFM Open License v1.0。
- **公开训练数据**:ToolACE、glaive-function-calling-v2、hermes-function-calling-v1、glaive_toolcall_zh 的数据集卡片写的是 Apache-2.0,Deepexi/function-calling-small 写的是 CC BY 4.0。各自的来源、修订、许可以及 Deepexi 要求的署名与改动说明见 `data/public/LICENSES.md`;转换后的训练池不随仓库分发。由这些数据改写的评测记录(`data/eval/ace-probe.jsonl`、`special-dev-a.jsonl`、`special-dev-b.jsonl`)各按来源许可,只留在私有仓库,不随公开仓库分发。ToolACE 的卡片要求引用 Liu et al., *ToolACE: Winning the Points of LLM Function Calling*, arXiv:2409.00920。
- **术语表**:`data/glossary/` 改编自机器之心(Synced)及其贡献者的《人工智能术语库》(Artificial Intelligence Terminology Database,AITD,<https://github.com/jiqizhixin/Artificial-Intelligence-Terminology-Database>,提交 `d4ec80fd`),按 CC BY-NC-SA 4.0(<https://creativecommons.org/licenses/by-nc-sa/4.0/>)使用,改动说明在私有仓库的 `data/glossary/NOTICE.md`,术语表数据只留在私有仓库。`tests/test_glossary.py` 中作为测试数据的几行 AITD 词条(部分经改动或仿写)同样按 CC BY-NC-SA 4.0;同一文件中摘自 Google 机器学习术语表(<https://developers.google.com/machine-learning/glossary>)的几个标题与一条释义按 CC BY 4.0(<https://creativecommons.org/licenses/by/4.0/>)。两处的来源与许可在该文件的注释中注明,这些行不在 MIT 许可之内。
- **AI 生成的内容**:合成训练数据、草拟评测题及其金标准、B2 的回答由 DeepSeek 的 deepseek-flash 生成;手写评测题与端到端任务由 AI 编写。DeepSeek 开放平台条款(2026-04-29 生效)第 4.2 条允许用其输出训练其他模型,第 8.1 条要求向用户说明内容由 AI 生成,本条即为此说明。
- **评测基准**:BFCL(`bfcl-eval` 2026.3.23,包元数据写 Apache 2.0);ACEBench(上游提交 `56dd66c`,其 `LICENSE.md` 为 MIT License,版权行写 Microsoft Corporation;本项目的补丁在 `third_party_patches/acebench.diff`,补丁中含 ACEBench 的上下文行,ACEBench 的许可原文随附于 `third_party_patches/ACEBench-LICENSE.md`)。两者都不随仓库分发。
- **arXiv**:Thank you to arXiv for use of its open access interoperability.
  - 按 arXiv 的 API 使用条款(2026-10-17 查阅):描述性元数据(标题、摘要、作者等)按 CC0 使用;论文正文受作者或出版方的版权保护,不得在自己的服务器上存放并对外提供;旧版 API 每 3 秒最多一次请求。
  - 本项目的限速是 API 每 3 秒一次;HTML 正文按 robots.txt 每 15 秒一次(`src/research_agent/net/ratelimit.py`)。
  - 私有仓库只收录 API 的元数据响应(`data/cassettes/api/`,CC0),公开仓库不含任何录像;正文的录像(`data/cassettes/fulltext/`)只留在本机,由 `.gitignore` 排除。开发集 `data/eval/dev.jsonl`、`dev-ext.jsonl` 与 `v2/dev-v2.jsonl` 含 32 段 arXiv 正文的节选(出自 16 篇论文,每段 1,200–1,500 个字符),同样只留在私有仓库。
  - 本项目与 arXiv 没有关联,也未获其认可。
