"""Write a reviewable 5.4.7 replacement and preserve the other report sections."""
import argparse
import csv
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT/'outputs/report547_tool_libs'))
from docx import Document
from docx.shared import Cm, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from lxml import etree as ET

W='http://schemas.openxmlformats.org/wordprocessingml/2006/main'
R='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
PKG='http://schemas.openxmlformats.org/package/2006/relationships'
NS={'w':W,'r':R}


def fmt(v,d=2):return '—' if v is None else f'{v:.{d}f}'


def blocks(m,e):
    rr=m['penetrations'];b=[]
    def h(t):b.append(('heading',t))
    def p(t):b.append(('paragraph',t))
    def eq(t):b.append(('equation',t))
    def fig(name,cap):b.append(('figure',name,cap))
    def table(cap,head,rows,widths=None):b.append(('table',cap,head,rows,widths))
    h('5.4.7 路口对向行驶车辆的无保护左转')
    h('1）场景描述')
    p('无保护左转是无信号交叉口中典型的冲突交互场景。左转车与对向直行车的行驶路径在局部空间交叉，路侧协同控制单元根据车辆位置、速度、转向意图及既有占用，协调各车到达冲突点的时刻。在保留真实占用、法定路权和实时安全约束的条件下，提前组织速度与通行次序，减少临近停止线的被动制动和停车等待。')
    p('本节采用包含直行、左转、右转及人工驾驶车辆的路口混合交通试验。两车交互用于解释无保护左转的协作过程，全路口多车结果用于检查效率、安全及对其他车辆的影响。协同目标是使相交路径在时间上错开，允许两车同时位于路口的不同位置，并非要求车辆依次独占整个路口；必要时仍须减速或停车。')
    fig('fig98_network','图98  无信号路口82及左转—对向直行的实际行驶路径')
    h('2）算法设计')
    h('（1）场景建立与协同目标')
    p('对每辆请求车辆i，建立运动状态xᵢ=(dᵢ,vᵢ,aᵢ)、转向mᵢ和可达进入时间窗。dᵢ为沿行驶路径到停止线的距离。将存在路径交叉或汇入关系的车辆连接为冲突关系，并维护同车道先后关系、HDV预测占用及已经锁定的预约。优化对象为冲突点的进入与离开时刻、车辆服务顺序和到达速度。')
    eq('Uₜ = {πᵢ, τᵢ, vᵢ*}ᵢ∈Iₜ ;   τᵢ ∈ [τᵢᵉᵃʳˡʸ, τᵢˡᵃᵗᵉ]')
    p('其中，πᵢ为服务优先级，τᵢ为停止线进入时刻，vᵢ*为目标进入速度。对于同一冲突点c，若i先于j通过，则应满足j的占用开始时刻不早于i的占用结束时刻及所需安全间隔之和。该约束作用于局部冲突点，因此不同车辆在路口内部的总体占用时间可以重叠。')
    eq('tⱼ,꜀ⁱⁿ ≥ tᵢ,꜀ᵒᵘᵗ + gᵢⱼ,꜀')
    h('（2）状态、动作与安全约束设计')
    p('采用原始v348/v142控制实现及其配套v235世界模型与Actor。路侧观测编码车辆运动、转向、队列、冲突关系、预约状态和最早可行安全时隙（Earliest Feasible Safe Slot，EFSS），并使用有效位掩码区分真实车辆与空槽位。联合Actor最多处理32个ICV槽位，每个槽位输出服务、优先级、时隙延迟残差和速度降低残差，共128维。')
    table('表34  无保护左转场景的状态—动作—约束—输出设计',
          ['结构化状态','联合动作','执行约束','调度输出'],[
          ['位置、速度、加速度、转向、队列及冲突关系','服务选择、通行优先级','同车道顺序、HDV路权、已锁定预约','车辆偏序与服务许可'],
          ['EFSS、实际占用、已有预约及历史状态','时隙延迟与目标速度残差','可达性、速度与加减速度边界、冲突点间隔','进入时间窗与目标速度'],
          ['实时前车、SUMO冲突车辆及执行偏差','执行、重新规划或安全等待','实时TTC、跟驰、停止线及内部占用','当前速度指令与执行状态']], [3.6,3.3,3.9,3.7])
    p('动作数值本身不构成通行许可。EFSS首先给出受占用和运动能力限制的基准时间窗，Actor在其上提出服务与残差动作，事务式时空图进一步校核联合方案。HDV保持SUMO原生驾驶行为，其状态进入占用预测与安全检查，不向HDV施加ICV控制指令。')
    h('（3）场景化模型架构与算法设计')
    p('在线控制由RSSM后验状态更新、冻结Actor推断、EFSS和事务式时空调度组成。RSSM利用当前观测、历史隐状态及上一拍Actor动作更新交通隐状态；Actor输出联合动作，确定性调度层负责将其映射为可执行时空资源。世界模型与Actor的参数在本次评价中保持固定，不进行在线训练。')
    eq('zₜ = RSSMPosterior(zₜ₋₁, oₜ, aₜ₋₁) ;   aₜ = Actorθ(zₜ) ⊙ mₜ')
    p('式中，zₜ为1536维潜在特征，mₜ为活动车辆掩码。原版使用上一拍Actor动作更新后验，调度投影后的实际执行另行记录。历史训练包含想象Actor–Critic学习，评价时调用已保存的策略；本次实验不将在线多候选MPC搜索或演化博弈迭代作为已执行的控制环节。')
    fig('fig99_architecture','图99  原始版本的RSSM—Actor—EFSS/时空调度闭环架构')
    p('时空图在同一状态快照上组织车辆偏序和候选时间窗，检查运动可达性、前驱依赖和冲突点占用，再整体提交通过校核的预约。已形成不可逆通行承诺的车辆作为固定约束；状态变化触发对可撤销方案的重新评估。预约约束为连续通行提供时间协调，也可能在预测与实际执行不一致时产生额外等待，因此控制效果最终以车辆实际轨迹验证。')
    h('（4）仲裁调度结果向规划控制的传递')
    p('路侧输出车辆通行顺序、停止线进入时刻和目标进入速度。车辆控制层将其转换为纵向速度轨迹，每0.2 s根据真实位置、速度和前车关系执行一次校核，保留SUMO冲突关系、跟驰和实时TTC屏障。可行且满足原生交接条件的车辆继续自然通行；不可执行或存在实时风险时，使用原版停止线安全控制与重新规划流程。')
    p('评价同时记录Actor输出、预约计划、控制模式、实际速度及安全决策。计划中的“不要求停车”字段只描述调度意图，是否停车由实际速度判定。这样可以区分提前调速后的连续通行、缓慢爬行以及真实停车等待。')
    h('（5）场景算法伪代码')
    p('算法7给出与本次冻结控制实现对应的主要闭环步骤。ObserveAndReconcile包含内部占用更新和预约状态维护；PrepareSTGraph与CommitTogether分别负责联合校核与提交；ExecuteWithShield包含原生交接、纵向跟踪和实时安全检查。')
    lines=[
      'Load frozen world model Θ and paired Actor θ; reset RSSM and reservations R',
      'for each simulation/control tick t, Δt = 0.2 s do',
      '    Xₜ, Oₜ, R ← ObserveAndReconcile(SUMO, R)',
      '    Iₜ ← CollectICVRequests(Xₜ, distance ≤ 150 m)',
      '    Hₜ ← PredictHDVOccupancy(Xₜ, statutory priority)',
      '    Eₜ ← ComputeEFSS(Iₜ, Oₜ, Hₜ, locked(R))',
      '    oₜ, mₜ ← EncodeScene(Xₜ, Eₜ, R, valid slots)',
      '    zₜ ← RSSMPosteriorΘ(zₜ₋₁, oₜ, aₜ₋₁)',
      '    aₜ ← ClipAndMask(Actorθ(zₜ), mₜ)',
      '    intents ← DecodeServicePriorityDelaySpeed(aₜ, Eₜ)',
      '    candidate ← PrepareSTGraph(intents, Oₜ, Hₜ, locked(R))',
      '    if JointReachabilityAndConflictChecks(candidate) then',
      '        R ← CommitTogether(candidate, R)',
      '    else',
      '        R ← PreserveValidCommitmentsAndApplyOriginalFallback(R)',
      '    end if',
      '    for each observed ICV i do',
      '        uᵢ ← ExecuteWithShield(Xₜ, Rᵢ, leader, SUMO foe, live TTC)',
      '        ApplyCurrentCommand(i, uᵢ)',
      '    end for',
      '    LogActorPlanExecutionAndSafety(); AdvanceSUMO(Δt)',
      'end for',
      'return observed trajectories, trip metrics and safety records']
    b.append(('algorithm','算法7  无保护左转的联合时空预约与安全执行',lines))
    h('3）仿真分析')
    h('（1）仿真场景的构建')
    p('沿用既有SUMO路网中的无信号路口82，不更改路网拓扑、转向连接和车辆模型。总到达需求为1400辆/h，到达间隔采用形状参数1.6的Weibull分布，四个进口的12种转向各占约1/12。各进口沿行驶路径距停止线150 m以内为控制区，路口内部为协调区的延续。ICV目标渗透率设为10%、20%、40%、60%、80%和100%。')
    table('表34-1  原始版本完整配对实验设置',['项目','设置'],[
      ['冻结版本','v348/v142；v235世界模型＋同次initial Actor'],
      ['仿真环境','Windows；Python 3.12；JAX CPU；SUMO/libsumo 1.27.1'],
      ['渗透率与随机种子','10/20/40/60/80/100%；每档种子42、73，共12组配对'],
      ['预热、测量与清空','60 s＋600 s＋最多180 s；车辆全部离开后可提前结束'],
      ['步长与决策周期','仿真、车辆控制、路侧决策均为0.2 s'],
      ['车辆参数','车长5 m、最小间距2.5 m、最大速度13.89 m/s'],
      ['驾驶行为','ICV：a=2.6、b=4.5 m/s²、σ=0；HDV：a=2.4、b=4.2 m/s²、σ=0.6'],
      ['安全统计阈值','TTC<3 s；PET<2 s；DRAC>3 m/s²'],
      ['对照条件','同一需求文件、路线、车型分配和种子；仅是否启用协同控制不同']], [3.5,11.0])
    p('原生对照组中所有车辆按SUMO原生跟驰与路口通行规则行驶；协同组仅对ICV启用冻结控制器。两组共享逐字节相同的需求文件。效率队列按计划出发时刻60≤t<660 s选取，跟踪至完成，避免剔除测量结束后才驶出的慢车。12组共2796条成对车辆记录，其中ICV为1453辆、左转ICV为491辆；各渗透率的实际ICV样本数单独报告。')
    h('（2）模型冻结与复现验证')
    p('本次不训练或重新选取模型，统一使用优化前的原始有效版本。在复跑前后固定运行源码、全部配置、权重及场景资产的SHA256，检查532项运行输入未变化。完整12组实验的逐车等待、时间损失和行程时长与历史原始记录一致，安全差值、控制调用及验收门检查同样一致。迁移仅保留运行时路网路径绑定修正，不引入后续控制优化候选。')
    p('种子42和73属于既有开发与历史复现样本，本节用于报告冻结版本在所测工况下的表现，不作为未见种子泛化验证。两种子仅提供有限的波动信息，不据此作统计显著性或所有交通需求下均改善的结论。')
    h('（3）评价指标')
    h('①配对等待、时间损失与通行速度')
    p('等待时间Wᵢ采用SUMO tripinfo的waitingTime，即非计划停车条件下速度不高于0.1 m/s的累计时间；时间损失Lᵢ采用timeLoss，表示相对车辆理想速度损失的时间，包含低速运行损失，不能用等待时间替代。行程时长Tᵢ为实际入网至到达的时间。对同一种子、同一车辆集合I计算：')
    eq('W̄ = (Σᵢ∈I Wᵢ)/N ;   L̄ = (Σᵢ∈I Lᵢ)/N ;   v̄ = 3.6(Σᵢ∈I Dᵢ)/(Σᵢ∈I Tᵢ)')
    p('其中Dᵢ为实际行驶距离，v̄单位为km/h，反映试验路线全行程平均通行速度，不是仅路口内部的瞬时速度。分别统计ICV、左转ICV、HDV和全部车辆。代价指标X的配对改善为ΔX=X原生−X协同，正值为改善；速度提升率采用相反方向。')
    eq('ηX,s = 100% × (X原生,s − X协同,s)/X原生,s ;   η̄X = (ηX,42 + ηX,73)/2')
    p('各渗透率表内均值按两个种子等权平均；改善率先逐种子配对计算，再等权平均，因此不必等于表内两个均值直接相除得到的比例。基线为零时不计算百分比。整体1453辆ICV汇总另按车辆加权，明确与种子等权结果区分。等待与时间损失定义依据SUMO TripInfo文档，本次取值以实际输出字段为准。')
    h('②连续通行、停车与爬行')
    p('协调区包含各进口停止线前0～150 m及路口内部。若队列车辆在该区任一采样速度v≤0.1 m/s，计为发生停车；0.1<v<2 m/s计为爬行。分别报告停车车辆比例、累计停车车辆时间及爬行车辆时间，避免仅通过长时间低速行驶使停车指标表面变好。')
    eq('Pstop = 100% × Nstop/N ;   Tstop = ΣᵢΣₖ Δt·1(vᵢ,ₖ≤0.1)')
    p('累计车辆时间仅对前后两个采样均位于协调区且连续相隔0.2 s的记录求和；区域进入的首个采样不外推时间。停车比例以全部配对队列车辆为分母，轨迹检查须覆盖全部车辆。连续通行案例使用实测速度与占用时刻，不以调度计划标签代替。')
    h('③代理安全指标与实际制动')
    p('跟驰条件下，对正接近速度Δv>0的前后车，可用净距d计算TTC=d/Δv及DRAC=(Δv)²/(2d)；无正接近速度时不将TTC置零。交叉与汇入关系使用SUMO SSM相遇记录，不能直接套用跟驰净距公式。PET为后车进入冲突区域与前车离开之间的时间差；对于可解析的车道冲突点，按实际轨迹及车身占用重算，不能解析时保留原始SSM值。')
    eq('PETᵢⱼ,꜀ = tⱼ,꜀ⁱⁿ − tᵢ,꜀ᵒᵘᵗ')
    p('以TTC<3 s、PET<2 s或DRAC>3 m/s²识别风险相遇。双向重复记录先合并，同一相遇触发多项指标时，风险相遇总数只计一次，各分项可交叉计数。低TTC和低PET表示较小安全裕度，不作为期望越小越好的目标。安全统计覆盖60≤t<660 s内全体车辆，并保留原始SSM计数作为核查数据；不按“控制是否负责”的归因标签排除不利事件。')
    p('轨迹制动按阈值进入事件计数，而非把每个采样计为新事件。急减速使用a≤−3.0 m/s²；强减速度沿用历史评估的−4.5 m/s²名义阈值和0.1 m/s²测量容差，实际统计边界为a≤−4.4 m/s²。连续低于阈值只计一次。两者与SUMO emergency braking日志警告分别记录，避免将事件数为零的警告误认为没有明显制动。')
    h('④完成率、外部影响与单车尾部')
    p('完成率以计划出发队列为分母。测量窗到达流率Q=3600N到达/600，统计该固定时间窗内到达的全部车辆；清空完成队列对应的完成流率另列，不能将等待或时间损失改善率直接称为吞吐提升率。HDV等待与时间损失单列，用于检查ICV收益是否伴随外部代价。')
    eq('δWᵢ = Wᵢ协同 − Wᵢ原生 ;   δLᵢ = Lᵢ协同 − Lᵢ原生')
    p('保留原始尾部门槛：最大ICV等待增量≤2 s、最大时间损失增量≤6.5 s，同时要求平均等待和时间损失改善均≥0.25 s，安全、完成率和吞吐不退化。任一单车超过尾部门槛均计入，不因风险归因标签而豁免。无信号路口不存在绿灯转换时刻，故本节不采用“绿灯起步响应时间”作为评价指标。')
    h('（4）结果分析与控制效果验证')
    h('①不同渗透率下的通行效率')
    fig('fig99_1_efficiency','图99-1  六种ICV渗透率下的等待、时间损失与停车表现')
    table('表34-2  ICV配对效率结果（两种子等权）',
          ['ICV比例','ICV数','等待/s\n原生→协同','等待改善/%','损失/s\n原生→协同','损失改善/%'],
          [[f"{r['penetration']}%",str(r['icv_n']),f"{fmt(r['icv_waiting_time_native'],3)}→{fmt(r['icv_waiting_time_controlled'],3)}",fmt(r['icv_waiting_time_improvement_pct']),f"{fmt(r['icv_time_loss_native'],3)}→{fmt(r['icv_time_loss_controlled'],3)}",fmt(r['icv_time_loss_improvement_pct'])] for r in rr], [1.2,1.1,3.5,2.1,3.5,2.1])
    p('表34-2中车辆数为两种子合计，其他统计按前述种子等权口径。六档ICV平均等待均减少，平均时间损失减少0.280～1.461 s。100%条件下等待由1.555 s降至0.148 s，时间损失由3.377 s降至1.916 s，配对改善率均值分别为90.26%和41.87%。60%条件的时间损失改善为8.21%，低于相邻渗透率，说明可控车辆比例提高并不保证收益单调增加。')
    table('表34-3  左转ICV、停车比例与平均通行速度',
          ['ICV比例','左转ICV数','左转损失/s\n原生→协同','左转损失\n改善/%','ICV停车比例/%\n原生→协同','ICV速度\n提升/%'],
          [[f"{r['penetration']}%",str(r['left_icv_n']),f"{fmt(r['left_icv_time_loss_native'],3)}→{fmt(r['left_icv_time_loss_controlled'],3)}",fmt(r['left_icv_time_loss_improvement_pct']),f"{fmt(r['icv_stop_rate_native_pct'])}→{fmt(r['icv_stop_rate_controlled_pct'])}",fmt(r['icv_speed_improvement_pct'])] for r in rr], [1.2,1.4,3.4,2.0,3.5,2.0])
    p('左转ICV在六档中的种子平均时间损失均下降，配对改善率均值为5.87%～42.04%。100%时左转ICV时间损失改善42.04%，且全部ICV停车比例由23.39%降至4.51%。全行程ICV平均速度提升0.96%～5.32%，只有100%达到5%的参考幅度；时间损失下降不能替代这一速度结论。')
    p('按全部1453辆ICV加权，平均等待减少0.955816 s，约下降58.3%；平均时间损失减少0.869174 s，约下降24.7%。协调区发生停车的ICV由360辆减少至175辆，累计停车车辆时间由2384.2降至995.4车辆·s，爬行车辆时间由545.6降至392.0车辆·s。三项方向一致，支持平均效率收益并非仅由停车转换为缓慢爬行产生。')
    h('②安全性及其适用范围')
    fig('fig99_2_safety','图99-2  六种渗透率下全体车辆的代理安全与制动指标')
    table('表34-4  全体车辆安全计数（60～660 s，两种子合计）',
          ['ICV比例','风险相遇\n原生→协同','TTC<3 s\n原生→协同','PET<2 s\n原生→协同','DRAC>3\n原生→协同','强减速度\n原生→协同','急减速\n原生→协同'],
          [[f"{r['penetration']}%"]+[f"{r[k+'_native']}→{r[k+'_controlled']}" for k in ['critical_encounter_count','critical_ttc_conflict_count','critical_pet_conflict_count','critical_drac_conflict_count','emergency_deceleration_event_count','harsh_braking_event_count']] for r in rr], [1.3,2.2,2.2,2.2,2.2,2.2,2.2])
    p('六档风险相遇总数均下降，其中100%由77次降至19次，减少75.32%；该档TTC<3 s由53次降至12次，PET<2 s由16次降至3次，强减速度事件由387次降至351次。各档强减速度累计事件也均减少，反映所测配对样本中冲突裕度与纵向制动的总体改善。这里的75.32%是相遇计数下降，不是事故率下降。')
    p('分项指标仍有差异：10%条件的PET<2 s相遇由16次增至17次，40%由13次增至14次；10%的DRAC>3 m/s²相遇由26次增至30次。故安全收益应表述为风险相遇总数和若干分项改善，不能声称所有渗透率、所有安全指标同时改善。强减速度事件还受ICV与HDV原始减速参数差异影响，应在同一渗透率内配对解释，不用跨渗透率的绝对次数判断风险趋势。')
    p('按a≤−3.0 m/s²统计的急减速次数在10%～60%减少，但80%由474次增至510次，100%由451次增至490次。较强制动减少与较低阈值制动次数增加可以同时出现，说明制动强度与调速频次的变化并不一致；本次结果不能支持平顺性全面改善。图99-2与表34-4同时保留两种阈值，避免通过选取单一制动指标放大安全优势。')
    p('所有配对实验均完成，已记录碰撞与teleport均为0。历史环境未显式开启SUMO路口内部碰撞检测，因此上述结果不构成完整的路口物理安全认证；本节保留这一复现边界，不将零碰撞记录解释为普遍无碰撞保证。')
    h('③左转—对向直行连续通行过程')
    fig('fig99_4_left_turn','图99-3  原始版本左转与对向直行车辆的连续通行实例')
    p('图99-3选取100% ICV、种子73中的W_L左转车与E_S对向直行车。协同组两车在150 m接近区及路口内的最低实测速度分别为9.95和7.23 m/s，均未停车。两车在531.0～531.8 s的采样时刻同时位于路口内部，但左转车在冲突点的占用先结束；基于实际车身占用重算的PET为3.16 s。该过程体现了路径在空间交叉、占用在时间错开的通行组织。')
    p('同车原生对照中，左转车等待3.6 s、时间损失14.54 s；协同后分别为0和1.09 s。对向直行车的时间损失由0增至2.81 s，说明该次协作通过直行车减速换取左转车更大的损失减少，两车合计时间损失减少10.64 s。图中完整保留这一代价，不能将该例写成两车均无减速或每辆车均获益。')
    p('该例为离线解释性选例：在指定场景中筛选左转与对向直行、均不爬行、至少两个共同内部采样且几何PET≥2 s的车辆对，再按两车合计时间损失改善排序，共有5对符合条件。它只说明连续通行可以发生，不另计为独立试验，也不代替完整矩阵的平均收益和尾部检查。')
    h('④混合车流影响、吞吐与单车尾部')
    fig('fig99_3_externality','图99-4  平均效率收益、HDV外部影响及ICV单车尾部')
    table('表34-5  外部影响与原始单车门槛检查',
          ['ICV比例','全车损失\n改善/s','HDV损失\n改善/s','窗内到达流率\n原生→协同/(辆/h)','ICV\n超限数','最大等待\n增量/s','最大损失\n增量/s'],
          [[f"{r['penetration']}%",fmt(r['all_time_loss_improvement_s'],3),fmt(r['hdv_time_loss_improvement_s'],3),f"{r['measurement_arrival_throughput_vph_native']:.0f}→{r['measurement_arrival_throughput_vph_controlled']:.0f}",str(r['icv_tail_count']),fmt(r['icv_max_wait_delta'],1),fmt(r['icv_max_loss_delta'])] for r in rr], [1.2,1.8,1.8,3.5,1.8,2.0,2.0])
    p('表34-5中改善为原生减协同，负值表示时间损失增加；100%没有HDV，记为“—”。40%和60%时HDV平均时间损失分别增加0.222和0.653 s；60%全体车辆平均时间损失增加0.091 s，其全行程平均通行速度下降0.29%。这说明该档ICV收益没有转化为全车流平均效率改善。其余五档全体车辆平均时间损失减少。')
    p('测量窗到达流率变化较小，为0～15辆/h；每组计划出发队列均为233辆且全部完成，清空完成流率均为1398辆/h，不能据此宣称交叉口容量显著增加。')
    p('完整样本中51/1453辆ICV超过等待或时间损失任一尾部门槛，占3.51%；最大等待增量24.2 s、最大时间损失增量32.07 s。10%和20%无尾部超限，但10%/种子42的均值改善未达到0.25 s门槛。原始正式验收仍未通过。结果支持本工况下平均等待、时间损失及部分安全指标改善，同时表明连续通行尚不能覆盖所有车辆，后续仍需约束个体长等待与HDV外部代价。')
    return b


def setfont(run,size=12,bold=False):
    run.font.name='Times New Roman';run.font.size=Pt(size);run.font.bold=bold
    run._element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'),'宋体')


def paragraph(doc,text,kind='paragraph'):
    p=doc.add_paragraph();pf=p.paragraph_format
    pf.space_before=Pt(0);pf.space_after=Pt(5);pf.line_spacing=1.25;pf.keep_together=True
    pf.first_line_indent=Pt(24) if kind=='paragraph' else Pt(0)
    if kind=='heading':
        pf.keep_with_next=True;pf.space_before=Pt(8)
    if kind in ('caption','equation'):p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    if kind=='equation':
        om=OxmlElement('m:oMath');mr=OxmlElement('m:r');mt=OxmlElement('m:t');mt.text=text;mr.append(mt);om.append(mr);p._p.append(om)
    else:setfont(p.add_run(text),11 if kind=='caption' else 12,kind=='heading')
    return p


def table(doc,headers,data,widths,algorithm=False):
    t=doc.add_table(rows=1, cols=len(headers));t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.autofit=False
    widths=widths or [14.5/len(headers)]*len(headers)
    for col,w in zip(t.columns,widths):col.width=Cm(w)
    for j,s in enumerate(headers):t.rows[0].cells[j].text=s
    for row in data:
        for c,s in zip(t.add_row().cells,row):c.text=str(s)
    borders=OxmlElement('w:tblBorders')
    for edge in ('top','bottom','insideH'):
        el=OxmlElement('w:'+edge);el.set(qn('w:val'),'single');el.set(qn('w:sz'),'8' if edge!='insideH' else '3');el.set(qn('w:color'),'595959' if edge!='insideH' else 'CCCCCC');borders.append(el)
    t._tbl.tblPr.append(borders)
    for i,row in enumerate(t.rows):
        pr=row._tr.get_or_add_trPr();pr.append(OxmlElement('w:cantSplit'))
        if i==0:pr.append(OxmlElement('w:tblHeader'))
        for j,cell in enumerate(row.cells):
            cell.width=Cm(widths[j]);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            if i==0:
                sh=OxmlElement('w:shd');sh.set(qn('w:fill'),'E9EFF2');cell._tc.get_or_add_tcPr().append(sh)
            for p in cell.paragraphs:
                pf=p.paragraph_format;pf.space_after=Pt(3);pf.space_before=Pt(3);pf.line_spacing=1.05
                pf.first_line_indent=Pt(0);pf.keep_with_next=i<len(t.rows)-1
                p.alignment=WD_ALIGN_PARAGRAPH.LEFT if algorithm or len(headers)==2 else WD_ALIGN_PARAGRAPH.CENTER
                for run in p.runs:setfont(run,9 if not algorithm else 9.5,i==0)
    return t


def write_chapter(blocks,figdir,out):
    doc=Document();s=doc.sections[0]
    s.page_width=Cm(21);s.page_height=Cm(29.7)
    s.top_margin=s.bottom_margin=Cm(2.54);s.left_margin=s.right_margin=Cm(3.18)
    s.header_distance=Cm(0);s.footer_distance=Cm(1.5)
    st=doc.styles['Normal'];st.font.name='Times New Roman';st.font.size=Pt(12);st._element.rPr.rFonts.set(qn('w:eastAsia'),'宋体')
    footer=s.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
    field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');footer._p.append(field)
    md=[]
    for block in blocks:
        kind=block[0]
        if kind in ('heading','paragraph','equation'):
            p=paragraph(doc,block[1],kind)
            if kind=='heading' and block[1].startswith('5.4.7'):
                p.style=doc.styles['Heading 3'];setfont(p.runs[0],14,True);p.runs[0].font.color.rgb=__import__('docx').shared.RGBColor(0,0,0)
            if block[1].startswith('算法7给出'):p.paragraph_format.keep_with_next=True
            md.append(('### ' if kind=='heading' else '')+block[1])
        elif kind=='figure':
            p=doc.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.paragraph_format.keep_with_next=True
            p.add_run().add_picture(str(figdir/(block[1]+'.png')),width=Cm(14.45))
            paragraph(doc,block[2],'caption');md.append(f'![{block[2]}](figures/{block[1]}.png)\n\n{block[2]}')
        elif kind=='table':
            p=paragraph(doc,block[1],'caption');p.paragraph_format.keep_with_next=True
            table(doc,block[2],block[3],block[4])
            (out/'tables').mkdir(exist_ok=True)
            with (out/'tables'/(block[1].split('  ')[0]+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
                w=csv.writer(f);w.writerow(block[2]);w.writerows(block[3])
            md.append(block[1]+'\n\n| '+' | '.join(s.replace('\n',' ') for s in block[2])+' |\n|'+'---|'*len(block[2])+'\n'+'\n'.join('| '+' | '.join(str(x).replace('\n',' ') for x in r)+' |' for r in block[3]))
        elif kind=='algorithm':
            p=paragraph(doc,block[1],'caption');p.paragraph_format.keep_with_next=True
            p=paragraph(doc,'输入：路网与车辆状态，冻结世界模型Θ与Actorθ，安全约束及预约状态。输出：当前控制指令、时空预约及实际运行记录。');p.paragraph_format.keep_with_next=True
            table(doc,['行','闭环步骤'],[[str(i),line] for i,line in enumerate(block[2],1)],[.8,13.7],True)
            md.append(block[1]+'\n\n```text\n'+'\n'.join(f'{i:02d} {line}' for i,line in enumerate(block[2],1))+'\n```')
    doc.save(out/'5.4.7_正文与伪代码.docx')
    (out/'5.4.7_正文与伪代码.md').write_text('\n\n'.join(md)+'\n',encoding='utf8')


def text(e):return ''.join(e.xpath('.//w:t/text()',namespaces=NS))


def replace_section(source,chapter,target,audit):
    with zipfile.ZipFile(source) as zin,zipfile.ZipFile(chapter) as frag:
        orig={n:zin.read(n) for n in zin.namelist()};root=ET.fromstring(orig['word/document.xml']);body=root.find('w:body',NS)
        start=next(i for i,e in enumerate(body) if e.tag==qn('w:p') and text(e).startswith('5.4.7 '))
        end=next(i for i,e in enumerate(body) if i>start and e.tag==qn('w:p') and text(e).startswith('5.4.8 '))
        before=[ET.tostring(e,method='c14n') for e in list(body)[:start]]
        after=[ET.tostring(e,method='c14n') for e in list(body)[end:]]
        heading=deepcopy(body[start]);anchors={}
        for e in list(body)[start+1:end]:
            bs=e.xpath('.//w:bookmarkStart',namespaces=NS);be=e.xpath('.//w:bookmarkEnd',namespaces=NS)
            if bs or be:
                key='图98' if '图 98' in text(e) else ('图99' if '图 99' in text(e) else '表34')
                anchors[key]=([deepcopy(x) for x in bs],[deepcopy(x) for x in be])
        froot=ET.fromstring(frag.read('word/document.xml'));fb=froot.find('w:body',NS)
        new=[deepcopy(e) for e in list(fb)[1:] if e.tag!=qn('w:sectPr')]
        rels=ET.fromstring(orig['word/_rels/document.xml.rels']);fr=ET.fromstring(frag.read('word/_rels/document.xml.rels'))
        rmap={};added={};existing={e.get('Id') for e in rels}
        for re in fr:
            if not re.get('Type','').endswith('/image'):continue
            rid='rId547_'+re.get('Id');assert rid not in existing
            dest='media/report547_'+Path(re.get('Target')).name
            added['word/'+dest]=frag.read('word/'+re.get('Target'))
            nr=deepcopy(re);nr.set('Id',rid);nr.set('Target',dest);rels.append(nr);rmap[re.get('Id')]=rid
        docpr='{http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing}docPr'
        maxid=max(int(x.get('id','0')) for x in root.iter(docpr))
        for e in new:
            for node in e.iter():
                for attr in (qn('r:embed'),qn('r:link')):
                    if node.get(attr) in rmap:node.set(attr,rmap[node.get(attr)])
                if node.tag==docpr:maxid+=1;node.set('id',str(maxid))
            if e.tag==qn('w:p'):
                for key,(bs,be) in anchors.items():
                    if text(e).startswith(key+'  '):
                        for node in reversed(bs):e.insert(1 if e.find('w:pPr',NS) is not None else 0,node)
                        for node in be:e.append(node)
        for e in list(body)[start:end]:body.remove(e)
        body.insert(start,heading)
        for i,e in enumerate(new,start+1):body.insert(i,e)
        assert [ET.tostring(e,method='c14n') for e in list(body)[:start]]==before
        assert [ET.tostring(e,method='c14n') for e in list(body)[start+1+len(new):]]==after
        replacements={'word/document.xml':ET.tostring(root,xml_declaration=True,encoding='UTF-8',standalone=True),
                      'word/_rels/document.xml.rels':ET.tostring(rels,xml_declaration=True,encoding='UTF-8',standalone=True)}
        # PNG is already declared in the original document; all other ZIP parts remain byte-identical.
        assert b'Extension="png"' in orig['[Content_Types].xml']
        with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED) as out:
            for info in zin.infolist():out.writestr(info,replacements.get(info.filename,orig[info.filename]))
            for n,v in added.items():out.writestr(n,v)
    with zipfile.ZipFile(target) as z:
        unchanged=[n for n,v in orig.items() if n not in replacements and z.read(n)==v]
        assert len(unchanged)==len(orig)-2
    result={'source':str(source),'output':str(target),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
            'source_section_start_block':start,'source_section_end_exclusive':end,
            'outside_section_xml_canonical_equal':True,'other_original_zip_parts_byte_equal':len(unchanged),
            'changed_original_zip_parts':list(replacements),'added_image_parts':list(added),
            'new_section_tracking':'Replaced 5.4.7 as current text; original tracked revisions outside 5.4.7 preserved.',
            'numbering':'Preserved figures 98/99, table34, algorithm7; new result figures99-1..99-4 and tables34-1..34-5.'}
    audit.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--artifacts',type=Path,required=True);p.add_argument('--report',type=Path,required=True)
    a=p.parse_args();m=json.loads((a.artifacts/'data/metrics.json').read_text(encoding='utf8'))
    e=json.loads((a.artifacts/'figures/left_turn_example.json').read_text(encoding='utf8'))
    write_chapter(blocks(m,e),a.artifacts/'figures',a.artifacts)
    replace_section(a.source,a.artifacts/'5.4.7_正文与伪代码.docx',a.report,a.artifacts/'document_edit_audit.json')
    print('Wrote chapter and full report; outside section preserved.')


if __name__=='__main__':main()
