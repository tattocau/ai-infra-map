# AI Infra 六大方向深度拆解与入行地图

> 起因：小红书帖《你认为 AI Infra 就是调 GPU？详细拆解》（博主"远方的飞猪"，2026-12，441赞/891藏）。
> 本文 = 原帖六分类的**展开重做版**：每方向给出工作日画像、三层技能树、一手资料（论文/文档/源码）、书目、阶段路线图、面试考点热点，并附原帖薪资口径的修正与存疑点标注。
> 撰写：2026-12-07。薪资均为帖主口径（已按"①②③⑥年薪 / ④⑤月薪"修正），市场数据请以当期 JD 为准。

---

## 0. 全局地图：六条赛道的关系

```mermaid
graph TB
    subgraph 硬件层
        HW[芯片/服务器硬件<br/>NVIDIA · 昇腾 · 寒武纪 · 摩尔线程]
    end
    subgraph 系统软件层
        K[① 算子开发与编译器<br/>CUDA/AscendC · MLIR/TVM]
        T[③ 分布式训练框架<br/>Megatron/DeepSpeed · NCCL]
        I[② 推理引擎与部署<br/>vLLM/SGLang/TRT-LLM]
    end
    subgraph 平台与服务层
        A[④ Agent Infrastructure<br/>沙箱 · rollout · 评测]
        M[⑤ MLOps / AI 平台工程<br/>流水线 · 注册 · FinOps]
        S[⑥ AI 算力 SRE<br/>集群交付 · 排障 · SLA]
    end
    HW --> K
    K --> I
    K --> T
    T --> I
    I --> A
    I --> M
    T --> M
    HW --- S
    K -.协同.-> S
    I -.支撑.-> A
    M -.服务.-> A
```

一句话分工：**① 造砖（单卡上把每个 kernel 榨干）→ ③ 盖楼（把几千张卡拼成一台超级计算机）→ ② 通车（模型进、token 出，每分钱换最多吞吐）→ ④ 在新城区跑网约车（Agent 运行时是新城）→ ⑤ 交管局（流程、版本、成本）→ ⑥ 道路养护（硬件脾气与集群可用性）。**

原帖的趋势判断（保留并批注）：

| 帖主判断 | 批注 |
|---|---|
| 推理已取代训练成为绝对主线（"90%成本在推理"） | **方向对，数字口径松**。大规模服务期推理占总 TCO 大头是共识，公开口径多在 2/3~9 成之间浮动，随训练节奏变化 |
| 国产化（昇腾/海光/摩尔线程）是第一驱动力 | 对中文求职者成立——它们同时抬高了①的岗位供给和薪资带 |
| NVIDIA 定标准 / 国产厂适配追赶 / 大厂用轮子最后一公里 | 成立，且决定你的技能"可迁移汇率"：越靠 NVIDIA 生态的技能越通用，越靠国产工具链的越专（溢价也越高） |
| 越靠近硬件越抗周期 | **可商榷**。近硬件确实难替代，但 Triton/自动调优正在吃掉低端算子活——①的护城河在"微架构判断力"，不在会写 kernel 本身 |
| 薪资：①30-120w+ ②50-90w ③校招SP 50-70w ④初级30-50k ⑤25-60k ⑥30-50w→120w+ | ⚠️ 帖内**单位混用**：①②③⑥为年薪（万元），④⑤为月薪（元）。这是小红书此类帖通病，照抄会误判 |

---

## 1. 方向①：算子开发与编译器（壁垒最高）

### 工作日画像
- 上午：给 FlashAttention 类融合算子换一档新量化格式（NVFP4/FP8），在 H100/B200 上用 Nsight Compute 比对 tensor core 利用率、smem 带宽、寄存器溢出；调 tile 尺寸与 swizzle 模式。
- 下午：给厂商编译器（MLIR dialect / TVM 模板库）加一条 lowering pass，让 PyTorch 图自动落到你的手写算子；给新算子补精度门（与 fp16 参考实现做 dKLD/top-1 对比）。
- 长期：追芯片微架构白皮书（新的 tensor core 指令、TMA/cluster、L2 分区），判断"这个 op 的理论上限在哪，现在差多少、差在哪"。

### 技能树
| 层 | 内容 |
|---|---|
| 地基 | C/C++、计算机体系结构（流水线/cache/内存墙）、GPU 执行模型（warp/smem/tensor core/occupancy）、线性代数与 Transformer 计算图 |
| 核心 | CUDA C++ → PTX 粗读 → CUTLASS 模板；Triton（Python 写 kernel 的现在时）；融合模式（epilogue fusion、FlashAttention、dequant-GEMM、grouped-GEMM for MoE）；Nsight Compute/roofline 分析 |
| 编译器 | MLIR（dialect 机制、linalg→gpu/affine 路径）、TVM（Relax/Ansor）、XLA 概念；PyTorch 的 ATen/dispatch 层与自定义 op 注册 |
| 差异化 | 一种国产栈的实战（AscendC/CANN 或 BANG 或 MUSA）；量化格式内核（E2M1/E4M3 缩放块布局）；会自建精度-性能评测门 |

### 一手资料
- 官方文档：CUDA C++ Programming Guide（docs.nvidia.com/cuda）；PTX ISA；CUTLASS repo（examples/ 是第二教材）；Triton 官方教程（triton-lang.org）
- 论文：FlashAttention 1/2/3（arXiv 2205.14135 / 2307.08691 / 2407.08608）；Roofline（CACM 2009）；Flash-Decoding、vAttention 等推理向 kernel 论文
- MLIR：官方 Tutorial（mlir.llvm.org）+ 开源书 mlir-book（mlir-book.readthedocs.io）
- 国产栈：昇腾 CANN / Ascend C 文档（hiascend.com）；寒武纪 BANG
- 练习场：KernelBench / AI CUDA Engineer 榜单、GPU MODE（Discord 社区，每周 kernel 赛）

### 书
- ★《Programming Massively Parallel Processors》4e（Hwu/Kirk）——唯一正统 GPU 编程教材
- 《计算机体系结构：量化研究方法》（Hennessy & Patterson）——微架构直觉之源，读第 1-4 章+GPU 附录
- 公开课：MIT 6.5940（Han Song，hanlab.mit.edu，全免费）；Horace He "Makes Fast" 系列博客

### 路线图（0→能干活，约 6-12 个月）
1. PMPP 通读 + CUDA Guide 前 6 章，手写 matmul 从 naive 到 smem tiling 到 double buffering（每步 NCU 画像存档）
2. Triton 官方 8 个 tutorial 全跑，把 softmax/layernorm/flash-attn 各重写一遍并与 CUDA 版对速
3. 精读 FlashAttention-2 论文并复现（面试硬通货）；进 CUTLASS 读懂一个 GEMM example 的模板参数
4. 给开源推理引擎提一个 kernel 级 PR（vLLM/SGLang 的 "good first kernel" 常挂 issue）
5. 选一条国产栈（若目标是昇腾系），把它的主力模型算子与 NVIDIA 版做移植对比报告

### 面试考点
- tensor core 的 mma 指令粒度与数据摆放；bank conflict 成因与消解；occupancy 与寄存器压力的权衡
- 给一个 elementwise+reduce 混合 op，现场设计融合方案与访存分析
- FlashAttention 为什么快（IO 复杂度论证，非算力论证）；online softmax 递推
- 量化 kernel：per-channel/group-wise scale 的 layout 设计；反量化放哪一步
- MLIR：dialect/lowering/pass manager 概念；linalg 与 tensor/memref 语义区别

---

## 2. 方向②：推理引擎与部署优化（需求最大，后端转行最丝滑）

### 工作日画像
- 早会：昨日线上 SLO 复盘（TTFT P99 / TPOT / goodput / 每百万 token 成本）。
- 白天：改 vLLM/SGLang 调度器或 KV cache 管理；上一版新模型权重跑量化矩阵选型（fp8/nvfp4/awq × kv int8/fp8）；PD 分离部署与 SLO 对赌；投机解码草稿模型接受率调优；显存碎片/OOM 排障。
- 长期：新硬件适配（新卡第一天把自家模型跑起来）、MoE offload/分层缓存策略、多轮对话 prefix cache 命中率工程。

### 技能树
| 层 | 内容 |
|---|---|
| 地基 | Python+C++ 工程力、Linux 性能工具（perf/nsys）、Transformer 推理全链路计算（prefill=算力瓶颈 / decode=带宽瓶颈的第一性） |
| 核心 | PagedAttention/KV block 管理；continuous batching；chunked prefill；prefix caching；RadixAttention；量化（GPTQ/AWQ/FP8/NVFP4/KV 量化）与精度评测；投机解码（EAGLE/Medusa）；PD 分离；并行切分（TP/EP/PP 在推理侧的用法） |
| 差异化 | MoE 专家分层缓存+offload（RAM↔VRAM 弹性）；多机 EP/DP 部署；benchmark 方法论（负载分布、SLO 约束下的 goodput，而非玩具吞吐）；会读 ①产出的 kernel 并选型 |

### 一手资料
- 论文：PagedAttention（SOSP'23，arXiv 2309.06180）；SGLang/RadixAttention（arXiv 2312.07104）；Speculative Decoding（2211.17192）；Medusa（2401.10774）；EAGLE-1/2/3；Splitwise/DistServe（PD 分离与 SLO 调度）；MInference 等长上下文加速
- 源码：vLLM（架构文档+core scheduler）、SGLang（含 **mini-sglang** 极简参考实现）、TensorRT-LLM、llama.cpp（端侧/混合 offload 的另一极）、你自用的 Basalt（分层专家缓存的活教材）
- 文档/博客：vLLM blog（v1 架构系列）；NVIDIA TRT-LLM docs；HF "Ultra-Scale Playbook" 推理章

### 书/课
- ★ 开源中文在线教材《**AI Systems**》（ai-systems.cc，从芯片到集群）——当前最系统的中文教材
- Han Song《Efficient Processing of Deep Neural Networks: A Survey》（arXiv 2303.15774）——压缩/加速全景图
- MIT 6.5940（与①共用）
- DDIA《数据密集型应用系统设计》——工程通识底座

### 路线图（后端工程师背景，3-6 个月）
1. 单卡部署三件套：vLLM / SGLang / TRT-LLM 各跑一个开源模型，用各自 benchmark 脚本画 TTFT/TPOT-并发曲线
2. 读 mini-sglang（约 5k 行），手写一个 mini 引擎：radix cache + continuous batching 两件事讲清楚
3. 量化实战：同一模型做 fp16/int8/fp8×KV int8/nvfp4 矩阵，搭 dKLD/top-1 精度门 + 吞吐对比报告（=你本机 Basalt 玩法的工业版）
4. MoE 专题：在 24G 显存上跑一个 30B-A3B（expert offload / llama.cpp / ktransformers 路线），把 PCIe 搬运账算清
5. 给 vLLM/SGLang 提一个部署或调度侧 PR

### 面试考点
- prefill 与 decode 的瓶颈差异及对应优化手段（chunked prefill 为什么救 TTOT 又威胁 TPOT）
- PagedAttention 解决什么问题；block table 与显存碎片；prefix cache 命中条件与失效场景
- 投机解码收益公式（接受率×开销）；EAGLE 和 Medusa 差别
- KV cache 量化：per-head/per-channel scale、离群通道处理；量化后长上下文退化如何评测
- 场景题：给定 SLO（TTFT<1s, TPOT<50ms）与预算，选卡、选并行、选量化档位

---

## 3. 方向③：分布式训练框架（头部厂专属，做的人最少）

### 工作日画像
- 盯千卡/万卡任务：loss 尖刺定位（坏卡/数据/超参三方排除）、restart 时间优化（checkpoint 保存策略、弹性恢复）、通信热区（all-reduce/all-to-all 占比）分析。
- 改框架：Megatron 里加并行策略组合（TP×PP×EP×CP×DP）、MoE all-to-all 通信重叠（计算通信 overlap）、ZeRO 与 offload 的显存-带宽-算力三角权衡。
- 新模型结构来了：改并行切分适配（如 MLA/线性注意力对 KV 通信的影响）。

### 技能树
| 层 | 内容 |
|---|---|
| 地基 | 集合通信语义（ring all-reduce/tree、butterfly all-to-all）；并行显存账（激活值/梯度/优化器状态怎么切）；PyTorch 分布式（ProcessGroup/FSDP 内部） |
| 核心 | Megatron-LM/DeepSpeed 源码级理解；TP/PP（1F1B、interleaved 调度）/DP/ZeRO1-3/EP/CP/SP 各自适用域与组合爆炸管理；NCCL 调优与 IB 网络（rail-optimized、SHARP、GPUDirect RDMA）；checkpoint 工程（异步、分片、弹性重切分） |
| 差异化 | 稳定性工程（千卡 MTBF、故障自愈、慢卡检测、数值一致性定位）；MoE 训练的负载均衡与容量因子；异构/国产集群迁移 |

### 一手资料
- 论文：Megatron-LM（1909.08053）与高效大规模训练（2104.04473）；ZeRO 三部曲（1910.02054 / 2104.07857）；PipeDream（1806.03377）；GPipe（1811.06965）；Megatron 论文族；GShard/Switch（EP 源流）；Recomputation/activation checkpointing
- 源码：NVIDIA/Megatron-LM、Megatron-Core、deepspeed、torchtitan（PyTorch 官方新参考实现，值得优先读）、Colossal-AI
- 文档：NCCL docs + nccl-tests；NVIDIA 多节点网络白皮书（BasePOD/SuperPOD）；RoCE vs IB 运维对比材料
- 书：HuggingFace **Ultra-Scale Playbook**（免费电子书+中文单行本）——训练并行入门最快路径

### 课
- Stanford **CS336 Language Modeling from Scratch**（cs336.stanford.edu，全套作业含分布式 scaling 实战）
- MIT 6.5940 并行章节

### 路线图（5-10 个月）
1. 显存账手推：7B/70B/MoE 在给定并行组合下每卡多少 GB，与 torchtitan 实测对齐
2. 8 卡跑通 Megatron TP2×PP2×DP2 全流程，画每阶段 GPU 利用率时间线，找出气泡（bubble）
3. nccl-tests 建立本机通信基线；人为断一张卡复现故障与弹性恢复流程
4. 精读 ZeRO 论文 + torchtitan FSDP2 实现，写一份"ZeRO-3 vs FSDP2 设计对比"
5. MoE 训练体验：一个小型 MoE（如 8×1B-A1B 仿造）跑 EP4，观察 all-to-all 占比与负载不均

### 面试考点
- 手算 TP/PP/ZeRO 的通信量与显存占用（给定卡数与带宽）
- 1F1B 调度为什么省激活显存；interleaved pipeline 的代价
- all-reduce vs all-gather+reduce-scatter（ZeRO 视角）；Ring 与 Tree 的延迟-带宽特性
- loss 尖刺排查 playbook；慢卡（straggler）怎么在日志层揪出来
- checkpoint 为什么是分布式训练第一工程问题

---

## 4. 方向④：Agent Infrastructure（蓝海，云原生背景低门槛切入）

### 工作日画像
- 维护 code-interpreter/浏览器执行沙箱池：冷启动 P99 压到 100-200ms（microVM 快照+预热池）、隔离逃逸审计、网络/文件系统策略。
- 跑 Agent 评测与 RL rollout 供给：每天几千次 episode 的并行调度、环境快照复用、结果校验（reward harness）、失败归因。
- 平台侧：Agent 工具调用的统一交付 SDK、会话状态持久化、trace（每次 tool call 可重放）。

### 技能树
| 层 | 内容 |
|---|---|
| 地基 | Linux 内核基础（namespace/cgroup/seccomp/overlayfs）、虚拟化原理、K8s 运维开发（operator 编写） |
| 核心 | Firecracker（microVM+快照恢复）/gVisor/Kata 三选一精通；冷启动工程（snapshot restore、warm pool、内存去重）；多租户隔离与逃逸面分析；Serverless 计费模型 |
| 差异化 | RL rollout 架构（推理引擎+环境+数据回流闭环，verl/GRPO 生态）；评测 harness 设计（SWE-bench 式可复现环境）；Agent 可观测性（OTel 扩展的 LLM trace） |

### 一手资料
- 论文/文档：**Firecracker（NSDI'20）**+AWS 设计文档；gVisor docs（gvisor.dev）；Kata Containers 架构文档
- 现役标杆架构 blog：**E2B**（e2b.dev）、**Modal**、**Daytona**——三家公开讲自家沙箱架构，就是本方向"教科书"
- 源码：OpenHands（含沙箱与 runtime 全链路）、SWE-bench / mini-swe-agent（评测环境最小参考）、verl（RL rollout 框架）
- 云原生：K8s 官方 + 各 CRD 实战

### 书
- ★ OSTEP《操作系统三步曲》（remzi 免费电子版）——虚拟化/隔离地基
- 《Kubernetes in Action 2e》
- （本方向无专门书——领域 2024 后才成型，跟 blog+源码就是跟前沿）

### 路线图（云原生工程师，2-4 个月）
1. 裸 Firecracker 起 microVM，做快照-恢复，把 resume 压到 <150ms 并压测
2. 用 gVisor 把现成 Docker 服务跑起来，对比 syscall 拦截的性能损失
3. 对照 E2B 架构 blog 自搭一个"代码执行即服务"（沙箱池+会话亲和+计费计量）
4. 给 mini-swe-agent 换沙箱后端，跑 SWE-bench 子集复现分数（练评测 harness）
5. 用 verl 跑一次小规模 GRPO rollout，理解"环境供给"为什么是 RL 后训练的卡脖子资源

### 面试考点
- microVM vs gVisor vs container 的安全-性能矩阵，选型论证
- 快照恢复的坑（时钟漂移、熵、网络连接状态）；冷启动优化的完整手段清单
- 多租户资源公平性；逃逸攻击面（内核接口暴露程度）
- RL rollout 与在线推理服务的异同（突发流量、可抢占性、确定性重放）

---

## 5. 方向⑤：MLOps / AI 平台工程（岗位分散，政企刚需）

### 工作日画像
- 维护模型流水线：数据版本→训练触发→评估门（离线指标+人审）→注册→灰度晋级→回滚，一整套 CI/CD 化。
- 平台运营：GPU 配额与利用率账单（FinOps）、实验追踪规范、特征/数据一致性（离线在线一致是老雷区）、监控告警（漂移、延迟、成本三张盘）。
- 大量沟通：算法要自由度、业务要 SLA、财务要降本——本质是"用工程制度驯服 ML 随机性"。

### 技能树
| 层 | 内容 |
|---|---|
| 地基 | 扎实软件工程 + DevOps 全套（容器、IaC、CI/CD、可观测性）；ML 流程素养（过拟合/泄漏/离线在线评估差异——不要求会调模型但要看得懂） |
| 核心 | 实验追踪与注册（MLflow/W&B）；serving 平台（KServe/Triton）；数据与特征管理（DVC/Iceberg/feature store）；模型质量门与回归测试；GPU 成本治理（调度、混部、spot 策略） |
| 差异化 | LLM 特化的 ops：token 成本核算、缓存命中率经营、评测集治理（防过拟合榜单）、多模型路由与降级 |

### 一手资料
- 论文：NeurIPS'18《Hidden Technical Debt in Machine Learning Systems》（入行宣言读物）
- 文档：MLflow、Kubeflow/KServe、Triton、Argo/tekton、Prometheus/Grafana 全家桶
- 大厂公开实践：字节/阿里/美团技术公众号的 ML 平台年终总结系列

### 书
- ★ Chip Huyen《Designing Machine Learning Systems》（O'Reilly 2022；有中译，购书时以英文原版封面核对版本）
- 《Machine Learning Design Patterns for Production》（Vishal，Manning 2024）——模式化思维
- 可选：《Fundamentals of Software Architecture》补架构语言

### 路线图（1-3 个月即可上岗，深度另算）
1. 给一个小模型搭全链路：DVC 数据版本 + MLflow 实验 + CI 评估门 + 注册晋级 + Grafana 三张盘
2. 写一份 GPU FinOps 报表：你自家三台机器的"每 token 成本/闲置浪费"就是完美练习数据
3. 读 Hidden Technical Debt 论文，对照自家平台列技术债清单

### 面试考点
- 离线评估好上线却劣化的归因清单（特征泄漏/分布漂移/延迟耦合）
- 模型回滚策略与数据 schema 演进；影子流量与灰度
- GPU 利用率从 30%→70% 的完整手段（bin-packing、分时、混部、checkpoint 抢占）

---

## 6. 方向⑥：AI 算力 SRE / 集群运维（壁垒=硬件手感）

### 工作日画像
- 交付验收：新集群上架→DCGM 烤机→nccl-tests 通信基线→拓扑核对（NVLink/IB rail 是否接对）→入池。
- 值班：Xid/ECC 错误码定性（该换卡还是重启就行）、过热降频（风道/液冷/环境）、慢卡揪除；大任务半夜挂了要在 SLA 内定位到人/卡/网/软件。
- 治理：K8s GPU 调度（MIG 切分/分时/拓扑感知/gang scheduling），利用率与碎片治理，故障自愈自动化。

### 技能树
| 层 | 内容 |
|---|---|
| 地基 | Linux 系统级排障（dmesg/numactl/lspci/PCIe 链路降速判断）、硬件基础（供电/散热/内存 ECC）、网络（RDMA/IB/以太网） |
| 核心 | DCGM+Prometheus 监控体系；Xid 错误码手册熟读；nccl-tests 基线管理与拓扑验证（nvidia-smi topo/nvlink 状态）；K8s GPU 生态（device plugin、MIG、Volcano/YuniKorn gang 调度）；checkpoint 与断点续训协同 |
| 差异化 | 液冷/整机柜运维（GB200 时代新贵）；带外管理（BMC/Redfish——你的 HB1 玩法即本行日常）；性能回归与坏卡模式库（几千卡踩出来的直觉=真壁垒） |

### 一手资料
- 文档：NVIDIA **DCGM**（github.com/NVIDIA/DCGM）；**GPU Xid 错误码手册**（docs.nvidia.com，本行字典）；NCCL docs+nccl-tests；NVIDIA HGX/OAM 参考架构与多节点部署白皮书
- 工具实战：nvidia-smi dmon（你已在用）→ DCGM 全量指标；dcgm-exporter+Grafana；sensors/ipmitool/Redfish
- 书：《Kubernetes in Action 2e》；OSTEP（IO/调度部分）；CSAPP（补硬件-软件接口层）

### 路线图（2-6 个月，"手感"靠年头）
1. 自家机器把 DCGM+dcgm-exporter+Grafana 全链路架起，覆盖功耗/温度/ECC/Xid 告警（把现有自研 dmon/rapl 采样升级成工业栈）
2. 人为制造故障演习：拔风扇看降频、热插拔式重启单卡、模拟 PCIe 降速，记录监控上的指纹
3. K8s 上跑通 MIG 切分与 gang scheduling 的批任务
4. 读 NVIDIA 集群部署白皮书，写一份"我 8 卡机的通信拓扑体检报告"

### 面试考点
- Xid 常见码定性表（哪些重启、哪些换卡、哪些查驱动）
- ECC 可纠正/不可纠正与页面退役机制；掉卡（fall off bus）排查路径
- 为什么训练任务要 gang scheduling；MIG 分时各自适用场景
- 一次完整故障复盘写作（时间线+根因+改进项）

---

## 7. 公共地基与选型建议

**共用地基**（欠了先补，优先级从高到低）：
1. Transformer 推理/训练计算图第一性（d2l.ai 免费 + Attention is All You Need）
2. MIT 6.5940（一门课覆盖①②③的效率视角，性价比之王）
3. CSAPP/体系结构（①⑥的地基）
4. K8s + Linux 系统能力（④⑤⑥的地基）

**按背景选赛道**（帖主观点+补充）：
- 后端工程师 → ②（最丝滑）或 ④（云原生直接平移）
- 算法/训练出身 → ③（转 infra 顺路）
- 有硬件/嵌入式底子 → ①⑥（抗周期但吃年头）
- 应届生：①③看天赋与厂运，②量最大，⑤最易进但天花板要自己破
- 抗周期排序（帖主观点）：①⑥ > ③ > ② > ④ > ⑤；**机会增速排序**：④ > ② > ①(国产加成) > ⑥ > ③ > ⑤——两个排序的张力就是择业的全部难题，按自己底牌选左边，按窗口期选右边。

---

## 8. 与个人 homelab 的映射（本仓库特色附录）

| 赛道 | 自家实验台能练什么 |
|---|---|
| ① | 5090D 上 Triton kernel 练习+NCU profiling 全功能；国产栈缺硬件（可上云租昇腾） |
| ② | 主战场：Basalt(v0.6.2, NVFP4-DQ6_K, KV int8, expert 分层缓存)、dKLD 精度门方法论、MoE offload PCIe 账（57GB/s 实测）——已是工业玩法的家用版 |
| ③ | HB1 双路+8 卡池做 nccl-tests 基线、torchititan 小规模 TP/PP 复现；千卡手感仍缺 |
| ④ | 现有 K8s/Docker 能力直接练 Firecracker 沙箱池（5090D 机器虚拟化支持待验） |
| ⑤ | 三机队=现成 FinOps 练习数据（rapl/dmon 采样→成本报表） |
| ⑥ | HB1 的 BMC/Redfish 运维、过热降频实战、温度墙排障=本行日常；缺的是 K8s 规模化那层 |

> 原帖存档：raw/articles/（xhslink 短链+正文快照）。所有链接以 2026-12 可达性为准。
