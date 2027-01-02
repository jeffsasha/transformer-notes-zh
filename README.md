# Transformer 中文笔记

<p align="center">
  <img src="https://img.shields.io/badge/articles-76-brightgreen" alt="articles published">
  <img src="https://img.shields.io/badge/new_article-daily-blue" alt="one new article every day">
  <img src="https://img.shields.io/badge/status-active-success" alt="series active">
</p>

用中文由浅入深讲解 Transformer 架构：从直觉出发，连接数学推导与实际计算，明确每个结论成立的条件。

适合希望理解注意力机制、位置编码及 Transformer 内部计算的读者。文章采用 GitHub Markdown，可直接阅读公式和示意图。

## 阅读目录

| 编号 | 文章 | 核心问题 |
|:-:|---|---|
| 01 | [正余弦位置编码如何影响注意力打分](articles/01-sinusoidal-positional-encoding-and-attention.md) | 位置信息如何进入 Q、K？相对位移性质为什么不等于纯相对位置打分？ |
| 02 | [缩放点积注意力：为什么除以 √d_k](articles/02-scaled-dot-product-attention.md) | 点积的方差为什么是 d_k？缩放如何影响 softmax 形态与梯度？ |
| 03 | [多头注意力：不同的头究竟在学习什么？](articles/03-multi-head-attention.md) | 不同的头为什么能学到不同的东西？多头注意力的参数量真的变多了吗？ |
| 04 | [因果 mask 与自回归生成](articles/04-causal-mask-and-autoregressive-generation.md) | 训练为什么能并行、生成必须逐词？mask 如何保证\"看不见未来\"？ |
| 05 | [RoPE 的二维旋转推导与实现](articles/05-rope-rotation-derivation.md) | 旋转后的打分为什么只依赖相对位移？快慢频率各自负责什么？ |
| 06 | [残差连接、LayerNorm 与前馈网络](articles/06-residual-layernorm-ffn.md) | 梯度如何穿过深层网络？归一化与逐位置变换各自解决什么问题？ |
| 07 | [从 Encoder、Decoder 到完整 Transformer](articles/07-encoder-decoder-full-transformer.md) | Encoder 和 Decoder 如何协作完成序列到序列任务？交叉注意力的 Q、K、V 分别来自哪里？ |
| 08 | [KV Cache：推理时为什么能省计算](articles/08-kv-cache.md) | 生成时每一步在重复算什么？缓存 K、V 如何把每步计算从 O(t·d²) 降到 O(d²)，又付出了多少内存？ |
| 09 | [GQA/MQA：注意力头的参数共享](articles/09-gqa-mqa.md) | query 头数不变、只共享 K/V 头，为什么能省内存？压缩带来的秩约束代价是什么？ |
| 10 | [训练目标：交叉熵与 teacher forcing](articles/10-training-objective.md) | 模型到底在优化什么？训练喂真实词、推理喂自己词，这两者之间的鸿沟叫什么？ |
| 11 | [解码策略：temperature / top-p / top-k](articles/11-decoding-strategies.md) | 温度如何改变分布形态？top-k 与 top-p 截断的本质区别是什么？ |
| 12 | [Adam 优化器直觉：动量与自适应学习率](articles/12-adam-optimizer.md) | 动量如何平滑震荡并加速？自适应学习率怎样给每个参数定制步长？ |
| 13 | [学习率 warmup：为什么训练开头要用小学习率？](articles/13-learning-rate-warmup.md) | 训练初期梯度噪声大、Adam 第一步几乎只认方向不认大小，warmup 如何把学习率从 0 线性拉大来避开发散？ |
| 14 | [FlashAttention 直觉：IO 才是注意力的真正瓶颈](articles/14-flashattention.md) | 注意力的瓶颈为什么是显存读写而不是计算？分块和在线 softmax 如何在不存 N×N 矩阵的情况下得到完全相同的结果？ |
| 15 | [混合精度训练](articles/15-mixed-precision-training.md) | 为什么 fp16 算得快却不能直接拿来训练？主权重、loss scaling 如何把精度和速度都保住？ |
| 16 | [梯度检查点：用时间换显存](articles/16-gradient-checkpointing.md) | 反向传播为什么必须存下每层账本？只存段边界、需要时重算，如何把显存从 O(n) 压到 O(√n)？ |
| 17 | [RLHF 直觉：从人类偏好到奖励模型](articles/17-rlhf-preference-reward-model.md) | 人类只说\"这个回答更好\"、没有打分，奖励模型怎么从成对比较里学出一个标量分数？KL 惩罚又为什么能防止模型为了刷分走偏？ |
| 18 | [混合专家 MoE 直觉：只激活一部分参数，为什么反而更强？](articles/18-mixture-of-experts.md) | 只激活一两个专家，总参数变大、单步计算却不爆炸，代价是什么？ |
| 19 | [DPO 直觉：不用奖励模型，怎么直接从偏好学对齐？](articles/19-dpo-direct-preference-optimization.md) | 奖励模型和 PPO 都可以省掉吗？最优策略本身如何反解出奖励？ |
| 20 | [LoRA 微调直觉：低秩更新为什么够用？](articles/20-lora-low-rank-adaptation.md) | 只训 $r(d+k)$ 个参数，为什么能逼近全参数微调？低秩假设的边界在哪里？ |
| 21 | [量化直觉：把权重压到 8-bit/4-bit，为什么模型还没坏？](articles/21-quantization-intuition.md) | int8/int4 的舍入误差上限是多少？为什么误差没把模型压垮？ |
| 22 | [权重衰减与 AdamW：为什么 Adam 加 L2 不等于 AdamW？](articles/22-weight-decay-and-adamw.md) | SGD 里 L2 等于权重衰减，为什么到了 Adam 里这个等式会失效？ |
| 23 | [学习率调度：warmup 之后，为什么还要让学习率衰减？](articles/23-learning-rate-schedule.md) | 恒定学习率为什么会在最优解附近打转？衰减如何把噪声球越缩越小，又为什么要在总步数确定后才谈衰减？ |
| 24 | [Scaling Law 直觉：参数、数据、算力怎么分配？](articles/24-scaling-law.md) | 算力约束 C ≈ 6ND 是怎么来的？固定算力下参数量 N 和数据量 D 为什么要按比例一起增长？ |
| 25 | [梯度裁剪：为什么大梯度会炸掉训练？](articles/25-gradient-clipping.md) | 梯度范数过大时，一步更新为什么会把参数推出山谷？裁剪只缩短步长、不改变方向，又为什么不能掩盖真正的问题？ |
| 26 | [位置外推：训练短、推理长时为什么会崩？](articles/26-length-extrapolation.md) | 序列变长时，softmax 分母、RoPE 旋转角和位置向量各出了什么问题？ |
| 27 | [注意力 sink：为什么开头几个 token 总吸走注意力？](articles/27-attention-sink.md) | softmax 的权重和必须为 1，模型把多余的注意力“倒”去了哪里？为什么删掉开头几个 token，模型就崩了？ |
| 28 | [权重初始化：为什么深层网络一开始就要把方差算对？](articles/28-weight-initialization.md) | 初始化标准差差一点点，十层之后信号就缩水百万倍或爆炸亿倍，方差该按什么公式算？ |
| 29 | [Dropout 直觉：训练时随机丢掉神经元，为什么反而更不容易过拟合？](articles/29-dropout.md) | 训练时随机丢掉一部分神经元，测试时全开——期望为什么能对上？随机性怎么变成正则化？ |
| 30 | [Batch Size 与学习率：大 batch 为什么要配大学习率？](articles/30-batch-size-and-learning-rate.md) | batch 翻倍时学习率为什么也要翻倍？超过临界 batch size 后再加 batch 为什么只剩浪费算力？ |
| 31 | [数据并行与张量并行](articles/31-data-parallelism-and-tensor-parallelism.md) | 数据、参数、梯度三种切分方式各解决什么问题？all-reduce 的通信量为什么是 2S？ |
| 32 | [ZeRO：单卡显存怎么从 16Ψ 降到 16Ψ/N？](articles/32-zero-redundancy-optimizer.md) | 数据并行每张卡都存着 3 份相同的模型状态，ZeRO 把参数、梯度和优化器状态切开后，显存降了多少、通信又多了多少？ |
| 33 | [流水线并行：把模型切成段，为什么还有一半时间在等？](articles/33-pipeline-parallelism.md) | P 段流水线、M 个 micro-batch 时气泡占比为什么是 (P-1)/(M+P-1)？1F1B 如何把激活显存从 M 份压到 P 份？ |
| 34 | [通信原语：all-reduce、all-gather 与 reduce-scatter 是怎么算出来的？](articles/34-communication-primitives.md) | all-reduce 的 2S 是怎么来的？ring 为什么是带宽最优、小消息为什么反而要用树？ |
| 35 | [专家并行与 all-to-all：MoE 的 token 是怎么跨卡路由的？](articles/35-expert-parallelism-and-all-to-all.md) | 专家分到不同卡上后，token 怎么跨卡找到自己的专家？一次 all-to-all 每卡要传多少、为什么总量不随卡数线性增长？ |
| 36 | [三维并行与混合并行：DP、TP、PP、EP 怎么拼成一张训练图？](articles/36-3d-parallelism-and-hybrid-strategy.md) | 四种并行各切什么维度？拼在一起时显存和通信量怎么叠加、分组又该怎么选？ |
| 37 | [PagedAttention：KV 缓存碎片化怎么解决？](articles/37-paged-attention.md) | 每 token 的 KV 缓存是多大？分页怎么把浪费压到每条请求不到一个块？ |
| 38 | [连续批处理：请求来了就插队，GPU 为什么不能闲着？](articles/38-continuous-batching.md) | 静态批处理为什么浪费超过一半算力？每步重新组 batch 后，吞吐量和延迟各变了多少？ |
| 39 | [推测解码：用小模型猜、大模型验，为什么推理能快 2–3 倍？](articles/39-speculative-decoding.md) | 小模型先猜 γ 个 token、大模型一次并行验证，输出分布严格不变，加速来自哪里、又受什么上限？ |
| 40 | [SwiGLU：门控激活为什么取代了 ReLU？](articles/40-swiglu-gated-activation.md) | 门控如何让 FFN 自己决定放行哪些维度？三个矩阵的代价又为什么是隐藏层缩到 2/3？ |
| 41 | [滑动窗口注意力：只看邻居，为什么长文还能读懂？](articles/41-sliding-window-attention.md) | 窗口只留最近 w 个 token，计算量和 KV 缓存怎么变？层叠之后感受野又能伸多远？ |
| 42 | [MLA：把 KV 压成一个潜向量，为什么推理显存省了十几倍？](articles/42-multi-head-latent-attention.md) | K、V 先压成一个低维潜向量再展开，KV 缓存能省多少、表达能力又丢了多少？ |
| 43 | [前缀缓存：相同的系统提示词，为什么只算一次就够了？](articles/43-prefix-caching.md) | 相同的系统提示词算一次就够了吗？块级哈希链和基数树怎么找到最长可复用前缀？ |
| 44 | [Chunked Prefill：长提示词怎么插队而不堵住正在生成的请求](articles/44-chunked-prefill.md) | 长提示词的 prefill 为什么会让正在生成的请求集体卡住？分块之后每对打分恰好算一次、结果为什么严格不变？ |
| 45 | [PD 分离：prefill 和 decode 为什么要分到不同机器上](articles/45-prefill-decode-disaggregation.md) | prefill 和 decode 混跑为什么互相伤害？分到两个 GPU 池后，每卡 goodput 为什么能提高约 2 倍？ |
| 46 | [Mooncake 与 KV 缓存池化：KV 缓存为什么不该只属于一个请求](articles/46-mooncake-kv-cache-pooling.md) | KV 缓存从请求的私有财产变成集群的共享资产后，命中一半前缀时 TTFT 能省多少、SSD 层什么时候才划算？ |
| 47 | [推理的排队论：请求一多，延迟为什么非线性上涨](articles/47-queueing-theory-for-llm-serving.md) | 利用率从 70% 涨到 90%，平均等待为什么不是涨 30% 而是涨近 4 倍？Little's Law 与 M/M/1 怎么算这笔账？ |
| 48 | [KV 缓存淘汰：H2O 与 SnapKV——哪些 token 的 KV 可以扔掉](articles/48-kv-cache-eviction-h2o-snapkv.md) | 注意力分数早就投了票：留住 heavy hitter 与观测窗口选出的关键 token，KV 缓存能压到多小、代价又是什么？ |
| 49 | [TTFT 与 TPOT：推理延迟到底花在了哪里](articles/49-ttft-tpot-latency-breakdown.md) | prefill 是算力瓶颈、decode 是显存瓶颈，batch 变大时吞吐与延迟各怎么变？ |
| 50 | [Goodput 与 SLO 达成率：推理的好坏到底怎么量](articles/50-goodput-and-slo-attainment.md) | 只报吞吐会骗人：goodput 是落在 SLO 框里的请求速率，峰值出现在哪里？ |
| 51 | [KV 缓存量化：把 K、V 压到 4-bit，为什么精度不崩？](articles/51-kv-cache-quantization.md) | K 按通道、V 按 token 量化，为什么精度不崩？误差被 softmax 与加权平均兜住了多少？ |
| 52 | [注意力稀疏化：长上下文里，大部分注意力分数真的可以扔掉吗？](articles/52-attention-sparsity.md) | 扔掉 90% 的注意力分数，输出误差能被丢掉的权重质量 δ 兜住吗？静态模式与动态选择各适合谁？ |
| 53 | [KV 缓存卸载：显存不够时，把 KV 搬到 CPU 和 SSD 去](articles/53-kv-cache-offloading.md) | decode 每步都要读全部 KV，搬到 CPU/SSD 后传输时间怎么藏？ |
| 54 | [分词与 BPE：模型是怎么把文字切成 token 的？](articles/54-tokenization-and-bpe.md) | 模型看到的不是字、不是词——BPE 是怎么从语料里学出一套切分规则的？ |
| 55 | [Unigram 与 WordPiece：BPE 之外的两种分词路线](articles/55-unigram-and-wordpiece.md) | BPE 按频率合并、WordPiece 按似然增益合并、Unigram 从大词表往小剪——三种分词路线的目标函数各是什么？ |
| 56 | [词向量与 Embedding：token id 是怎么变成向量的？](articles/56-token-embedding.md) | token id 只是编号，查表得到的向量才是模型的输入——embedding 的语义从哪来、输出端为什么能复用同一张表？ |
| 57 | [残差流视角：每一层到底在改写什么？](articles/57-residual-stream.md) | 每一层只往残差流里加一个修正量——最终 logit 能逐项归因到每一层的写入吗？logit lens 又为什么只是近似？ |
| 58 | [叠加与稀疏特征：$d_{\text{model}}$ 装不下所有概念，模型是怎么挤的？](articles/58-superposition-and-sparse-features.md) | 特征数远多于维度数时，非正交方向为什么挤得下？稀疏性如何替干扰付账，SAE 又怎么把特征拆回来？ |
| 59 | [归纳头：模型是怎么在上下文里学会复制的？](articles/59-induction-heads-in-context-learning.md) | 看到 `[A][B] … [A]` 就预测 `[B]`——为什么一个头不够，必须两个头跨两层复合？ |
| 60 | [Logit Lens：把每一层的残差流直接读成预测，会看到什么？](articles/60-logit-lens.md) | 中间层残差流借用最终解码器读出的分布，几分是模型真在想、几分是透镜畸变？ |
| 61 | [探针与因果干预：读得出信息，不等于模型在用它](articles/61-probes-and-causal-intervention.md) | 探针证明信息存在、干预证明信息被使用——选择性、消融与激活修补恢复率各能证明什么？ |
| 62 | [稀疏自编码器（SAE）：把叠加在一起的特征拆开](articles/62-sparse-autoencoders.md) | 过完备字典加稀疏激活，怎么把叠加的特征拆成可读方向？拆得开为什么不等于拆得对？ |
| 63 | [激活操控（Steering）：沿一个方向推残差流，行为为什么会变？](articles/63-activation-steering.md) | 均值差分怎么估出行为方向？推多大幅度、推哪一层，为什么太小没用、太大崩坏？ |
| 64 | [电路发现：把一个行为拆成一小张计算图](articles/64-circuit-discovery.md) | 一个行为是哪些组件接力完成的？逐边修补、ACDC 与梯度归因怎么找出这张子图，又凭什么说它可信？ |
| 65 | [跨层转码器与归因图：把特征连成一张可审计的图](articles/65-cross-layer-transcoders-and-attribution-graphs.md) | SAE 拆开了特征，特征之间怎么接力？跨层转码器如何把影响算成带权重的边，误差节点又占了多少未解释部分？ |
| 66 | [MLP 的键-值记忆：前馈网络到底在存什么？](articles/66-mlp-key-value-memory.md) | MLP 输出恒等于值向量的加权和——键是模式探测器、值是续写分布，这幅图景哪些是恒等式、哪些是经验证据？ROME 的秩一编辑又凭什么不碰坏别的事实？ |
| 67 | [Grokking：训练集早已背完，泛化为什么姗姗来迟？](articles/67-grokking-delayed-generalization.md) | 训练准确率 100% 之后很久验证准确率才跃升——背诵与规则两套解如何此消彼长，权重衰减又在推什么？ |
| 68 | [涌现能力：能力跃变是真的，还是度量方式制造的幻影？](articles/68-emergent-abilities-or-metric-artifact.md) | 精确匹配的 $p^L$ 与阈值评分如何把平滑进步压成跃变？换连续度量后，跃变还在吗？ |
| 69 | [双下降：参数越多、过拟合越轻，经典偏差-方差曲线为什么失效？](articles/69-double-descent.md) | 测试误差为什么先降、再冲到峰值、然后又降？插值阈值处方差为什么发散，越过之后最小范数解又如何把方差压回去？ |
| 70 | [隐式正则化：没加正则项，梯度下降为什么自己挑了最平滑的解？](articles/70-implicit-regularization.md) | 插值解有无穷多个，梯度下降为什么偏偏落在离初始化最近、范数最小的那一个？这个「简单」又是谁定义的？ |
| 71 | [彩票假说：大网络里藏着一个一开始就能单独训练的小网络吗？](articles/71-lottery-ticket-hypothesis.md) | 子网络回滚到原始初始值还能训练出来，靠的是结构还是初始值？两个对照实验各排除了什么？ |
| 72 | [神经正切核（NTK）：无限宽时，神经网络为什么变成核方法？](articles/72-neural-tangent-kernel.md) | 宽度无穷时核为什么冻结在初始化？$\dot f = -K_\infty(f-y)$ 如何让训练等价于核回归，懒惰训练又为什么解释不了特征学习？ |
| 73 | [μP 与特征学习：宽度变大时，学习率为什么要跟着缩放？](articles/73-mup-and-feature-learning.md) | 宽度变大时，学习率为什么要跟着缩放？ |
| 74 | [深度缩放：层数翻倍时，残差分支为什么要除以 $`\sqrt{L}`$？](articles/74-depth-scaling-residual-branch.md) | $`L`$ 个分支往残差流里叠加，随机求和涨 $`\sqrt{L}`$、同向更新涨 $`L`$——分支乘子与 Adam 学习率为什么各除以 $`\sqrt{L}`$，压到 $`1/L`$ 又为什么丢了特征多样性？ |
| 75 | [QK-Norm：注意力 logit 为什么会爆炸，又该怎么压住？](articles/75-qk-norm-attention-logit-explosion.md) | 除以 $`\sqrt{d_k}`$ 只管初始化，训练中 q、k 范数平方放大 logit——归一化如何把上界夹到 $`\sqrt{d_h}`$，长上下文下这个上界为什么又可能太小？ |
| 76 | [注意力温度与熵：softmax 的「果断程度」能不能按层、按头学？](articles/76-attention-temperature-and-entropy.md) | 温度是旋钮、熵是仪表：$`dH/d\beta=-\beta\,\mathrm{Var}_p(s)`$ 如何决定果断程度的可调性？没有 QK-Norm 时可学习温度为什么是冗余的，长上下文下同一个温度为什么越来越犹豫？ |

## 第一篇的阅读路线

位置与顺序 → 多频率正余弦 → Q/K 投影 → 打分的四项展开 → 相对位移性质 → softmax 权重 → 与 RoPE 的联系。

文章包含完整推导、数值示例、常见误区及自测题。想先建立直觉，可以先读第 1—3 节和第 7 节，再回到推导。

## 内容原则

- 先解释问题，再介绍公式与计算过程。
- 区分直觉、严格推导和需要实验验证的结论。
- 保持符号和向量方向一致。
- 优先引用原始论文；欢迎通过 Issue 指出错误或提出问题。

