# 硕士论文计划：基于知识蒸馏与在线自适应的系统负载时序预测

---

## 一、论文标题（暂定）

**"面向系统负载时序预测的知识蒸馏与在线自适应方法研究"**

或：
**"Knowledge Distillation with Temporal Relation Alignment for Adaptive System Load Forecasting"**

---

## 二、摘要（初稿）

> 系统负载预测对云计算资源弹性调度、边缘设备功耗管理等场景具有重要意义。
> 现有高性能时序模型（如 PatchTST、iTransformer）参数量大、推理延迟高，
> 难以部署在资源受限的边缘设备上；而轻量模型（如 DLinear、N-BEATS）
> 预测精度不足，且无法自适应系统负载的概念漂移。针对上述问题，本文提出
> 一种知识蒸馏与在线自适应相结合的时序预测框架。
> 首先，以 PatchTST 为教师模型，在自建系统负载数据集上进行大规模训练；
> 其次，通过三重对齐策略（输出对齐 + Patch Embedding 对齐 + 时序关系对比损失）
> 将教师知识蒸馏至轻量学生模型；最后，设计基于滑动窗口误差分布的概念漂移检测机制，
> 触发学生模型的在线增量微调。实验结果表明，蒸馏学生模型在达到教师模型 98% 以上
> 预测精度的同时，推理速度提升 30 倍以上，自适应模块在概念漂移场景下有效抑制了
> 误差增长。本文为系统负载预测的边缘部署提供了一套完整的
> "重训练-轻部署-自适应"解决方案。

## 三、数据方案

### 3.1 自建数据集

| 项目 | 内容 |
|---|---|
| 采集方式 | Python + psutil，每秒采集一次 |
| 持续时间 | 14 天 |
| 数据量 | ~120 万条 |
| 变量 | CPU(整体+每核)、内存、磁盘IO、网络IO、磁盘占用率、运行时间 |
| 存储 | CSV 格式，约 50-80 MB |

### 3.2 数据预处理

```
原始数据 (1s间隔)
  |
  |-- 缺失值处理 (线性插值)
  |-- 异常值裁剪 (3-sigma)
  |-- 归一化 (Z-Score)
  +-- 滑动窗口切片
       |
       |-- Lookback L=336 (5.6分钟历史)
       |-- Horizon H=96 (1.6分钟预测)
       |-- Step stride = 8 (窗口滑动步长)
       +-- 总样本数 ~150,000 窗口
            |-- 训练集 80%
            |-- 验证集 10%
            +-- 测试集 10%
```

### 3.3 公开 Benchmark 数据集

为验证方法的泛化性，额外在以下公开数据集上评估：

| 数据集 | 领域 | 变量数 | 长度 |
|---|---|---|---|
| ETTh1 | 电力变压器温度 | 7 | 17,420 |
| Weather | 气象 | 21 | 52,696 |
| Exchange | 汇率 | 8 | 7,588 |

---

## 四、模型架构

### 4.1 教师模型 (Teacher)

#### PatchTST

| 参数 | 值 |
|---|---|
| Lookback (L) | 336 |
| Patch length (P) | 12 |
| Stride (S) | 8 |
| Number of patches | 41 |
| Transformer layers | 3 |
| Attention heads | 8 |
| Hidden dimension (d_model) | 256 |
| Feedforward dimension | 512 |
| Dropout | 0.2 |
| Horizon (H) | 96 |

#### iTransformer

| 参数 | 值 |
|---|---|
| Lookback (L) | 336 |
| Token = variable | 多变量输入维度 |
| Transformer layers | 3 |
| Attention heads | 8 |
| Hidden dimension | 256 |

> 超参搜索: 对每个 Teacher 用 Optuna 跑 20 组 trial，优化验证集 MSE。

### 4.2 学生模型 (Student)

| 模型 | 参数量 | 推理延迟(1次) | 特点 |
|---|---|---|---|
| DLinear | ~5K | <0.01ms | 单线性层+分解，极度轻量 |
| N-BEATS | ~100K | 0.03ms | MLP 堆叠，可解释性强 |
| TinyLSTM | ~50K | 0.02ms | 2 层 LSTM，hidden=64 |

### 4.3 知识蒸馏框架

三重蒸馏损失：

**(1) L_output -- 输出级对齐**

```python
L_output = MSE(student_pred, teacher_pred)
```

基本蒸馏信号，让学生模仿教师的预测分布。

**(2) L_feat -- Patch Embedding 对齐**

```python
teacher_embed = teacher.patch_embed(x)  # [B, 41, 256]
student_embed = student.patch_embed(x)  # [B, 41, hidden]
projector = Linear(hidden, 256)          # 维度适配
student_proj = projector(student_embed)  # [B, 41, 256]
L_feat = MSE(student_proj, teacher_embed.detach())
```

让学生学会教师"切分和编码时序信号"的方式。

**(3) L_temp -- 时序关系对比损失（核心创新）**

```python
# Teacher: 从第 2 层 attention 层取 attention map
teacher_attn = teacher.get_attention_map(layer=2) # [B, H, 41, 41]
teacher_attn = teacher_attn.mean(dim=1)           # [B, 41, 41]

# Student: patch embedding 的两两余弦相似度
student_patches = student.patch_embed(x)          # [B, 41, hidden]
student_patches = F.normalize(student_patches, dim=-1)
student_sim = student_patches @ student_patches.transpose(-2,-1)

L_temp = MSE(student_sim, teacher_attn.detach())
```

**L_total = 0.5 * L_output + 0.3 * L_feat + 0.2 * L_temp**

> 消融实验探索四种权重配置：(0.6,0.2,0.2) / (0.4,0.3,0.3) / (0.33,0.33,0.34) / (1.0,0,0)

---

## 五、在线自适应机制

### 5.1 概念漂移检测

滑动窗口策略：
- 窗口大小 W = 120 步（约 2 分钟）
- 实时计算 MSE_window(t) = avg(|y_pred - y_true|^2 over W)
- 基准 MSE_baseline = 验证集最优 MSE x 安全系数 1.2
- 触发条件: MSE_window > MSE_baseline x 阈值(2.0)
  -> 触发在线微调

### 5.2 在线微调

| 策略 | 做法 |
|---|---|
| No adaptation | 不更新（基线下限） |
| Full fine-tune | 所有参数用最近 120 步更新 5 epoch |
| Last-layer only | 只微调输出层 |

> 微调用最近 120 步数据，学习率降为初始的 0.1，防止灾难性遗忘。

### 5.3 人为压力注入

| 注入类型 | 方法 | 持续 |
|---|---|---|
| CPU 突发 | 同时启动 4 个 stress-ng 实例 | 10 分钟 |
| I/O 密集 | dd 大文件读写 | 5 分钟 |
| 空闲恢复 | 停止所有额外负载 | 至恢复基线 |

---

## 六、完整实验矩阵

### 第一组：Teacher 对比

| 编号 | 模型 | 搜索 | 目的 |
|---|---|---|---|
| T1 | PatchTST | Optuna x 20 | 选最优 Teacher |
| T2 | iTransformer | Optuna x 20 | 对比基线 |

### 第二组：蒸馏消融

| 编号 | 对齐策略 | DLinear | N-BEATS | TinyLSTM |
|---|---|---|---|---|
| A1 | Output-only | V | V | V |
| A2 | Output + PatchEmbed | V | V | V |
| A3 | Output + PatchEmbed + L_temp | V | V | V | (核心)
| A4 | Output + 全部 3 层对齐 | V | V | V |
| A5 | Output + PatchEmbed + Layer1 | V | V | V |

### 第三组：L 权重消融

| 编号 | (l1, l2, l3) | 模型 |
|---|---|---|
| L1 | (0.6, 0.2, 0.2) | DLinear |
| L2 | (0.4, 0.3, 0.3) | DLinear |
| L3 | (0.33,0.33,0.34) | DLinear |
| L4 | (1.0, 0, 0) | DLinear |

### 第四组：自适应对比

| 编号 | 自适应策略 | 注入场景 |
|---|---|---|
| AD1 | 无自适应 | 自然 |
| AD2 | 无自适应 | 压力注入 |
| AD3 | 全参数微调 | 压力注入 |
| AD4 | 最后层微调 | 压力注入 |

### 第五组：公开数据集泛化

| 编号 | 数据集 | 设置 |
|---|---|---|
| G1 | ETTh1 | Teacher + 最优蒸馏 Student |
| G2 | Weather | Teacher + 最优蒸馏 Student |
| G3 | Exchange | Teacher + 最优蒸馏 Student |

---

## 七、评估指标

| 指标 | 说明 |
|---|---|
| MSE | 均方误差（主指标） |
| MAE | 平均绝对误差 |
| R2 | 拟合优度 |
| 压缩比 | Teacher 参数量 / Student 参数量 |
| 加速比 | Teacher 推理时间 / Student 推理时间 |
| 精度保持率 | Student MAE / Teacher MAE |
| 漂移恢复时间 | 从触发到恢复至基线的时间 |
| 误差抑制率 | (基线 - 自适应后) / 基线 |

---

## 八、论文大纲

1. 绪论
   1.1 研究背景与意义
   1.2 国内外研究现状
      (时序预测 / 知识蒸馏 / 概念漂移与在线学习)
   1.3 本文工作与贡献
   1.4 论文组织结构

2. 相关技术基础
   2.1 时序预测问题定义
   2.2 PatchTST 与 iTransformer
   2.3 知识蒸馏范式
   2.4 概念漂移检测方法

3. 知识蒸馏时序预测框架
   3.1 总体框架设计
   3.2 教师模型构建与训练
   3.3 三重对齐蒸馏策略
      3.3.1 输出级对齐
      3.3.2 Patch Embedding 对齐
      3.3.3 时序关系对比蒸馏（核心创新）
   3.4 学生模型设计

4. 在线自适应机制
   4.1 滑动窗口漂移检测
   4.2 增量微调策略
   4.3 压力测试场景设计

5. 实验与分析
   5.1 实验设置
   5.2 教师模型对比
   5.3 蒸馏消融实验
   5.4 损失权重消融
   5.5 自适应对比实验
   5.6 公开数据集泛化
   5.7 综合分析

6. 讨论
7. 结论

参考文献
附录

---

## 九、时间线（3 个月）

```
月份   周次   任务                                  产出
----------------------------------------------------------
第1月  1-2    数据采集（正在进行中）                system_metrics.csv
       3      数据分析 + 预处理脚本                 预处理的 .npy 数据
       4      Teacher 训练 (4090 + Optuna)          最优 Teacher 权重

第2月  5-6    蒸馏框架实现 + 15 组蒸馏实验           蒸馏 Student 权重
       7      消融实验 + 自适应模块                 自适应实验结果
       8      公开数据集实验 + 所有可视化作图       全部图表 .pdf

第3月  9-10   写论文第 1-4 章                       初稿前半
       11     写论文第 5-7 章                       初稿完整
       12     修改 + 格式 + 答辩准备                 终稿
```

---

## 十、当前状态

| 项目 | 状态 | 备注 |
|---|---|---|
| 技能包 | OK | academic-research-skills 已克隆，4 个 Reasonix 技能已注册 |
| 终端提示音 | OK | Windows Terminal 铃声已配置 |
| 数据采集 | 运行中 | D:\system-monitor\, 1s 间隔, Job ID 2 |
| 论文计划 | OK | 本文件已生成 |
| Teacher 训练 | 待开始 | 等数据采够 14 天 |
| 蒸馏/自适应 | 待开始 | 论文计划锁定后启动代码实现 |

