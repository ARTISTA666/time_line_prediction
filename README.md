# System Load Forecasting with Knowledge Distillation

硕士论文：基于知识蒸馏与在线自适应的系统负载时序预测

## 项目结构

```
├── thesis_plan.md          ← 论文计划文档
├── collect_metrics.py     ← 数据采集脚本
├── exp_distillation.py    ← 蒸馏实验
├── distillation/          ← 蒸馏模块（核心贡献）
│   ├── kd_loss.py         — 三重蒸馏损失
│   ├── kd_trainer.py      — 蒸馏训练器
│   ├── projector.py       — 维度对齐
│   ├── teacher_wrapper.py — Teacher Hook 封装
│   └── dataset.py         — 数据加载
├── adaptation/            ← 自适应模块
│   ├── drift_detector.py  — 概念漂移检测
│   └── online_finetune.py — 在线增量微调
└── Time-Series-Library/   ← TSLib 依赖 (需自行克隆)
```

## 依赖

```bash
git clone https://github.com/thuml/Time-Series-Library.git
pip install torch numpy pandas sklearn matplotlib optuna
```

## 使用

### 1. 数据采集
```bash
python collect_metrics.py        # 采集系统负载数据
```

### 2. 训练 Teacher
```bash
python Time-Series-Library/run.py --task_name long_term_forecast \n  --is_training 1 --model PatchTST --data ETTh1 \n  --root_path ./data/ETT/ --data_path ETTh1.csv \n  --seq_len 336 --pred_len 96 \n  --d_model 256 --n_heads 8 --e_layers 3 --train_epochs 50 \n  --use_gpu --gpu 0
```

### 3. 知识蒸馏
```bash
# (需将 exp_distillation.py 集成到 TSLib 的 run.py 中)
python Time-Series-Library/run.py --task_name kd_distillation ...
```

## 论文

详见 thesis_plan.md
