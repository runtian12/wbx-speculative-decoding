# 研究点二：基于改进推测解码的车云协同推理方法

本研究点面向车云协同推理场景下的低时延大模型解码问题，复现内容包括熵引导动态草稿长度控制、接受概率预测、Pivot-Aware 验证、带宽约束实验、硬件平台实验和第 4.2 节推测解码表格结果。

## 代码对应关系

| 内容 | 代码路径 | 运行入口 |
| --- | --- | --- |
| EGASD 改进推测解码 | `egasd` | `python -m egasd.example_usage` |
| 接受概率预测头训练 | `egasd` | `python -m egasd.train_acceptance_head` |
| PAD Pivot-Aware 推测解码 | `PAD-main` | `dataset_generation.py`、`train_classifier.py`、`decode.py` |
| SpecDec++ 对比方法 | `SpecDec_pp-main` | `specdec_pp/train.py`、`specdec_pp/evaluate.py` |
| 带宽约束实验图 | `experiments/chapter2_plots` | `run_bandwidth_experiment.py` |
| 硬件平台实验图 | `experiments/chapter2_plots` | `run_hardware_plot_experiment.py` |
| 表 4-8 模型与数据集对比 | `experiments/chapter4_tables` | `run_table_4_8_model_dataset.py` |
| 表 4-9 阈值敏感性实验 | `experiments/chapter4_tables` | `run_table_4_9_threshold.py` |
| 表 4-10 硬件平台对比 | `experiments/chapter4_tables` | `run_table_4_10_hardware.py` |
| 表 4-11 消融实验 | `experiments/chapter4_tables` | `run_table_4_11_ablation.py` |

## 环境配置

在 PowerShell 中进入仓库根目录：

```powershell
cd "C:\Users\32437\Desktop\wbx\daima"
```

检查仓库文件结构：

```powershell
python scripts\check_project.py
```

安装图表和表格复现依赖：

```powershell
pip install -r experiments\chapter2_plots\requirements.txt
```

运行 EGASD 代码时安装对应依赖：

```powershell
pip install -r egasd\requirements.txt
```

`PAD-main` 和 `SpecDec_pp-main` 固定了各自依赖版本，建议在独立虚拟环境中安装，避免不同版本的 `transformers`、`torch`、`vllm` 相互冲突。

## 第 4.2 节图实验复现

从仓库根目录执行：

```powershell
python experiments\chapter2_plots\run_bandwidth_experiment.py
python experiments\chapter2_plots\run_hardware_plot_experiment.py
```

两个脚本分别调用：

```text
experiments/chapter2_plots/202.py
experiments/chapter2_plots/204.py
```

实验输出写入：

```text
outputs/chapter2_plots/
```

## 第 4.2 节表格实验复现

从仓库根目录执行：

```powershell
python experiments\chapter4_tables\run_table_4_8_model_dataset.py
python experiments\chapter4_tables\run_table_4_9_threshold.py
python experiments\chapter4_tables\run_table_4_10_hardware.py
python experiments\chapter4_tables\run_table_4_11_ablation.py
```

实验输出写入：

```text
outputs/chapter4_tables/
```

每个脚本对应一个论文表格，会导出原始 CSV、Markdown 表格和 `summary.txt`，用于复核模型-数据集组合、阈值变化、硬件平台变化和模块消融带来的速度与质量差异。

## EGASD 推测解码复现

CPU 小模型 smoke test：

```powershell
python -m egasd.example_usage `
  --draft_model hf-internal-testing/tiny-random-LlamaForCausalLM `
  --target_model hf-internal-testing/tiny-random-LlamaForCausalLM `
  --device cpu `
  --max_new_tokens 16 `
  --no_pivot
```

GPU 正式实验示例：

```powershell
python -m egasd.example_usage `
  --draft_model Qwen/Qwen2.5-0.5B `
  --target_model Qwen/Qwen2.5-7B `
  --device cuda `
  --max_new_tokens 128
```

训练接受概率预测头：

```powershell
python -m egasd.train_acceptance_head `
  --draft_model_path Qwen/Qwen2.5-0.5B `
  --target_model_path Qwen/Qwen2.5-7B `
  --train_data_path egasd\data\train.json `
  --output_dir egasd\output\acceptance_head `
  --num_epochs 3 `
  --batch_size 4 `
  --device cuda `
  --bf16
```

## PAD 与 SpecDec++ 对比复现

PAD 复现流程：

```powershell
cd PAD-main
pip install -r requirements.txt
pip install -r requirements-vllm.txt
python dataset_generation.py --dataset gsm8k --target_model_name Qwen/Qwen3-8B --draft_model_name Qwen/Qwen3-0.6B --spec_len 1 --max_iter 1000 --save_name v31_gpt_fast
python train_classifier.py
python decode.py --dataset gsm8k --target_model_name Qwen/Qwen3-8B --draft_model_name Qwen/Qwen3-0.6B --classifier_ckp path/to/classifier.pt --runner hf --spec_len 10 --threshold 0.5 --max_iter 200
cd ..
```

SpecDec++ 复现流程：

```powershell
cd SpecDec_pp-main
pip install -r requirements.txt
```

数据构造、接受预测头训练和 benchmark 命令见 `SpecDec_pp-main/README.md`。核心流程为：

```text
data/gen_data.sh
specdec_pp/train.py
specdec_pp/evaluate.py
```

## PyCharm 运行入口

在 PyCharm 中打开 `C:\Users\32437\Desktop\wbx\daima`，将项目解释器设置为已安装 `matplotlib` 的 Python 环境。录屏或演示时可以分别运行以下文件：

```text
experiments/chapter2_plots/run_bandwidth_experiment.py
experiments/chapter2_plots/run_hardware_plot_experiment.py
experiments/chapter4_tables/run_table_4_8_model_dataset.py
experiments/chapter4_tables/run_table_4_9_threshold.py
experiments/chapter4_tables/run_table_4_10_hardware.py
experiments/chapter4_tables/run_table_4_11_ablation.py
egasd/example_usage.py
```
