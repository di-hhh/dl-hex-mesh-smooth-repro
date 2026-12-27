# Liu 2023 · 六面体网格局部平滑 Model A

[训练、验证与测试报告](docs/model-a-results.md) · [论文](https://ssrn.com/abstract=4554459) · [数据生产](docs/data.md) · [数据审计表](docs/data-audit.md) · [模型与实验决策](docs/model-a.md) · [训练前验收](docs/preflight.md)

在固定边界与连接关系下，使用局部邻域点云预测中心节点的三维相对位移。独立实现论文 Table I 六项节点质量指标。当前版本限于位移回归基线。

## 本机直接开始

PowerShell 7 中打开本仓库，以下命令在同一个终端依次运行。已有 dlhex 环境与数据无需重建。

```powershell
Set-Location -LiteralPath 'D:\SITP\Graduation_Design\code\reproduction'
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
conda activate dlhex
python -X utf8 -c "import sys,os,torch; print(sys.executable,sys.prefix); assert sys.prefix==os.environ['CONDA_PREFIX'] and os.environ['CONDA_DEFAULT_ENV']=='dlhex'; print(torch.__version__,torch.cuda.get_device_name())"
```

**下面这条命令会正式训练 100 轮**，只在准备好时单独执行一次。默认仅使用本地日志。

```powershell
python -m dlhex.train --config configs/training/model_a.yaml
```

程序输出本次运行目录 `runs/model_a/<UTC时间戳>/`。训练只读取 train 和 val 两个集合的样本。每一轮保存 metrics.csv、metrics.jsonl 和 checkpoints/last.pt，验证损失创新低时更新 checkpoints/best.pt。目录还包含配置、平台和代码版本、数据清单，完成后生成 curves.png 与 summary.json。

- 需要 W&B 时，在同一条训练命令末尾追加 `--tracking offline` 或 `--tracking online`。在线模式会发送训练配置、数据清单摘要哈希、标量及 W&B 默认运行信息。不将网格、权重或密钥作为实验文件上传。
- 中断后可以从已完成的最后一轮恢复。下面示例取最近一次保存的 last.pt，执行前确认路径属于目标运行。续训新建目录，校验配置与数据清单并保留历史最佳权重。勿删除或改名单独的 best.pt。

```powershell
$last = Get-ChildItem -Path 'runs/model_a/*/checkpoints/last.pt' -File | Sort-Object LastWriteTime -Descending | Select-Object -First 1
$last.FullName
if ($last) { python -m dlhex.train --config configs/training/model_a.yaml --resume $last.FullName }
```

## 训练前检查（可选）

```powershell
python -m pip check
python -m pytest -q
python -m dlhex.dataset.audit data/processed/liu-a-v1
python -m dlhex.smoke
```

smoke 仅在临时目录对训练和验证各 128 条样本做 4 次参数更新，使用本地日志，执行后删除临时权重。它不会创建正式 runs 记录。

## 训练完成后的手动评估

先检查权重路径。下面默认选择最近完成的训练目录中的 best.pt。验证阶段只用 val，冻结方案后再运行 test。训练脚本不会触发这些命令。

```powershell
$summary = Get-ChildItem -Path 'runs/model_a/*/summary.json' -File | Sort-Object LastWriteTime -Descending | Select-Object -First 1
$best = Join-Path $summary.Directory.FullName 'checkpoints/best.pt'
$best
python -m dlhex.evaluate --checkpoint $best --split val --steps 10 --compare-laplacian
```

```powershell
python -m dlhex.evaluate --checkpoint $best --split test --steps 10 --compare-laplacian --generalization
```

- 默认保留全部迭代，附加 `--stop-on-drop` 可启用首次下降停止。每次评估在 `runs/evaluation/` 下新建目录。
- regression.csv 和 regression_summary.json 记录回归误差，分别提供逐网格、按样本加权和按网格扰动等权的统计。smoothing.csv 记录平滑结果。子目录保存每轮六项质量统计、负角点与负角单元数、边界与内部位移、耗时、最佳迭代的 .mesh 以及绘图用逐节点质量数组。
- 当前是按实体留出的独立测试集。论文中的 Notched Cube、Kitty 原件未获得，文献 [8] 优化器也未包含在此版本中。最佳迭代仍可能有无效单元，检查负角点和内部正性筛查结果后再使用。

## 新电脑安装与数据重建

仅在新环境运行。以下使用 [PyTorch 官网 CUDA 13.0 构建](https://pytorch.org/get-started/previous-versions/)，适用于支持该运行时的 Windows 驱动。安装前先确保当前目录为仓库根目录。

```powershell
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
conda env create --file environment.yml
conda activate dlhex
python -X utf8 -c "import sys,os; print(sys.executable,sys.prefix); assert sys.prefix==os.environ['CONDA_PREFIX'] and os.environ['CONDA_DEFAULT_ENV']=='dlhex'"
python -m pip install torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -e ".[train,tracking,test]" -c requirements-win-cu130.txt
python -m pip check
python -c "import torch; print(torch.__version__,torch.cuda.get_device_name())"
```

只使用数据生产与几何模块时，安装基础包 `python -m pip install -e .` 即可。已生成的目录不会被覆盖。首次运行从原作者网站下载并校验 ZIP，后续可复用本地原件。

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
python -m dlhex.dataset.pipeline --config configs/dataset/livesu.yaml
python -m dlhex.dataset.audit data/processed/liu-a-v1 --report docs/data-audit.md
```

完整数据与训练输出分别保存在 data/ 和 runs/，均已排除在 Git 外。若新建数据版本，应同步修改数据配置的 output、训练配置的 data 和评估时的 --data。
