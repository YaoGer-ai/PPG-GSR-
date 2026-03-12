# 两组实验（可独立上传 GitHub）

这个文件夹是从原项目中剥离出的最小可运行版本，只保留两组实验：

1. `inception_aug_3cls`
2. `inception_no_gsr_aug_3cls`

## 目录说明

- `train.py`：统一训练入口（严格受试者级划分）
- `run_inception_aug.py`：运行 `inception + PPG增强`
- `run_gsr_noaug.py`：运行 `inception + GSR辅助（禁用GSR增强）`
- `run_two_target_results.py`：按顺序运行上述两组
- `models/` `data/` `evaluation/`：两组实验依赖的模型、数据、评估代码

## 运行方式

```bash
python run_two_target_results.py
```

或者单独运行：

```bash
python run_inception_aug.py
python run_gsr_noaug.py
```

## 结果保存位置

两组实验输出都会保存在本目录下：

- `./checkpoints/<时间戳>_inception_aug_3cls`
- `./checkpoints/<时间戳>_inception_no_gsr_aug_3cls`

## 数据路径

当前脚本默认 DREAMT 数据路径为：

- `E:\GraduateProject\Wav2SleepPPG__more\dreamt\data`

如需迁移机器，请修改：

- `run_inception_aug.py` 中的 `SHARED_ARGS["data_dir"]`
- `run_gsr_noaug.py` 中的 `SHARED_ARGS["data_dir"]`
- 或 `config.json` 中的 `data_dir`
