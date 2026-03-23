# Tunnel Adaptive Super-Resolution

这是一个面向“隧道监控图像自适应超分辨率”研究的 PyTorch 工程，当前版本已经补齐了训练、评估、消融和导出闭环，重点支持以下能力：

- 非端到端权重预测 + 可微 bicubic-style 重建
- `bicubic_only / weight_predictor / env_adapter / hybrid_router` 四种消融模式
- AdamW + AMP + gradient clipping 训练
- L1 + SSIM + Edge Loss
- PSNR / SSIM / LPIPS / Params / FLOPs / Latency 评估
- best checkpoint、CSV、TensorBoard、随机种子固定
- ONNX / TorchScript 导出

## 目录结构

```text
bicubic/
├── configs/
│   ├── train_x2.yaml
│   └── train_x4.yaml
├── datasets/
│   ├── __init__.py
│   ├── degradations.py
│   └── paired_image_dataset.py
├── losses/
│   ├── __init__.py
│   └── image_losses.py
├── models/
│   ├── __init__.py
│   ├── blocks.py
│   ├── reconstruction.py
│   └── tunnel_adaptive_sr.py
├── scripts/
│   └── prepare_datasets.py
├── tests/
│   └── test_weight_predictor_sr.py
├── utils/
│   ├── __init__.py
│   ├── config.py
│   ├── image_utils.py
│   ├── logger.py
│   ├── metrics.py
│   ├── model_utils.py
│   └── seed.py
├── eval.py
├── export.py
├── infer.py
├── requirements.txt
├── train.py
└── README.md
```

## 1. 环境安装

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

如果你已经有匹配 CUDA 的 PyTorch，可以先按官方方式装好 `torch/torchvision`，再安装其余依赖。

## 2. 数据准备

### 2.1 下载公开数据集

```bash
python scripts/prepare_datasets.py download --dataset div2k_train_hr div2k_valid_hr flickr2k --output_root data/raw --extract_root data
```

### 2.2 构建验证/测试成对数据

生成 `Set5` 的 `x4` 隧道退化测试对：

```bash
python scripts/prepare_datasets.py build --hr_dirs data/benchmark/Set5/HR --output_root data/benchmark/Set5 --scales 4 --preset tunnel
```

生成标准双三次对照组：

```bash
python scripts/prepare_datasets.py build --hr_dirs data/benchmark/Set5/HR --output_root data/benchmark/Set5 --scales 4 --preset bicubic
```

训练集默认使用在线退化生成，验证/测试建议固定离线 LR-HR 对，方便复现实验结果。

## 3. 训练

### 默认训练

```bash
python train.py --config configs/train_x4.yaml
```

```bash
python train.py --config configs/train_x2.yaml
```

### 指定消融模式

```bash
python train.py --config configs/train_x4.yaml --ablation_mode bicubic_only
python train.py --config configs/train_x4.yaml --ablation_mode weight_predictor
python train.py --config configs/train_x4.yaml --ablation_mode env_adapter
python train.py --config configs/train_x4.yaml --ablation_mode hybrid_router
```

### 训练输出

```text
outputs/
└── tunnel_adaptive_sr_x4/
    ├── checkpoints/
    │   ├── best.pth
    │   └── latest.pth
    ├── tensorboard/
    ├── val_images/
    ├── config.yaml
    ├── metrics.csv
    └── train.log
```

## 4. 评估

使用配置文件里的验证集：

```bash
python eval.py --config configs/train_x4.yaml --checkpoint outputs/tunnel_adaptive_sr_x4/checkpoints/best.pth --save_images
```

手动指定 HR/LR：

```bash
python eval.py --config configs/train_x4.yaml --checkpoint outputs/tunnel_adaptive_sr_x4/checkpoints/best.pth --hr_dir data/benchmark/Set5/HR --lr_dir data/benchmark/Set5/LR_tunnel/X4 --output_dir outputs/eval_set5_x4 --save_images
```

评估结果会输出：

- `metrics.json`
- `per_image_metrics.csv`
- 可选的重建图像

默认统计：

- `PSNR`
- `SSIM`
- `LPIPS`
- `Params`
- `FLOPs`
- `Latency(ms)`
- `FPS`

## 5. 推理

单张图像：

```bash
python infer.py --config configs/train_x4.yaml --checkpoint outputs/tunnel_adaptive_sr_x4/checkpoints/best.pth --input demo\lr.png --output_dir outputs\demo
```

批量推理：

```bash
python infer.py --config configs/train_x4.yaml --checkpoint outputs/tunnel_adaptive_sr_x4/checkpoints/best.pth --input demo\lr_images --output_dir outputs\demo_batch
```

分块推理：

```bash
python infer.py --config configs/train_x4.yaml --checkpoint outputs/tunnel_adaptive_sr_x4/checkpoints/best.pth --input demo\lr_images --output_dir outputs\demo_batch --tile 256 --tile_overlap 32
```

## 6. 导出

同时导出 ONNX 和 TorchScript：

```bash
python export.py --config configs/train_x4.yaml --checkpoint outputs/tunnel_adaptive_sr_x4/checkpoints/best.pth --output_dir outputs/export_x4
```

只导出 ONNX：

```bash
python export.py --config configs/train_x4.yaml --checkpoint outputs/tunnel_adaptive_sr_x4/checkpoints/best.pth --output_dir outputs/export_x4 --format onnx
```

## 7. 消融说明

### `bicubic_only`

- 只走固定双三次权重
- 用作算法基线

### `weight_predictor`

- 只启用权重预测网络
- 不启用环境适配
- 不启用混合路由

### `env_adapter`

- 启用权重预测
- 启用环境统计分支
- 用环境参数对权重 logits 做仿射调制
- 不启用路由

### `hybrid_router`

- 启用权重预测
- 启用环境适配
- 启用复杂度/显著性路由
- 复杂区域走学习权重，平滑区域偏向固定 bicubic

## 8. 模型与实验设计

当前模型由三部分组成：

1. 轻量特征提取与权重预测网络  
输入 LR，输出每个位置、每个子像素对应的 `4x4` 邻域权重 logits。

2. 环境自适应分支  
根据亮度、对比度、噪声估计生成调制参数，对基础权重进行缩放/平移调制。

3. 复杂度路由器  
结合特征分支预测的 gate 与基于 LR 图像梯度/局部方差的 complexity prior，决定某些区域更偏向学习权重还是固定 bicubic。

## 9. 单元测试

```bash
python -m unittest tests/test_weight_predictor_sr.py
```

目前测试覆盖：

- 固定 bicubic 权重归一化
- hybrid 零 gate 退化为固定 bicubic
- `x2/x4` 输出形状与权重归一化
- 梯度可回传
- 参数量控制
- 四种消融模式可正常前向

## 10. 建议实验顺序

1. 先跑 `bicubic_only` 建立算法基线
2. 再跑 `weight_predictor`
3. 然后跑 `env_adapter`
4. 最后跑 `hybrid_router`
5. 用 `eval.py` 统一导出 `PSNR / SSIM / LPIPS / Params / FLOPs / Latency`

这样就能直接拼出论文里常见的主结果表和消融表。
