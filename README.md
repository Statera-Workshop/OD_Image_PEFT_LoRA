# OD_Image_PEFT_LoRA

**Phase 2 item `LoRA` - S-verification (works + converges on simple data) on FashionLetters36**

Part of the Physical AI Spider Grid (PAI-SG) Phase 2 series of the Statera Working Group. This repository is at the **S level**: one setting, no tuning, seed 777 (other seeds where listed). It shows that the method runs and converges on the controlled data named above; it is not a benchmark, and differences smaller than the seed spread below are not evidence. The detailed verification (D) is added later.

## Status

| item | function (Taxonomy v0.8) | learning paradigm | evidence_level | S verdict (seed 777) | value |
|---|---|---|---|---|---|
| LoRA | M01 perception.detection | supervised (adaptation) | adapted | pass | 0.584 mean over 12 seeds (range 0.123 - 0.684) |

## Method

LoRA (r=8, alpha=16) on every Conv2d of the frozen fp32 reference (2.11 % of the parameters trained), 10 epochs on FL36-C (FL36 with a fixed blur + contrast + noise + JPEG corruption).

Paper: Hu et al., LoRA: Low-Rank Adaptation of Large Language Models, ICLR 2022 (arXiv:2106.09685); convolutional LoRA as in loralib ConvLoRA

## Results (FL36 test, 1,024 images)

| run | seed | S verdict | metric | value | loss first 10 % -> last 10 % | GPU-h | details |
|---|---|---|---|---|---|---|---|
| lora_r8 | 777 | pass | mAP50_FL36C | 0.629 | 2.327 -> 0.791 | 0.31 | map50_fl36c_zero_shot=0.000, trainable_pct=2.110, sec_per_epoch=108.400, peak_vram_gb=0.630 |
| lora_r8_s778 | 778 | pass | mAP50_FL36C | 0.614 | 2.048 -> 0.767 | 0.30 | map50_fl36c_zero_shot=0.000, trainable_pct=2.110, sec_per_epoch=104.400, peak_vram_gb=0.630 |
| lora_r8_s779 | 779 | pass | mAP50_FL36C | 0.617 | 3.638 -> 0.805 | 0.29 | map50_fl36c_zero_shot=0.000, trainable_pct=2.110, sec_per_epoch=102.000, peak_vram_gb=0.630 |
| lora_r8_s780 | 780 | pass | mAP50_FL36C | 0.637 | 1.513 -> 0.781 | 0.30 | map50_fl36c_zero_shot=0.000, trainable_pct=2.110, sec_per_epoch=102.900, peak_vram_gb=0.630 |
| lora_r8_s781 | 781 | pass | mAP50_FL36C | 0.684 | 1.638 -> 0.745 | 0.29 | map50_fl36c_zero_shot=0.000, trainable_pct=2.110, sec_per_epoch=100.600, peak_vram_gb=0.630 |
| lora_r8_s782 | 782 | pass | mAP50_FL36C | 0.604 | 6.204 -> 0.831 | 0.29 | map50_fl36c_zero_shot=0.000, trainable_pct=2.110, sec_per_epoch=100.300, peak_vram_gb=0.630 |
| lora_r8_s783 | 783 | pass | mAP50_FL36C | 0.123 | 6.131 -> 2.484 | 0.29 | map50_fl36c_zero_shot=0.000, trainable_pct=2.110, sec_per_epoch=101.700, peak_vram_gb=0.630 |
| lora_r8_s784 | 784 | pass | mAP50_FL36C | 0.676 | 1.652 -> 0.760 | 0.29 | map50_fl36c_zero_shot=0.000, trainable_pct=2.110, sec_per_epoch=101.800, peak_vram_gb=0.630 |
| lora_r8_s785 | 785 | pass | mAP50_FL36C | 0.514 | 2.156 -> 0.896 | 0.29 | map50_fl36c_zero_shot=0.000, trainable_pct=2.110, sec_per_epoch=102.300, peak_vram_gb=0.630 |
| lora_r8_s786 | 786 | pass | mAP50_FL36C | 0.675 | 3.012 -> 0.744 | 0.29 | map50_fl36c_zero_shot=0.000, trainable_pct=2.110, sec_per_epoch=101.500, peak_vram_gb=0.630 |
| lora_r8_s787 | 787 | pass | mAP50_FL36C | 0.614 | 1.915 -> 0.815 | 0.29 | map50_fl36c_zero_shot=0.000, trainable_pct=2.110, sec_per_epoch=102.000, peak_vram_gb=0.630 |
| lora_r8_s788 | 788 | pass | mAP50_FL36C | 0.621 | 1.761 -> 0.798 | 0.29 | map50_fl36c_zero_shot=0.000, trainable_pct=2.110, sec_per_epoch=100.600, peak_vram_gb=0.630 |

S verdict rule: completed; training loss of the last 10 % of the steps <= 0.8 x the first 10 % (1.05 for a fine-tune that starts from a converged model, 0.95-1.0 for adaptation); value >= the job's minimum (stored in `results/<run>/result.json`). `loss.jsonl` holds every step.

## Weights (Release v1.0)

| file | run | SHA-256 |
|---|---|---|
| lora_r8_adapter.pth | lora_r8 | `5ec18c1a5cdbea033e7a61106526d7ec81235c6ebcdee14a75f4e944e5ee66e3` |

## Reproduce

```bash
git clone https://github.com/Statera-Workshop/OD_Image_1-Stage_CenterNet od_repo && git -C od_repo checkout f323948   # FL36 generator + detector code
export P2_ROOT=$PWD/p2 P2_OD_REPO=$PWD/od_repo   # FL36: generate with od_repo/data_processing_fl36.py into $P2_ROOT/datasets
cd code && python data_prep.py fl36c && python data_prep.py semseg   # derived FL36-C / FL36_SemSeg
python det_train.py --method lora --name lora_r8 --epochs 10 --lr 0.0001 --init $P2_ROOT/results/base_fp32/model.pth
```

Environment of the results: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4, torchvision 0.20.1. Detector, data, loss, post-processing and mAP50 come unchanged from Statera-Workshop/OD_Image_1-Stage_CenterNet (commit f323948); `code/` adds only the method and the per-step loss log.

## Limitations

- S level: one seed per row, no hyper-parameter search, short schedules (CenterNet 30 epochs; official 140).
- The data are small and controlled; nothing here is a robot, Jetson or driving-stack result.
- Laptop GPU numbers (time, memory) are for reference only.
