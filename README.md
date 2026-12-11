# Cross from Left to Right Brain: Adaptive Text Dreamer for Vision-and-Language Navigation

**CVPR 2026**

Pingrui Zhang, Yifei Su, Pengyuan Wu, Dong An, Li Zhang, Zhigang Wang, Dong Wang, and Bin Zhao

[Paper (arXiv)](https://arxiv.org/abs/2505.20897) · [CVPR supplementary material](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Zhang_Cross_from_Left_CVPR_2026_supplemental.pdf)

Adaptive Text Dreamer (ATD) combines state estimation and imagination to guide a graph-based navigation policy. During navigation, a state-guided cross-attention module uses the state-estimation latents to refine the imagination latents before the policy selects its next viewpoint.

This release provides **Stage 2 policy training on Room-to-Room (R2R) in Matterport3D**. Training starts from two pretrained Stage 1 branches and uses the Flan-T5 encoders with precomputed EVA-CLIP-g patch features.

![Adaptive Text Dreamer architecture](assets/atd-architecture.png)

## Installation

Use a Linux machine with a CUDA GPU that supports bfloat16. The setup follows [NavGPT-2](https://github.com/GengzeZhou/NavGPT-2).

```bash
conda create -n atd python=3.10 -y
conda activate atd
python -m pip install torch==2.2.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

Build the Python bindings for [Matterport3D Simulator](https://github.com/peteanderson80/Matterport3DSimulator) in the same environment. With the simulator's system dependencies installed, an OSMesa build can be configured as follows. Run the remaining ATD commands from the root of this repository.

```bash
git clone --recursive https://github.com/peteanderson80/Matterport3DSimulator.git
cmake -S Matterport3DSimulator -B Matterport3DSimulator/build -DOSMESA_RENDERING=ON
cmake --build Matterport3DSimulator/build --parallel
export PYTHONPATH="$(pwd)/Matterport3DSimulator/build${PYTHONPATH:+:$PYTHONPATH}"
python -c "import MatterSim; print(MatterSim.__file__)"
```

ATD uses MatterSim with rendering disabled. Connectivity graphs and the precomputed candidate patches supply the observations for this workflow.

## Data preparation

Download the R2R annotations, connectivity graphs, and EVA-CLIP-g candidate patch features from [NavGPT-R2R](https://huggingface.co/datasets/ZGZzz/NavGPT-R2R/tree/main). The split archives total approximately 52 GB. Leave enough disk space for the archives and the extracted features.

```bash
python download.py --data
cat datasets/R2R.zip.* > datasets/R2R.zip
unzip datasets/R2R.zip -d datasets
```

```text
datasets/
└── R2R/
    ├── annotations/
    │   ├── R2R_train_enc.json
    │   ├── R2R_val_seen_enc.json
    │   ├── R2R_val_unseen_enc.json
    │   ├── R2R_test_enc.json
    │   ├── scanvp_candidates.json
    │   └── prevalent_aug.json
    ├── connectivity/
    │   └── <scan>_connectivity.json
    └── features/
        └── MP3D_eva_clip_g_can.lmdb/
            └── data.mdb
```

`prevalent_aug.json` is used when training with PREVALENT augmentation. `R2R_test_enc.json` is used to export test predictions. If your data is stored elsewhere, pass `--root_dir /path/to/datasets` or use an existing NavGPT-2 dataset directory.

## Stage 1 checkpoints

Download the State Estimation and Imagination checkpoints for your backbone into `checkpoints/stage1/`. [ATD-Stage1 on Hugging Face](https://huggingface.co/pingruizhang1/ATD-Stage1)

For Flan-T5 XL, the default backbone, run the following command from the repository root.

```bash
huggingface-cli download pingruizhang1/ATD-Stage1 \
  flant5xl-state.pth flant5xl-imagination.pth \
  --local-dir checkpoints/stage1
```

For Flan-T5 XXL, download this pair and pass `--model_type flant5xxl` to the training or evaluation script.

```bash
huggingface-cli download pingruizhang1/ATD-Stage1 \
  flant5xxl-state.pth flant5xxl-imagination.pth \
  --local-dir checkpoints/stage1
```

Verify the files against [SHA256SUMS](checkpoints/stage1/SHA256SUMS). The runner loads the base Flan-T5 model and BERT tokenizer from Hugging Face. Use `--t5_model` and `--bert_model` to point to local copies, and `--stage1_dir` to use a different checkpoint directory.

## Stage 2 policy training

Train on R2R using Flan-T5 XL:

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_stage2.sh --output_dir outputs/r2r-xl
```

Use `--aug datasets/R2R/annotations/prevalent_aug.json` to alternate R2R and PREVALENT batches, as in the augmented setting in the paper. The release defaults use AdamW, a batch size of 2 per GPU, a learning rate of `1e-5`, a 15-step rollout limit, and four state-guided cross-attention layers for XL.

```bash
CUDA_VISIBLE_DEVICES=0,1 GPUS=2 bash scripts/run_stage2.sh \
  --aug datasets/R2R/annotations/prevalent_aug.json \
  --output_dir outputs/r2r-xl-prevalent
```

Select `--model_type flant5xxl` to train with the XXL pair and its one state-guided cross-attention layer. `--iters`, `--log_every`, `--batch_size`, and `--lr` control the training schedule. Run `bash scripts/run_stage2.sh --help` for options.

The output directory contains TensorBoard logs and policy checkpoints under `ckpts/`. `best_val_unseen` tracks the best validation SPL and `latest_dict` stores the most recent snapshot. To continue a run, add `--resume_file outputs/r2r-xl/ckpts/latest_dict --resume_optimizer` and set `--iters` to the desired total step count.

## Evaluation

Evaluate a checkpoint on R2R `val_seen` and `val_unseen`:

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_stage2.sh --test \
  --resume_file outputs/r2r-xl/ckpts/best_val_unseen \
  --output_dir outputs/r2r-xl-eval
```

Use the same backbone as training. The runner writes metrics to `metrics.json` and trajectories to `preds/`. Add `--submit` to export R2R test trajectories, or use `--splits val_unseen` for one validation split.

For zero-shot navigation evaluation, add `--dataset r4r --splits val_unseen` or `--dataset reverie --splits val_unseen` to the evaluation command and evaluate the R2R-trained policy. Place the corresponding `R4R_val_unseen_enc.json` or `REVERIE_val_unseen_enc.json` in `datasets/R4R/annotations/` or `datasets/REVERIE/annotations/`. REVERIE also uses `BBoxes.json` to determine which viewpoints observe the target object. Both benchmarks reuse the R2R connectivity and patch-feature directories. [DUET benchmark preparation](https://github.com/cshizhe/VLN-DUET#preparation)

## Acknowledgments

ATD builds on NavGPT-2, DUET, and InstructBLIP. We thank the authors of these projects and Matterport3D for making their work available. [NavGPT-2](https://github.com/GengzeZhou/NavGPT-2) · [DUET](https://github.com/cshizhe/VLN-DUET) · [LAVIS](https://github.com/salesforce/LAVIS) · [Matterport3D Simulator](https://github.com/peteanderson80/Matterport3DSimulator)

The Q-Former is adapted from LAVIS and Hugging Face Transformers. Their license notices are in [LAVIS LICENSE.txt](map_nav_src/models/lavis/LICENSE.txt) and [LICENSE-APACHE](LICENSE-APACHE). The NavGPT-2 MIT notice is preserved in [LICENSE](LICENSE).

## Citation

```bibtex
@inproceedings{zhang2026adaptive,
  title     = {Cross from Left to Right Brain: Adaptive Text Dreamer for Vision-and-Language Navigation},
  author    = {Zhang, Pingrui and Su, Yifei and Wu, Pengyuan and An, Dong and Zhang, Li and Wang, Zhigang and Wang, Dong and Zhao, Bin},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages     = {1006--1019},
  year      = {2026}
}
```

## Contact
`
zprzpr121@gmail.com
`

