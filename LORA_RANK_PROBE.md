# CG-STVG LoRA Rank Probe 실험 기록

## 목적

CG-STVG(`/mnt/icelab_4tb/CGSTVG`)에 [LoRA (Low-Rank Adaptation of Large Language Models)](https://arxiv.org/abs/2106.09685)를 적용하려는데, 어느 레이어에 어느 정도 rank로 LoRA를 꽂는 게 적절한지 사전에 가늠하기 위한 실험이다.

방법은 LoRA 논문 Section 7.3과 동일한 아이디어:

1. 관심 레이어들에 대해 **짧게 full fine-tuning**을 돌린다 (수렴할 필요 없음, 방향성만 보면 됨).
2. `ΔW = W_finetuned − W_pretrained`를 구한다.
3. `ΔW`를 SVD 분해해서 singular value가 얼마나 빨리 죽는지를 본다.
4. singular value가 소수만 크고 나머지가 빠르게 0에 가까우면 → 그 레이어의 업데이트는 원래 low-rank → **LoRA로 잘 근사할 수 있는 레이어**라고 판단.

## 베이스 모델 / 데이터

- 베이스 체크포인트: `/mnt/icelab_4tb/vidstg.pth` (VidSTG로 학습된 CG-STVG 체크포인트, resnet101 backbone + roberta-base + spatio-temporal ground_encoder/decoder + vidswin 포함)
- 전이 대상 데이터셋: HC-STVG2 (`/mnt/icelab_4tb/AIMD/datasets/visual_grounding/hc-stvg2`)
- Config: [`experiments/hcstvg2_lora_probe.yaml`](experiments/hcstvg2_lora_probe.yaml) (`experiments/hcstvg2.yaml`을 probe용으로 변형)

## 짧은 fine-tuning 설정

| 항목 | 값 | 이유 |
|---|---|---|
| 데이터 | train split에서 800개만 사용 (`DATA_TRUNK: 800`) | 전체 10,131개를 다 쓰면 한 epoch도 오래 걸림. 방향성만 필요하므로 subset으로 충분 |
| MAX_EPOCH | 3 | 총 2,400 iteration |
| 학습 시간 | 실측 26분 34초 (GPU 1개, 0.66 s/it) |
| ResNet backbone | **freeze** (`VIS_BACKBONE_LR: 0.0`) | 분석 대상에서 제외 (LoRA 논문도 attention 위주로 봄, conv backbone은 범위 밖) |
| VidSwin | **freeze** (코드에서 항상 `requires_grad=False`, config 무관) | 위와 동일 |
| RoBERTa text_encoder / ground_encoder / ground_decoder | **학습함** (freeze=False) | 이번 분석 대상 |
| Loss | 시작 평균 ≈5.90 → 종료 평균 ≈5.24 (완전히 수렴 X, 방향성만 확인하는 목적이라 의도된 것) |

이 옵션들은 CLAUDE 챗에서 사전에 합의한 내용:
- resnet/vidswin은 freeze, 나머지(roberta ~ encoder ~ decoder)는 전부 freeze=False로 분석
- 아직 짧은 fine-tune 체크포인트가 없어서 이번에 새로 돌림
- 바로 도는 분석 스크립트를 산출물로 요청

## 진행 중 발견/수정한 버그 (참고용)

`vidstg.pth`에는 원래 VidSTG 학습 때 저장된 `iteration: 12610`이 그대로 들어있었는데, 체크포인트 로더(`utils/checkpoint.py`)가 전이학습 시 이 값을 안 지우고 새 학습의 시작 iteration으로 흘려보내는 버그가 있었다. 그 결과 총 iteration 수가 12,610보다 작은 학습(이번 probe처럼 2,400 iteration짜리)은 **iteration 기반 샘플러가 이미 다 끝난 것으로 착각해서 배치를 단 하나도 안 돌리고 조용히 "학습 완료"로 끝나버리는** 문제가 있었다. `_load_pretrained`에서 `iteration` 키도 같이 pop하도록 수정 후 정상 동작 확인.

## 분석 스크립트

[`scripts/lora_rank_probe.py`](scripts/lora_rank_probe.py)

```bash
PYTHONPATH=. python scripts/lora_rank_probe.py \
  --pretrained /mnt/icelab_4tb/vidstg.pth \
  --finetuned data/hcstvg2_lora_probe/checkpoints/model_final.pth \
  --out lora_rank_report.csv
```

- 분석 범위: `text_encoder.*`, `ground_encoder.*`, `ground_decoder.*` 아래의 모든 2D weight 행렬(embedding table 제외). `vis_encoder`(ResNet)와 `vid`(VidSwin)는 이번 실험에서 freeze했으므로 ΔW=0이라 애초에 분석 대상에서 제외.
- 합성 데이터(인위적으로 rank-5 perturbation을 주입한 가짜 체크포인트)로 로직 검증 완료: 주입한 rank와 `eff_rank_90` 계산값이 정확히 일치.

### 산출 컬럼 (CSV / 터미널 표)

| 컬럼 | 정의 | 의미 |
|---|---|---|
| `key` | 파라미터 이름 | 어떤 가중치인지 |
| `module` | `key`의 최상위 prefix | text_encoder / ground_encoder / ground_decoder |
| `kind` | 이름 패턴으로 분류한 레이어 종류 | 예: "decoupled k-proj", "BERT-style Wq", "self_attn.in_proj (QKV fused)" 등 |
| `lr_group` | 학습 중 어떤 LR을 받았는지 | BASE_LR(끝까지 일정) / TEXT_LR·TEMP_LR(끝으로 갈수록 0으로 decay) |
| `shape` | 행렬 크기 (d_out, d_in) | |
| `full_rank` | `min(shape)` | 이 행렬이 가질 수 있는 이론상 최대 rank |
| `fro_norm` | `‖ΔW‖_F` | 이 레이어가 학습 중 절대적으로 얼마나 많이 바뀌었는지(크기) |
| `stable_rank` | `‖ΔW‖_F² / σ₁²` | 임계값 없는 연속적 rank 지표. LoRA 논문 §7.3의 amplification factor 분석과 같은 맥락 |
| `eff_rank_90` | 누적 `σᵢ²`이 전체의 90%를 넘기는 최소 rank k | "rank-k LoRA면 ΔW의 90%를 설명한다"는 근거 값 |
| `eff_rank_90_ratio` | `eff_rank_90 / full_rank` | 행렬 크기가 다른 레이어끼리 비교 가능하게 정규화(0에 가까울수록 LoRA 적합) |
| `eff_rank_95`, `eff_rank_95_ratio` | 위와 동일, 기준만 95% | 더 엄격한 기준 |

터미널 리포트는 두 개의 요약 표도 같이 출력한다:
- **Summary by weight kind**: 같은 종류 레이어(예: RoBERTa 12개 층의 Wq 전부)를 묶어서 `eff_rank_90` / `stable_rank` / `ratio`를 평균낸 것. `ratio` 오름차순 정렬 = 위쪽일수록 LoRA 적합.
- **Summary by LR group**: BASE_LR / TEXT_LR / TEMP_LR 그룹별 평균. TEXT_LR·TEMP_LR은 스케줄상 후반부 LR이 0으로 죽기 때문에, 이 그룹의 절대값은 BASE_LR 그룹과 "공정한 비교"가 아닐 수 있음(아래 주의사항 참고).

## 결과 요약 (2026-07-20 실행분)

*(정확한 수치는 첨부하는 `lora_rank_report.csv` / 터미널 출력 참고. 아래는 그 실행 결과에 대한 해석.)*

- **가장 좋은 LoRA 후보**: decoder의 "분리형(content/pos/time)" projection들 — `sa_kpos_proj`, `ca_qpos_sine_proj`, `sa_qtime_proj` 등. 256차원인데 rank 1~10이면 변화량의 90%가 설명됨 (ratio 0.004~0.08 수준). Position/time 신호만 다루는 좁은 역할이라 업데이트도 원래 low-rank.
- **중간**: RoBERTa attention (Wq/Wk ratio ~0.22~0.23, Wv/out_proj ~0.26~0.27), ground_encoder의 spatial self-attention (ratio ~0.34~0.44).
- **나쁜 후보(=LoRA 비추천)**: ground_encoder의 **temporal** self-attention과 그 FFN (ratio 0.73~0.82, 거의 풀랭크로 재조정됨), RoBERTa FFN (intermediate/output.dense, ratio ~0.42~0.48).
- **무의미**: 출력 차원이 1~4인 작은 head(`bbox_embed` 마지막 층, `conf` 등)는 `full_rank`가 원래 작아서 ratio=1.0이 자동으로 나옴 — LoRA 적용 실익 없음, 그냥 fully-trainable로 두면 됨.

### 제안하는 초기 LoRA 배치

| Rank | 대상 |
|---|---|
| 4~8 | decoder의 `sa_*_proj` / `ca_*_proj` (content/pos/time 분리형), `self_attn.out_proj`, `cross_attn.out_proj` |
| 16~32 | RoBERTa Wq/Wk/Wv/out_proj, ground_encoder spatial self_attn |
| LoRA 미적용 (그대로 두거나 full FT) | ground_encoder temporal self-attn/FFN, RoBERTa FFN, 출력 dim 1~4 head들 |

## 주의사항 (이 결과를 그대로 믿기 전에)

1. **수렴 안 된 짧은 실험**이다 (800 샘플 × 3 epoch). 어떤 레이어가 상대적으로 더/덜 low-rank인지의 **방향성**은 신뢰할 만하지만, "정확히 rank=19가 최적"처럼 절대 숫자를 그대로 믿지는 말 것.
2. **TEXT_LR / TEMP_LR 그룹은 학습 스케줄상 후반부에 LR이 0으로 decay**된다(`engine/lr_scheduler.py`의 `multistep_with_warmup` 설계, `text_encoder_gamma`가 `curr_step → num_training_steps`일 때 선형으로 0에 수렴). 즉 RoBERTa와 `ground_decoder.time_decoder`는 학습 후반 절반가량 사실상 거의 안 움직였다는 뜻이라, BASE_LR 그룹(ground_encoder, decoder의 spatial 부분 — 끝까지 LR 유지)과 "동일한 학습 기회"로 비교한 게 아니다. RoBERTa/temporal branch를 다시 조사하려면 이 스케줄을 constant LR로 바꿔서 재실험하는 것도 고려할 만함.
3. 이번 실험은 ResNet/VidSwin을 완전히 freeze하고 돌렸기 때문에, backbone 쪽 LoRA 적합성은 이 데이터로 판단할 수 없다 (원래 LoRA 논문 범위도 attention 위주라 backbone은 제외하기로 합의했음).
