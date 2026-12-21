# DAD-PROTAC

ZINC에서 두 fragment를 고정하고 linker의 좌표, 원자 타입, 결합을 생성한다.
PROTAC-DB 실험에서는 사전학습 모델을 고정하고 Classifier W와 보정 모델 ψ를 학습한다.

## 데이터와 체크포인트

[Google Drive에서 다운로드](https://drive.google.com/drive/folders/19n2XV6iAu7dliUfehGobU1E0IbZWK9vr?usp=sharing)

샘플링만 실행할 때는 해당 ZIP 하나를 프로젝트 루트에 풀면 된다. 각 ZIP에 입력 데이터와 가중치가 들어 있다.

| 목적 | Drive 파일 |
|---|---|
| ZINC 생성 및 평가 | `sampling/zinc_sampling.zip` |
| PROTAC 생성 및 평가 | `sampling/protac_sampling.zip` |
| 전처리된 데이터로 학습 | `zinc/zinc_processed.zip`, `protacdb/protacdb_processed.zip` |
| 원본부터 전처리 | `zinc/zinc_raw.zip`, `protacdb/protacdb_source.zip` |
| ZINC EGNN, Classifier W, 보정 모델 ψ 가중치 | `checkpoints/best_models.zip` |
| 실험 지표와 그림 | `results/results.zip` |

## 실험 결과

| 실험 | 조건 | 결과 |
|---|---|---|
| [ZINC 사전학습](results/zinc_pretrain_001/loss.png) | 50 epochs, batch 256 | [Validation loss](results/zinc_pretrain_001/val_metrics.csv) |
| [ZINC 생성](results/zinc_sampling_001/summary.csv) | Test 400 × 250 | Valid 7.74%, Unique 67.13%, Novel 24.82%, Rec 33.0% |
| [PROTAC 생성](results/protac_sampling_001/summary.csv) | Validation 40 × 50, 조건별 | 예측 결합 기준 Valid 0.40% (기본), 0.55% (λ=0.05) |
| [좌표 분포](results/xyz_ablation_001/comparison.png) | ZINC validation 40 × 50 | [Timestep별 반경](results/xyz_ablation_001/trajectory.csv) |
| [Timestep-dependent skip](results/timestep_skip_001/summary.csv) | ZINC 10,000개, 3,000 steps | [역확산 좌표 분포](results/timestep_skip_001/trajectory.csv) |

ZINC 생성은 정답 linker 길이와 고정된 fragment 자세를 사용했다. PROTAC 결과에서
`predicted`는 모델이 예측한 결합, `openbabel`은 좌표로부터 추정한 결합을 사용한다.
Skip 실험은 좌표 분포까지 평가했다.

## 디렉토리

```text
dad/         모델, 확산, 학습, 평가
configs/     실험별 YAML 설정
scripts/     데이터 전처리와 실행 스크립트
notebooks/   데이터 확인, 학습 로그, 분자별 예측 분석
data/        ZINC와 PROTAC-DB 입력
results/     기존 실험의 지표와 그림
runs/        실행 시 생성되는 로그, 체크포인트, 샘플
```

## 환경

Python 3.8과 PyTorch 1.13.1 환경에서 실행했다. CUDA 버전에 맞게 PyTorch와
PyG 확장을 설치한 뒤 `pip install -r requirements.txt`를 실행한다.
[LinkerNet](https://github.com/guanjq/LinkerNet/tree/280759c16ccecece0d81ab9cebe3f44041b80e51)의
인코더와 전처리 코드를 가져온다. 두 저장소를 같은 상위 폴더에 두거나
`LINKERNET_ROOT`에 LinkerNet 경로를 지정한다.

## 샘플링과 평가

해당 샘플링 ZIP을 푼 뒤 프로젝트 루트에서 아래 명령 중 한 묶음을 실행한다.

```bash
# ZINC
python prepare_zinc_sampling.py
python scripts/sample.py
python scripts/evaluate.py

# PROTAC
python scripts/sample_protac.py
python scripts/evaluate_protac.py
```

## 학습

전처리된 ZIP 두 개를 프로젝트 루트에 풀었다면 ZINC는 `--cache-only`부터,
PROTAC은 `train_classifier.py`부터 실행한다. 처음부터 학습할 때는 기존 가중치가 필요 없다.

원본부터 시작할 때는 [데이터 준비](data/README.md)를 참고한다.
`protacdb_source.zip`은 저장소의 상위 폴더에, `zinc_raw.zip`은 프로젝트 루트에 푼다.

```bash
# ZINC
python scripts/prepare_zinc.py
python scripts/pretrain.py --cache-only
python -m torch.distributed.run --standalone --nproc_per_node=2 scripts/pretrain.py

# PROTAC-DB
python scripts/prepare_protacdb.py
python scripts/generate_conformers.py
python scripts/train_classifier.py
python scripts/train_psi.py --config configs/psi_log.yaml
```

GPU 한 장에서는 `python scripts/pretrain.py`를 사용한다. ZINC 학습과 샘플링을
재개할 때는 각각 기존 명령에 `--resume`을 붙인다.
