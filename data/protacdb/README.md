# PROTAC-DB CRBN/VHL 2D 데이터

```text
protacdb/
├── README.md            # 파일 구성과 전처리 기준
├── molecules.csv        # 고유 분자 9,810개와 대표 fragment mask
├── train.csv            # 학습용 분자 7,848개
├── val.csv              # 검증용 분자 981개
├── test.csv             # 평가용 분자 981개
├── excluded.csv         # 제외된 고유 분자 415개와 제외 사유
├── repairs.csv          # [R1], [R2] 표기를 복구한 분자 13개
├── multiple_masks.csv   # 분할 방법이 여러 개인 분자 19개의 mask와 대표 선택 여부
└── summary.json         # 원본 파일 해시, 분할 시드, 전처리 통계
```

## 전처리와 데이터 사용법

원본은 프로젝트 기준 `../protacdb/results/protacdb_raw_components_CRBN_VHL.csv`이다.
프로젝트 루트에서 `python scripts/prepare_protacdb.py`를 실행하면 이 폴더의 CSV와 JSON을 다시 작성한다.

- molecules.csv에는 고유 분자별 대표 분해와 split이 있다. train.csv, val.csv, test.csv는 그 부분집합이다.
- fragment_mask는 문자열로 읽는다. pandas에서는 dtype={"fragment_mask": str}을 지정한다. 원자 순서는 RDKit MolFromSmiles(smiles) 기준이며 canonical 열로 읽으면 순서가 달라질 수 있다. 0은 linker, 1은 warhead, 2는 E3 ligand다.
- source_row는 원본 헤더를 1행으로 센 레코드 번호다. match가 stereo인 경우 원본의 입체화학을 유지한다.
- multiple_masks.csv에 복수 매핑 19개 분자의 모든 검증된 mask를 보존한다. selected=1은 구성 요소 ID 수, 입체화학 일치 순으로 선택한 대표다.
- repairs.csv에는 복구한 13개, excluded.csv에는 제외한 고유 분자 415개가 있다.
- 동일한 입체화학 제거 후 전체 구조 또는 Warhead 구조(부착점 포함), 동일한 대표 Warhead ID를 그룹으로 묶는다. 대체 mask도 분할에 반영한다. seed 2023으로 그룹 순서를 500번 섞어 80/10/10과 VHL 비율에 가까운 분할을 선택했다. 이는 프로젝트용 분할이다.
- summary.json에 입력 해시, 버전과 통계를 기록했다. 3D conformer는 포함하지 않는다.

## 3D 기준 구조 생성

프로젝트 루트의 targetdiff 환경에서 처음 실행할 때는 `python -u scripts/generate_conformers.py`를 사용한다.
중단한 작업은 같은 명령에 `--resume`을 붙여 재개한다. 입력 CSV, 분자 생성 설정, RDKit 버전이 같아야 한다. 작업자 수와 스레드 수는 재개 시 변경할 수 있다.

`configs/conformer_protac.yaml`의 기본값은 LinkerNet의 PROTAC 전처리를 따른다.
RDKit 기본 임베딩으로 분자당 최대 20개를 시도하고 seed 1, MMFF94 최대 1,000회 반복을 적용한다.
수렴한 구조 중 에너지가 가장 낮은 1개를 저장한다. 기본값은 작업자 8개와 작업자당 RDKit 스레드 8개다. LinkerNet의 스레드 자동 설정을 대체하기 위해 임베딩과 MMFF94를 직접 호출한다. 완료 순서대로 부모 프로세스가 SQLite에 기록하고 최종 파일은 mol_id 순서로 내보낸다.

실행 시 생성되는 파일은 다음과 같다.

```text
conformers/
├── train.sdf          # 성공한 학습용 구조
├── val.sdf            # 성공한 검증용 구조
├── test.sdf           # 성공한 평가용 구조
├── progress.sqlite    # 분자 처리 직후 기록하는 재개용 데이터
├── status.csv         # 처리한 분자의 mol_id, split, 성공 여부, 실패 사유
├── summary.json       # 설정, 입력 해시, 진행 상태, 분할별 성공 및 실패 수
└── .lock              # 같은 폴더에 대한 동시 실행 방지
```

SDF와 보고서는 정상 종료 또는 Ctrl+C 처리 시 내보낸다. 강제 종료 후에도 SQLite에 저장된 결과부터 재개할 수 있다.
실패로 기록한 분자도 처리 완료로 간주하며 자동 재시도하지 않는다. 원본 CSV와 SDF는 mol_id로 연결한다.
