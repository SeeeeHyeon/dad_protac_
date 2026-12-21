# 데이터

## ZINC

DiffLinker의 ZINC 파일을 `data/zinc_difflinker/`에 둔다.
train, val, test 각각에 아래 네 파일이 필요하다.

```text
zinc_final_train.pt
zinc_final_train_mol.sdf
zinc_final_train_frag.sdf
zinc_final_train_link.sdf
```

`scripts/prepare_zinc.py`가 LinkerNet 전처리로 `processed/index_full.pkl`을 만든다.
기존 인덱스가 있으면 검증만 한다. Fragment mask에서 0은 linker, 1과 2는 두 fragment다.
`scripts/pretrain.py --cache-only`로 train과 val 캐시를 만든다.
경로가 바뀌면 캐시 이름도 바뀐다. 최초 생성 시 인덱스 전체를 메모리에 올린다.

ZINC 생성 평가에는 LinkerNet의 `utils/train_linker_smiles.pkl`과
`utils/fpscores.pkl.gz`도 필요하다.

## PROTAC-DB

[CRBN/VHL 분자 필터링, 분할 및 conformer 생성](protacdb/README.md)을 참고한다.
프로젝트 루트 기준 입력 파일은 `../protacdb/results/protacdb_raw_components_CRBN_VHL.csv`다.
