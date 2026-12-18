# 서로 다른 망막 파운데이션 모델의 상대 깊이를 맞춘 다층 지식 증류

**Yohan Ban · Soochahn Lee** · 국민대학교

[English](../README.md) · [학습 환경과 데이터 준비](training.md) · [벤치마크별 결과](results.md) · [실험 설정](../recipes.py)

RET-CLIP, RETFound, UrFound가 안저 영상에서 추출한 특징을 하나의 ViT-B/14에 전달합니다. 세 모델의 마지막 층과 중간층 7개를 합친 10개 타깃을 학생 모델의 상대 깊이가 비슷한 블록에 배정합니다.

![논문 그림 1. 마지막 층만 사용하는 방법과 깊이를 맞춘 방법의 비교](figures/fig1-strategies.png)

## 어떤 차이가 있었나

8개 데이터셋에서 선형 평가 평균 AUROC는 **0.9090**으로, 마지막 층만 사용한 기준 모델보다 **1.96%p** 높았습니다. 전체 미세조정에서는 두 모델의 차이가 시드 간 변동 범위 안에 있었습니다.

| 모델 | 선형 평가 | 전체 미세조정 |
|:---|---:|---:|
| RET-CLIP | 0.8761 | 0.8599 |
| RETFound | 0.8462 | 0.8415 |
| UrFound | 0.8918 | 0.9027 |
| 마지막 층만 사용 | 0.8894 | 0.9155 |
| **깊이 정렬 + 공동 학습** | **0.9090** | **0.9169** |

학생 모델에서 어느 층에 손실을 연결하는지가 핵심입니다. 같은 10개 타깃과 학습률을 유지한 채 모든 손실을 마지막 블록에 연결하면 0.8909, 깊이를 맞춰 분산하면 0.9090이었습니다. [그림 3과 데이터셋별 평가 결과](results.md)에서 중간층 선정 근거를 확인할 수 있습니다.

## 구현 원리

![논문 그림 2. 10개 타깃과 학생 블록의 연결](figures/fig2-method.png)

예를 들어 24층 RETFound의 17층은 12층 학생의 8.5층에 해당해 9번 블록에 연결됩니다. 이 블록은 RET-CLIP의 9층에서도 학습합니다. 두 타깃은 서로 다른 projector를 사용합니다.

[학생 모델](../model/dune.py)은 한 번의 순전파에서 7·9·10·11번 블록 출력을 hook으로 저장하고 12번 블록의 출력은 직접 사용합니다. 각 타깃은 클래스 토큰과 패치 토큰 각각에 대해 코사인 거리와 Smooth L1 손실을 같은 비율로 계산합니다. 추론에는 학생 인코더만 필요합니다.

## 실행

[설치 및 체크포인트 안내](training.md)에 따라 세 모델의 가중치와 `image_path` 열이 있는 CSV를 준비하세요. 마지막 5,000행이 검증용입니다. 데이터가 작다면 `FUNDUS_NVAL`을 전체 행 수보다 작은 양의 정수로 설정하세요.

```bash
python recipes.py joint
python -m unittest discover -s tests -v
export FUNDUS_CSV="$PWD/datasets/fundus.csv"
export TEACHER_DIR="$PWD/checkpoints"
CUDA_VISIBLE_DEVICES=0 python main_dune.py --recipe joint
python extract_features.py runs/joint/checkpoint.pth example.jpg --output features.npy
```

| 기존 실험명 | 배포본의 `--recipe` | 차이점 |
|:---|:---|:---|
| `notdrop` | `joint` | 논문의 제안 방법. 10개 타깃을 모두 학습 |
| `notdrop_nomap` | `unaligned` | 10개 타깃을 모두 마지막 블록에 연결 |
| `depth_ratio` | `global-drop` | 전체 타깃 중 손실이 가장 큰 타깃을 유지하고 나머지는 각각 50% 확률로 제외 |
| `layergroup_tdrop` | `grouped-drop` | 같은 학생 블록에 연결된 타깃끼리 위 규칙 적용 |

위 성능 수치는 논문에 보고한 결과입니다. 학습된 학생 모델의 가중치와 별도의 다운스트림 평가 코드는 배포본에서 제외했습니다.

## 감사의 글 및 라이선스

### 연구 지원 및 의료 데이터 비공개

본 연구는 **분당서울대학교병원(Seoul National University Bundang Hospital, SNUBH)**의 지원을 받아 수행했습니다. 학생 모델의 지식 증류에 필요한 안저 영상을 제공해 주신 분당서울대학교병원에 감사드립니다. 환자 개인정보 보호와 의료 데이터 보안을 위해 연구에 사용한 임상 데이터셋과 영상 경로 목록은 공개하지 않습니다.

본 연구는 정부(과학기술정보통신부)의 재원으로 한국연구재단의 지원을 받았습니다(과제번호 RS-2026-25522067).

### 사전학습된 교사 모델

사전학습 가중치를 제공한 세 연구팀에 감사드립니다. 본 연구에서는 세 인코더의 가중치를 고정하고 중간층 7개와 최종층 3개의 특징을 학생 모델의 학습에 사용했습니다.

| 교사 모델 및 공식 코드 | 사용한 모델 | 사전학습 방식 | 원 논문 |
|:---|:---|:---|:---|
| [RET-CLIP](https://github.com/sStonemason/RET-CLIP) | ViT-B/16 | 망막 영상과 임상 판독문을 이용한 대조 학습 | [Du et al., MICCAI 2024](https://papers.miccai.org/miccai-2024/652-Paper1812.html) |
| [RETFound](https://github.com/rmaphoh/RETFound) | ViT-L/14, MEH | DINOv2 기반 자기 증류 | [Zhou et al., Nature Communications 2026](https://www.nature.com/articles/s41467-026-70077-z) |
| [UrFound](https://github.com/yukkai/UrFound) | ViT-B/16, 멀티모달 | 지식 기반 마스킹 모델링 | [Yu et al., MICCAI 2024](https://papers.miccai.org/miccai-2024/825-Paper1942.html) |

이 저장소에서는 교사 모델의 가중치를 재배포하지 않습니다. [체크포인트 안내](training.md#teacher-checkpoints)에서 필요한 파일을 확인하고 각 프로젝트의 이용 조건에 따라 가중치를 받으세요.

### 코드 출처 및 라이선스

학생 인코더, Transformer projector와 학습 코드는 Sariyildiz 등이 공개한 [DUNE](https://github.com/naver/dune)(CVPR 2025)을 바탕으로 구현했습니다. [DUNE 원본 고지문](../ACKNOWLEDGEMENTS.txt)에 열거된 데이터셋은 DUNE 프로젝트에 관한 기록입니다. 본 연구에서는 해당 데이터셋을 학생 모델의 학습이나 평가에 사용하지 않았습니다.

DUNE에서 파생된 코드에는 [NAVER의 비상업적 사용 조건](../LICENSE)이 적용됩니다. Meta의 Apache 2.0 고지가 있는 파일에는 [Apache 2.0 라이선스](../licenses/Apache-2.0.txt)가 적용됩니다.
