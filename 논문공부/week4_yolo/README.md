# 4주차 — YOLO (v1 → YOLO26) 와 화재 감지

> **학습용 재현 코드입니다.** 발표 데모(공장 실내 화재 감지)의 **학습 데이터·가중치가 저장소에 없어** 그대로 재현하지 못했습니다. 아래 코드는 파이프라인(후보 검출 → 추론 → 결과 저장)이 동작하는지만 합성 프레임으로 확인하며, **합성 데이터 결과는 성능 주장이 아닙니다.** 라벨 있는 평가셋이 없어 mAP·정확도는 `Not evaluated`입니다.
> 출처 태그: `[출처: 슬라이드 …p.N]`의 p.N은 슬라이드에 인쇄된 쪽번호, `[AI 보강 — 원문 확인]`은 슬라이드에 없는 내용입니다.

## 1. 논문 정보

슬라이드는 챕터로 v1, v2, v3, v4, v5, v8, v10, v12, YOLO26의 아홉 버전을 다루고, v6·v7·v9·YOLO11·v13은 별도 챕터 없이 필요한 곳에서만 언급합니다. [출처: 슬라이드 팀피지컬_권준_YOLO_261204_RealLast.pptx p.1–p.2, p.21]

| 버전 | 연도·주체 | 링크(슬라이드 기재) |
|---|---|---|
| YOLOv1 | 2015, Redmon 외 — You Only Look Once: Unified, Real-Time Object Detection | [arXiv 1506.02640](https://arxiv.org/abs/1506.02640) |
| YOLOv2 | 2016, Redmon·Farhadi — YOLO9000: Better, Faster, Stronger | [arXiv 1612.08242](https://arxiv.org/abs/1612.08242) |
| YOLOv3 | 2018, Redmon·Farhadi — YOLOv3: An Incremental Improvement | [arXiv 1804.02767](https://arxiv.org/abs/1804.02767) |
| YOLOv4 | 2020, Bochkovskiy 외 — YOLOv4: Optimal Speed and Accuracy of Object Detection | [arXiv 2004.10934](https://arxiv.org/abs/2004.10934) |
| YOLOv5 | 2020, Ultralytics (논문 없음, 코드 공개) | 슬라이드: ultralytics/yolov5 코드 |
| YOLOv8 | 2023, Ultralytics (논문 없음) | 슬라이드: Ultralytics 문서·코드 |
| YOLOv10 | 2024, Wang 외 (칭화대) — YOLOv10: Real-Time End-to-End Object Detection | [arXiv 2405.14458](https://arxiv.org/abs/2405.14458) |
| YOLOv12 | 2025, Tian·Ye·Doermann — YOLOv12: Attention-Centric Real-Time Object Detectors | [arXiv 2502.12524](https://arxiv.org/abs/2502.12524) |
| YOLO26 | 2026, Ultralytics (Jocher 외) — Ultralytics YOLO26: Unified Real-Time End-to-End Vision Models | [arXiv 2606.03748](https://arxiv.org/abs/2606.03748) |

[출처: 슬라이드 팀피지컬_권준_YOLO_261204_RealLast.pptx p.2] · 논문 제목·저자 전체 표기 및 링크 접속(HTTP 200): [AI 보강 — 원문 확인 (arXiv 메타데이터)]

## 2. 발표 요약 — YOLO v1 ~ YOLO26 버전별 표 (슬라이드 기준)

| 버전 | 핵심 변화 | 구조(백본·넥·헤드/출력) | 의미 | 근거 |
|---|---|---|---|---|
| v1 (2015) | 검출을 하나의 회귀 문제로 (1-stage). S×S 그리드, 셀마다 박스 B=2 + 클래스 한 세트 | conv 24 + FC 2, 448 입력 → 7×7×30(=7×7×(2·5+20)=1,470). Loss는 5개 항의 sum-squared error (λcoord 5, λnoobj 0.5) | R-CNN 계열 다단계를 CNN 한 번으로. VOC07 63.4 mAP·45 FPS, 위치 오류가 주된 한계 | p.3–p.7 |
| v2 (2016) | anchor 도입(k-means, 거리 1−IoU, k=5), FC 제거, batch norm, passthrough, multi-scale 학습 | Darknet-19(conv 19 + pool 5), 13×13×125 = anchor 5×(4+1+20). 디코딩 `σ(t)+c`, `p·e^t` | anchor 대비 offset 예측으로 학습 안정화. VOC07 78.6 mAP·40 FPS(544) | p.8–p.9, p.20 |
| v3 (2018) | 3스케일 예측(13·26·52), softmax → 독립 sigmoid(multi-label), Darknet-53(residual) | FPN(concat), 3×S×S×255(=3×(4+1+80)), 박스 10,647개. 좌표 SSE + objectness·class BCE | 작은 물체 개선(COCO 소형 AP 5.0→18.3). COCO AP 33.0 | p.10–p.13, p.20 |
| v4 (2020) | CSPDarknet53 + Mish, SPP + PAN, CIoU loss, Mosaic, grid sensitivity 보정(`1.2σ−0.1`), IoU>0.213 anchor 다중 배정 | v3 헤드 3×S×S×255 | Bag of Freebies/Specials 정리. COCO AP 43.5·62 FPS(V100, 608) | p.14–p.16, p.20 |
| v5 (2020) | Ultralytics PyTorch 구현. 중심 `2σ−0.5`, 크기 `(2σ)²`(anchor의 0~4배), 크기비율<4 + 이웃 셀 2개 배정(정답당 예측 12개), objectness 목표=IoU | C3 · SPPF · SiLU, PAN 넥, 640→80·40·20 | e^t의 상한 없음 문제 해결. COCO 37.4(s)·약 156 FPS(V100) | p.17–p.20 |
| v8 (2023) | anchor-free, decoupled 헤드, DFL(16칸 분포), TAL 배정(`t=s^0.5·IoU^6`, 상위 10개), objectness 제거 | C2f · SPPF · PAN, 점마다 144ch(box 64 + cls 80), 추론 84×8400. loss cls BCE 0.5·CIoU 7.5·DFL 1.5 | 이후 Ultralytics 계열의 기본 틀. s 44.9 mAP | p.22–p.23, p.21 |
| v10 (2024) | NMS-free: dual assignment (one-to-many로 학습 + one-to-one 헤드로 추론), consistent matching metric | 백본·넥 공유 + 헤드 2개. 효율(depthwise 분류 헤드, CIB)·정확도(7×7 large-kernel, PSA) 설계 | 처음으로 NMS 없는 실시간 검출. S 46.3 mAP | p.24–p.25, p.21 |
| v12 (2025) | 백본 P4·P5에 Area Attention(A2C2f, ABlock), R-ELAN | P4는 4개 area로 계산 1/4, 위치는 7×7 depthwise conv, 넥·헤드는 YOLO11 계열 | 실시간 YOLO에 attention. S 48.0 mAP | p.26, p.21 |
| YOLO26 (2026) | DFL 제거 + NMS-free(one-to-one 기본), STAL·ProgLoss·MuSGD | 점마다 84ch(box 4 + cls 80), 8400칸 → 상위 300 → 300×6, loss CIoU 7.5 + L1 1.5 + BCE 0.5 | 엣지·CPU 배포 단순화. s 47.8 mAP(NMS-free) | p.27, p.21 |

그 밖에 슬라이드는 v6·v7(re-parameterization, v6부터 anchor-free decoupled head), v9(GELAN·PGI), YOLO11(C3k2·C2PSA), v13(HyperACE·FullPAD)을 한 단락으로만 언급합니다. [출처: 슬라이드 팀피지컬_권준_YOLO_261204_RealLast.pptx p.21]
출력 텐서의 흐름: 7×7×30 → 13×13×125 → 3장×255 → 144×8400 → 84×8400 → 300×6. 사람이 정한 규칙과 후처리를 학습 안으로 옮기는 방향입니다. [출처: 슬라이드 팀피지컬_권준_YOLO_261204_RealLast.pptx p.27]
성능 수치의 GPU·입력 크기가 서로 달라 FPS·mAP는 직접 비교할 수 없다고 슬라이드가 명시합니다. [출처: 슬라이드 팀피지컬_권준_YOLO_261204_RealLast.pptx p.20–p.21]

## 3. 핵심 개념·수식

- IoU·NMS: NMS는 점수순 정렬 → 1등 유지 → IoU>임계값 박스 삭제 → 반복. 임계값이 낮으면 붙은 두 물체 중 하나가 지워지고 높으면 중복이 남습니다. [출처: 슬라이드 팀피지컬_권준_YOLO_261204_RealLast.pptx p.24]
- v1 confidence = `Pr(Object) × IoU(pred, truth)`, 테스트 점수 = class prob × confidence. [출처: 슬라이드 팀피지컬_권준_YOLO_261204_RealLast.pptx p.4, p.6]
- CIoU: `L = 1 − IoU + ρ²(b,b̂)/c² + α·v`. [출처: 슬라이드 팀피지컬_권준_YOLO_261204_RealLast.pptx p.16]
- TAL: `t = s^0.5 × IoU^6`. [출처: 슬라이드 팀피지컬_권준_YOLO_261204_RealLast.pptx p.22–p.23]

## 4. 발표 데모 (화재 감지) — 슬라이드가 보여준 것

D-Fire로 학습한 yolo26s를 공장 실내 데이터(0: smoke, 1: fire)로 8 epoch 파인튜닝했습니다(`freeze=10`, SGD, `lr0=0.0005`, warmup 0). conf 0.25에서 프레스 양쪽 불꽃 두 곳(fire 0.49·0.54)을 잡았고, 다른 프레임은 conf를 0.1로 낮춰야 smoke 0.12, fire 0.16~0.40이 나와 솟는 연기·먼 불꽃은 아직 약하다고 했습니다. [출처: 슬라이드 팀피지컬_권준_YOLO_261204_RealLast.pptx p.28]

## 5. 실습 코드 설명

| 파일 | 내용 | 근거 |
|---|---|---|
| `code/synth_frames.py` | 파이프라인 검증용 **합성 프레임 생성기**. 불꽃 유사 영역(주황~노랑 타원, 프레임마다 위치·크기 변동)이 있는 시퀀스와 없는 시퀀스(회색 배경 + 정적인 붉은 박스 distractor) 각 12장, 프레임별 라벨 JSON | 데모 상황(공장 실내 화재) [출처: 슬라이드 팀피지컬_권준_YOLO_261204_RealLast.pptx p.28] |
| `code/hsv_fire_baseline.py` | (a) 베이스라인: HSV 색상 범위 마스크 + 최소 면적 + 연속 프레임 마스크 변화(깜빡임 점수)로 화재 **후보** 검출, 프레임별 CSV·주석 이미지 저장 | — (구현 설계: 색상+시간 변화 기반 베이스라인) |
| `code/yolo_infer.py` | (b) ultralytics YOLO 추론. `--weights`로 화재 학습 가중치를 받고 `boxes.xyxy`/`cls`/`conf`를 로그에 남김. 클래스명에 `fire`·`smoke`가 없으면 경고(COCO 사전학습 가중치에는 fire 클래스가 없음) | 추론 출력 형식·conf 임계값 [출처: 슬라이드 팀피지컬_권준_YOLO_261204_RealLast.pptx p.28] |
| `code/find_local_captures.py` | 로컬 `Desktop`·`Documents`·`Downloads`·`work`에서 이름에 fire/factory/화재/공장/unity가 든 이미지·영상의 **경로만 읽기 전용으로** 나열(내용 열람·복사 없음) | — (유니티 캡처 탐색) |

COCO 사전학습 가중치(`yolo26n.pt`)의 80개 클래스에는 fire/smoke가 없습니다. 슬라이드의 데모는 D-Fire로 학습한 yolo26s를 공장 실내 데이터로 파인튜닝한 가중치를 썼으며 그 가중치·데이터는 이 저장소에 없습니다. [출처: 슬라이드 팀피지컬_권준_YOLO_261204_RealLast.pptx p.28, logs\yolo_infer.log]

## 6. 실행 방법 (Windows, cmd)

```bat
:: 저장소 루트에서
conda create -n paper-study python=3.12 -y
conda activate paper-study
pip install -r 논문공부\requirements.txt

cd 논문공부\week4_yolo\code
set PYTHONUTF8=1
python synth_frames.py --n 12 --seed 42 > ..\logs\synth_frames.log 2>&1
python hsv_fire_baseline.py --input ..\data_synth\flame > ..\logs\hsv_fire_baseline_flame.log 2>&1
python hsv_fire_baseline.py --input ..\data_synth\no_flame > ..\logs\hsv_fire_baseline_no_flame.log 2>&1
:: 파이프라인 확인용 COCO 소형 가중치(최초 실행 시 자동 다운로드, 저장소 미포함). 화재 가중치는 --weights 로 직접 지정
python yolo_infer.py --source ..\data_synth\flame > ..\logs\yolo_infer.log 2>&1
python find_local_captures.py > ..\logs\find_local_captures.log 2>&1
```

각 스크립트는 `--help`를 지원합니다. [출처: Reviewer 재현 — 새 venv에서 `--help` 실행 확인] 합성 이미지(`week4_yolo\data_synth\`)는 `.gitignore`로 제외되어 위 명령으로 다시 생성합니다.
## 7. 실행 결과 (logs 기준)

환경: Python 3.12, PyTorch 2.6.0+cu124, NVIDIA GeForce RTX 3060, ultralytics 8.4.227, seed 42. [출처: logs\yolo_infer.log]

| 스크립트 | 결과(로그 실제 값) | 종료코드 |
|---|---|---|
| `synth_frames.py` | 합성 24장 생성(flame 12, no_flame 12) [출처: logs\synth_frames.log] | 0 |
| `hsv_fire_baseline.py` (flame) | 12프레임 중 후보 11개. 후보가 아닌 1프레임은 `frame_000`(깜빡임 점수 0.000)입니다. 주석 이미지 6장 [출처: logs\hsv_fire_baseline_flame.log, logs\flame_detections.csv] | 0 |
| `hsv_fire_baseline.py` (no_flame) | 12프레임 중 후보 0개 [출처: logs\hsv_fire_baseline_no_flame.log] | 0 |
| `yolo_infer.py` (`yolo26n.pt`, COCO) | 합성 flame 12장 처리, 검출 박스 0개, `WARNING: … COCO pretrained weights have no fire class` [출처: logs\yolo_infer.log] | 0 |
| `find_local_captures.py` | 조건에 맞는 로컬 이미지·영상 경로 0개 (Documents의 접근 거부 링크 폴더 3곳은 건너뜀) [출처: logs\find_local_captures.log] | 0 |

- 위 숫자는 **직접 만든 합성 프레임에서 파이프라인이 동작함**을 보인 것일 뿐 화재 검출 성능이 아닙니다. 합성 데이터라 결과가 설계에 따라 정해져 있습니다. [출처: logs\hsv_fire_baseline_flame.log]
- 라벨이 있는 실제 평가셋이 없어 mAP·정확도는 **`Not evaluated (no labeled real dataset)`** 입니다. [출처: logs\hsv_fire_baseline_flame.log]
- YOLO 추론의 박스 0개는 COCO 가중치에 fire 클래스가 없기 때문이며 화재 모델 성능 평가가 아닙니다. [출처: logs\yolo_infer.log]

## 8. 한계 / 미검증

- 유니티 공장 장면 캡처/영상과 슬라이드의 파인튜닝 가중치(D-Fire → 공장 실내)는 로컬에서 찾지 못해 발표 데모(conf 0.25에서 fire 0.49·0.54 등)는 **재현하지 못했습니다** → `Not verified`. [출처: 슬라이드 팀피지컬_권준_YOLO_261204_RealLast.pptx p.28, logs\local_captures.txt]
- 슬라이드의 성능 수치(COCO mAP, FPS 등)는 각 논문·문서의 보고값이며 이 코드로 재현하지 않았습니다. GPU·입력 크기가 달라 FPS는 직접 비교할 수 없습니다. [출처: 슬라이드 팀피지컬_권준_YOLO_261204_RealLast.pptx p.20–p.21]
- HSV 베이스라인은 색상·깜빡임 휴리스틱이라 조명·붉은 물체·반사에 취약할 수 있으나 실제 영상으로는 검증하지 않았습니다. [AI 보강 — 원문 확인: 휴리스틱의 일반적 한계, 실제 데이터 미검증]

## 9. 출처

- 발표 슬라이드: 팀피지컬_권준_YOLO_261204_RealLast.pptx (본인 최종 발표자료; 원본·슬라이드 이미지는 저장소에 올리지 않음. 첫 페이지에 발표자 목록 포함)
- arXiv: 1506.02640, 1612.08242, 1804.02767, 2004.10934, 2405.14458, 2502.12524, 2606.03748 (링크 접속 확인, HTTP 200)
- 실행 결과: `logs\` 아래 로그·CSV·주석 이미지
