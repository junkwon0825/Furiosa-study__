# 논문공부 — 퓨리오사 팀 피지컬 논문 스터디 (1~4주차) 정리 + 학습용 재현 코드

> 이 폴더는 **본인이 발표한** 4주차 논문 스터디(1주차 R-CNN 계열, 2주차 Transformer, 3주차 CoT/ReAct/Reflexion, 4주차 YOLO)를 정리한 학습 기록입니다.
> 각 주차의 코드는 **학습용 재현 코드**이며, 논문 성능을 재현하거나 새 성능을 주장하지 않습니다. 모든 문단은 출처 태그(`[출처: 슬라이드 …p.N]`, `[출처: logs\…]`, `[AI 보강 — 원문 확인]`)를 달았고, 실행하지 않았거나 확인하지 못한 것은 `Not verified` / `Not evaluated` / `Not run`으로 표기했습니다.

## 학습 흐름

객체 검출의 2-stage 계열(R-CNN → Mask R-CNN)로 시작해 → 어텐션만으로 시퀀스를 처리하는 Transformer → 이를 LLM 에이전트의 추론·행동·반성 루프(CoT → ReAct → Reflexion)로 확장하고 → 다시 실시간 1-stage 검출(YOLO v1 → YOLO26)과 화재 감지 응용으로 마무리하는 흐름입니다. [출처: 슬라이드 팀피지컬_MaskRCNN_발표자료.pptx p.2, 팀피지컬_권준_261119.pptx p.7, 팀피지컬_권준_React_261125.pptx p.20, 팀피지컬_권준_YOLO_261204_RealLast.pptx p.2]

## 주차 표

| 주차 | 논문 | 발표(슬라이드 기준) | 실습 코드 | 검증 상태 |
|---|---|---|---|---|
| [1주차](week1_rcnn/README.md) | R-CNN [1311.2524](https://arxiv.org/abs/1311.2524) · Fast R-CNN [1504.08083](https://arxiv.org/abs/1504.08083) · Faster R-CNN [1506.01497](https://arxiv.org/abs/1506.01497) · Mask R-CNN [1703.06870](https://arxiv.org/abs/1703.06870) | 후보 영역(Selective Search→RPN), RoI Pooling→RoI Align, Mask Branch, 파인튜닝 데모 | IoU/NMS, RoI Pool vs Align, COCO Mask R-CNN 추론, 6클래스 헤드 교체 smoke test | 코드 4/4 실행 성공, 새 venv에서 Reviewer 재현 일치. 얼굴 식별 데모는 슬라이드에 없어 미구현. 80 epoch 파인튜닝·mAP: `Not evaluated` |
| [2주차](week2_transformer/README.md) | Attention Is All You Need [1706.03762](https://arxiv.org/abs/1706.03762) | Seq2Seq→Attention→Transformer, QKV, 마스크, 멀티헤드, 위치 인코딩 | PyTorch 처음부터 구현 + pytest 8개 + copy/reverse 장난감 학습 | pytest 8 passed. copy/reverse 장난감 과제 held-out 정확도 1.0(seed 42 단일 실행, 새 venv 재실행에서 학습 곡선 동일). 슬라이드의 복권 데모: `Not verified` |
| [3주차](week3_react/README.md) | CoT [2201.11903](https://arxiv.org/abs/2201.11903) · ReAct [2210.03629](https://arxiv.org/abs/2210.03629) · Reflexion [2303.11366](https://arxiv.org/abs/2303.11366) | Reasoning→Grounded Acting→Feedback Memory, 리만 가설 ReAct 실습 | 결정적 mock으로 4가지 방식 루프 비교(+선택 Ollama) | mock 트레이스 8종 새 환경에서 바이트 단위 재현, pytest 5 passed. Ollama는 1회 기록(비결정적). 리만 가설 최신 진전: `Not verified` |
| [4주차](week4_yolo/README.md) | YOLOv1 [1506.02640](https://arxiv.org/abs/1506.02640) ~ YOLO26 [2606.03748](https://arxiv.org/abs/2606.03748) (v1·v2·v3·v4·v5·v8·v10·v12·YOLO26) | 버전별 구조·출력 텐서·loss·배정 변천, 공장 실내 화재 파인튜닝 데모 | HSV+깜빡임 베이스라인, ultralytics 추론 스크립트, 합성 프레임 생성기 | 합성 프레임 파이프라인(HSV 후보 11/0, CSV 일치) 재현. 화재 파인튜닝 가중치·유니티 데이터 없음 → 발표 데모 `Not verified`, mAP `Not evaluated` |

## 실행 환경

- Windows, Python 3.12, NVIDIA RTX 3060 12GB (CUDA 12.4 빌드 PyTorch로 검증)
- 설치: `pip install -r requirements.txt` (conda 환경 이름은 `paper-study` 권장)
- 각 주차 폴더의 `README.md`에 Windows(cmd) 실행 명령과 `logs\` 로그 설명이 있습니다.

## 폴더 구조

```
논문공부/
  README.md            # 이 문서
  requirements.txt     # 버전 고정 최소 의존성
  week1_rcnn/  README.md  code/  logs/
  week2_transformer/ ...
  week3_react/ ...
  week4_yolo/ ...
```

## 데이터·개인정보 정책

- 논문 원문 PDF, 발표 슬라이드 원본·이미지, 모델 가중치, 데이터셋, 팀원 얼굴·이름·임베딩은 저장소에 올리지 않았습니다. 슬라이드는 첫 페이지에 발표자 목록이 있어 업로드하지 않았습니다. 논문은 링크만 제공합니다.
- 샘플 이미지·ultralytics 가중치는 최초 실행 시 `%PAPER_STUDY_CACHE%`(기본 `%USERPROFILE%\.cache\paper-study`)로, torchvision 가중치는 torch 기본 캐시로 내려받습니다.
- 합성 데이터·mock 결과는 파이프라인 동작 확인용이며 성능 주장이 아닙니다.
