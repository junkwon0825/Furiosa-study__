# 1주차 — R-CNN 계열 (R-CNN → Fast → Faster → Mask R-CNN)

> **학습 코드입니다.** 발표 슬라이드에 나온 개념·예제 수치를 코드로 다시 확인한 것이며, 논문 성능을 재현하거나 새 성능을 주장하지 않습니다.
> 출처 태그: `[출처: 슬라이드 …p.N]`의 p.N은 슬라이드에 인쇄된 쪽번호, `[AI 보강 — 원문 확인]`은 슬라이드에 없는 내용을 arXiv 페이지에서 확인한 것입니다.

## 1. 논문 정보

| 모델 | 제목 | 저자 | 연도 | 링크 |
|---|---|---|---|---|
| R-CNN | Rich feature hierarchies for accurate object detection and semantic segmentation | Girshick, Donahue, Darrell, Malik | 2014 (슬라이드 표기) | [arXiv 1311.2524](https://arxiv.org/abs/1311.2524) |
| Fast R-CNN | Fast R-CNN | Girshick | 2015 | [arXiv 1504.08083](https://arxiv.org/abs/1504.08083) |
| Faster R-CNN | Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks | Ren, He, Girshick, Sun | 2015 | [arXiv 1506.01497](https://arxiv.org/abs/1506.01497) |
| Mask R-CNN | Mask R-CNN | He, Gkioxari, Dollár, Girshick | 2017 | [arXiv 1703.06870](https://arxiv.org/abs/1703.06870) |

[출처: 슬라이드 팀피지컬_MaskRCNN_발표자료.pptx p.4, p.8, p.10, p.13] · 제목·저자 전체 표기: [AI 보강 — 원문 확인 (arXiv 메타데이터)]
논문 PDF는 저장소에 올리지 않고 링크만 둡니다. [출처: 저장소 운영 방침(본 README)]

## 2. 발표 요약 (슬라이드 기준)

- **발전 흐름**: R-CNN은 Selective Search 후보마다 CNN을 실행, Fast R-CNN은 전체 이미지 CNN 1회 + RoI Pooling, Faster R-CNN은 RPN으로 후보 생성을 학습 가능하게 바꿨고, Mask R-CNN은 RoI Align과 Mask Branch를 추가해 Class + Box + Mask를 출력합니다. [출처: 슬라이드 팀피지컬_MaskRCNN_발표자료.pptx p.2]
- **R-CNN**: Sliding Window 대신 Selective Search(이미지당 약 2,000 proposal)를 쓰고, 후보를 227×227로 crop·warp해 CNN(fc7 4,096차원) → Linear SVM·Box Regressor로 처리합니다. 슬라이드는 PASCAL VOC 2012 mAP 40.9% → 53.3%, VGG16 기준 이미지당 약 47초라고 적었습니다. [출처: 슬라이드 팀피지컬_MaskRCNN_발표자료.pptx p.4–p.6]
- **Fast R-CNN**: 이미지당 CNN 1회로 만든 공유 feature map에 RoI Pooling(7×7)을 적용하고 Softmax·Box Regressor를 내부 Head로 두어 Multi-task Loss `L = Lcls + λ[u≥1]Lbox`로 함께 학습합니다. 슬라이드는 약 47초 → 0.32초(Selective Search 1.5~2초 제외), mAP 62.4% → 66.9%라고 적었습니다. [출처: 슬라이드 팀피지컬_MaskRCNN_발표자료.pptx p.7–p.9, Appendix B p.19]
- **Faster R-CNN**: RPN은 3×3 Conv 뒤 두 개의 1×1 Conv로 objectness(2k=18)와 box offset(4k=36)을 내며 anchor는 3 scale × 3 ratio = 9개, NMS 후 약 300 proposal을 사용합니다. Proposal 1.5s → 10ms, `L = LRPN + LDetector`. [출처: 슬라이드 팀피지컬_MaskRCNN_발표자료.pptx p.10–p.11, Appendix C p.20]
- **RoI Pooling의 정렬 오차**: RoI 좌표 (2.4, 3.7)을 (2, 4)로 반올림하고, 폭 10px를 7등분(1.43px)할 때 bin 경계도 정수화해 1px·2px bin이 섞입니다. 박스 검출은 괜찮지만 segmentation에서는 위치 정렬이 어긋납니다. [출처: 슬라이드 팀피지컬_MaskRCNN_발표자료.pptx p.12]
- **Mask R-CNN**: RoI Align은 소수 좌표를 쌍선형 보간으로 계산(예: `0.5×{(1×0.5)+(3×0.5)} + 0.5×{(5×0.5)+(7×0.5)} = 4.0`)하고, Mask Branch는 FCN Conv → Deconv 2×로 28×28×K binary mask를 내며 정답 클래스의 mask에만 loss를 계산합니다. `L = Lcls + Lbox + Lmask`, 슬라이드 기재 5 fps · Mask AP 35.7. [출처: 슬라이드 팀피지컬_MaskRCNN_발표자료.pptx p.13–p.14, Appendix D p.21]
- **발표 데모**: 출력층을 6개 클래스로 교체해 AdamW로 80 epoch 파인튜닝한 Mask R-CNN의 추론 결과(박스·클래스·점수·마스크)를 보여 주었습니다. 학습 데이터와 6개 클래스의 구성은 슬라이드 텍스트에 나와 있지 않습니다. [출처: 슬라이드 팀피지컬_MaskRCNN_발표자료.pptx p.15–p.16]

## 3. 핵심 개념·수식

- IoU와 NMS: 점수순 정렬 → 1등 유지 → IoU가 임계값보다 큰 박스 삭제 → 반복(슬라이드 YOLO 발표의 NMS 설명과 동일한 절차). [출처: 슬라이드 팀피지컬_권준_YOLO_261204_RealLast.pptx p.24] · IoU 정의 `교집합/합집합`: [AI 보강 — 원문 확인]
- RoI Align vs RoI Pooling: 좌표를 반올림하지 않고 소수 좌표를 보간해 정렬 오차를 없앱니다. [출처: 슬라이드 팀피지컬_MaskRCNN_발표자료.pptx p.13, Appendix D p.21]

## 4. 실습 코드 설명

| 파일 | 내용 | 근거 |
|---|---|---|
| `code/iou_nms.py` | IoU와 NMS를 직접 구현. `--selftest`가 무작위 박스 24개에서 `torchvision.ops.box_iou`·`nms`와 결과를 대조 | NMS 절차 [출처: 슬라이드 팀피지컬_권준_YOLO_261204_RealLast.pptx p.24] |
| `code/roi_align_demo.py` | 슬라이드의 쌍선형 보간 4.0 예제, 좌표 (2.4, 3.7)→(2, 4) 반올림, 10px/7bin=1.43px 예제를 계산하고, 합성 feature map에서 `roi_pool`과 `roi_align`을 RoI를 0.2px 이동시켜 비교 | [출처: 슬라이드 팀피지컬_MaskRCNN_발표자료.pptx p.12–p.13] |
| `code/maskrcnn_demo.py` | torchvision COCO 사전학습 Mask R-CNN(ResNet-50 FPN)으로 공개 샘플 이미지(torchvision 갤러리 `dog1.jpg`)를 추론, 점수 0.5 이상 검출 목록과 마스크 오버레이 PNG 저장 | 발표 데모의 추론 출력(박스·클래스·점수·마스크) 형식 [출처: 슬라이드 팀피지컬_MaskRCNN_발표자료.pptx p.16] |
| `code/maskrcnn_finetune_head.py` | 출력층(box/mask predictor)을 6클래스(배경 포함 `--num-classes 6`)로 교체하고 AdamW로 합성 사각형·원 데이터에서 몇 step만 도는 **구조 smoke test** | 6클래스·AdamW [출처: 슬라이드 팀피지컬_MaskRCNN_발표자료.pptx p.15] |
| `code/runtime_utils.py` | seed 고정, 환경 정보 출력, 로그·종료코드 기록 공통 함수 | — (구현 보조) |

발표 데모는 얼굴이 아니라 파인튜닝된 Mask R-CNN의 추론 결과였고, 슬라이드 텍스트에 얼굴 식별 데모가 없어 **얼굴 검출·임베딩·매칭 코드는 만들지 않았습니다.** 팀원 얼굴 이미지·이름·임베딩은 저장소에 없습니다. [출처: 슬라이드 팀피지컬_MaskRCNN_발표자료.pptx p.15–p.16]

## 5. 실행 방법 (Windows, cmd)

```bat
:: 저장소 루트에서
conda create -n paper-study python=3.12 -y
conda activate paper-study
pip install -r 논문공부\requirements.txt

cd 논문공부\week1_rcnn\code
set PYTHONUTF8=1
python iou_nms.py --selftest
python roi_align_demo.py
python maskrcnn_demo.py
python maskrcnn_finetune_head.py
```

각 스크립트는 `--help`를 지원하고(Reviewer 재현으로 확인), 실행 로그를 `week1_rcnn\logs\<스크립트명>.log`(마지막 줄 `EXIT_CODE=`)에 자동 저장합니다. 샘플 이미지는 `%PAPER_STUDY_CACHE%`(기본 `%USERPROFILE%\.cache\paper-study`)에, torchvision 가중치는 torch 기본 캐시(`%TORCH_HOME%` 또는 `%USERPROFILE%\.cache	orch`)에 내려받으며 둘 다 저장소에 포함되지 않습니다. [출처: logs\maskrcnn_demo.log]

## 6. 실행 결과 (logs 기준)

환경: Python 3.12, PyTorch 2.6.0+cu124, NVIDIA GeForce RTX 3060, seed 42. [출처: logs\iou_nms.log]

| 스크립트 | 결과(로그 실제 값) | 종료코드 |
|---|---|---|
| `iou_nms.py --selftest` | IoU 최대 절대 오차 0.0, NMS 유지 인덱스 20개가 torchvision과 일치, `SELFTEST=PASS` [출처: logs\iou_nms.log] | 0 |
| `roi_align_demo.py` | 쌍선형 보간 결과 4.0, (2.4, 3.7)→(2, 4), bin 폭 1.428571px, RoI 0.2px 이동 시 이 합성 feature map에서 평균 절대 출력 변화량: RoI Pooling 1.000000, RoI Align 0.600001 [출처: logs\roi_align_demo.log] | 0 |
| `maskrcnn_demo.py` | 점수 ≥0.5 검출 3건: dog 0.9987, person 0.7188, person 0.6528. 오버레이 `logs\maskrcnn_overlay.png` [출처: logs\maskrcnn_demo.log] | 0 |
| `maskrcnn_finetune_head.py` | 6클래스, 3 step, total loss 시퀀스 [4.113, 9.701, 3.932], `SMOKE_TEST=PASS` [출처: logs\maskrcnn_finetune_head.log] | 0 |

- RoI 비교 수치는 임의로 만든 합성 패턴에서의 값이며, "RoI Align이 더 낫다"는 일반적 성능 주장이 아니라 소수 좌표 이동에 대한 출력 변화를 보여 주는 예시입니다. [출처: logs\roi_align_demo.log]
- smoke test의 loss는 3 step 동안 단조 감소하지 않았습니다(4.11 → 9.70 → 3.93). 목적은 헤드 교체 → forward → loss → backward → AdamW step이 연결되는지 확인하는 것이며 학습 성능은 주장하지 않습니다. [출처: logs\maskrcnn_finetune_head.log]

## 7. 한계 / 미검증

- 발표의 6개 클래스 정의와 학습 데이터가 없어 80 epoch 파인튜닝은 **재현하지 않았습니다.** `Not evaluated`: mAP·정확도는 계산하지 않았습니다. [출처: 슬라이드 팀피지컬_MaskRCNN_발표자료.pptx p.15]
- 슬라이드의 성능 수치(mAP 40.9→53.3 등)는 논문 보고값이며 이 저장소의 코드로 재현한 것이 아닙니다. [출처: 슬라이드 팀피지컬_MaskRCNN_발표자료.pptx p.5, p.8]
- `maskrcnn_demo.py`는 COCO 사전학습 가중치와 공개 샘플 1장만 사용했습니다(최초 실행 시 네트워크 필요). [출처: logs\maskrcnn_demo.log]
- 발표자료(pptx)는 `slides/`에 있으며 발표자 본인 이름만 표기되도록 수정한 파일입니다. 슬라이드 안 이미지에 다른 이름이 있는지는 자동 확인하지 못했습니다(텍스트·표·노트만 검사). [출처: 저장소 운영 방침(본 README)]

## 8. 출처

- 발표 슬라이드: 팀피지컬_MaskRCNN_발표자료.pptx (본인 최종 발표자료, `slides/`에 pptx로 포함)
- arXiv: 1311.2524, 1504.08083, 1506.01497, 1703.06870 (링크 접속 확인, HTTP 200)
- 실행 결과: `logs\` 아래 로그 파일
