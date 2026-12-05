# 2주차 — Transformer (Attention Is All You Need)

> **학습용 재현 코드입니다.** 논문 구조를 PyTorch로 처음부터 구현해 슬라이드의 예제 수치와 동작(shape, 마스크 등)을 확인한 것이며, 번역 성능(BLEU)을 재현하지 않습니다.
> 출처 태그: `[출처: 슬라이드 …p.N]`의 p.N은 슬라이드에 인쇄된 쪽번호(부록은 A1…A10 표기), `[AI 보강 — 원문 확인]`은 슬라이드에 없는 내용입니다.

## 1. 논문 정보

| 항목 | 내용 |
|---|---|
| 제목 | Attention Is All You Need |
| 저자 | Vaswani, Shazeer, Parmar, Uszkoreit 외 |
| 연도 | 2017 (NeurIPS) |
| 링크 | [arXiv 1706.03762](https://arxiv.org/abs/1706.03762) |

[출처: 슬라이드 팀피지컬_권준_261119.pptx p.7] · 저자 표기: [AI 보강 — 원문 확인 (arXiv 메타데이터)]
선행 논문으로 슬라이드는 Sutskever et al. 2014(Seq2Seq), Bahdanau et al. 2015(Attention)를 다룹니다. [출처: 슬라이드 팀피지컬_권준_261119.pptx p.3, p.5]

## 2. 발표 요약 (슬라이드 기준)

- **Seq2Seq의 병목**: 인코더가 입력 문장을 고정 크기 문맥 벡터 v 하나로 압축하므로 문장이 길수록 앞부분 정보가 흐려지고, RNN은 순차 계산이라 병렬화가 어렵습니다. [출처: 슬라이드 팀피지컬_권준_261119.pptx p.3–p.4]
- **Attention(Bahdanau)**: 인코더 출력 h₁…hₙ 전체를 가중합해 단계마다 다른 문맥 벡터 cₜ를 만듭니다. 에너지 → softmax 가중치 → 가중합의 세 단계입니다. [출처: 슬라이드 팀피지컬_권준_261119.pptx p.5–p.6]
- **Transformer**: 순환을 제거하고 어텐션과 피드포워드 블록을 N층 쌓으며, 순서 정보는 위치 인코딩으로 더합니다. 논문 기본 설정은 N=6, d_model=512, 헤드 h=8. [출처: 슬라이드 팀피지컬_권준_261119.pptx p.7–p.8]
- **입력·인코더·디코더**: 입력은 단어 임베딩 + 위치 인코딩. 인코더 층은 `LayerNorm(x + Sublayer(x))` 구조의 Multi-Head Attention + FFN이고, 마지막 인코더 출력이 모든 디코더 층에 전달됩니다. 추론 때만 `<sos>`부터 한 단어씩 생성하고, 학습 때는 정답을 통째로 넣고 마스크로 미래를 가립니다. [출처: 슬라이드 팀피지컬_권준_261119.pptx p.9–p.12]
- **핵심 계산**: `Attention(Q,K,V) = softmax(QKᵀ/√dₖ)V`. 점수를 √dₖ로 나누어 softmax 포화(기울기 소실)를 막습니다. Multi-Head는 8헤드 × 64차원 = 512를 이어 붙여 W_O를 곱합니다. [출처: 슬라이드 팀피지컬_권준_261119.pptx p.13–p.16, A4(p.26)]
- **마스크**: 보면 안 되는 위치의 점수에 −∞를 **더해**(곱이 아님) softmax 뒤 가중치를 0으로 만듭니다. [출처: 슬라이드 팀피지컬_권준_261119.pptx p.17]
- **그 밖의 구성요소**: FFN `max(0,xW₁+b₁)W₂+b₂`(512→2048→512), 잔차 연결, LayerNorm, 임베딩 ×√d_model 및 임베딩·출력 Linear 가중치 공유. [출처: 슬라이드 팀피지컬_권준_261119.pptx A5(p.27)]
- **위치 인코딩**: `PE(pos,2i)=sin(pos/10000^(2i/d_model))`, `PE(pos,2i+1)=cos(...)`. [출처: 슬라이드 팀피지컬_권준_261119.pptx A7, A8]
- **학습 설정**: Adam(β₁ 0.9, β₂ 0.98, ε 1e-9), warmup 4,000, `lrate = d_model^-0.5 · min(step^-0.5, step·warmup^-1.5)`, Dropout 0.1, Label smoothing 0.1. [출처: 슬라이드 팀피지컬_권준_261119.pptx A9]
- **슬라이드의 구현 데모**: 슬라이드 p.19–p.21은 토큰 90종·128차원, 인코더 4·디코더 6 모듈로 구성한 Transformer를 복권 번호 입력(월·일 토큰 + 직전 회차 번호 6개)에 적용한 예시이며, 테스트 구간 평균 적중 0.919개 vs 무작위 기대값 0.800개를 표시했습니다. 이 데모의 데이터가 없어 **재현하지 않았고**, 아래 코드는 그 숫자를 사용하지 않습니다. [출처: 슬라이드 팀피지컬_권준_261119.pptx p.19–p.21]

## 3. 핵심 개념·수식

슬라이드의 설명용 예시 수치(코드로 재현해 아래 결과와 대조): [출처: 슬라이드 팀피지컬_권준_261119.pptx p.15, p.17, A4, A9]
- q·k = (1.2, 2.6, 1.9), d_k=2 → ÷√2 → softmax = (0.19, 0.50, 0.31) [출처: 슬라이드 팀피지컬_권준_261119.pptx p.15]
- 점수 (8, 4, 0)의 softmax = (0.982, 0.018, 0) / √64로 나눈 (1, 0.5, 0)의 softmax = (0.506, 0.307, 0.186) [출처: 슬라이드 팀피지컬_권준_261119.pptx A4(p.26)]
- 마스크 예: 점수행렬 [[2.1,0.4,1.3],[0.9,1.8,0.6],[1.1,2.2,1.5]] + 하삼각 마스크 → [[1,0,0],[0.29,0.71,0],[0.18,0.55,0.27]] [출처: 슬라이드 팀피지컬_권준_261119.pptx p.17]
- warmup 4,000 step까지 선형 상승해 최고 약 0.0007 [출처: 슬라이드 팀피지컬_권준_261119.pptx A9]

## 4. 실습 코드 설명

| 파일 | 내용 | 근거 |
|---|---|---|
| `code/transformer.py` | Scaled Dot-Product Attention, Multi-Head Attention, Sinusoidal Positional Encoding, Encoder/Decoder 레이어(Residual + LayerNorm, FFN), padding/causal mask(점수에 0/−inf를 더함), 임베딩 ×√d_model, 선택적 임베딩·출력 가중치 공유(`--share-embeddings`), Xavier 초기화를 직접 구현(`nn.Transformer`·`nn.MultiheadAttention` 미사용, `nn.Linear`·`nn.LayerNorm` 등 기본 층만 사용) | [출처: 슬라이드 팀피지컬_권준_261119.pptx p.8–p.17, A5(p.27)] |
| `code/tests/test_transformer.py` | pytest 8개: shape, attention 가중치 행 합=1, causal mask 누수 없음(미래 토큰을 바꿔도 앞 위치 출력 불변), padding 위치 가중치 0, PE 범위·첫 행, Xavier/padding 행, 디코더 입력 shift, held-out 중복 방지 | [출처: 슬라이드 팀피지컬_권준_261119.pptx p.12, p.17] |
| `code/slide_examples.py` | 슬라이드의 설명용 수치 예(softmax 0.19/0.50/0.31, 8·4·0 스케일 비교, 마스크 예, warmup 학습률), PE 40×16 요약을 재현 | [출처: 슬라이드 팀피지컬_권준_261119.pptx p.15, p.17, A4(p.26), A8, A9] |
| `code/train_toy.py` | 장난감 과제 `--task copy|reverse`(어휘 크기 20(특수 토큰 3개 포함), 길이 8~12)로 작은 모델(d_model 128, 2 layers, 4 heads, d_ff 512, dropout 0.1)을 학습. 매 step 새 랜덤 시퀀스, 학습셋과 겹치지 않는 고정 held-out 256개로 teacher-forcing·greedy 정확도 평가 | 위치 인코딩·마스크·학습 스케줄 [출처: 슬라이드 팀피지컬_권준_261119.pptx A9] |

작은 모델 크기(d_model 128 등)는 논문 기본값(512, N=6)이 아니라 이 장난감 과제를 위해 줄인 값입니다. [출처: 슬라이드 팀피지컬_권준_261119.pptx p.8] · 장난감 과제 선택은 본 저장소의 검증용 설계입니다. [AI 보강 — 원문 확인: 논문은 번역 과제를 사용, arXiv 1706.03762]

## 5. 실행 방법 (Windows, cmd)

```bat
:: 저장소 루트에서
conda create -n paper-study python=3.12 -y
conda activate paper-study
pip install -r 논문공부\requirements.txt

cd 논문공부\week2_transformer\code
set PYTHONUTF8=1
python transformer.py --seed 42 > ..\logs\transformer.log 2>&1
python slide_examples.py > ..\logs\slide_examples.log 2>&1
python -m pytest -q tests > ..\logs\pytest.log 2>&1
python train_toy.py --task copy > ..\logs\train_toy_copy.log 2>&1
python train_toy.py --task reverse > ..\logs\train_toy_reverse.log 2>&1
```

각 스크립트는 `--help`를 지원합니다. [출처: Reviewer 재현 — 새 venv에서 `--help` 실행 확인] (저장소의 로그는 위 명령의 출력 뒤에 `EXIT_CODE=`를 덧붙인 것입니다.)

## 6. 실행 결과 (logs 기준)

환경: Python 3.12, PyTorch 2.6.0+cu124, NVIDIA GeForce RTX 3060, seed 42. [출처: logs\train_toy_copy.log]

- **pytest**: `8 passed`. [출처: logs\pytest.log]
- **슬라이드 수치 재현**: 첫 예시 softmax는 (0.188, 0.505, 0.308)로 슬라이드의 (0.19, 0.50, 0.31)과 반올림 범위에서 일치, 8·4·0 점수는 (0.982, 0.018, 0.0) / √64로 나누면 (0.506, 0.307, 0.186), 마스크 예는 [[1,0,0],[0.29,0.71,0],[0.18,0.55,0.27]], warmup 4,000 step에서 학습률 최고 0.0006988, PE는 shape (40, 16)·범위 [−0.99999, 1.0]. [출처: logs\slide_examples.log]
- **copy 과제**(4,000 step, batch 64, warmup 800, label smoothing 0.0, held-out 256개): step 500에서 시퀀스 완전일치 0.8555, step 1000에서 0.9883, step 2000·2500·3500·4000에서 token·sequence 정확도 1.0000(step 3000은 sequence 0.9883), 최종(step 4000) train loss 0.0211, greedy token/sequence 정확도 1.0000/1.0000. [출처: logs\train_toy_copy.log]
- **reverse 과제**(같은 설정): step 500에서 시퀀스 완전일치 0.6680, step 1000에서 0.9141, step 2000·3000에서 1.0000(step 2500은 0.9922, step 3500은 0.9961), 최종 train loss 0.0252, greedy token/sequence 정확도 1.0000/1.0000. [출처: logs\train_toy_reverse.log]
- 처음 구현 시도에서는 같은 과제를 고정된 768개 학습 샘플로 20 epoch 학습했을 때 train loss 3.05→1.97, held-out token 정확도 0.33(copy)·0.30(reverse), 시퀀스 완전일치 0.0이었습니다. 이후 Xavier 초기화 추가, 매 step 새 랜덤 데이터, warmup 800·label smoothing 0 변경과 함께 위 결과가 나왔고, 어느 변경이 기여했는지는 분리 실험(ablation)을 하지 않았습니다. [출처: 로그 비교 — Builder 보고(RESULT.md, 저장소 미포함)]

## 7. 한계 / 미검증

- 어휘 20·길이 8~12의 단순 장난감 과제이며 seed 1개(42)의 단일 실행입니다. 정확도 1.0은 이 과제·이 설정에 한정된 값으로 번역 성능(BLEU) 등 논문 결과의 재현이 아닙니다. [출처: logs\train_toy_copy.log]
- 슬라이드의 복권 번호 데모(평균 적중 0.919 vs 무작위 기대 0.800)는 데이터·평가 설정을 알 수 없어 `Not verified`로 두며 재현하지 않았습니다. [출처: 슬라이드 팀피지컬_권준_261119.pptx p.21]
- 인코더-디코더 어텐션 shape와 마스크 동작은 테스트했지만 다층(N=6, d_model 512) 전체 모델의 번역 학습은 하지 않았습니다. [출처: logs\pytest.log]

## 8. 출처

- 발표 슬라이드: 팀피지컬_권준_261119.pptx (본인 최종 발표자료; 원본·슬라이드 이미지는 저장소에 올리지 않음. 첫 페이지에 발표자 목록 포함)
- arXiv: 1706.03762 (링크 접속 확인, HTTP 200)
- 실행 결과: `logs\` 아래 로그 파일
