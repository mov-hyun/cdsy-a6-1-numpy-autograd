# cdsy-a6-1-numpy-autograd

**NumPy로 만든 자동 미분 엔진은 올바른 기울기를 계산하고, 실제 분류 모델을 학습시킬 수 있을까?** Codyssey A6-1에서는 역전파를 중앙차분으로 검증한 뒤 XOR와 MNIST에 같은 엔진을 적용했다.

| 검증 항목 | 과제 기준 | 측정 결과 |
| --- | --- | --- |
| 기울기 검증 | 모든 레이어 상대 오차 < 1e-7 | 15개 항목·83개 좌표, 최대 L2 상대 오차 **1.416e-10** |
| Zero 초기화 | 50 epoch 후 손실 감소 없음 | 최초와 50 epoch 모두 **0.693147**, 정확도 50% |
| He 초기화 XOR | 100 epoch 안에 손실 < 0.1 또는 정확도 ≥ 95% | **21 epoch에 4/4 정답**, 65 epoch에 손실 < 0.1 |
| MNIST | 1 epoch, 과제 원문 ≥ 80% · 사전평가 ≥ 95% | 정식 테스트셋 **9,659 / 10,000 (96.59%)** |

[구현 계획](docs/superpowers/plans/2026-12-10-autograd.md) · [검증 로그](reports/gradient_check.txt) · [실험 보고서](reports/experiments.md) · [MNIST 실행 결과](reports/mnist.json)

MNIST의 모델과 시드는 고정하고 [학습 분할 안에서 여섯 설정을 비교](reports/mnist_validation.json)했다. 검증 정확도 95.80%로 선택된 배치 32·학습률 0.002를 사용해 60,000장 전체를 정확히 한 번 학습했다. 최종 테스트 정확도는 기존 94.51%에서 **2.08%p** 올랐다.

## 설치와 실행

Python 3.10 이상을 권장한다. 결과를 기록한 환경은 Python 3.12.16, NumPy 2.5.5, Matplotlib 3.11.2이다. 프레임워크와 학습에는 NumPy를 쓰며 Matplotlib은 그림을 그릴 때만 불러온다.

```bash
git clone https://github.com/mov-hyun/cdsy-a6-1-numpy-autograd.git
cd cdsy-a6-1-numpy-autograd
# 검증 환경: Python 3.12.16, NumPy 2.5.5, Matplotlib 3.11.2
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python -m unittest discover -v  # 네트워크 없이 단위·통합 테스트 실행
python gradient_check.py       # 중앙차분 검증, 기준 초과 시 종료 코드 1
python train_xor.py --seed 42  # 3종 초기화 비교, CSV 및 PNG 저장
python train_mnist.py --seed 42  # MNIST 1 epoch 학습, 테스트 정확도와 JSON 출력
python regularization.py       # 선택 과제. 4가지 정규화 조건의 CSV 저장
```

MNIST는 첫 실행에 [공개 미러](https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz)에서 gzip 파일 4개를 받는다. 개별 파일의 MD5를 [공개 목록](https://github.com/pytorch/vision/blob/main/torchvision/datasets/mnist.py)과 대조한다. 오프라인에서는 같은 파일을 `data/mnist/`에 넣거나 `--data-dir`로 지정한다. 테스트용 손글씨 대체 데이터, 학습 프레임워크, 외부 데이터 로더는 사용하지 않는다.

### 결과 파일 다시 만들기

| 재현 명령 | 확인할 파일 |
| --- | --- |
| `python gradient_check.py > reports/gradient_check.txt` | [레이어별 기울기 오차와 재현 방법](reports/gradient_check.txt) |
| `python train_xor.py --seed 42 > reports/xor.txt` | [손실 곡선](figures/xor_initialization.png)과 [Zero 내부 상태](reports/xor_zero_snapshots.json). epoch 0과 50의 가중치·은닉 출력을 비교한다. |
| `python xor_seeds.py` | [시드 0~9에서 세 초기화의 100 epoch 결과](reports/xor_seeds.csv) |
| `python select_mnist.py` | [학습 분할 안에서 비교한 여섯 후보](reports/mnist_validation.json) |
| `python train_mnist.py --seed 42` | [공식 테스트 정확도와 기준 충족 여부](reports/mnist.json). 95% 미만이면 종료 코드 1을 반환한다. |
| `python regularization.py` | [정규화 유무에 따른 학습·검증 정확도](reports/regularization.csv) |

원본 데이터를 받은 뒤 `MNIST_DATA_DIR="$PWD/data/mnist" python -m unittest discover -v`를 실행하면 실제 MNIST 1 epoch 학습을 포함해 검사한다.

## 수치미분을 검증에만 쓰는 이유

중앙차분은 역전파 수식 없이 입력을 조금 바꿔 손실의 기울기를 근사한다. 매끄러운 지점에서는 정확도가 높아 직접 구현한 미분을 점검하기 좋다. 하지만 파라미터가 P개이면 한 배치의 전체 기울기를 구하는 데 순전파를 **2P회** 반복해야 한다. 이 레포의 MNIST 모델은 파라미터가 101,770개이므로 **한 배치에 203,540회**다. 역전파는 같은 배치에서 순전파 1회와 역전파 1회로 모든 기울기를 계산한다. 이 계산비용 때문에 전체 모델을 수치미분으로 학습시키는 일은 실용적이지 않다.

새 연산이나 레이어의 미분 코드를 바꿨을 때는 단위 테스트 뒤, 긴 학습을 시작하기 전에 `python gradient_check.py`를 실행한다. 작은 입력에서 수치 기울기와의 오차를 확인하고, 실제 학습에서는 `loss.backward()`를 쓴다. [보고서에서 근사 오차와 계산 횟수 확인하기](reports/experiments.md#수치미분의-정확성과-계산비용)

## 모듈 구조

| 위치 | 역할과 의존 관계 |
| --- | --- |
| [core/tensor.py](core/tensor.py), [core/autograd.py](core/autograd.py) | Tensor의 사칙연산·행렬곱·합계, 동적 계산 그래프, 역위상 순회, 브로드캐스팅 역전파 |
| [nn/layers.py](nn/layers.py), [nn/losses.py](nn/losses.py) | core를 사용해 Linear, 활성화 함수, Dropout, Sequential, 평균 교차 엔트로피 구현 |
| [optim/optimizers.py](optim/optimizers.py) | Tensor의 data와 grad를 받아 SGD·Adam으로 갱신. L2 가중치 감쇠 지원 |
| [gradient_check.py](gradient_check.py) | 입력·파라미터 각 좌표를 ±1e-5만큼 바꿔 수치 기울기와 비교 |
| [mnist_data.py](mnist_data.py) | gzip 해제, 빅엔디언 IDX 헤더 검사, NumPy 배열 변환, 셔플·미니배치 생성 |
| [train_xor.py](train_xor.py), [train_mnist.py](train_mnist.py), [regularization.py](regularization.py) | 두 학습 문제와 정규화 실험을 같은 공개 모듈로 실행 |

## 사용 예시

같은 텐서가 연산에 두 번 쓰이면 두 경로에서 돌아온 기울기를 더한다. 아래 예제에서 편향 하나는 두 출력에 쓰이므로 편향의 기울기는 2다.

```python
from core import Tensor

x = Tensor([2., 3.])
b = Tensor(1.)
loss = (x * x + b).sum()
loss.backward()
print(loss.data, x.grad, b.grad)  # 15.0, [4. 6.], 2.0
```

각 연산은 부모 텐서와 국소 미분 함수 `_backward`를 기록한다. 최종 손실에서 시작해 출력을 먼저 방문하는 순서로 역전파하면, 각 노드는 모든 자식의 기여를 받은 뒤 연쇄 법칙을 적용한다. 잎 텐서의 기울기는 누적된다. 매 학습 스텝마다 `zero_grad()`로 비우고 `backward()`가 끝난 다음 파라미터를 갱신한다. 순전파와 역전파 사이에 입력이나 파라미터의 `data`를 직접 바꾸지 않는다.

| Tensor 속성 | 위 예제에서 하는 일 |
| --- | --- |
| `data` | `x`의 실제 값인 `[2., 3.]`을 보관한다. |
| `grad` | 손실을 각 원소로 미분한 값을 보관한다. 첫 역전파 뒤 `x.grad`는 `[4., 6.]`이다. |
| `_parents` | 연산의 입력을 가리킨다. `x * x`는 두 입력 모두 같은 `x`를 가리킨다. |
| `_backward` | 출력에서 받은 기울기로 각 입력에 돌아갈 기여를 계산한다. 잎 텐서에는 이 함수가 없다. |

연산별 국소 미분 코드는 [덧셈·부호·뺄셈](core/tensor.py#L38-L51), [곱셈·나눗셈](core/tensor.py#L53-L66), [행렬곱](core/tensor.py#L68-L85), [합계](core/tensor.py#L90-L95)에서 확인할 수 있다. 가령 행렬곱의 역전파를 수정했다면 `python -m unittest tests.test_core`로 벡터·배치 모양을 먼저 검사하고, `python gradient_check.py`로 Linear 입력과 가중치의 미분을 확인한다. 두 검사를 통과한 뒤 XOR와 MNIST를 학습시킨다.

위 예제에서 값을 갱신하거나 기울기를 비우지 않고 `loss.backward()`를 한 번 더 부르면 `x.grad`는 `[8., 12.]`가 된다. 따라서 미니배치 사이에 `optimizer.zero_grad()`를 생략하면 이전 배치의 기울기까지 다음 갱신에 들어간다.

```python
import numpy as np
from core import Tensor
from nn import Linear, ReLU, Sequential, Softmax, cross_entropy
from optim import Adam

rng = np.random.default_rng(42)
model = Sequential(Linear(2, 8, "he", rng), ReLU(), Linear(8, 2, "he", rng))
optimizer = Adam(model.parameters(), lr=0.01)
x = Tensor.constant([[0, 1], [1, 1]])
y = np.array([1, 0])
optimizer.zero_grad()
loss = cross_entropy(model(x), y)  # 정규화 전 점수(logits)를 받는다.
loss.backward()
optimizer.step()
probabilities = Softmax()(model.eval()(x)).data
print(probabilities.round(3))
```

Linear의 초기화 옵션은 `zero`, `random`, `he`, `xavier`다. 편향은 모두 0이다. 가중치는 각각 0, 표준정규분포, 표준편차 √(2/n_in)인 정규분포, 표준편차 √(2/(n_in + n_out))인 정규분포를 쓴다. 층을 거듭할 때 가중치 스케일이 지나치게 작거나 크면 신호와 기울기가 줄거나 커질 수 있다. 초깃값 z가 0에 대칭이면 E[ReLU(z)²] = E[z²]/2다. 독립인 가중치의 분산을 2/n_in으로 두면 다음 층의 합에서 이 절반이 보상되어 신호의 2차 모멘트가 대략 유지된다. 이 실험에서는 손실과 정확도를 측정했다.

## 실험 결과와 자가 점검

![Zero, Random, He 초기화의 XOR 손실 변화](figures/xor_initialization.png)

*그림은 시드 42에서 얻은 곡선이다. 각 점은 XOR 입력 네 개의 평균 손실이다. 별도로 [시드 0~9의 반복 결과](reports/xor_seeds.csv)를 집계한 100 epoch 손실(평균 ± 표본 표준편차)은 Random 0.011825 ± 0.009180, He 0.006369 ± 0.005192였다.*

같은 네 점에서 Random과 He 모두 100% 정확도에 도달했다. 100 epoch의 평균 손실은 Random 0.101155, He 0.033837이었다. Zero는 네 점에 같은 확률을 출력했다. 서로 다른 초기화가 학습 속도에 어떤 차이를 냈는지와 비교의 한계는 [실험 보고서](reports/experiments.md)에 정리했다.

- [x] 레이어별 역전파와 수치 미분을 비교하고 [최대 상대 오차](reports/gradient_check.txt)를 확인했다.
- [x] Zero 학습 실패와 He XOR 성공을 같은 설정에서 재현했다.
- [x] [초기화 비교 그래프](figures/xor_initialization.png)와 [epoch별 원자료](reports/xor_history.csv)를 저장했다.
- [x] 모듈 구조, 설치 명령, 실행 순서, 사용 예시를 기록했다.
- [x] MNIST 1 epoch 학습 후 [정식 테스트셋 정확도](reports/mnist.json)를 기록했다.
- [x] 선택 과제인 Tanh·LeakyReLU·ELU의 역전파, inverted Dropout의 학습·평가 구분, SGD·Adam의 L2 및 [정규화 비교](reports/regularization.csv)를 검증했다.
