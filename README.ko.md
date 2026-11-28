# convLexecutor

[원본 실행 복구·검증 기록](tests/reports/native-interface-2026-11-29.md)

기본 실행 경로는 원본 LeRobot 명령을 그대로 호출합니다. 이전 보고서의 함수 교체·자동 호환 처리·메모리 절감 수치는 당시 구현의 기록이며 현재 동작의 보장이 아닙니다. 엔진 내부 오류는 원본 오류로 보고하고 실행기에서 대체 구현하지 않습니다.

convLexecutor는 선택한 환경의 `lerobot-train`·`lerobot-eval`에 설정을 전달하는 인터페이스입니다. 배치·태스크 병렬 실행·가중치 로딩·영상 저장은 원래 LeRobot이 담당합니다. 사용자가 지정하지 않은 비동기 옵션을 넣거나 저장 명령·체크포인트·원본 함수를 자동으로 바꾸지 않습니다.

새 작업의 모델 선택창은 설치된 설정 파일의 등록 이름만 읽어 준비합니다. 모델·시뮬레이터 코드를 불러오지 않으며, 상세 호환성 검사는 선택 후와 실행 준비 단계에서 유지합니다. 목록 자체가 실행 가능 판정은 아니며 직접 모델 이름 입력도 유지합니다.

병렬 평가의 완료 에피소드 수는 원래 로그의 확정된 완료 출력으로 집계합니다. 전체 완료율과 남은 시간 추정에는 활성 배치의 단계 진행률도 반영하며, 모든 게이지를 최소 0.1초 간격, 즉 초당 최대 10회로 함께 갱신합니다. 진행 로그가 들어올 때 갱신하며 별도 반복 조회 스레드는 만들지 않습니다. 부분 배치가 요청 에피소드 수를 부풀리지 않도록 태스크 안의 배치 작업량을 균등하게 가중합니다. 완료율은 뒤로 가지 않고 최종 결과 확인 전에는 100%로 표시하지 않습니다. 에피소드가 일찍 끝나거나 영상 저장 시간이 달라지면 남은 시간 추정도 달라질 수 있습니다.

동시 태스크가 4개면 대기 중인 슬롯을 포함해 `[Episode]` 줄 4개를 표시합니다. 실제 태스크 수가 더 작으면 그 수로 제한합니다. 각 줄에는 `Task 1 | Batch 14`처럼 태스크 표시 번호가 배치 번호 앞에 옵니다. `Task` 번호는 원래 벤치마크 이름이나 식별 번호가 아닌 표시 슬롯이며, 끝난 배치가 슬롯을 반납하면 새 배치를 표시합니다. 외부 메시지가 섞여 완료를 확정할 수 없는 출력은 추측하지 않고 최종 결과로 완료 에피소드 수를 확정합니다. 이 처리는 출력 파이프를 읽는 표시 기능이며 LeRobot 실행 옵션이나 내부 함수를 변경하지 않습니다.

학습 완료율과 남은 시간도 원래 `Training` 진행 막대를 읽어 같은 최소 0.1초 갱신 간격을 적용합니다. 이어 학습에서 막대가 남은 반복 수만 세면 체크포인트 시작 단계를 더하고, 전체 단계 수를 표시하는 형식도 지원합니다. 유효한 원본 막대를 읽기 시작하면 축약된 정기 로그보다 정확한 단계 수를 우선하며, 막대가 없는 실행은 기존 단계·체크포인트 로그를 계속 읽습니다. 이 표시 수정은 기존 학습 명령이나 로그 주기를 바꾸지 않고 별도 조회 스레드도 만들지 않습니다.

프로젝트 폴더의 `./run.sh`는 현재 Python 3으로 `executor/manage.py`를 실행합니다. 입력한 인자는 그대로 전달합니다.

실행 전에 작업 설정을 검사하며, 알 수 없는 학습·평가 키나 유효하지 않은 배치 크기·체크포인트 저장 간격은 수정 안내와 함께 거부한다. 네이티브 정책의 추가 필드는 `policy_options`, 추가 LeRobot 인자는 `extra`에 지정한다. Gaussian Actor는 이 실행기에서 평가할 수 있으며, 학습에는 LeRobot의 별도 강화학습 actor/learner 실행기가 필요하다.

모델별 학습 메뉴는 지원되는 손실 설정과 기울기 체크포인팅 등도 제공한다. 선택적 설정의 `null`은 해당 정책의 자동·기본 동작을 사용한다. 체크포인트의 기존 설정을 유지하려면 해당 옵션을 선택하지 않는다. 모델별 예제에는 추가 설정과 가능한 선택 값을 주석으로 표시한다.

모델 실행 전에 의존성 준비가 실패하면 간단한 원인과 `executor/setup.log` 경로를 표시한다. 결과 저장을 선택한 작업에는 재사용 설정, 재시도용 `run.py`, 모델 단계가 실행되지 않았음을 나타내는 실패 상태도 남긴다. 관리자 전용 Conda 복제 환경의 메타데이터는 패키지 기록과 구분하며, 실행을 확정한 준비 단계에서만 과거 형식을 안전하게 이전한다. 목록 조회와 실행 미리보기는 환경을 변경하지 않는다. 평가 환경을 지정했더라도 해당 원본에서 관리자가 복제한 호환 환경은 검증 후 재사용하며, 관계없는 환경으로 바꾸지 않는다. 마지막 부분 배치에서는 요청한 에피소드에 해당하는 영상만 저장한다.

[English README](README.md)

LeRobot의 학습·평가·재개 작업을 실행하는 도구입니다. 대화형 메뉴로 작업을 설정하거나 파일에서 작업 큐를 가져올 수 있습니다. 예제에는 기본 모델 평가, 저장된 체크포인트 평가, 초기화 학습, 기존 가중치에서 새 최적화 상태로 이어 학습, 중단 지점에서 정확히 재개하는 작업이 들어 있습니다.

**AI 작성 고지.** 실행 관리자, 예제 큐, 준비 스크립트, 이 프로젝트의 TinyVLA(Vision-Language-Action, 시각·언어·행동 모델) 연결 코드 등 프로젝트 자체의 실행 스크립트는 모두 AI(Artificial Intelligence, 인공지능)가 작성했습니다. 함께 제공하는 상위 프로젝트 코드는 원래 작성자와 고지를 유지합니다. [외부 소스와 라이선스](THIRD_PARTY.md)

## 직접 설치하기

아래 명령은 Git과 Conda를 설치한 Linux의 Bash 터미널에서 실행합니다.

실행 관리자는 `convLexecutor/`의 `scripts/`에서 작업 큐를, `datasets/`에서 데이터를, `externals/`에서 모델 연결을 읽습니다. 결과는 `outputs/`에 저장합니다. LeRobot은 선택한 Conda 환경에서 실행합니다. 기존 소스 폴더에 연결된 설치도 사용할 수 있습니다.

자동 검사 파일은 실행 도구와 구분한 `tests/`에 모아 둡니다. 프로젝트 루트에서 `python -B -m unittest discover -v`로 실행합니다. 일회성 서버 검증 도구와 기록은 소스 사본 밖의 검증 전용 폴더에 보관하고, 필요한 근거를 남긴 뒤 검증용 가중치·데이터·결과는 정리합니다.

가져온 학습 설정의 구성 요소·옵션 이름은 선택된 LeRobot 버전의 모델 설정 필드와 대조합니다. 실행 환경을 아직 조회할 수 없으면 준비 후 검사하며, 정확한 재개에서는 저장된 설정을 유지합니다.

가져온 작업 큐의 평가 옵션도 선택한 실행 환경이 실제로 제공하는 목록과 대조합니다. LeRobot 평가의 자동 혼합 정밀도는 CUDA(Compute Unified Device Architecture, NVIDIA의 그래픽 연산 플랫폼)에 적용되며 CPU(Central Processing Unit, 중앙처리장치)의 자동 자료형 변환을 켜지는 않습니다. 가중치 저장 자료형은 모델별로 지원 여부가 다른 별도 설정입니다.

학습 메뉴는 모델이 선언한 최적화 계수 묶음과 이름별 손실·스케줄러 설정도 제공합니다. JSON(JavaScript Object Notation, 자바스크립트 객체 표기법) 배열·객체로 입력하거나 표시된 기본값을 유지합니다. GR00T의 자체 어댑터는 크기·배율·드롭아웃·전체 모델 적용을 별도로 설정하며 크기 0이면 사용하지 않습니다. 해당 값은 `train.policy_training`, 일반 최적화·손실 설정은 `train.policy_options`에 저장합니다. 모델별 포맷에 지원 필드·기본값을 주석으로 표시하며 선택하지 않은 옵션은 임의로 활성화하지 않습니다.

학습 옵션 메뉴는 선택한 로컬 체크포인트의 유효한 저장값을 표시하며, 선택하지 않은 옵션은 그대로 상속합니다.

**Policy Evaluation Options**에서는 선택한 실행 환경의 모델이 선언한 예측당 실행 행동 수·잡음 제거 추론 횟수·자료형·컴파일 옵션 등을 지원 범위에 맞게 고릅니다. 가져온 작업은 `eval.policy_options`를 사용하며, 모델별 예제에 가능한 필드를 주석으로 표시했습니다. 선택하지 않은 항목은 체크포인트 값을 유지합니다. 예측당 행동 수를 늘리면 추론 빈도와 제어 방식이 달라지므로 사용자가 명시적으로 선택합니다. 이 옵션이 모델의 장치 메모리 요구를 없애거나 중앙처리장치의 낮은 정밀도 연산을 항상 빠르게 만드는 것은 아닙니다.

검증 환경은 Linux, Conda, LeRobot 0.6.2의 `145cc7ea53e5864bd5efec4e9bb70ee799e47bd8` 소스 버전, bfloat16을 지원하는 NVIDIA 장치입니다. 기존 호환 환경이 있으면 재사용합니다. 새 환경은 아래 명령으로 만들 수 있습니다. LIBERO(Lifelong Learning Benchmark on Robot Manipulation, 로봇 조작 평생학습 벤치마크)의 환경 요구 사항은 공식 문서에서 확인할 수 있습니다. [영문 설치 안내](README.md#manual-setup) · [LIBERO 설치](https://huggingface.co/docs/lerobot/libero)

TinyVLA(Vision-Language-Action, 시각·언어·행동 모델)는 별도의 Conda 환경을 사용합니다. 모델 환경 이름은 `tinyvla_infer` 또는 `lerobot_tinyvla`입니다. `lerobot` 환경에는 이 저장소의 평가 연결 패키지를 설치합니다.

```bash
git clone https://github.com/kimlvis31/convenient-lerobot-executor.git ~/convLexecutor
cd ~/convLexecutor
conda create -n lerobot python=3.12 pip
conda run -n lerobot python -m pip install \
  "lerobot[libero] @ git+https://github.com/huggingface/lerobot.git@145cc7ea53e5864bd5efec4e9bb70ee799e47bd8"
conda run -n lerobot lerobot-train --help

conda create -n tinyvla_infer python=3.10 pip
conda run -n tinyvla_infer python -m pip install -r externals/TinyVLA/sources/TinyVLA/requirements.txt
conda run -n tinyvla_infer python -c "import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()"
conda run -n lerobot python -m pip install --no-deps --no-build-isolation --editable \
  "./externals/TinyVLA/lerobot_policy_tinyvla"
```

평가 연결 패키지를 편집 가능 모드로 설치하면 `git pull`로 응용 프로그램과 연결 코드가 함께 갱신되며, 이전에 패키지 복사본으로 설치했다면 위 연결 패키지 설치 명령을 한 번 다시 실행하면 됩니다.

LeRobot 기본 모델만 사용한다면 별도 모델 환경과 아래 TinyVLA(Vision-Language-Action, 시각·언어·행동 모델) 예제 준비 단계는 건너뛸 수 있습니다.

## 실습 자산 준비와 실행

```bash
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate lerobot
python -B ~/convLexecutor/executor/prepare_examples.py --dry-run
python -B ~/convLexecutor/executor/prepare_examples.py
python -B ~/convLexecutor/executor/manage.py --inventory
python -B ~/convLexecutor/executor/manage.py \
  --queue ~/convLexecutor/scripts/example_script.py
```

준비 스크립트는 버전을 고정한 공개 기반 가중치와 크림치즈 집기 시연 1개를 사용하는 데 필요한 파일을 받습니다. 행동 출력부를 4단계 학습해 `outputs/example/`에 4단계 모델과 2단계 재개 상태를 만듭니다. 재개 상태에는 해당 컴퓨터의 기반 모델 위치가 들어가므로 각 컴퓨터에서 준비 명령을 실행합니다.

업데이트 후 생성된 예제의 재개 상태가 소스 검사와 맞지 않으면 기존 모델과 사용자 학습 상태를 보존하고 새 `--checkpoint-root` 위치에 예제를 준비한 뒤, [임시 생성·검증 안내](externals/TinyVLA/README.md#regenerate-source-bound-example-resume-states)에 따라 확인된 생성 예제만 교체합니다.

직접 설정하려면 `manage.py`를 실행하고 **Configure a new job**을 선택합니다. 한 목록에서 모델을 고르고 평가 벤치마크나 LIBERO(Lifelong Learning Benchmark on Robot Manipulation, 로봇 조작 평생학습 벤치마크) 스위트를 선택합니다. Enter를 누르면 표시된 기본값이 적용됩니다. 준비된 작업 큐를 실행하려면 **Import a job queue script**를 선택합니다. [예제 설정](scripts/example_script.py)

작업을 시작하면 convLexecutor가 선택한 모델과 벤치마크를 함께 실행할 수 있는 Conda 환경을 찾아 재사용합니다. π 계열의 SentencePiece처럼 현재 LeRobot 버전이 선언한 패키지가 빠져 있으면 필요한 것만 설치합니다. 기존 버전을 유지한 상태에서 의존성이 충돌하면 별도 환경을 만듭니다. 관리자가 설치 명세를 제공하는 소스형 벤치마크는 실행을 확정한 작업에서 처음 필요할 때 자동으로 준비합니다. 미리보기에서는 설치하지 않습니다. 여전히 **Manual Setup**이 필요한 벤치마크에는 부족한 실행 조건을 표시하며, 설치된 LeRobot 환경 플러그인은 자동으로 조회합니다. 체크포인트는 작업 설정에서 선택합니다. PushT와 ALOHA는 작업 하나당 태스크 하나를 평가합니다. 배치 추론은 유지하고 시뮬레이터 단계는 기본적으로 동기 실행합니다. Meta-World는 시뮬레이터의 기본 에피소드 길이를 사용합니다.

**Parallel Evaluation Tasks**는 LeRobot 기본 정책과 TinyVLA(Vision-Language-Action, 시각·언어·행동 모델)에서 서로 다른 태스크를 함께 평가할 수를 설정합니다. **Evaluation Batch Size**는 각 태스크 안에서 동시에 실행할 에피소드 수입니다. 예를 들어 태스크 3개와 배치 2는 최대 에피소드 6개를 함께 진행합니다. 태스크별 정책 상태·처리기를 분리하고 기본 정책의 가중치는 공유하며 추론은 순서대로 처리합니다. 실제 태스크 수를 넘는 동시 실행 요청은 줄여서 적용하고, 태스크별 캐시와 시뮬레이터에는 추가 메모리가 필요합니다. PushT와 ALOHA는 작업당 태스크가 하나이므로 에피소드 배치를 사용합니다. 가져온 작업 큐에서는 `eval.parallel_tasks`를 지정하며 기본값은 1입니다. [평가 설정과 실행 조건](executor/README.md)

의존성 충돌로 관리자가 새로 만든 복제 환경은 원본의 `conda-meta/state.env_vars` 선언을 자식 프로세스 메모리에서 이어받습니다. 지원하는 모델 접근·캐시 설정을 유지하면서 대상 환경의 제어 설정과 프로젝트 데이터셋 위치를 보존합니다. 복제 환경에는 원본 환경 위치만 기록하며 인증값을 그 기록·실행 설정·로그로 복사하지 않습니다. 선언된 변수의 상속을 지원하며 원본 `activate.d`의 임의 스크립트나 그 스크립트가 계산하는 설정을 다시 실행하지는 않습니다.

지원되는 Linux 구성에서 FLUX.3 실행 준비를 확정하면 선택한 Torch 설치를 바꾸지 않고 호환되는 공식 `natten` 바이너리를 준비해 불러오기를 확인하며, 지원하지 않는 조합은 소스를 임의로 컴파일하는 대신 필요한 조건을 안내합니다. [공식 확장 라이브러리 설치 조건](https://natten.org/install/)

정책이나 그 모델이 사용하는 하위 모델에 승인이 필요하면 Settings에서 알려진 저장소 링크를 볼 수 있습니다. 예를 들어 GR00T N1.7은 정책 체크포인트가 공개 상태여도 Cosmos-Reason2-2B 접근 권한을 요구할 수 있습니다. 실행 컴퓨터에서 쓰는 계정으로 안내된 저장소를 열어 약관에 동의하거나 권한을 신청하세요. 승인 후 해당 저장소를 읽을 수 있는 토큰으로 다시 실행하면 됩니다. 실행 도중 새로 발견된 저장소의 권한 오류는 Result에 표시됩니다. [Hugging Face 모델 접근 안내](https://huggingface.co/docs/hub/models-gated)

평가 동작 가능 여부는 패키지 설치 여부와 별도로 검사합니다. 확인한 기본 Unitree G1 MuJoCo 모듈은 외부 DDS(Data Distribution Service, 데이터 분산 서비스)로 모터 명령을 받으며, `step(action)`이 정책 행동을 적용하거나 태스크 성공·에피소드 종료를 정의하지 않습니다. 관리자는 기본 모듈의 기본 선택, `main`, 확인한 버전을 의존성 준비 전에 중단하고 태스크 어댑터가 필요함을 설명합니다. `--env.hub_path=owner/task-environment` 또는 LeRobot 환경 플러그인으로 실제 태스크 환경을 지정할 수 있습니다. 그 밖의 명시한 버전은 평가 능력 미확인 안내와 함께 선택할 수 있으며, 행동 적용·성공·종료 동작은 별도로 검증해야 합니다. [확인한 Unitree 소스](https://huggingface.co/lerobot/unitree-g1-mujoco/blob/b00f8b114c3d5d98b44b7ad0285d631af73f4bc5/env.py)

공개된 `lerobot/FineART-VLA-subtask-midtrained` 체크포인트와 기본 양팔 환경(`aloha`)을 함께 선택하면 Settings에 확인된 관절·제어 차이를 안내합니다. 체크포인트는 팔마다 팔 관절 5개와 그리퍼 값 2개를, 기본 양팔 환경은 팔 관절 6개와 정규화한 그리퍼 값 1개를 사용합니다. 양쪽 모두 14개 값이어도 관절 순서·단위·제어 의미가 같다는 뜻은 아니며 카메라 이름 변경만으로 해결되지 않습니다. 해당 환경에 맞게 추가 학습한 체크포인트나 의미가 일치하는 태스크 어댑터를 사용해야 합니다. 이 안내는 확인한 공개 체크포인트와 기본 환경의 조합에 해당하며, 별도 학습한 체크포인트나 사용자 환경을 일괄 금지하지 않습니다. [공개 FineART 체크포인트](https://huggingface.co/lerobot/FineART-VLA-subtask-midtrained)

로컬 학습 데이터셋은 폴더를 선택하면 됩니다. `selection.json`에 저장소 이름과 학습 에피소드 목록이 있으면 자동으로 사용합니다. TinyVLA는 로컬 학습 분할의 태스크가 선택한 태스크와 일치하면 해당 분할을 자동으로 사용합니다. **Use a dataset repository**를 고르면 Hugging Face 저장소 이름을 입력합니다.

정책 목록은 로컬 체크포인트가 없는 모델을 흐리게 표시합니다. Hugging Face 캐시도 로컬에 포함합니다. 평가에는 선택한 벤치마크에 맞는 체크포인트를 사용합니다. LeRobot 모델은 현재 버전의 정책 설정이 지원하는 학습 범위와 LoRA(Low-Rank Adaptation, 저랭크 적응), 학습 옵션을 보여줍니다. TinyVLA는 행동 헤드만 학습하거나 행동 헤드와 언어 어텐션에 LoRA(Low-Rank Adaptation, 저랭크 적응)를 함께 적용할 수 있습니다. 정확한 재개는 기존 설정과 옵티마이저 상태를 복원합니다.

각 작업의 실제 실행 파일 `run.py`, 다시 가져올 수 있는 `script.py`, 시작·종료·소요 시간과 단계별 콘솔 로그는 각 결과 폴더의 `executor/`에 기록합니다. 평가 결과는 `outputs/evaluation/`, 학습 결과는 `outputs/training/`에 저장합니다. Git으로 관리하는 파일은 소스, 설정과 출처 목록입니다. 데이터, 가중치, 실행 로그와 결과는 로컬에서 생성합니다.

모델을 선택할 때는 번호를 직접 입력합니다. [모델별 포맷](scripts/)에는 학습 작업과 평가 작업이 각각 하나씩 들어 있으며, 필수·선택 항목과 모델별 선행 조건을 주석으로 표시합니다.

**Save Job Outputs?**에서 **N**을 선택하면 임시 폴더에서 실행하고 결과는 터미널에 표시합니다. 파이썬 작업 큐에서는 개별 작업에 `"save_outputs": False`를 지정합니다. 실행이 끝나면 임시 결과와 로그를 정리합니다. 학습 후 평가에서는 평가가 끝날 때까지 체크포인트를 임시로 사용합니다.

**Settings**에서 각 단계의 Conda 환경, 선택 이유, 모델과 시뮬레이터의 요구 패키지와 확인된 버전을 볼 수 있습니다. TinyVLA는 모델 실행 환경과 LeRobot 데이터 읽기 또는 평가 환경을 각각 표시합니다. `unverified`는 확인하지 못한 항목입니다. `--dry-run`으로 설치 없이 미리 볼 수 있습니다. 실행 준비 중 환경이 달라지면 최종 선택을 표시하고 실행 스크립트에 기록합니다.

설치 작업을 에이전트에게 맡길 때는 [AGENTS.md](AGENTS.md)를 사용하세요.

## RoboMME 평가

소스형 벤치마크는 원래 LeRobot에서 지원하는 호환 환경과 플러그인이 필요합니다. 실행기는 분리 시뮬레이터·평가 함수 교체 경로를 자동 삽입하지 않으며, 그 경로가 필요하면 설치 전에 오류를 표시합니다. 명시적으로 실행하는 소스 준비 도구는 별도이며, 설치 완료를 원본 명령 지원으로 간주하지 않습니다.

관리자 전용 소스 환경에서도 선택한 정책 환경의 Hugging Face·Torch 모델 캐시 경로를 유지한다. 인증과 지원되는 실행 변수는 활성화된 자식 프로세스의 메모리에서 이어받고, 비활성화할 때 이전 값으로 복원한다. 인증 값은 작업 설정·환경 검증 기록·활성화 스크립트에 복사하지 않는다. 시뮬레이터와 컴파일러의 전용 경로를 우선한다.

Linux x86-64와 LeRobot 0.6.2에서 네 소스 벤치마크 모두 새 환경 준비·실제 카메라·초기화·물리 한 단계·환경 재사용을 검증했다. RoboTwin은 임시 초기화 정책으로 배치 크기 2의 동기 작업 두 개와 비동기 작업 한 개, 합계 짧은 에피소드 여섯 개를 실행했다. 스크립트·로그 저장과 부모 프로세스의 예기치 않은 종료에 따른 자식 정리도 확인했다. 모델 성능은 학습된 체크포인트와 별도의 평가 기준으로 측정한다.

개발 검증에서는 `CONVLEX_RUNTIME_CACHE`와 작업 결과를 전용 임시 경로로 지정하고 확인 직후 해당 경로만 정리한다. 실제 사용을 위해 남겨 둔 시뮬레이터 환경과 자산은 이후 실행에도 필요한 의존성이다. 이를 지우면 다음 실행에서 다시 준비한다. 드라이버 누락, 하드웨어 제한, 상위 다운로드 권한 또는 소스 버전 문제가 있으면 사용 가능으로 처리하지 않고 원인과 설치 로그를 보여준다.

## 통합 검증 기록

[27개 정책 검증 표](tests/reports/model-audit-2026-11-23.md)에 선택지 전달 검사, 실제 짧은 학습·평가·재개, 장비·접근 조건과 검증 자산 정리 결과를 기록했습니다. 이는 기능 연결 검사이며 정책 성능 검증이 아닙니다. 원본 LeRobot·모델 소스 파일은 보존합니다. 실행기 자식 프로세스의 임시 호환 처리는 실행 중 로딩·장치 배치·평가 보조 동작을 조정할 수 있습니다.
