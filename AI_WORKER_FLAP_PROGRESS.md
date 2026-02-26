# AI Worker Fold-Box 작업 정리

## 1) 목표
- IsaacLab-newton 환경에서 `AI Worker` 로봇으로 박스 날개(flap)를 접근/파지/접기 학습 실험.
- 기존 단팔 reach에서 양팔 + 그리퍼 포함 제어로 확장.

## 1-1) 핵심 5개 구성(요약)

### 1. 로봇 제어 구성
- 구성 내용:
  - 양팔 관절 제어(`arm_l_joint1~7`, `arm_r_joint1~7`)
  - 그리퍼 제어(`gripper_l_joint1~4`, `gripper_r_joint1~4`)
  - 각 그룹 액추에이터(stiffness/damping/effort) 설정
- 현재 상태:
  - `source/isaaclab_assets/isaaclab_assets/robots/ai_worker.py`에 양팔/그리퍼 액추에이터 반영됨
- 남은 작업:
  - 그리퍼 effort/stiffness 미세 튜닝(접촉 시 미끄럼/관통 방지)

### 2. 조작 대상(박스/받침) 구성
- 구성 내용:
  - `fold_box.urdf`에 4면 flap + 힌지축/limit/damping/friction 설정
  - `stand.urdf`로 받침대 구성
  - 로봇-박스-받침 초기 배치/회전/높이 고정
- 현재 상태:
  - `spring_mass_models/cloth/fold_box.urdf`, `spring_mass_models/cloth/stand.urdf` 적용
  - 초기 배치는 `source/isaaclab_assets/isaaclab_assets/robots/ai_worker.py`의 `FOLD_BOX_URDF_CFG`, `STAND_URDF_CFG`에서 관리
- 남은 작업:
  - flap 관성/마찰 재조정(중력 처짐/접힘 저항 목표치 맞추기)

### 3. 관측/보상 구성
- 구성 내용:
  - 양팔 EE의 flap 타깃점 접근 보상
  - 그리퍼 닫힘 보상(근접 시 활성 게이팅)
  - joint velocity/action rate 정규화
- 현재 상태:
  - `source/isaaclab_tasks/.../joint_pos_env_cfg.py`에 양팔 접근 + 게이팅 보상 반영
  - `source/isaaclab_tasks/.../rewards.py`에 보조 보상 함수 추가
- 남은 작업:
  - 접촉 유지(hold-time) 보상 추가 여부 결정
  - 접근/파지 보상 가중치 스케일 재밸런싱

### 4. 단계 분리 학습 구성
- 구성 내용:
  - 1단계: 자세/접근(그리퍼 보상 비활성)
  - 2단계: 파지(그리퍼 닫힘 보상 활성)
  - 3단계: 접기(flap 회전 목표 보상 강화)
- 현재 상태:
  - 현재는 1단계/혼합 단계 전환 실험 중
- 남은 작업:
  - 단계별 cfg를 파일 분리(`posture`, `grasp`, `fold`)해 재현성 확보

### 5. Newton 제약 대응
- 구성 내용:
  - Newton 다중 env에서 world ordering 이슈 대응
  - 디버그/시각화 제약(newton marker 미지원) 고려
- 현재 상태:
  - `num_envs>1` + (로봇/박스/받침 articulation)에서 `Invalid world ordering` 발생 확인
  - `replicate_physics=False`로도 미해결
- 남은 작업:
  - 실무 우회안 확정:
    - 박스/받침 포함 시 `num_envs=1` 운용 또는
    - 박스/받침 표현을 다른 방식으로 바꿔 멀티 env 가능화

## 2) 주요 추가/변경 파일

### 에셋/로봇
- `spring_mass_models/cloth/fold_box.urdf`
  - 4개 날개(`flap_front/back/left/right`) + 각 `revolute` 힌지 구성.
  - 박스/날개 치수, 질량, damping/friction, joint limit 조정.
- `spring_mass_models/cloth/stand.urdf`
  - 학습용 받침대(stand) 추가.
- `source/isaaclab_assets/isaaclab_assets/robots/ai_worker.py`
  - `AI_WORKER_URDF_CFG`, `FOLD_BOX_URDF_CFG`, `STAND_URDF_CFG` 구성.
  - `ROS_PACKAGE_PATH`에 `/home/youngho/git/ai-worker` 및 repo root 보강.
  - 로봇 액추에이터 확장:
    - `arm_left`, `arm_right`
    - `gripper_left`, `gripper_right`

### 태스크/보상
- `source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/reach/config/ai_worker/joint_pos_env_cfg.py`
  - 장면에 `fold_box`, `stand` 추가, table 제거.
  - 현재 액션:
    - `arm_action`: 양팔 `arm_[lr]_joint[1-7]`
    - `gripper_action`: `stage_mode`에 따라 활성/비활성 (`posture`에서는 비활성)
  - 현재 보상:
    - 왼팔 EE(`eepoint_l`) -> `flap_left + offset(0, 0.175, 0)` 접근
    - 오른팔 EE(`eepoint_r`) -> `flap_back + offset(0, -0.175, 0)` 접근
    - 그리퍼 닫힘 보상은 **양팔 모두 근접 시에만 활성** (게이팅)
    - 로봇 joint velocity 정규화
- `source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/reach/mdp/rewards.py`
  - 추가 함수:
    - `body_to_body_offset_distance_tanh`
    - `joint_pos_target_error_when_near_bodies`

## 3) 현재 학습 로직(핵심)
현재 `joint_pos_env_cfg.py`는 `stage_mode` 기반으로 단계 전환하도록 구조화됨.

- 위치: `source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/reach/config/ai_worker/joint_pos_env_cfg.py`
- 핵심 스위치:
  - `stage_mode = "posture" | "grasp" | "fold"`
  - `arm_scale`, `ee_std`, `near_distance`, `gripper_close_target`
  - `use_newton_multi_env_workaround`
  - 현재 값(최근 수정):
    - `stage_mode = "posture"`
    - `ee_std = 0.3`
    - `self.observations.policy.pose_command = None` (관측-보상 목표 불일치 제거)

### stage_mode별 동작
- `posture`
  - 양팔 EE 접근 보상만 사용
  - 그리퍼 액션 비활성(`gripper_action = None`)
  - `pose_command` 관측 비활성(`None`)
  - 자세/접근 학습용
- `grasp`
  - 양팔 EE 접근 보상 + 근접 게이팅된 그리퍼 닫힘 보상
  - 그리퍼 이진 액션 활성
  - 파지 학습용
- `fold`
  - `grasp` 구성 + flap 접힘 조인트(`fold_left_joint`) 목표 보상 추가
  - 접기 학습용

## 4) 주의사항
- 액션 차원이 기존(단팔) 대비 커졌기 때문에, 이전 체크포인트와 호환되지 않을 수 있음.
- `--visualizer` 옵션의 유효값은 `newton`, `rerun`, `omniverse` (`ov` 아님).
- Newton 뷰어는 기본적으로 IsaacLab `VisualizationMarkers`를 직접 지원하지 않음.
- Newton에서 현재 구성(로봇+박스+받침 articulation)으로 `num_envs>1` 실행 시
  `Invalid world ordering` 이슈가 발생할 수 있음.
  - 코드에서 우회 옵션: `use_newton_multi_env_workaround = True`
  - 단, 우회 후에도 환경/버전에 따라 다중 env가 실패할 수 있음.

## 5) 알려진 관찰 포인트
- 로그에 `Not all actuators are configured` 경고가 일부 케이스에서 발생할 수 있음.
- 로그에 fixed-base 관련 COM velocity 경고는 일반적으로 치명적 오류 아님.
- 팔이 극단 자세로 가면:
  - `arm_action scale`, `joint_vel weight`, `near_distance`를 우선 튜닝.

## 6) 다음 추천 튜닝
- `arm_action scale`: `0.12 -> 0.08~0.10`
- `near_distance`: `0.08 -> 0.06~0.10` 실험
- 그리퍼 목표(`close=0.9`)와 보상 가중치(`-0.02`) 동시 튜닝
- 필요 시 파지 성공(접촉 유지 시간) 보상 추가

## 7) 추가 메모: 왜 이 기능들을 물어봤고, 왜 쓰는가

### A. 단팔 reach에서 양팔+그리퍼로 바꾼 이유
- 목표가 단순 end-effector 도달이 아니라, 실제로 **박스 날개를 잡고(파지) 움직이는 조작**이기 때문.
- 단팔 reach만으로는 flap을 안정적으로 고정/접기 어려워, 양팔 지지와 그리퍼 개폐가 필요함.

### B. flap 타깃을 body+offset으로 둔 이유
- flap은 힌지로 움직이므로, 월드 고정점 타깃은 실제 조작점과 빠르게 어긋남.
- `flap_link + local offset`을 타깃으로 잡으면 날개가 움직여도 목표점이 따라가서
  “끝점 접근”이라는 과제가 유지됨.

### C. 접근 보상과 파지 보상을 분리(게이팅)한 이유
- 접근/파지를 동시에 최적화하면 초기 탐색에서 정책이 쉽게 정체(제자리 진동)됨.
- 그래서 “먼저 접근 성공 -> 그 다음 파지 보상 활성” 구조로 학습 난이도를 낮춤.
- 이는 sparse reward 문제를 줄이고, 성공 행동 시퀀스를 단계적으로 학습시키기 위한 설계임.

### D. stage_mode(posture/grasp/fold)를 코드에 넣은 이유
- 같은 파일에서 학습 단계를 명시적으로 전환하기 위해서.
- 실험 반복 시 매번 보상/액션 코드를 수동 수정하지 않게 하려는 목적.
- 실무적으로는:
  - `posture`: 양팔 접근 안정화
  - `grasp`: 접근 위에 파지 추가
  - `fold`: 파지 위에 flap 회전 목표 추가

### E. Newton 제약 대응 옵션을 둔 이유
- 현재 조합(로봇+박스+받침 articulation)에서 `num_envs>1`일 때
  Newton builder world ordering 오류가 발생.
- 그래서 `replicate_physics` 관련 우회 옵션을 코드에 넣어 실험 실패 원인을
  설정에서 빠르게 분기/확인하려고 함.
- 결론적으로 다중 env 안정화 전까지는 단일 env 또는 단계 분리 전략이 현실적.

### F. 튜닝 질문(왜 움직이지 않는가, 왜 부들대는가)을 반복한 이유
- 현재 문제는 “정답 행동 없음”이 아니라 “탐색이 약해 실제 이동이 안 나오는 상태”였음.
- 그래서 `arm_scale`, `ee_std`, reward weight, joint vel penalty를 조정해
  초기 움직임을 먼저 만들고 이후 정밀화하는 순서로 접근.

### G. 부모 cfg 상속을 끊은 이유
- 상위 `ReachEnvCfg` 변경이 AIWorker 실험에 예상치 못한 영향을 주지 않게 하기 위함.
- 독립 cfg로 바꿔 실험 재현성과 디버깅 안정성을 높임.

## 8) IsaacLab vs Newton 매칭 표 (현재 기준)

| 비교 축 | IsaacLab 측 코드 | Newton 측 코드 | 비고 |
|---|---|---|---|
| 학습 엔트리 | `train.py` | `scripts/reinforcement_learning/rsl_rl/train.py` | 둘 다 RSL-RL 학습 실행 |
| 플레이 엔트리 | `play.py` | `scripts/reinforcement_learning/rsl_rl/play.py` | 체크포인트 로딩/재생 |
| 환경 cfg | `stack_joint_pos_env_cfg_ai_worker.py` | `source/isaaclab_tasks/.../config/ai_worker/joint_pos_env_cfg.py` | obs/action/reward/termination 핵심 |
| reward 수식 | `flap_mdp.py` | `source/isaaclab_tasks/.../mdp/rewards.py` | Newton 측은 reach 기반 확장 |
| 로봇/씬 초기조건 | `scene_objects_cfg_ai_worker.py` | `source/isaaclab_assets/.../ai_worker.py` + `joint_pos_env_cfg.py` | Newton 측은 env cfg 내부에서 asset 교체 |
| PPO 하이퍼파라미터 | `rsl_rl_ppo_cfg_ai_worker.py` | `source/isaaclab_tasks/.../agents/rsl_rl_ppo_cfg.py` | runner/optimizer 비교 필요 |
| reward 로깅 | `reward_manager.py` | `reward_manager.py` + env cfg term 설정 | term 이름/가중치 일치 확인 필요 |

## 9) 항목별 Diff 체크리스트

### 1. 액션
- [ ] 액션 차원 동일한가 (단팔/양팔/그리퍼 포함 여부)
- [ ] 액션 스케일(`arm_scale`) 동일한가
- [ ] 그리퍼 액션 타입 동일한가 (`Binary`/`AbsBinary`/연속)

### 2. 보상
- [ ] 접근 보상 함수 동일한가 (`tanh`/L2)
- [ ] `std`, weight가 동일한가
- [ ] 게이팅 조건(근접 시 활성) 동일한가
- [ ] 패널티(`action_rate`, `joint_vel`) 크기/부호가 동일한가

### 3. 관측
- [ ] `pose_command` 포함 여부 동일한가
- [ ] target 관측과 reward target이 같은 기준 프레임인가
- [ ] 관측 노이즈가 동일한가

### 4. 종료/리셋
- [ ] `time_out`/success termination이 동일한가
- [ ] reset joint range/velocity range가 동일한가
- [ ] init pose(로봇/박스/받침)가 동일한가

### 5. PPO/학습
- [ ] batch size / horizon / lr / entropy coef 동일한가
- [ ] reward normalization, obs normalization 동일한가
- [ ] seed/device/num_envs 조건이 동일한가

### 6. 엔진 제약
- [ ] Newton 다중 env 제약(`world ordering`) 회피 전략 반영됐는가
- [ ] 같은 실험 조건에서 env 수를 맞췄는가

## 10) 앞으로 진행 순서(권장)

### 단계 1: 기준선 고정
1. `stage_mode="posture"`로 고정
2. `num_envs=1`로 Newton 안정 실행
3. 로그에서 아래 3개만 우선 확인
   - `Episode_Reward/end_effector_position_tracking`
   - `Episode_Reward/end_effector_position_tracking_fine_grained`
   - `Metrics/ee_pose/*` (참고용)

### 단계 2: 자세 학습 수렴
1. 접근 보상이 안정적으로 증가하는지 확인
2. 제자리 진동 시 `arm_scale`, `ee_std`, `action_rate`만 조정
3. 이 단계에서 그리퍼/접기 보상은 끄고 유지

### 단계 3: 파지 단계 전환
1. `stage_mode="grasp"`로 전환
2. 근접 게이팅 + 그리퍼 보상 활성
3. 접촉 유지 실패 시 그리퍼 stiffness/effort와 보상 가중치 튜닝

### 단계 4: 접기 단계 전환
1. `stage_mode="fold"`로 전환
2. flap joint 목표 보상 추가
3. 최종적으로 성공률/에피소드 길이/동작 안정성 비교

### 단계 5: 비교 분석 정리
1. IsaacLab baseline과 Newton 결과를 동일 지표로 표준화
2. 액션/보상/관측 차이가 결과에 미친 영향 기록
3. 최종 설정을 별도 cfg 파일로 고정
