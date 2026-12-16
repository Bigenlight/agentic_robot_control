# ARC: Agentic Robot Control 하네스

**처음 보는** 코딩 에이전트(Claude Code의 sonnet / opus / fable, 나중에는 OpenAI Codex CLI의 GPT 모델)가 **하네스(harness)만**
받은 상태에서 MuJoCo 로봇 팔을 실시간으로 조작하는 벤치마크 환경이다. 하네스는 지시문 `AGENTS.md`/`CLAUDE.md`와
로봇 도구(robot tools)로 이루어진다. 에이전트는 RGB 카메라 이미지만 보고 판단하고, 사람은 그 과정을 MuJoCo 뷰어로 지켜본다.
모델별로 성공률, 벽시계 시간(wall-clock), 시도 횟수, 도구 호출 수, 토큰과 비용을 비교한다.

**입력은 RGB 이미지다.** 물체 좌표 같은 시뮬레이터 상태는 주지 않는다. 다만 기본 프로파일에는 에이전트가 이미지에서 고른 픽셀의
3D 위치를 시뮬레이터의 깊이(depth) 값으로 알려 주는 `probe` 도구가 있다(즉 RGB + 고른 지점의 깊이). 깊이 없이 실험하려면
`--profile strict`를 쓴다(대신 한 번에 5 cm까지만 이동).

- **지금까지의 실험 결과**: [`results/`](results/)
- **다른 PC에서 실험하기 (Codex 등)**: [아래 절](#다른-pc에서-실험하기-codex-등)
- 하네스 구성과 다른 에이전트 연결법: [`harness/README.md`](harness/README.md) / 리포를 연 에이전트용 안내: [`AGENTS.md`](AGENTS.md)
- 인터페이스 계약(단일 기준 문서): [`docs/CONTRACT.md`](docs/CONTRACT.md)
- 설계 근거 조사: [`docs/research/`](docs/research/) (DexHarness, VIA 등 관련 하네스, 에이전트 CLI 격리, 환경 점검)

## 구조 (architecture)

```
 python -m arc.eval run  (벤치마크 러너, 에피소드 1회 = 아래 과정 1번)
   1) sim server 시작 ─────────────▶ python -m arc.server  (MuJoCo 물리 + 뷰어 + 렌더러 + judge, HTTP 127.0.0.1:8765)
   2) workspace 생성                     ▲  POST /tool/<name>       ▲ GET /admin/status (러너 전용 토큰)
      ~/.cache/agentic_robot_control/    │                          │
      workspaces/<run_id>/               │ HTTP                     │
        AGENTS.md = CLAUDE.md (하네스)    │                          │
        frames/  notes.md  .git/   arc.harness.mcp_server (MCP stdio 서버 "robot")
   3) 에이전트 실행 (격리 홈)               ▲
      claude -p ... / codex exec ...  ───┘  도구: get_task_info, observe, probe, move_to, move_by, gripper, go_home, finish
   4) 에피소드 종료 감지 → 에이전트 종료 → runs/<run_id>/result.json + runs/results.csv
```

- **MCP** (Model Context Protocol): 에이전트 CLI가 외부 도구를 붙이는 표준. 같은 도구를 셸에서 쓰는
  `python -m arc.harness.cli <tool> ...`도 있다.
- 에이전트는 **TCP**(tool centre point, 두 손가락 패드의 중점) 목표 위치와 yaw를 제안한다. 서버(host)가 검증하고
  **IK**(inverse kinematics, 역기구학)를 푼 뒤 짧은 동작을 실제 속도로 실행하고, 측정된 결과와 새 이미지를 돌려준다.
  한계를 넘는 요청은 텍스트로 거절되며, 이때 로봇은 움직이지 않는다.
- 성공 여부는 서버 안의 **judge**(특권 정보로 판정하는 심판)가 정한다. 에이전트의 `finish`는 "끝났다"는 주장을 제출할 뿐이다.
  물체의 실제 위치(ground truth)는 에이전트에게 절대 전달되지 않는다.

## 빠른 시작 (quickstart)

```bash
git clone https://github.com/Bigenlight/agentic_robot_control.git
cd agentic_robot_control
# 1) 설치 (한 번만): Python 환경, 시뮬레이션 점검, 격리된 에이전트 홈 준비. git과 uv 필요, 모델 호출 없음
scripts/setup.sh
# 2) 태스크 목록
.venv/bin/python -m arc.eval list-tasks -v
# 3) 시뮬레이터만 띄워 직접 조작해 보기 (뷰어 창이 뜸)
scripts/run_sim.sh cube_triple/task1_single_pnp 0
#    다른 터미널에서:
.venv/bin/python -m arc.harness.cli get_task_info
.venv/bin/python -m arc.harness.cli move_by --dz 0.05 --note "lift a little"
# 4) 에이전트 한 명을 지켜보며 실행 (뷰어 + 이 터미널의 에이전트 TUI)
scripts/agent_interactive.sh cube_triple/task1_single_pnp sonnet claude
#    = .venv/bin/python -m arc.eval run --interactive --client claude --model sonnet --effort low \
#        --task cube_triple/task1_single_pnp --seed 0
#    에피소드가 끝나면 TUI를 종료해야(/exit, Ctrl-D, Ctrl-C 두 번) result.json이 기록된다.
# 5) 헤드리스 벤치마크 (자동 종료와 기록, 뷰어는 기본으로 켜짐. --no-viewer로 끌 수 있음)
.venv/bin/python -m arc.eval run --client claude --model sonnet --effort low \
    --task cube_triple/task1_single_pnp --seed 0 --trials 3
MODELS="sonnet opus fable" TASKS="cube_triple/task1_single_pnp tabletop/apple_in_bowl" TRIALS=3 \
    scripts/bench_claude.sh            # 모델 × 태스크 × 시도 반복, 끝나면 report 출력
# 6) 결과 표 (무효 시도는 기본으로 빠짐)
.venv/bin/python -m arc.eval report            # --csv A B: 여러 PC 결과 합치기, --only-clean: 무결성 위반 제외, --include-invalid: 무효 시도 포함
# 7) Codex 격리 점검 (API 호출 없음): 모델이 보게 될 도구/스킬/서브에이전트를 렌더링해 확인
.venv/bin/python -m arc.eval preflight --model gpt-6-luna
# 8) 영상 (사람용, 에이전트는 못 봄)
.venv/bin/python -m arc.eval.replay runs/<run_id>     # 끝난 run의 액션을 새 시뮬에 다시 보내 runs/<run_id>/replay.mp4 생성
                                                      # (모델 호출 없음, 무료. 멈춰 있던 시간은 잘라냄)
.venv/bin/python -m arc.eval run ... --record         # 실제 run을 실시간 그대로 runs/<run_id>/video.mp4로 녹화
```

TUI는 terminal UI, 즉 터미널 안의 대화형 화면을 말한다.

## 다른 PC에서 실험하기 (Codex 등)

Linux(Ubuntu 24.04)에서만 확인했다. `git`, [`uv`](https://docs.astral.sh/uv/), Codex CLI가 필요하고, 영상까지 만들려면 `ffmpeg`도 필요하다.

```bash
# 1) 설치. 끝에 Codex 로그인 명령을 출력하면 그대로 한 번 실행하고 setup_bench_homes.sh를 다시 실행
scripts/setup.sh
scripts/setup_bench_homes.sh          # "isolation: OK"와 이 계정에서 쓸 수 있는 모델 목록이 나와야 함
# 2) 한 번만 돌려 확인 (뷰어가 뜸)
.venv/bin/python -m arc.eval run --client codex --model <slug> --effort low --task cube_triple/task1_single_pnp --seed 0
# 3) 본 실험: results/에 있는 Claude 결과와 같은 과제, 같은 시드
MODELS="<slug1> <slug2>" SEED=0 TRIALS=3 \
  TASKS="cube_triple/task2_triple_pnp cube_triple/task4_cycle cube_triple/task5_stack tabletop/apple_in_bowl tabletop/can_on_plate" \
  scripts/bench_codex.sh
# 4) 결과를 커밋할 수 있는 폴더로 내보내기 (CSV, 도구 호출 기록, 영상. 인증 정보와 이미지는 제외)
.venv/bin/python -m arc.eval export --label pc2 --out results/<날짜>_codex_pc2
# 5) 모든 PC의 결과를 한 표로 비교
.venv/bin/python -m arc.eval report --csv results/*/results.csv
```

공정하게 비교하려면:
- 표의 `harness` 값(에이전트가 보는 모든 내용의 해시)이 같은 행끼리만 비교한다. 다르면 `report`가 경고한다.
- Codex는 항상 셸을 쓸 수 있다. 같은 조건의 Claude 결과는 `EXTRA="--allow-bash" scripts/bench_claude.sh`로 얻는다.
- Codex 로그인은 다른 폴더로 복사하지 않는다. 갱신 토큰이 일회용이라 한쪽이 로그아웃된다. 그래서 벤치마크용 홈은 따로 로그인한다.

`arc.eval run`의 주요 옵션: `--client claude|codex`, `--model`, `--effort low`, `--task`, `--seed`, `--profile default|strict`,
`--trials N`(시드 S..S+N-1을 순서대로 실행), `--no-viewer`, `--interactive`, `--timeout-s`(기본값은 프로파일의
`max_wall_time_s` + 300초), `--port 8765`, `--allow-bash`(Claude에 Bash 도구 추가, 기본은 꺼짐. Codex와 셸 조건을 맞춘
비교용), `--codex-sandbox bypass|workspace-write`(Codex 셸 샌드박스, 기본 bypass; 아래 격리 절 참고),
`--allow-unknown-model`(Codex: 이 로그인의 모델 목록에 없는 slug도 실행), `--keep-server`,
`--grace-s 90`(에피소드가 끝난 뒤 에이전트가 스스로 종료하도록 기다리는 시간), `--max-turns`, `--dry-run`(실행하지 않고
실제로 실행될 바이너리 경로, 명령, 환경 변수, 프롬프트만 출력).

중단: Ctrl-C, SIGTERM, SIGHUP 모두 같은 경로로 처리한다. 에이전트와 서버를 정리하고 부분 결과(`valid=false`,
`invalid_reasons=["interrupted"]`)를 남긴 뒤 종료 코드 130으로 끝난다. 서버와 에이전트 프로세스에는 `PR_SET_PDEATHSIG`
(부모 프로세스가 죽으면 자식에게 신호를 보내는 Linux 기능)를 걸어 두어, 러너가 강제 종료(SIGKILL)되어도 함께 종료된다.
`scripts/bench_*.sh`는 종료 코드 130을 받거나 신호를 받으면 반복을 멈춘다.

### 태스크 (task)
| 이름 | 로봇 | 내용 |
|---|---|---|
| `cube_triple/task1_single_pnp` … `task5_stack` | UR5e + Robotiq 2F-85 | OGBench cube-triple 복원판. 빨강/파랑/주황 큐브를 같은 색의 반투명 "ghost" 목표 위치로 옮김 (task5 = 3단 쌓기) |
| `arch/task1_standing`, `task2_lying` | UR5e + Robotiq 2F-85 | **어려운 과제.** 직사각형 블록 3개로 아치(기둥 2개 + 가로대) 만들기. 목표 표시가 없어 위치와 간격을 직접 정해야 함. task1은 기둥이 서 있고, task2는 셋 다 누워 있어 손을 기울여(`tilt`) 세워야 함 |
| `tabletop/apple_in_bowl`, `can_on_plate`, `fruits_in_bowl` | Franka Panda | RoboCasa/Objaverse 물체로 하는 pick-and-place |

## 결과 파일과 지표 (metrics)

`runs/<YYYYmmdd_HHMMSS>_<client>-<model>-<effort>_<task>_s<seed>/`
- `trace.jsonl`: 도구 호출 하나당 한 줄(인자, 응답, 시간). `frames/`에는 에이전트가 실제로 본 PNG가 그대로 저장된다.
  특권 judge 스냅샷은 에피소드 중에는 메모리에만 두고, 끝난 뒤 `judge_trace.jsonl`에 쓴다.
- `episode.json`: 서버가 집계한 값. `success`, `end_reason`, `time_to_success_s`, `n_actions`, `n_grasp_attempts`,
  `n_finish_attempts`, `n_rejected`, `n_guarded_stops`, 도구별 호출 수.
- `result.json`: episode.json + client/model/effort/prompt, `wall_time_s`(에이전트 프로세스 시간), 에이전트 종료 코드와 종료 사유,
  사용량(Claude: `total_cost_usd`, `num_turns`, `usage`, `duration_ms` / Codex: `turn.completed` usage 합계. 러너가 턴 도중에
  Codex를 멈춘 경우에는 세션 rollout의 누적 `token_count`를 쓴다), 에이전트 로그 기준 도구 호출 수, 무결성 플래그(integrity flags).
  추가 필드:
  - `valid` / `invalid_reasons`: 이 시도가 "요청한 모델의 실제 시도"인지. 무효 = 러너 중단(`interrupted`), 시뮬레이터 서버 죽음
    (`server_died`), API·로그인·모델 사용 불가 오류(`api_error`, 이미 judge 성공한 경우는 제외), 도구 호출이 하나도 없음
    (`no_tool_calls`). timeout이나 예산 소진은 에이전트의 실패이므로 유효하다. 무결성 위반은 무효가 아니라 따로 표시한다.
  - `capabilities`: 로봇 도구 외에 에이전트가 가진 능력. `files`(Claude 기본: Read/Write/Edit/Glob/Grep) 또는
    `files+shell`(Claude `--allow-bash`, Codex는 항상). `sandbox`: 에이전트 명령의 OS 샌드박스(`none` 또는 `workspace-write`).
  - `n_shell_commands`(셸 명령 수), `progress`(judge 진행도 0..1), `model_resolved`와 `model_resolved_source`(Claude는 로그의
    `modelUsage`, Codex는 세션 rollout의 `turn_context.model`), `result_subtype`, `result_is_error`, `api_error_status`,
    `permission_denials`, `n_turn_failed`, `n_batched_rejected`, `n_partial_moves`.
  - `harness_sha` + `harness_parts`: 에이전트가 볼 수 있는 모든 것의 해시. 공유 지시문, 패밀리 힌트, 프롬프트, 도구 설명과
    MCP 스키마(`arc/harness/client.py`, `mcp_server.py`, `cli.py`), 서버 응답 문구(`arc/server/tools.py`), 장면 텍스트(지시문, 로봇과
    카메라 설명, 경계), 프로파일(resolved).
  - Codex: `codex_preflight`(실행 전 점검 요약), `codex_model_catalog`(이 로그인에서 쓸 수 있는 slug).
- `agent_events.jsonl`(Claude stream-json, Codex `--json`; base64 이미지는 실행 직후 크기만 적힌 자리표시로 바뀐다. 이미지
  원본은 `frames/`에 있다), `agent_stderr.txt`, `prompt.txt`, `agent_cmd.json`(실행 명령, workspace 경로, 격리 관련 환경 변수),
  `mcp.json`과 `last_message.txt`(실제 파일은 `.bench/agent_io/<workspace id>/`에 있고 run 폴더에는 링크만 둔다. 에이전트의 `ps`에 run 이름이 드러나지 않게), `server.log`, `workspace_notes.md`(에이전트가 쓴 notes.md 사본). Codex는 `codex_preflight.json`과
  `codex_rollout.jsonl`(세션 기록. 다음 에이전트가 못 읽도록 `.bench/codex_home`에서 run 폴더로 옮김)도 남긴다.
- `runs/results.csv`: 에피소드마다 한 줄. `report`는 (client, model, model_resolved, effort, capabilities, profile, harness_sha, task)
  묶음별로 시도 수, 성공률, 평균 progress, **TTS**(time to success: 첫 도구 호출부터 judge 성공까지)의 중앙값, 평균 action,
  grasp, finish 시도, 도구 호출 수, 셸 명령 수, 비용, 토큰을 표로 낸다. 하네스 버전, 프로파일, 도구 조건이 다른 시도는 섞이지
  않는다. 무효 시도는 기본으로 빼고 개수만 알려 준다(`--include-invalid`로 포함).
  토큰은 Claude는 input+output+cache, Codex는 input+output으로 센다. Codex는 ChatGPT 로그인이라 비용 정보가 없다.

**무결성 플래그 (integrity flags)**: 에이전트 로그에서 다음을 검사한다. workspace 밖 경로에 대한 Read/Glob/Grep/Write,
셸 명령으로 시뮬레이터 내부(`arc/server`, `.venv`, `episode.json`, `admin_token` 등)에 접근, 시뮬레이터 HTTP를 직접 호출
(`curl 127.0.0.1...`), 허용되지 않은 도구(Bash 미허용인데 사용, WebSearch 등), 추가 MCP 서버 연결, 로봇 MCP 연결 실패.
**서브에이전트 활동**(Claude의 Agent/Task 도구나 sidechain 메시지, `subagent_stats.spawned>0`, Codex의 collaboration 도구,
collab 항목, 추가 thread)도 hard 위반이다. 서브에이전트는 다른 모델을 쓸 수 있어 요청한 모델의 측정이 아니게 되기 때문이다.
이런 hard 위반이 하나라도 있으면 `integrity_ok=false`가 된다.

## 하네스 설계 요약 (harness design)

- **공유 지시문** [`harness/template/AGENTS.md`](harness/template/AGENTS.md)(약 100줄)은 각 workspace에 `AGENTS.md`와
  `CLAUDE.md`로 복사된다. DexHarness의 pre-training 원칙에 따라 태스크 이름과 장면별 숫자는 넣지 않았다
  ([`docs/research/dexharness.md`](docs/research/dexharness.md) 1, 5, 10절). 들어 있는 내용:
  역할(실시간, 사람이 관찰 중, 자율 수행), 도구 계약(좌표계, 단위, yaw 규약, TCP, host가 검증하는 한계와 거절, 매 동작 뒤 이미지,
  픽셀 격자, `+` TCP 표식, probe와 plane 모드), 범용 조작 절차
  (관찰 → `get_task_info` 1회 → 두 개 이상의 시점에서 물체를 찾고 probe → 계획 → 안전 높이에서 접근 → wrist 뷰로 yaw 정렬
  → guarded 하강 → 잡기 → tactile과 **test lift**로 잡기 검증("IK가 성공했다는 것이 잡았다는 증거는 아니다") → 안전 높이로 운반
  → 내려놓고 놓기 → 후퇴 → 두 개 이상의 시점에서 확인 → finish), 쌓기와 놓기 팁, 실패 복구, 규칙(로봇 도구만 사용,
  workspace 밖 파일과 시뮬레이터 소스 금지, 한 번에 동작 하나, 눈으로 확인하기 전에는 성공 주장 금지, 예산 관리, notes.md).
- **패밀리 힌트**(태스크 계열별 힌트) [`harness/tasks/<family>.md`](harness/tasks/)는 프롬프트 뒤에 붙는다
  (DexHarness의 post-training에 해당). 물체 종류와 전략 정도만 쓰고 숫자는 쓰지 않는다.
- **프롬프트**는 레지스트리의 태스크 지시문, 패밀리 힌트, 그리고 "Use the robot tools; follow AGENTS.md/CLAUDE.md." 한 줄로 이루어진다.
  러너가 `get_task_info`를 직접 부르지 않는 이유는 그 호출이 에피소드 시계를 시작시키기 때문이다.
- 도구 설명(모델이 실제로 읽는 문구)은 [`arc/harness/client.py`](arc/harness/client.py)의 `TOOL_DOCS`에 있고,
  `get_task_info`는 수치(카메라 보정, 작업공간 경계, 동작 한계, 예산)를 텍스트로 준다. 하네스 문서는 이것들과 모순되지 않게 짧게 유지한다.
- 관련 하네스 조사([`docs/research/related_harnesses.md`](docs/research/related_harnesses.md) 3절)의 권고도 반영했다.
  픽셀 격자와 probe로 공간을 잡게 하고, 매 동작 뒤 측정값과 이미지를 돌려주고, 거절은 같은 대화 안으로 돌려주고,
  `note`를 필수로 받고, judge가 판정하고, 성공한 시도 기준으로 시간, 호출 수, 비용을 기록한다.
- 하네스를 개선할 때: `runs/*/trace.jsonl`, `frames/`, `workspace_notes.md`, `result.json`의 `agent_final_message`를 읽고
  `harness/template/AGENTS.md`를 수정한다. 버전은 `harness_sha`로 구분한다.

## 격리 (isolation): 에이전트는 하네스만 본다

[`docs/research/agent_cli_isolation.md`](docs/research/agent_cli_isolation.md)에서 검증한 방법을 그대로 쓴다.
- **Claude Code**: `CLAUDE_CONFIG_DIR=.bench/claude_home`(복사한 credentials 사용. `.bench/claude_oauth_token`이 있으면
  `CLAUDE_CODE_OAUTH_TOKEN`을 대신 사용), 실행 전마다 workspace trust 등록, `--strict-mcp-config --mcp-config`(로봇 서버만 연결),
  `--tools Read,Write,Edit,Glob,Grep`(Bash, WebFetch, Agent 없음), `--disable-slash-commands`,
  `--permission-mode bypassPermissions`, 환경 변수 `CLAUDE_CODE_DISABLE_AUTO_MEMORY/BUNDLED_SKILLS/CRON=1`.
  사용자 전역 `~/.claude/CLAUDE.md`는 로드되지 않는다.
- **에이전트 환경 변수**(두 클라이언트 공통): 물려받은 `CLAUDE*`(상위 세션의 `CLAUDECODE`, `CLAUDE_PID`, `CLAUDE_EFFORT=xhigh`,
  `CLAUDE_CODE_*` 등), `ARC_*`, `CODEX_*`, 모델을 바꿔치기하는 `ANTHROPIC_MODEL`/`ANTHROPIC_DEFAULT_*`를 지운 뒤 러너 값만 넣는다.
- **Codex CLI**: `CODEX_HOME=.bench/codex_home`(전용 로그인 + 최소 config.toml)과 **`HOME=~/.cache/agentic_robot_control/codex_user_home`(빈 폴더, 리포 밖)**.
  실제 HOME을 쓰면 Codex가 `~/.agents/skills`의 개인 스킬 23개를 모든 세션에 노출한다(검증함). 바이너리는
  `/usr/lib/chatgpt/resources/codex`(snap 0.114는 너무 오래됨. `ARC_CODEX_BIN`으로 바꿀 수 있음). 추가 격리 플래그(0.169에서
  `codex debug prompt-input`으로 검증):
  - `--disable apps`: 깨끗한 CODEX_HOME에서도 ChatGPT 계정의 커넥터(Gmail, Calendar, GitHub, Slack 등 204개 도구)가
    `mcp__codex_apps__*` 지연 로드(deferred) 도구로 보였다. 이 플래그로 사라진다. `--disable plugins`: 플러그인 추천 목록 제거.
  - `-c agents.enabled=false`: 서브에이전트 도구(`spawn_agent`, `followup_task`, `wait_agent` 등) 제거. 모델 목록에서
    `multi_agent_version=v2`인 모델(gpt-6-luna, gpt-5.6-terra)은 이 도구를 받는데, `--disable multi_agent(_v2)`로는 안 없어진다.
  - `-c skills.bundled.enabled=false`(기본 내장 스킬 imagegen, skill-installer 등 제거; Claude의 BUNDLED_SKILLS=1과 같은 조건),
    `-c web_search="disabled"`, `--disable image_generation`.
  - MCP는 `-c mcp_servers.robot.*`로 등록하고 `default_tools_approval_mode="approve"`를 준다(이게 없으면 action 도구가 승인
    대기에 걸려 실패함). 그 밖에 `--json`, `--skip-git-repo-check`, `-C <workspace>`.
  - **사전 점검(preflight)**: 매 실행 전에 같은 플래그로 `codex debug prompt-input`(모델이 첫 턴에 보는 입력을 렌더링,
    API 호출 없음)을 돌려, CODEX_HOME 밖의 스킬, 커넥터 도구, 서브에이전트 도구, workspace 밖의 AGENTS.md가 하나라도 보이면
    아무것도 띄우지 않고 실패한다. 결과는 `codex_preflight.json`. 모델 slug도 `codex debug models`(이 로그인의 모델 목록)로
    먼저 확인한다. 이 점검을 직접 해 보려면 `python -m arc.eval preflight --model <slug>`.
  - 남는 도구: `exec`(JavaScript로 도구를 호출하는 Codex의 기본 방식. 안에 셸 `exec_command`, `apply_patch`, `view_image`,
    MCP 리소스 도구), `wait`, `request_user_input`, (gpt-6-luna) `clock.sleep`, 그리고 로봇 MCP 도구.
  - **샌드박스**: 기본은 `--dangerously-bypass-approvals-and-sandbox`(샌드박스 없음). `--codex-sandbox workspace-write`
    (`-s workspace-write`, 쓰기는 workspace와 /tmp만, 셸 명령은 네트워크 차단)를 시험했다. 로봇 MCP 서버는 샌드박스 밖에서
    돌기 때문에 정상 동작했다(실제 호출로 확인). 그러나 이 머신에서는 Codex의 bubblewrap 샌드박스 자체가 시작하지
    못한다(`bwrap: loopback: Failed RTM_NEWADDR: Operation not permitted`. 원인은
    `kernel.apparmor_restrict_unprivileged_userns=1`로 비특권 user namespace가 막혀 있기 때문). 그래서 에이전트의 셸 명령이
    전부 실패하므로 기본값은 bypass다. workspace-write를 고르면 러너가 실행 전에 `codex sandbox ... -- true`로 자가 점검하고,
    실패하면 실행하지 않는다.
- **workspace**: repo **밖**(`~/.cache/agentic_robot_control/workspaces/<무작위 16자 id>`)에 있고 `git init`으로 만든다.
  이름이 무작위라 에이전트가 자기 cwd에서 태스크, 모델, run id를 알 수 없다. id와 run의 대응은 run 폴더(`result.json`의
  `workspace`, `agent_cmd.json`의 `cwd`)에만 있다. git 루트이므로 Codex는 상위 디렉터리의 `~/AGENTS.md`를 읽지 않는다(preflight가
  매번 확인). Claude는 workspace의 `CLAUDE.md`만 프로젝트 지시문으로 읽는다.
- **admin 토큰**(러너가 judge 상태를 묻는 `/admin/*` 열쇠): 러너가 만들어 메모리에 두고, `.bench/tokens/<무작위>`(0600)
  파일로 서버에 넘긴다(`ARC_ADMIN_TOKEN_FILE`). 서버는 시작할 때 읽고 바로 지운다. 그래서 실행 중에는 디스크에도,
  `/proc/<pid>/environ`(같은 사용자의 프로세스가 읽을 수 있는 환경 변수)에도 토큰이 없다. `--keep-server`일 때만 에피소드가
  끝난 뒤 `run_dir/admin_token`에 쓴다. 토큰을 모르는 예전 서버가 직접 `admin_token`을 쓴 경우에는 그 파일을 쓴다.
- 인증 주의: Codex는 벤치마크용 홈에 따로 로그인한다(`setup_bench_homes.sh`가 명령을 알려 준다). Claude는 credentials를 복사하므로
  원래 로그인과 refresh token을 공유한다. 한쪽이 로그아웃되면
  `scripts/setup_bench_homes.sh`를 다시 실행하거나 `claude setup-token`으로 만든 토큰을 `.bench/claude_oauth_token`에 저장한다.
  `.bench/`는 gitignore되어 있다(자격 증명 포함).

## Codex 테스트 방법

```bash
.venv/bin/python -m arc.eval run --client codex --model <정확한-모델-slug> --effort low --task cube_triple/task1_single_pnp
MODELS="<slug1> <slug2>" TRIALS=3 scripts/bench_codex.sh
.venv/bin/python -m arc.eval run --client codex --model <slug> --interactive --task tabletop/apple_in_bowl
```
- **모델 slug(모델 식별 문자열)**: 쓸 수 있는 모델은 계정과 시점에 따라 다르다. 2026-12-15에는 한 ChatGPT 로그인에서 `gpt-6-luna`,
  `gpt-5.6-luna`, `gpt-5.6-terra`만 되고 `gpt-6.1-sol`, `gpt-6-sol`, `gpt-6-astra`는 "not supported when using Codex with a
  ChatGPT account"로 거부되었다. 12-16에는 같은 계정의 목록에 sol과 astra도 나타났지만, 실제로 응답하는지는 아직 확인하지 못했다.
  러너는 목록에 없는 slug를 서버를 띄우기 전에 거절한다(`--allow-unknown-model`로 무시 가능). 지금 쓸 수 있는 목록은
  `python -m arc.eval preflight`의 `available_models`로 볼 수 있다.
- Codex는 비용 필드가 없어 `cost_usd`가 비고, 토큰과 벽시계 시간만 기록된다. 셸 도구는 끌 수 없어서(`capabilities=files+shell`)
  셸 명령 수(`n_shell_commands`)를 세고 무결성 플래그로 감시한다. Claude와 같은 조건으로 비교하려면 Claude를
  `--allow-bash`(벤치 스크립트에서는 `EXTRA="--allow-bash"`)로 돌린다.
- 대화형(`--interactive`) Codex는 TUI 세션 기록(`rollout-*.jsonl`, 실행 후 run 폴더의 `codex_rollout.jsonl`로 옮김)에서
  사용량을 가능한 범위에서(best effort) 파싱한다. Claude 대화형은 `.bench/claude_home/projects/*/<session>.jsonl`에서 파싱한다(비용 정보 없음).

## 프로파일 (profile)

`harness/profiles/default.yaml`: 호출당 최대 이동 0.15 m, depth probe 사용, 200 actions, 40분.
`strict.yaml`: 호출당 5 cm / 0.35 rad, probe는 RGB와 평면 교차만 사용(Astranomy/DexHarness 방식).
`--profile strict`로 고른다.

## 개발 (development)

- 개발자와 개발용 에이전트를 위한 안내는 [`CLAUDE.md`](CLAUDE.md)와 [`AGENTS.md`](AGENTS.md)에 있다. 이 두 파일은 **테스트 대상 에이전트의 하네스가 아니다**.
- 테스트: 각 파일을 직접 실행한다. 예: `.venv/bin/python tests/test_eval.py`. 전체 실행:
  `for f in tests/test_*.py; do MUJOCO_GL=egl .venv/bin/python "$f" || break; done`
- 레이아웃: `arc/server`(시뮬레이터 서버), `arc/control`(IK와 모션), `arc/scenes` + `assets/`(태스크),
  `arc/robots`, `arc/perception`(카메라 보정, 오버레이), `arc/harness`(MCP와 CLI 클라이언트), `arc/eval`(러너, 로그 파싱, 리포트),
  `harness/`(template, tasks, profiles), `scripts/`, `runs/`(이 PC의 원본 결과, gitignore됨), `results/`(내보내서 커밋한 결과).
