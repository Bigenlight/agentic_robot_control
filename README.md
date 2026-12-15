# ARC: Agentic Robot Control 하네스

**처음 보는** 코딩 에이전트(Claude Code의 sonnet / opus / fable, 나중에는 OpenAI Codex CLI의 GPT 모델)가 **하네스(harness)만**
받은 상태에서 MuJoCo 로봇 팔을 실시간으로 조작하는 벤치마크 환경이다. 하네스는 지시문 `AGENTS.md`/`CLAUDE.md`와
로봇 도구(robot tools)로 이루어진다. 에이전트는 RGB 카메라 이미지만 보고 판단하고, 사람은 그 과정을 MuJoCo 뷰어로 지켜본다.
모델별로 성공률, 벽시계 시간(wall-clock), 시도 횟수, 도구 호출 수, 토큰과 비용을 비교한다.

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
cd ~/Downloads/agentic_robot_control
# 0) 의존성: .venv 이미 있음 (uv sync). 모든 명령은 .venv/bin/python 사용
# 1) 격리된 에이전트 홈 준비 (한 번만; ~/.claude, ~/.codex는 읽기/복사만 함)
scripts/setup_bench_homes.sh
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
# 6) 결과 표
.venv/bin/python -m arc.eval report            # --only-clean: 무결성 위반 시도 제외
```

TUI는 terminal UI, 즉 터미널 안의 대화형 화면을 말한다.

`arc.eval run`의 주요 옵션: `--client claude|codex`, `--model`, `--effort low`, `--task`, `--seed`, `--profile default|strict`,
`--trials N`(시드 S..S+N-1을 순서대로 실행), `--no-viewer`, `--interactive`, `--timeout-s`(기본값은 프로파일의
`max_wall_time_s` + 300초), `--port 8765`, `--allow-bash`(Claude에 Bash 도구 추가, 기본은 꺼짐), `--keep-server`,
`--grace-s 90`(에피소드가 끝난 뒤 에이전트가 스스로 종료하도록 기다리는 시간), `--max-turns`, `--dry-run`(실행하지 않고
명령과 프롬프트만 출력).

### 태스크 (task)
| 이름 | 로봇 | 내용 |
|---|---|---|
| `cube_triple/task1_single_pnp` … `task5_stack` | UR5e + Robotiq 2F-85 | OGBench cube-triple 복원판. 빨강/파랑/주황 큐브를 같은 색의 반투명 "ghost" 목표 위치로 옮김 (task5 = 3단 쌓기) |
| `tabletop/apple_in_bowl`, `can_on_plate`, `fruits_in_bowl` | Franka Panda | RoboCasa/Objaverse 물체로 하는 pick-and-place |

## 결과 파일과 지표 (metrics)

`runs/<YYYYmmdd_HHMMSS>_<client>-<model>-<effort>_<task>_s<seed>/`
- `trace.jsonl`: 도구 호출 하나당 한 줄(인자, 응답, 시간, 특권 judge 스냅샷). `frames/`에는 에이전트가 실제로 본 PNG가 그대로 저장된다.
- `episode.json`: 서버가 집계한 값. `success`, `end_reason`, `time_to_success_s`, `n_actions`, `n_grasp_attempts`,
  `n_finish_attempts`, `n_rejected`, `n_guarded_stops`, 도구별 호출 수.
- `result.json`: episode.json + client/model/effort/prompt, `wall_time_s`(에이전트 프로세스 시간), 에이전트 종료 코드와 종료 사유,
  사용량(Claude: `total_cost_usd`, `num_turns`, `usage`, `duration_ms` / Codex: `turn.completed` usage 합계),
  에이전트 로그 기준 도구 호출 수, 무결성 플래그(integrity flags), `harness_sha`(하네스 문서 버전 해시).
- `agent_events.jsonl`(Claude stream-json, Codex `--json`), `agent_stderr.txt`, `prompt.txt`, `agent_cmd.json`, `mcp.json`,
  `server.log`, `workspace_notes.md`(에이전트가 쓴 notes.md 사본).
- `runs/results.csv`: 에피소드마다 한 줄. `report`가 (client, model, effort, task)별로 시도 수, 성공률,
  **TTS**(time to success: 첫 도구 호출부터 judge 성공까지)의 중앙값, 평균 action, grasp, finish 시도, 도구 호출 수, 비용, 토큰을 표로 낸다.
  토큰은 Claude는 input+output+cache, Codex는 input+output으로 센다. Codex는 ChatGPT 로그인이라 비용 정보가 없다.

**무결성 플래그 (integrity flags)**: 에이전트 로그에서 다음을 검사한다. workspace 밖 경로에 대한 Read/Glob/Grep/Write,
셸 명령으로 시뮬레이터 내부(`arc/server`, `.venv`, `episode.json`, `admin_token` 등)에 접근, 시뮬레이터 HTTP를 직접 호출
(`curl 127.0.0.1...`), 허용되지 않은 도구(Bash 미허용인데 사용, WebSearch 등), 추가 MCP 서버 연결, 로봇 MCP 연결 실패.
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
  상위 Claude 세션의 `CLAUDE_CODE_*` 환경 변수는 제거한다. 사용자 전역 `~/.claude/CLAUDE.md`는 로드되지 않는다.
- **Codex CLI**: `CODEX_HOME=.bench/codex_home`(auth.json + 최소 config.toml), 바이너리는 `/usr/lib/chatgpt/resources/codex`
  (snap 0.114는 너무 오래됨. `ARC_CODEX_BIN`으로 바꿀 수 있음), MCP는 `-c mcp_servers.robot.*`로 등록하고
  `default_tools_approval_mode="approve"`를 준다(이게 없으면 action 도구가 승인 대기에 걸려 실패함). 그 밖에 `--json`,
  `--skip-git-repo-check`, `--ephemeral`, `-C <workspace>`, `--dangerously-bypass-approvals-and-sandbox`를 쓴다.
- workspace는 repo **밖**에 있고 `git init`으로 만든다. 그래서 Codex는 workspace를 프로젝트 루트로 보고
  상위 디렉터리의 `~/AGENTS.md`를 읽지 않는다. Claude는 workspace의 `CLAUDE.md`만 프로젝트 지시문으로 읽는다.
- 인증 주의: 복사한 credentials는 원래 로그인과 refresh token을 공유한다. 한쪽이 로그아웃되면
  `scripts/setup_bench_homes.sh`를 다시 실행하거나 `claude setup-token`으로 만든 토큰을 `.bench/claude_oauth_token`에 저장한다.
  `.bench/`는 gitignore되어 있다(자격 증명 포함).

## Codex 테스트 방법

```bash
.venv/bin/python -m arc.eval run --client codex --model <정확한-모델-slug> --effort low --task cube_triple/task1_single_pnp
MODELS="<slug1> <slug2>" TRIALS=3 scripts/bench_codex.sh
.venv/bin/python -m arc.eval run --client codex --model <slug> --interactive --task tabletop/apple_in_bowl
```
- **모델 slug(모델 식별 문자열) 주의**: "sol"과 "astra"는 현재 ChatGPT 로그인에서 해당 slug를 찾을 수 없었다
  (`gpt-6-sol`, `gpt-5.6-sol`, `gpt-6-astra`는 "not supported when using Codex with a ChatGPT account"로 거부됨).
  이 계정에서 확인된 slug는 `gpt-6-luna`, `gpt-5.6-luna`, `gpt-5.6-terra` 등이다. 정확한 slug를 `--model`로 그대로 넘기면 된다.
- Codex는 비용 필드가 없어 `cost_usd`가 비고, 토큰과 벽시계 시간만 기록된다. 셸 도구는 끌 수 없어서 대신 무결성 플래그로 감시한다.
- 대화형(`--interactive`) Codex는 TUI 세션 기록(`.bench/codex_home/sessions/**/rollout-*.jsonl`)에서 사용량을
  가능한 범위에서(best effort) 파싱한다. Claude 대화형은 `.bench/claude_home/projects/*/<session>.jsonl`에서 파싱한다(비용 정보 없음).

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
  `harness/`(template, tasks, profiles), `scripts/`, `runs/`(결과, gitignore됨).
