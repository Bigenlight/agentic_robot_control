# 실험 결과

![Opus가 큐브 3개를 옮기는 모습 (2배속)](demo.gif)

| 폴더 | 내용 |
|---|---|
| [`2026-12-15_claude_pc1/`](2026-12-15_claude_pc1/) | Claude Code (Sonnet, Opus, Fable), effort low, 11개 run |

새 결과를 추가하고 모든 PC를 한 표로 비교하는 방법:

```bash
.venv/bin/python -m arc.eval export --label <PC 이름> --out results/<날짜>_<에이전트>_<PC 이름>
.venv/bin/python -m arc.eval report --csv results/*/results.csv
```

각 폴더의 `results.csv`는 run마다 한 줄, `summary.md`는 집계 표, `traces/`는 모든 도구 호출과 응답 문구, `videos/`는 영상,
`env.json`은 내보낸 시점의 OS와 버전 정보다.
