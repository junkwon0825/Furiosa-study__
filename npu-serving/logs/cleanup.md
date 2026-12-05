# N6 정리 기록 (재현 실행 2026-12-06 KST = 2026-12-05T16:3xZ)

- 내가 띄운 원격 프로세스: `furiosa-llm serve furiosa-ai/Qwen3-4B-FP8` 1개(+ 이를 감싼 셸). 로그에 `Scheduler exits normally`, `Finished server process`로 정상 종료 확인.
- 로컬 SSH 터널(로컬 loopback → 원격 서버 포트): `tunnel stop`으로 종료.
- 원격 작업 디렉터리 `~/<WORKDIR>/`(내가 새로 만든 디렉터리; 다운로드한 모델 가중치/HF 캐시 5.6 GB 포함)를 통째로 삭제했고, 삭제 후 존재하지 않음을 확인.
- 삭제 범위는 위 디렉터리 안으로만 한정했고, 원격 홈의 다른 항목은 조회/수정/삭제하지 않았다(삭제 후 홈 항목 수 26개 확인).
- 종료 후 `furiosa-smi status`: 두 장치 모두 메모리 0.00 / 47.50 GiB.
- 원격 서버에는 다른 사용자의 프로세스가 계속 실행 중이었고(내가 시작한 것이 아님), 건드리지 않았다.
- 내가 시작한 `furiosa-llm serve` / `fxb build` 프로세스 수: 0 (최종 확인).
