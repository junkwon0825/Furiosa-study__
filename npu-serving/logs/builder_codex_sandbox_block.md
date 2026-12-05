# Builder(Codex)의 원격 실행 시도 기록 (2026-12-06)

- 상황: Builder에게 NPU 재현 코드 작성과 원격 실행을 맡겼다. 원격 접근은 접속 정보를 읽는 래퍼 스크립트 하나로만 허용했다.
- 관찰된 오류(마스킹 원문): `PermissionError: [Errno 13] Permission denied: '<KEY_PATH>'`
- 원인: Codex 실행 샌드박스가 비밀키/접속 설정이 있는 사용자 폴더 읽기를 거부함(비밀 보호 측면에서는 의도된 동작).
- 시도: 서로 다른 Python 실행기로 2회 → 같은 실패. Builder는 직접 ssh/scp 우회나 설정 파일 직접 읽기를 하지 않고 중단했다.
- 결과: Builder는 코드 3개(`n1_torch_compile_linear`, `n1_torch_resnet18`, `4_client_loadtest_openai`)를 작성하고 로컬 구문·`--help` 검증까지만 수행. 원격 명령은 전달되지 않았다.
- 조치: 비밀을 Codex에 넘기지 않는 쪽을 택해, Builder가 쓴 코드를 Head(Claude Code)가 같은 래퍼로 원격에 올려 실행했다.
