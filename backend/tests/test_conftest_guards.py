# 테스트 코드 규칙 검사 (테스트끼리 서로 망가뜨리는 코드가 다시 들어오지 않게)
# 1. tests/ 아래 .py 에서 monkeypatch.setattr(<무엇>.state, ...) 를 찾으면 실패
#    → pytest 9.2.0 은 Starlette State 에 대해 되돌릴 때 원래 값을 복원하지 않고 지워버림 (pytest-dev/pytest #15099)
#    → 그 뒤에 도는 API 테스트가 app.state.models 없이 실패했음. 대신 conftest 의 app_models 픽스처를 씀
# 2. 이 파일 자신과 주석 줄은 검사하지 않음 → 설명·샘플 문자열 때문에 스스로 걸리지 않음
import re
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).resolve().parent
GUIDE = "app_models 픽스처를 쓰세요 (pytest 9.2.0 버그, #15099)"

# monkeypatch.setattr( 의 첫 인자가 .state 로 끝나는 호출
# 1. 첫 인자 = 여는 괄호 뒤부터 첫 쉼표 전까지. 줄바꿈·공백이 끼어도 잡음 (여러 줄 호출)
# 2. client.app.state / main.app.state / app.state / request.state 모두 해당
#    → app.state.models 처럼 .state 뒤에 더 붙은 것, "app.main.app.state" 같은 문자열 경로는 대상 아님
STATE_SETATTR = re.compile(r"monkeypatch\.setattr\(\s*([\w.]+\.state)\s*,")


# 주석 줄을 빈 줄로 바꾼 본문
# 1. 줄 수는 그대로 둠 → 찾은 위치의 줄 번호가 원래 파일과 같음
def _code_only(text: str) -> str:
    return "\n".join("" if line.lstrip().startswith("#") else line for line in text.splitlines())


# 본문에서 규칙 위반 찾기 → [(줄 번호, 첫 인자)]
def find_state_setattr(text: str) -> list[tuple[int, str]]:
    code = _code_only(text)
    return [(code.count("\n", 0, m.start()) + 1, m.group(1)) for m in STATE_SETATTR.finditer(code)]


# 실제 tests/ 폴더 검사
# 1. 하위 폴더까지 모든 .py 를 읽음 (이 파일 제외)
# 2. 하나라도 있으면 "파일:줄 첫인자" 목록과 안내 문구로 실패
def test_no_monkeypatch_on_state():
    me = Path(__file__).resolve()
    found = []
    for path in sorted(TESTS_DIR.rglob("*.py")):
        if path.resolve() == me:
            continue
        for line, target in find_state_setattr(path.read_text(encoding="utf-8")):
            found.append(f"{path.relative_to(TESTS_DIR)}:{line} monkeypatch.setattr({target}, ...)")
    assert not found, f"{GUIDE}\n" + "\n".join(found)


# 정규식이 실제로 잡는지 확인 (문자열 샘플)
# 1. 잡아야 하는 것: 한 줄·여러 줄·공백, 다양한 .state 대상
# 2. 잡으면 안 되는 것: 주석 줄, .state 뒤에 더 붙은 대상, 다른 객체, monkeypatch.setitem
@pytest.mark.parametrize(
    "sample",
    [
        'monkeypatch.setattr(client.app.state, "models", x)',
        'monkeypatch.setattr(main.app.state, "models", x, raising=False)',
        '    monkeypatch.setattr( app.state , "models", x)',
        'monkeypatch.setattr(\n    request.state,\n    "user",\n    x,\n)',
    ],
)
def test_pattern_catches(sample):
    assert find_state_setattr(sample), sample


# 주석·다른 대상은 잡지 않음
@pytest.mark.parametrize(
    "sample",
    [
        '# monkeypatch.setattr(client.app.state, "models", x)',
        '    # 예전: monkeypatch.setattr(app.state, "models", x)',
        'monkeypatch.setattr(app.state.models, "onnx_session", x)',
        'monkeypatch.setattr(main, "rate_limiter", x)',
        'monkeypatch.setattr(get_settings(), "MAX_UPLOAD_MB", 1)',
        'monkeypatch.setitem(app.state._state, "models", x)',
        'monkeypatch.setattr(estate, "x", 1)',
    ],
)
def test_pattern_ignores(sample):
    assert not find_state_setattr(sample), sample


# 줄 번호가 원래 파일 기준인지 (주석 줄을 지워도 밀리지 않음)
def test_reports_line_number():
    text = "# 주석\nimport x\n\nmonkeypatch.setattr(app.state, 'm', 1)\n"
    assert find_state_setattr(text) == [(4, "app.state")]
