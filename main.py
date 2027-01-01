#!/usr/bin/env python3
"""Mini NPU Simulator - MAC 연산 기반 패턴 판별 시뮬레이터.

MAC(Multiply-Accumulate) 연산의 원리 학습 및 성능 분석
"""

import json
import time
from typing import Dict, List, Optional

EPSILON = 1e-9  # 점수 차이가 이보다 작으면 동점으로 본다

# ============================================================================
# 1. 데이터 구조 및 기본 유틸
# ============================================================================


class Matrix:
    """n×n 2차원 행렬 클래스."""

    def __init__(self, size: int, data: Optional[List[List[float]]] = None):
        """크기와 값을 저장한다. 값이 없으면 0.0으로 채운다."""
        self.size = size
        if data is None:
            self.data = [[0.0] * size for _ in range(size)]
        else:
            self.data = data

    def set(self, row: int, col: int, value: float):
        """특정 위치의 값 설정 (범위 밖이면 무시)."""
        if 0 <= row < self.size and 0 <= col < self.size:
            self.data[row][col] = value

    def get(self, row: int, col: int) -> float:
        """특정 위치의 값 조회 (범위 밖이면 0.0)."""
        if 0 <= row < self.size and 0 <= col < self.size:
            return self.data[row][col]
        return 0.0

    def __repr__(self):
        """행렬 크기를 보여 주는 문자열."""
        return f"Matrix({self.size}×{self.size})"


def normalize_label(label: str) -> str:
    """라벨 정규화: '+' → 'Cross', 'x' → 'X'."""
    label = label.strip().lower()
    if label in ["+", "cross"]:
        return "Cross"
    elif label in ["x"]:
        return "X"
    return label


def _print_title(title: str):
    """위아래에 줄을 그은 제목 출력."""
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


# ============================================================================
# 2. MAC 연산 구현
# ============================================================================


def mac_operation(pattern: Matrix, filter_matrix: Matrix) -> float:
    """MAC(Multiply-Accumulate) 연산.

    두 행렬의 같은 위치 요소를 곱하고 모두 더함
    """
    score = 0.0
    for i in range(pattern.size):
        for j in range(pattern.size):
            score += pattern.get(i, j) * filter_matrix.get(i, j)
    return score


def measure_mac_performance(
    pattern: Matrix, filter_matrix: Matrix, repeat_count: int = 10
) -> float:
    """MAC 연산 시간 측정 (밀리초).

    repeat_count번 반복 실행하여 평균 계산
    """
    start_time = time.time()

    for _ in range(repeat_count):
        mac_operation(pattern, filter_matrix)

    end_time = time.time()
    elapsed_ms = (end_time - start_time) / repeat_count * 1000
    return elapsed_ms


# ============================================================================
# 3. 입력 처리 (모드 1: 사용자 입력 3×3)
# ============================================================================


def input_matrix(size: int, prompt: str) -> Optional[Matrix]:
    """사용자로부터 n×n 행렬 입력받기.

    입력 검증: 행/열 개수, 숫자 파싱
    """
    matrix = Matrix(size)
    format_error = (
        f"입력 형식 오류: 각 줄에 {size}개의 숫자를 "
        "공백으로 구분해 입력하세요."
    )
    print(f"\n{prompt} ({size}줄 입력, 공백 구분)")

    for i in range(size):
        while True:
            try:
                line = input()
                values = list(map(float, line.split()))

                if len(values) != size:
                    print(format_error)
                    continue

                for j, val in enumerate(values):
                    matrix.set(i, j, val)
                break

            except ValueError:
                print(format_error)
                continue

    return matrix


def mode_user_input():
    """모드 1: 사용자 입력 3×3."""
    _print_title("# [1] 필터 입력")

    filter_a = input_matrix(3, "필터 A")

    _print_title("# [1-2] 필터 B 입력")

    filter_b = input_matrix(3, "필터 B")

    _print_title("# [2] 패턴 입력")

    pattern = input_matrix(3, "패턴")

    _print_title("# [3] MAC 결과")

    # MAC 연산
    score_a = mac_operation(pattern, filter_a)
    score_b = mac_operation(pattern, filter_b)

    # 시간 측정
    perf_time = measure_mac_performance(pattern, filter_a, repeat_count=10)

    print(f"A 점수: {score_a}")
    print(f"B 점수: {score_b}")
    print(f"연산 시간(평균/10회): {perf_time:.3f} ms")

    # 판정
    if abs(score_a - score_b) < EPSILON:
        print(f"판정: 판정 불가 (|A-B| < {EPSILON})")
    elif score_a > score_b:
        print("판정: A")
    else:
        print("판정: B")

    # 3×3 성능 분석
    _print_title("# [4] 3×3 성능 분석 (평균/10회)")

    perf_time_3x3 = measure_mac_performance(pattern, filter_a, repeat_count=10)
    print("크기       평균 시간(ms)    연산 횟수")
    print("-" * 40)
    print(f"3×3            {perf_time_3x3:.3f}           9")


# ============================================================================
# 4. JSON 로드 및 스키마 검증 (모드 2: data.json)
# ============================================================================


def load_filters(data: dict) -> Dict[str, Matrix]:
    """data.json에서 필터 로드.

    형식: filters: { size_N: { cross: [...], x: [...] }, ... }
    """
    filters = {}

    if "filters" not in data:
        print("오류: data.json에서 'filters' 키를 찾을 수 없습니다.")
        return filters

    filter_data = data["filters"]

    for size_key in ["size_5", "size_13", "size_25"]:
        if size_key not in filter_data:
            print(f"경고: {size_key}를 찾을 수 없습니다.")
            continue

        size_num = int(size_key.split("_")[1])
        filters_by_size = filter_data[size_key]

        # Cross 필터
        if "cross" in filters_by_size:
            cross_matrix = Matrix(size_num, filters_by_size["cross"])
            filters[f"{size_key}_cross"] = cross_matrix

        # X 필터
        if "x" in filters_by_size:
            x_matrix = Matrix(size_num, filters_by_size["x"])
            filters[f"{size_key}_x"] = x_matrix

    return filters


def load_patterns(data: dict) -> Dict[str, dict]:
    """data.json에서 패턴 로드.

    형식: patterns: { size_{N}_{idx}: { input: [...], expected: '...' }, ... }
    """
    patterns = {}

    if "patterns" not in data:
        print("오류: data.json에서 'patterns' 키를 찾을 수 없습니다.")
        return patterns

    for key, value in data["patterns"].items():
        patterns[key] = value

    return patterns


def extract_size_from_pattern_key(key: str) -> int:
    """패턴 키에서 크기 추출: 'size_5_1' → 5."""
    parts = key.split("_")
    if len(parts) >= 2:
        try:
            return int(parts[1])
        except ValueError:
            return -1
    return -1


def _group_filters_by_size(
    filters: Dict[str, Matrix],
) -> Dict[int, Dict[str, Matrix]]:
    """필터를 크기별로 묶기: 'size_5_cross' → {5: {'cross': 행렬}}."""
    size_to_filters = {}
    for key, matrix in filters.items():
        parts = key.split("_")
        size = int(parts[1])
        label = parts[2]
        size_to_filters.setdefault(size, {})[label] = matrix
    return size_to_filters


def _print_filter_status(size_to_filters: Dict[int, Dict[str, Matrix]]):
    """크기마다 Cross/X 필터가 있는지 출력."""
    for size in sorted(size_to_filters.keys()):
        has_cross = "cross" in size_to_filters[size]
        has_x = "x" in size_to_filters[size]
        print(
            f"✓ size_{size:2d}  필터 로드 완료 "
            f"(Cross: {has_cross}, X: {has_x})"
        )


def _fail(pattern_key: str, reason: str) -> dict:
    """실패한 케이스의 결과 기록 만들기."""
    return {"key": pattern_key, "status": "FAIL", "reason": reason}


def _judge(score_cross: float, score_x: float) -> str:
    """점수가 큰 쪽 라벨 고르기. 동점이면 'UNDECIDED'."""
    if abs(score_cross - score_x) < EPSILON:
        return "UNDECIDED"
    if score_cross > score_x:
        return "Cross"
    return "X"


def _check_judgment(pattern_key: str, judgment: str, expected: str) -> dict:
    """판정을 기대값과 비교해 출력하고 결과 기록 반환."""
    if judgment == "UNDECIDED":
        # 동점은 기대값이 Cross나 X가 아닐 때만 통과
        passed = expected not in ["Cross", "X"]
        fail_text = "FAIL (동점 규칙)"
        reason = "동점(UNDECIDED) 처리 규칙"
    else:
        passed = judgment == expected
        fail_text = "FAIL"
        reason = "판정 불일치"

    state = "PASS" if passed else fail_text
    print(f"판정: {judgment} | expected: {expected} | {state}")
    if passed:
        return {"key": pattern_key, "status": "PASS"}
    return _fail(pattern_key, reason)


def _analyze_pattern(
    pattern_key: str,
    pattern_info: dict,
    size_to_filters: Dict[int, Dict[str, Matrix]],
    performance_data: Dict[int, List[float]],
) -> Optional[dict]:
    """패턴 하나를 검증하고 판정해 결과 기록 반환.

    측정한 시간은 performance_data에 크기별로 추가한다.
    키에서 크기를 알 수 없으면 집계에서 빼려고 None을 반환한다.
    """
    # 크기 추출
    size = extract_size_from_pattern_key(pattern_key)

    if size <= 0:
        print(f"경고: {pattern_key}에서 크기를 추출할 수 없습니다.")
        return None

    if size not in size_to_filters:
        print(f"오류: size_{size}에 해당하는 필터가 없습니다.")
        return _fail(pattern_key, f"size_{size} 필터 없음")

    # 패턴 데이터 추출
    try:
        pattern_data = pattern_info["input"]
        expected_raw = pattern_info.get("expected", "UNDECIDED")
    except KeyError as e:
        print(f"오류: {pattern_key}의 스키마가 잘못되었습니다 - 키 {e} 누락")
        return _fail(pattern_key, "데이터 스키마 오류")

    # 라벨 정규화
    expected = normalize_label(expected_raw)

    # 패턴 크기 검증
    if len(pattern_data) != size or any(
        len(row) != size for row in pattern_data
    ):
        print(f"오류: {pattern_key}의 패턴 크기가 {size}×{size}가 아닙니다.")
        return _fail(pattern_key, "패턴 크기 불일치")

    cross_filter = size_to_filters[size].get("cross")
    x_filter = size_to_filters[size].get("x")
    if cross_filter is None or x_filter is None:
        print(f"오류: {pattern_key}의 필터(Cross/X)가 불완전합니다.")
        return _fail(pattern_key, "필터 불완전")

    # 성능 측정
    pattern_matrix = Matrix(size, pattern_data)
    perf_time = measure_mac_performance(
        pattern_matrix, cross_filter, repeat_count=10
    )
    performance_data.setdefault(size, []).append(perf_time)

    # MAC 연산
    score_cross = mac_operation(pattern_matrix, cross_filter)
    score_x = mac_operation(pattern_matrix, x_filter)

    print(f"\n- -- {pattern_key} ---")
    print(f"Cross 점수: {score_cross}")
    print(f"X 점수: {score_x}")

    return _check_judgment(pattern_key, _judge(score_cross, score_x), expected)


def _print_performance(performance_data: Dict[int, List[float]]):
    """크기별 평균 시간과 연산 횟수 표 출력."""
    print("크기       평균 시간(ms)    연산 횟수")
    print("-" * 40)

    for size in sorted(performance_data.keys()):
        avg_time = sum(performance_data[size]) / len(performance_data[size])
        ops = size * size
        print(f"{size:2d}×{size:<2d}          {avg_time:.3f}         {ops:3d}")


def _print_summary(test_results: List[dict]):
    """통과/실패 개수와 실패 이유 출력."""
    total_tests = len(test_results)
    passed_tests = sum(1 for r in test_results if r["status"] == "PASS")
    failed_tests = total_tests - passed_tests

    print(f"총 테스트: {total_tests}개")
    print(f"통과: {passed_tests}개")
    print(f"실패: {failed_tests}개")

    if failed_tests > 0:
        print("\n실패 케이스:")
        for result in test_results:
            if result["status"] == "FAIL":
                print(f"- {result['key']}: {result['reason']}")


def mode_json_analysis():
    """모드 2: JSON 분석 (data.json)."""
    # JSON 로드
    try:
        with open("data.json", "r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        print("오류: data.json 파일을 찾을 수 없습니다.")
        return
    except json.JSONDecodeError as e:
        print(f"오류: JSON 파싱 실패 - {e}")
        return

    _print_title("# [1] 필터 로드")
    size_to_filters = _group_filters_by_size(load_filters(data))
    _print_filter_status(size_to_filters)

    _print_title("# [2] 패턴 분석 (라벨 정규화 적용)")
    patterns = load_patterns(data)
    test_results = []
    performance_data = {}
    for pattern_key in sorted(patterns.keys()):
        result = _analyze_pattern(
            pattern_key,
            patterns[pattern_key],
            size_to_filters,
            performance_data,
        )
        if result is not None:
            test_results.append(result)

    _print_title("# [3] 성능 분석 (평균/10회)")
    _print_performance(performance_data)

    _print_title("# [4] 결과 요약")
    _print_summary(test_results)


# ============================================================================
# 5. 메인 실행 흐름
# ============================================================================


def main():
    """모드를 선택받아 실행."""
    _print_title("=== Mini NPU Simulator ===")
    print("\n[모드 선택]\n")
    print("1. 사용자 입력 (3x3)")
    print("2. data.json 분석")

    while True:
        try:
            choice = input("\n선택: ").strip()
            if choice == "1":
                mode_user_input()
                break
            elif choice == "2":
                mode_json_analysis()
                break
            else:
                print("잘못된 선택입니다. 1 또는 2를 입력하세요.")
        except KeyboardInterrupt:
            print("\n프로그램이 중단되었습니다.")
            break
        except Exception as e:
            print(f"오류 발생: {e}")
            break


if __name__ == "__main__":
    main()
