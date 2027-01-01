#!/usr/bin/env python3
"""
Mini NPU Simulator - MAC 연산 기반 패턴 판별 시뮬레이터
MAC(Multiply-Accumulate) 연산의 원리 학습 및 성능 분석
"""

import json
import time
from typing import Dict, List, Optional, Tuple

# ============================================================================
# 1. 데이터 구조 및 기본 유틸
# ============================================================================


class Matrix:
    """n×n 2차원 행렬 클래스"""

    def __init__(self, size: int, data: Optional[List[List[float]]] = None):
        self.size = size
        if data is None:
            self.data = [[0.0] * size for _ in range(size)]
        else:
            self.data = data

    def set(self, row: int, col: int, value: float):
        """특정 위치의 값 설정"""
        if 0 <= row < self.size and 0 <= col < self.size:
            self.data[row][col] = value

    def get(self, row: int, col: int) -> float:
        """특정 위치의 값 조회"""
        if 0 <= row < self.size and 0 <= col < self.size:
            return self.data[row][col]
        return 0.0

    def __repr__(self):
        return f"Matrix({self.size}×{self.size})"


def normalize_label(label: str) -> str:
    """라벨 정규화: '+' → 'Cross', 'x' → 'X'"""
    label = label.strip().lower()
    if label in ["+", "cross"]:
        return "Cross"
    elif label in ["x"]:
        return "X"
    return label


# ============================================================================
# 2. MAC 연산 구현
# ============================================================================


def mac_operation(pattern: Matrix, filter_matrix: Matrix) -> float:
    """
    MAC(Multiply-Accumulate) 연산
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
    """
    MAC 연산 시간 측정 (밀리초)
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
    """
    사용자로부터 n×n 행렬 입력받기
    입력 검증: 행/열 개수, 숫자 파싱
    """
    matrix = Matrix(size)
    print(f"\n{prompt} ({size}줄 입력, 공백 구분)")

    for i in range(size):
        while True:
            try:
                line = input()
                values = list(map(float, line.split()))

                if len(values) != size:
                    print(
                        f"입력 형식 오류: 각 줄에 {size}개의 숫자를 공백으로 구분해 입력하세요."
                    )
                    continue

                for j, val in enumerate(values):
                    matrix.set(i, j, val)
                break

            except ValueError:
                print(
                    f"입력 형식 오류: 각 줄에 {size}개의 숫자를 공백으로 구분해 입력하세요."
                )
                continue

    return matrix


def mode_user_input():
    """모드 1: 사용자 입력 3×3"""
    print("\n" + "=" * 60)
    print("# [1] 필터 입력")
    print("=" * 60)

    filter_a = input_matrix(3, "필터 A")

    print("\n" + "=" * 60)
    print("# [1-2] 필터 B 입력")
    print("=" * 60)

    filter_b = input_matrix(3, "필터 B")

    print("\n" + "=" * 60)
    print("# [2] 패턴 입력")
    print("=" * 60)

    pattern = input_matrix(3, "패턴")

    print("\n" + "=" * 60)
    print("# [3] MAC 결과")
    print("=" * 60)

    # MAC 연산
    score_a = mac_operation(pattern, filter_a)
    score_b = mac_operation(pattern, filter_b)

    # 시간 측정
    perf_time = measure_mac_performance(pattern, filter_a, repeat_count=10)

    print(f"A 점수: {score_a}")
    print(f"B 점수: {score_b}")
    print(f"연산 시간(평균/10회): {perf_time:.3f} ms")

    # 판정
    epsilon = 1e-9
    if abs(score_a - score_b) < epsilon:
        print(f"판정: 판정 불가 (|A-B| < {epsilon})")
    elif score_a > score_b:
        print("판정: A")
    else:
        print("판정: B")

    # 3×3 성능 분석
    print("\n" + "=" * 60)
    print("# [4] 3×3 성능 분석 (평균/10회)")
    print("=" * 60)

    perf_time_3x3 = measure_mac_performance(pattern, filter_a, repeat_count=10)
    print("크기       평균 시간(ms)    연산 횟수")
    print("-" * 40)
    print(f"3×3            {perf_time_3x3:.3f}           9")


# ============================================================================
# 4. JSON 로드 및 스키마 검증 (모드 2: data.json)
# ============================================================================


def load_filters(data: dict) -> Dict[str, Tuple[Matrix, Matrix]]:
    """
    data.json에서 필터 로드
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
    """
    data.json에서 패턴 로드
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
    """패턴 키에서 크기 추출: 'size_5_1' → 5"""
    parts = key.split("_")
    if len(parts) >= 2:
        try:
            return int(parts[1])
        except ValueError:
            return -1
    return -1


def mode_json_analysis():
    """모드 2: JSON 분석 (data.json)"""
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

    print("\n" + "=" * 60)
    print("# [1] 필터 로드")
    print("=" * 60)

    filters = load_filters(data)

    size_to_filters = {}
    for key, matrix in filters.items():
        parts = key.split("_")
        size = int(parts[1])
        label = parts[2]

        if size not in size_to_filters:
            size_to_filters[size] = {}

        size_to_filters[size][label] = matrix

    for size in sorted(size_to_filters.keys()):
        has_cross = "cross" in size_to_filters[size]
        has_x = "x" in size_to_filters[size]
        status = "✓"
        print(
            f"{status} size_{size:2d}  필터 로드 완료 (Cross: {has_cross}, X: {has_x})"
        )

    print("\n" + "=" * 60)
    print("# [2] 패턴 분석 (라벨 정규화 적용)")
    print("=" * 60)

    patterns = load_patterns(data)

    test_results = []
    performance_data = {}

    for pattern_key in sorted(patterns.keys()):
        pattern_info = patterns[pattern_key]

        # 크기 추출
        size = extract_size_from_pattern_key(pattern_key)

        if size <= 0:
            print(f"경고: {pattern_key}에서 크기를 추출할 수 없습니다.")
            continue

        if size not in size_to_filters:
            print(f"오류: size_{size}에 해당하는 필터가 없습니다.")
            test_results.append(
                {
                    "key": pattern_key,
                    "status": "FAIL",
                    "reason": f"size_{size} 필터 없음",
                }
            )
            continue

        # 패턴 데이터 추출
        try:
            pattern_data = pattern_info["input"]
            expected_raw = pattern_info.get("expected", "UNDECIDED")
        except KeyError as e:
            print(
                f"오류: {pattern_key}의 스키마가 잘못되었습니다 - 키 {e} 누락"
            )
            test_results.append(
                {
                    "key": pattern_key,
                    "status": "FAIL",
                    "reason": "데이터 스키마 오류",
                }
            )
            continue

        # 라벨 정규화
        expected = normalize_label(expected_raw)

        # 패턴 크기 검증
        if len(pattern_data) != size or any(
            len(row) != size for row in pattern_data
        ):
            print(
                f"오류: {pattern_key}의 패턴 크기가 {size}×{size}가 아닙니다."
            )
            test_results.append(
                {
                    "key": pattern_key,
                    "status": "FAIL",
                    "reason": "패턴 크기 불일치",
                }
            )
            continue

        # 패턴 행렬 생성
        pattern_matrix = Matrix(size, pattern_data)

        # MAC 연산
        cross_filter = size_to_filters[size].get("cross")
        x_filter = size_to_filters[size].get("x")

        if cross_filter is None or x_filter is None:
            print(f"오류: {pattern_key}의 필터(Cross/X)가 불완전합니다.")
            test_results.append(
                {"key": pattern_key, "status": "FAIL", "reason": "필터 불완전"}
            )
            continue

        # 성능 측정
        perf_time = measure_mac_performance(
            pattern_matrix, cross_filter, repeat_count=10
        )

        if size not in performance_data:
            performance_data[size] = []
        performance_data[size].append(perf_time)

        score_cross = mac_operation(pattern_matrix, cross_filter)
        score_x = mac_operation(pattern_matrix, x_filter)

        print(f"\n- -- {pattern_key} ---")
        print(f"Cross 점수: {score_cross}")
        print(f"X 점수: {score_x}")

        # 판정
        epsilon = 1e-9
        if abs(score_cross - score_x) < epsilon:
            judgment = "UNDECIDED"
            print(f"판정: {judgment} | expected: {expected} | ", end="")
            if judgment == expected or (
                judgment == "UNDECIDED" and expected not in ["Cross", "X"]
            ):
                print("PASS")
                test_results.append({"key": pattern_key, "status": "PASS"})
            else:
                print("FAIL (동점 규칙)")
                test_results.append(
                    {
                        "key": pattern_key,
                        "status": "FAIL",
                        "reason": "동점(UNDECIDED) 처리 규칙",
                    }
                )
        elif score_cross > score_x:
            judgment = "Cross"
            print(f"판정: {judgment} | expected: {expected} | ", end="")
            if judgment == expected:
                print("PASS")
                test_results.append({"key": pattern_key, "status": "PASS"})
            else:
                print("FAIL")
                test_results.append(
                    {
                        "key": pattern_key,
                        "status": "FAIL",
                        "reason": "판정 불일치",
                    }
                )
        else:
            judgment = "X"
            print(f"판정: {judgment} | expected: {expected} | ", end="")
            if judgment == expected:
                print("PASS")
                test_results.append({"key": pattern_key, "status": "PASS"})
            else:
                print("FAIL")
                test_results.append(
                    {
                        "key": pattern_key,
                        "status": "FAIL",
                        "reason": "판정 불일치",
                    }
                )

    # 성능 분석
    print("\n" + "=" * 60)
    print("# [3] 성능 분석 (평균/10회)")
    print("=" * 60)

    print("크기       평균 시간(ms)    연산 횟수")
    print("-" * 40)

    for size in sorted(performance_data.keys()):
        avg_time = sum(performance_data[size]) / len(performance_data[size])
        ops = size * size
        print(f"{size:2d}×{size:<2d}          {avg_time:.3f}         {ops:3d}")

    # 결과 요약
    print("\n" + "=" * 60)
    print("# [4] 결과 요약")
    print("=" * 60)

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
                reason = result.get("reason", "알 수 없음")
                print(f"- {result['key']}: {reason}")


# ============================================================================
# 5. 메인 실행 흐름
# ============================================================================


def main():
    print("\n" + "=" * 60)
    print("=== Mini NPU Simulator ===")
    print("=" * 60)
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
