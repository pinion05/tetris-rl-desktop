from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import Dict, List, Optional, Tuple

# 이 파일은 간단한 테트리스 시뮬레이터와 휴리스틱 기반 자동 플레이를 한 파일에 담고 있다.
# "학습"이라기보다는 가중치(휴리스틱)를 무작위로 변이시키며 성능 변화를 관찰하는 구조다.

# 보드 크기(셀 단위)와 렌더링 관련 설정값들
# 테트리스 보드의 가로 칸 수 (10칸)
BOARD_WIDTH = 10
# 테트리스 보드의 세로 칸 수 (20칸)
BOARD_HEIGHT = 20
# 화면에 그릴 때 한 칸의 픽셀 크기
CELL_SIZE = 12
# 화면에 여러 보드를 격자 형태로 배치할 때 가로로 배치할 보드 개수
GRID_COLUMNS = 5
# 화면에 여러 보드를 격자 형태로 배치할 때 세로로 배치할 보드 개수
GRID_ROWS = 2
# 총 보드 개수 = 가로 개수 × 세로 개수
BOARD_COUNT = GRID_COLUMNS * GRID_ROWS
# 보드 간의 간격 (픽셀 단위)
GRID_PADDING = 8
# 화면 상단에 표시되는 HUD(정보 표시 영역)의 높이
HUD_HEIGHT = 40
# 게임 속도의 최소값 (밀리초 단위, 1ms)
MIN_SPEED_MS = 1

# 테트리스 7종 블록 정의 (shape의 1이 실제 블록 칸)
# 각 블록은 이름(name), 모양(shape), 색상(color)으로 구성됨
PIECES = [
    {
        # I 블록: 4칸짜리 일자 블록
        "name": "I",
        "shape": [
            [1, 1, 1, 1],
        ],
        "color": (0, 245, 255),  # 시안색
    },
    {
        # O 블록: 2×2 정사각형 블록
        "name": "O",
        "shape": [
            [1, 1],
            [1, 1],
        ],
        "color": (255, 215, 0),  # 금색
    },
    {
        # T 블록: T자 모양 블록
        "name": "T",
        "shape": [
            [0, 1, 0],
            [1, 1, 1],
        ],
        "color": (155, 89, 182),  # 복숭아색
    },
    {
        # S 블록: S자 모양 블록 (지그재그)
        "name": "S",
        "shape": [
            [0, 1, 1],
            [1, 1, 0],
        ],
        "color": (46, 204, 113),  # 초록색
    },
    {
        # Z 블록: Z자 모양 블록 (역지그재그)
        "name": "Z",
        "shape": [
            [1, 1, 0],
            [0, 1, 1],
        ],
        "color": (231, 76, 60),  # 빨간색
    },
    {
        # J 블록: J자 모양 블록
        "name": "J",
        "shape": [
            [1, 0, 0],
            [1, 1, 1],
        ],
        "color": (52, 152, 219),  # 파란색
    },
    {
        # L 블록: L자 모양 블록
        "name": "L",
        "shape": [
            [0, 0, 1],
            [1, 1, 1],
        ],
        "color": (243, 156, 18),  # 주황색
    },
]

# 보드에 표시할 숫자 인덱스(0은 빈칸) 매핑
# 블록 이름을 숫자 인덱스로 변환하는 딕셔너리
# I=1, O=2, T=3, S=4, Z=5, J=6, L=7
PIECE_INDEX_BY_NAME = {piece["name"]: idx + 1 for idx, piece in enumerate(PIECES)}

# 렌더링용 색상 테이블
# 보드의 각 칸에 표시될 색상을 정의한 딕셔너리
# 키: 0(빈칸), 1~7(각 블록 종류)
COLORS: Dict[int, Tuple[int, int, int]] = {
    0: (26, 26, 46),  # 빈칸: 어두운 남색
    1: (0, 245, 255),  # I: 시안색
    2: (255, 215, 0),  # O: 금색
    3: (155, 89, 182),  # T: 복숭아색
    4: (46, 204, 113),  # S: 초록색
    5: (231, 76, 60),  # Z: 빨간색
    6: (52, 152, 219),  # J: 파란색
    7: (243, 156, 18),  # L: 주황색
}

# 가중치 파일 및 기본 휴리스틱 파라미터
# 값의 부호는 "좋음(+)/나쁨(-)" 방향을 의미하며 선형 점수에 바로 반영된다.
# 높이/구멍/굴곡은 낮을수록 좋은 지표이므로 음수 가중치를 둔다.
# 가중치를 저장할 JSON 파일 이름
WEIGHTS_FILENAME = "weights.json"
# 기본 휴리스틱 가중치 값들
# height: 높이 합계 (낮을수록 좋음, 음수)
# lines: 지운 줄 수 (많을수록 좋음, 양수)
# holes: 구멍 개수 (적을수록 좋음, 음수)
# bumpiness: 울퉁불퉁함 (적을수록 좋음, 음수)
DEFAULT_WEIGHTS: Dict[str, float] = {
    "height": -0.510066,
    "lines": 0.760666,
    "holes": -0.35663,
    "bumpiness": -0.184483,
}


@dataclass
class GameState:
    # 단일 보드(에이전트)의 상태 묶음
    # board: 보드 상태(0은 빈칸, 1~7은 블록 종류)
    # current_piece/current_position: 현재 낙하 중인 블록과 좌상단 기준 좌표
    # next_piece: 다음에 등장할 블록
    # score/lines_cleared/level: 점수 및 진행 상황
    # game_over: 게임 종료 여부
    # move_queue: 자동 플레이가 계산한 회전/이동 목표
    # move_queue 형식: {"rotations": 회전 횟수, "target_x": 목표 x 좌표}

    # 보드 상태를 나타내는 2차원 리스트
    # 0은 빈칸, 1~7은 각 블록 종류를 의미
    board: List[List[int]]
    # 현재 낙하 중인 블록 (없으면 None)
    current_piece: Optional[dict]
    # 현재 블록의 위치 (x: 가로 좌표, y: 세로 좌표)
    current_position: Dict[str, int]
    # 다음에 등장할 블록
    next_piece: dict
    # 현재까지 획득한 점수
    score: int
    # 지금까지 지운 총 줄 수
    lines_cleared: int
    # 현재 레벨 (줄을 10개 지울 때마다 1 증가)
    level: int
    # 게임 종료 여부
    game_over: bool
    # 자동 플레이를 위한 이동 계획 (없으면 None)
    move_queue: Optional[Dict[str, int]]

    @staticmethod
    def new() -> "GameState":
        # 새로운 게임 상태를 초기화하여 반환하는 정적 메서드
        # 빈 보드를 생성하고, 다음 블록을 무작위로 선택하여 초기 상태를 구성
        return GameState(
            board=create_empty_board(),  # 빈 보드 생성
            current_piece=None,  # 현재 블록은 아직 없음
            current_position={"x": 0, "y": 0},  # 초기 위치
            next_piece=random_piece(),  # 다음 블록 무작위 선택
            score=0,  # 초기 점수 0
            lines_cleared=0,  # 초기 클리어 줄 수 0
            level=1,  # 초기 레벨 1
            game_over=False,  # 게임 진행 중
            move_queue=None,  # 이동 계획 없음
        )


def create_empty_board() -> List[List[int]]:
    # 0으로 가득 찬 빈 보드를 생성하는 함수
    # BOARD_HEIGHT(20)개의 행과 BOARD_WIDTH(10)개의 열로 구성
    # 모든 칸은 0(빈칸)으로 초기화됨
    return [[0 for _ in range(BOARD_WIDTH)] for _ in range(BOARD_HEIGHT)]


def init_generation(count: int) -> List[GameState]:
    # 여러 보드를 한 세대(동시 시뮬레이션)로 초기화하는 함수
    # count 개수만큼의 새로운 GameState를 생성하여 리스트로 반환
    return [GameState.new() for _ in range(count)]


def all_game_over(states: List[GameState]) -> bool:
    # 모든 보드가 종료되었는지 확인하는 함수
    # states 리스트의 모든 GameState의 game_over가 True인지 검사
    # 하나라도 진행 중이면 False 반환
    return all(state.game_over for state in states)


def compute_generation_stats(states: List[GameState]) -> Dict[str, int]:
    # 세대 전체 통계를 계산하는 함수
    # 평균 점수, 최고 점수, 총 클리어 라인 수를 계산하여 반환
    if not states:
        # 상태가 비어있으면 0으로 초기화된 통계 반환
        return {"avg_score": 0, "max_score": 0, "total_lines": 0}
    # 모든 보드의 점수를 리스트로 수집
    scores = [state.score for state in states]
    # 모든 보드의 클리어 줄 수 합계 계산
    total_lines = sum(state.lines_cleared for state in states)
    # 평균 점수 계산 (정수로 변환)
    avg_score = int(sum(scores) / len(scores))
    # 최고 점수 계산
    max_score = max(scores)
    return {"avg_score": avg_score, "max_score": max_score, "total_lines": total_lines}


def get_board_origins(
    columns: int,
    rows: int,
    board_width_px: int,
    board_height_px: int,
    padding: int,
    top_offset: int,
) -> List[Tuple[int, int]]:
    # 여러 보드를 격자 형태로 그리기 위한 좌상단 좌표 목록을 생성하는 함수
    # columns: 가로로 배치할 보드 개수
    # rows: 세로로 배치할 보드 개수
    # board_width_px: 한 보드의 가로 픽셀 크기
    # board_height_px: 한 보드의 세로 픽셀 크기
    # padding: 보드 간 간격
    # top_offset: 화면 상단에서의 여백 (HUD 높이 등)
    origins: List[Tuple[int, int]] = []
    total = columns * rows  # 총 보드 개수
    for idx in range(total):
        # 현재 인덱스를 행과 열로 변환
        col = idx % columns  # 가로 위치 (0부터 columns-1)
        row = idx // columns  # 세로 위치 (0부터 rows-1)
        # x 좌표 계산: 왼쪽 패딩 + (보드 너비 + 패딩) × 열 번호
        x = padding + col * (board_width_px + padding)
        # y 좌표 계산: 상단 여백 + 위쪽 패딩 + (보드 높이 + 패딩) × 행 번호
        y = top_offset + padding + row * (board_height_px + padding)
        origins.append((x, y))
    return origins


def clamp_speed(speed_ms: int, delta: int, min_speed: int, max_speed: int) -> int:
    # 속도 변경 시 최소/최대 범위를 벗어나지 않게 보정하는 함수
    # speed_ms: 현재 속도 (밀리초)
    # delta: 변경량 (양수면 느려짐, 음수면 빨라짐)
    # min_speed: 최소 속도 (가장 빠름)
    # max_speed: 최대 속도 (가장 느림)
    # 반환값: 범위 내로 클램핑된 새 속도
    return max(min_speed, min(max_speed, speed_ms + delta))


def rotate_piece(shape: List[List[int]]) -> List[List[int]]:
    # 2D 배열을 시계 방향 90도 회전하는 함수
    # zip(*shape)으로 열을 행으로 변환하고, reversed로 순서를 뒤집음
    # 예: [[1,2],[3,4]] → [[3,1],[4,2]]
    return [list(reversed(col)) for col in zip(*shape)]


def place_piece(
    board: List[List[int]], piece: dict, pos: Dict[str, int]
) -> List[List[int]]:
    # 현재 블록을 보드에 실제로 "고정"한 상태의 보드를 생성하는 함수
    # 원본 보드를 복사하여 새 보드 생성 (깊은 복사)
    new_board = [row[:] for row in board]
    # 블록 이름을 숫자 인덱스로 변환
    piece_index = PIECE_INDEX_BY_NAME[piece["name"]]
    # 블록의 각 칸을 순회하며 보드에 배치
    for r, row in enumerate(piece["shape"]):
        for c, cell in enumerate(row):
            # cell이 1이면 블록이 있는 칸
            if cell and pos["y"] + r >= 0:
                # y 좌표가 0 이상일 때만 보드에 기록 (음수는 화면 위쪽)
                new_board[pos["y"] + r][pos["x"] + c] = piece_index
    return new_board


def clear_lines(board: List[List[int]]) -> Tuple[List[List[int]], int]:
    # 한 줄이 가득 찬 행을 제거하고 위에서 빈 줄을 채우는 함수
    # 반환값: (새 보드, 지워진 줄 수)
    # 빈칸이 있는 줄만 유지 (가득 찬 줄은 자동으로 제거됨)
    new_board = [row for row in board if any(cell == 0 for cell in row)]
    # 지워진 줄 수 계산
    lines_cleared = BOARD_HEIGHT - len(new_board)
    # 지워진 만큼 위쪽에 빈 줄 추가
    while len(new_board) < BOARD_HEIGHT:
        new_board.insert(0, [0] * BOARD_WIDTH)
    return new_board, lines_cleared


def random_piece() -> dict:
    # 다음 블록을 무작위로 선택하는 함수
    # PIECES 리스트에서 하나를 무작위로 선택하여 반환
    return random.choice(PIECES)


def is_valid_position(
    board: List[List[int]], shape: List[List[int]], pos: Dict[str, int]
) -> bool:
    # 블록이 보드 범위 내에 있고 기존 블록과 충돌하지 않는지 검사하는 함수
    # pos["x"], pos["y"]: 블록의 좌상단 좌표
    for r, row in enumerate(shape):
        for c, cell in enumerate(row):
            # cell이 0이면 빈 칸이므로 검사할 필요 없음
            if not cell:
                continue
            # 블록의 실제 좌표 계산
            new_x = pos["x"] + c
            new_y = pos["y"] + r
            # 보드 가로 범위 검사 (0 ~ BOARD_WIDTH-1)
            if new_x < 0 or new_x >= BOARD_WIDTH:
                return False
            # 보드 세로 범위 검사 (BOARD_HEIGHT 이상이면 안됨)
            if new_y >= BOARD_HEIGHT:
                return False
            # new_y < 0인 영역은 보드 위(스폰 구역)로 충돌 체크를 하지 않는다.
            # 보드 범위 내에서 기존 블록과 충돌 검사
            if new_y >= 0 and board[new_y][new_x]:
                return False
    return True


def rotate_n(shape: List[List[int]], times: int) -> List[List[int]]:
    # 블록을 times회 90도 회전하는 함수 (4회 주기)
    # times % 4로 0~3회로 정규화 (4회 회전하면 원래 모양)
    rotated = shape
    for _ in range(times % 4):
        rotated = rotate_piece(rotated)
    return rotated


def place_shape(
    board: List[List[int]],
    shape: List[List[int]],
    piece: dict,
    pos: Dict[str, int],
) -> List[List[int]]:
    # 특정 shape(회전 적용된 모양)을 보드에 고정한 결과를 생성하는 함수
    # place_piece와 유사하지만, 이미 회전된 shape를 직접 받음
    # 원본 보드를 복사하여 새 보드 생성
    new_board = [row[:] for row in board]
    # 블록 이름을 숫자 인덱스로 변환
    piece_index = PIECE_INDEX_BY_NAME[piece["name"]]
    # shape의 각 칸을 순회하며 보드에 배치
    for r, row in enumerate(shape):
        for c, cell in enumerate(row):
            # cell이 1이고 y 좌표가 0 이상일 때만 기록
            if cell and pos["y"] + r >= 0:
                new_board[pos["y"] + r][pos["x"] + c] = piece_index
    return new_board


def get_column_heights(board: List[List[int]]) -> List[int]:
    # 각 열의 높이(최상단 블록 기준)를 계산하는 함수
    # 반환값: 각 열의 높이를 담은 리스트 (길이 BOARD_WIDTH)
    heights: List[int] = []
    for col in range(BOARD_WIDTH):
        height = 0
        # 위에서부터 아래로 검색하며 첫 번째 블록 찾기
        for row in range(BOARD_HEIGHT):
            if board[row][col]:
                # 블록을 찾으면 높이 계산 (보드 높이 - 행 번호)
                height = BOARD_HEIGHT - row
                break
        heights.append(height)
    return heights


def get_holes(board: List[List[int]]) -> int:
    # 구멍(위에 블록이 있고 아래가 빈칸인 상태)의 개수를 계산하는 함수
    # 구멍은 테트리스에서 플레이를 어렵게 만드는 요소
    holes = 0
    for col in range(BOARD_WIDTH):
        block_found = False
        # 위에서부터 아래로 검색
        for row in range(BOARD_HEIGHT):
            if board[row][col]:
                # 블록을 찾으면 flag 설정
                block_found = True
            elif block_found:
                # 블록 아래에 빈 칸이 있으면 구멍으로 카운트
                holes += 1
    return holes


def get_bumpiness(heights: List[int]) -> int:
    # 인접 열 높이 차이의 합 (울퉁불퉁함)을 계산하는 함수
    # bumpiness가 높으면 보드가 고르지 않아 플레이가 어려움
    bumpiness = 0
    # 인접한 열들의 높이 차이를 모두 더함
    for i in range(len(heights) - 1):
        bumpiness += abs(heights[i] - heights[i + 1])
    return bumpiness


def evaluate_board(
    board: List[List[int]], lines_cleared: int, weights: Dict[str, float]
) -> float:
    # 보드 상태를 휴리스틱으로 평가하는 함수
    # 높은 점수일수록 좋은 상태
    # aggregate_height: 전체 높이 합(낮을수록 좋음)
    # lines_cleared: 이번 수로 지워진 라인 수(클수록 좋음)
    # holes: 구멍 개수(적을수록 좋음)
    # bumpiness: 열 간 높이 차이(적을수록 좋음)

    # 각 열의 높이 계산
    heights = get_column_heights(board)
    # 전체 높이 합계
    aggregate_height = sum(heights)
    # 구멍 개수 계산
    holes = get_holes(board)
    # 울퉁불퉁함 계산
    bumpiness = get_bumpiness(heights)

    # 가중치를 적용하여 최종 점수 계산
    # 각 항목에 해당 가중치를 곱하고 합산
    return (
        weights["height"] * aggregate_height
        + weights["lines"] * lines_cleared
        + weights["holes"] * holes
        + weights["bumpiness"] * bumpiness
    )


def find_best_move(
    board: List[List[int]], piece: dict, weights: Dict[str, float]
) -> Optional[dict]:
    # 현재 보드와 블록에 대해 가능한 모든 회전/가로 위치를 탐색하는 함수
    # 각 후보 위치에서 블록을 "떨어뜨린" 결과를 평가하여 최고 점수 선택
    # 반환값: {"rotation": 회전 횟수, "x": x좌표, "score": 점수} 또는 None

    best_move: Optional[dict] = None
    best_score = float("-inf")  # 최고 점수를 음의 무한대로 초기화

    # 4가지 회전 상태(0°, 90°, 180°, 270°)를 모두 시도
    for rotation in range(4):
        # 현재 회전 횟수만큼 블록 회전
        shape = rotate_n(piece["shape"], rotation)
        piece_width = len(shape[0])  # 회전된 블록의 가로 길이

        # 가능한 모든 x 위치 탐색 (좌우 여유를 두어 벽 근처 회전도 커버)
        for x in range(-2, BOARD_WIDTH - piece_width + 3):
            # 보드 위쪽(음수 y)에서 시작해 바닥까지 내리기
            y = -len(shape)
            # 블록이 아래로 내려갈 수 있는 최대 위치 찾기
            while is_valid_position(board, shape, {"x": x, "y": y + 1}):
                y += 1

            # 최종 위치가 유효하지 않으면 스킵
            if not is_valid_position(board, shape, {"x": x, "y": y}):
                continue

            # 블록을 해당 위치에 배치한 보드 생성
            new_board = place_shape(board, shape, piece, {"x": x, "y": y})
            # 줄 클리어 적용
            cleared_board, lines = clear_lines(new_board)
            # 휴리스틱 점수 계산
            score = evaluate_board(cleared_board, lines, weights)

            # 더 좋은 점수를 찾으면 최고 이동으로 갱신
            if score > best_score:
                best_score = score
                best_move = {"rotation": rotation, "x": x, "score": score}

    return best_move


def spawn_piece(state: GameState, weights: Dict[str, float]) -> None:
    # 다음 블록을 현재 블록으로 가져와 스폰하고, 자동 이동 계획을 계산하는 함수
    # state: 현재 게임 상태 (수정됨)
    # weights: 휴리스틱 가중치

    # 다음 블록을 현재 블록으로 설정
    new_piece = state.next_piece
    # 블록의 초기 x 위치: 보드 중앙에 위치하도록 계산
    start_x = (BOARD_WIDTH - len(new_piece["shape"][0])) // 2
    # 블록의 초기 y 위치: 보드 위쪽에서 시작
    start_y = -1

    # 시작 위치가 막혀 있으면 게임 오버
    if not is_valid_position(
        state.board, new_piece["shape"], {"x": start_x, "y": start_y + 1}
    ):
        state.game_over = True
        return

    # 최적의 이동을 계산
    best_move = find_best_move(state.board, new_piece, weights)
    if best_move:
        # 이동 계획을 move_queue에 저장
        state.move_queue = {
            "rotations": best_move["rotation"],
            "target_x": best_move["x"],
        }

    # 현재 블록과 위치 설정
    state.current_piece = new_piece
    state.current_position = {"x": start_x, "y": start_y}
    # 다음 블록을 새로 무작위 선택
    state.next_piece = random_piece()


def step_game(state: GameState, weights: Dict[str, float]) -> None:
    # 한 프레임(틱)에서 게임 상태를 한 단계 진행하는 함수
    # state: 현재 게임 상태 (수정됨)
    # weights: 휴리스틱 가중치

    # 게임이 종료되었거나 현재 블록이 없으면 아무것도 하지 않음
    if state.game_over or not state.current_piece:
        return

    # 현재 블록과 위치를 복사 (수정 가능하도록)
    new_piece = state.current_piece
    new_pos = {"x": state.current_position["x"], "y": state.current_position["y"]}

    # 자동 이동 계획이 있으면 실행
    if state.move_queue:
        # 자동 이동: 회전 우선 처리 후 좌우 이동을 한 칸씩 수행
        rotations = state.move_queue["rotations"]
        target_x = state.move_queue["target_x"]

        # 회전 처리
        if rotations > 0:
            # 목표 회전 횟수만큼 회전된 모양 계산
            test_shape = new_piece["shape"]
            for _ in range(rotations):
                test_shape = rotate_piece(test_shape)
            # 회전된 위치가 유효하면 적용
            if is_valid_position(state.board, test_shape, new_pos):
                new_piece = {**new_piece, "shape": test_shape}
            # 회전은 한 번에 반영하고 move_queue에서 제거
            state.move_queue["rotations"] = 0

        # 좌우 이동 처리
        if new_pos["x"] < target_x:
            # 목표보다 왼쪽에 있으면 오른쪽으로 이동
            if is_valid_position(
                state.board,
                new_piece["shape"],
                {"x": new_pos["x"] + 1, "y": new_pos["y"]},
            ):
                new_pos["x"] += 1
        elif new_pos["x"] > target_x:
            # 목표보다 오른쪽에 있으면 왼쪽으로 이동
            if is_valid_position(
                state.board,
                new_piece["shape"],
                {"x": new_pos["x"] - 1, "y": new_pos["y"]},
            ):
                new_pos["x"] -= 1

        # 목표 x에 도달하면 이동 큐 해제
        if new_pos["x"] == target_x:
            state.move_queue = None

    # 중력 적용: 아래로 한 칸 이동 시도
    next_pos = {"x": new_pos["x"], "y": new_pos["y"] + 1}
    if is_valid_position(state.board, new_piece["shape"], next_pos):
        # 아래로 내려갈 수 있으면 위치만 갱신
        state.current_piece = new_piece
        state.current_position = next_pos
        return

    # 더 내려갈 수 없으면 블록을 고정하고 라인 정리
    # 현재 위치에 블록을 고정한 새 보드 생성
    new_board = place_shape(state.board, new_piece["shape"], new_piece, new_pos)
    # 완성된 줄 제거
    cleared_board, lines_cleared = clear_lines(new_board)

    # 점수 계산: 1~4줄 동시 클리어에 따른 점수표
    line_scores = [0, 100, 300, 500, 800]
    # 레벨에 따른 점수 배율 적용
    score_gain = line_scores[lines_cleared] * state.level

    # 게임 상태 업데이트
    state.board = cleared_board
    state.current_piece = None  # 현재 블록 제거 (다음 틱에서 새로 스폰)
    state.current_position = {"x": 0, "y": 0}
    state.score += score_gain
    state.lines_cleared += lines_cleared
    # 10줄마다 레벨 업
    state.level = state.lines_cleared // 10 + 1


def mutate_weights(weights: Dict[str, float]) -> Dict[str, float]:
    # 가중치에 작은 랜덤 변이를 적용하는 함수
    # 현재는 성능 기반 선택 없이 무작위로만 바뀐다.
    # 각 항목은 [-0.05, +0.05] 범위로 흔들리며 별도 클램핑은 없다.
    return {
        "height": weights["height"] + (random.random() - 0.5) * 0.1,
        "lines": weights["lines"] + (random.random() - 0.5) * 0.1,
        "holes": weights["holes"] + (random.random() - 0.5) * 0.1,
        "bumpiness": weights["bumpiness"] + (random.random() - 0.5) * 0.1,
    }


def init_population_weights(
    base_weights: Dict[str, float], count: int
) -> List[Dict[str, float]]:
    # 초기 세대의 가중치 풀을 만드는 함수 (기본값 + 변이)
    # base_weights: 기준 가중치
    # count: 생성할 가중치 개체 수
    if count <= 0:
        return []
    # 첫 개체는 기본값을 그대로 유지해 기준점을 보장한다.
    population = [base_weights.copy()]
    # 나머지 개체들은 기본값에서 변이시켜 생성
    while len(population) < count:
        population.append(mutate_weights(base_weights))
    return population


def select_elite_weights(
    states: List[GameState],
    population_weights: List[Dict[str, float]],
    elite_fraction: float = 0.2,
) -> List[Dict[str, float]]:
    # 점수 기준 상위 엘리트를 선택하는 함수
    # states: 각 보드의 게임 상태
    # population_weights: 각 보드에 대응하는 가중치
    # elite_fraction: 엘리트로 선택할 비율 (기본 20%)
    if not states or not population_weights:
        return []
    # 상태와 가중치를 인덱스로 묶어 점수 기준으로 정렬한다.
    ranked = sorted(
        zip(states, population_weights),
        key=lambda pair: pair[0].score,
        reverse=True,  # 높은 점수가 앞에 오도록
    )
    # 엘리트 개수 계산 (최소 1개)
    elite_count = max(1, int(len(population_weights) * elite_fraction))
    # 상위 엘리트들의 가중치를 복사하여 반환
    return [weights.copy() for _, weights in ranked[:elite_count]]


def evolve_population(
    states: List[GameState],
    population_weights: List[Dict[str, float]],
    elite_fraction: float = 0.2,
) -> Tuple[List[Dict[str, float]], List[Dict[str, float]]]:
    # 엘리트를 기반으로 다음 세대 가중치 풀을 생성하는 함수
    # states: 각 보드의 게임 상태
    # population_weights: 현재 세대의 가중치들
    # elite_fraction: 엘리트 선택 비율
    # 반환값: (다음 세대 가중치 리스트, 선택된 엘리트 리스트)

    # 엘리트 선택
    elites = select_elite_weights(states, population_weights, elite_fraction)
    if not elites:
        # 예외 상황: 엘리트가 없으면 기본값으로 다시 시작한다.
        fallback = DEFAULT_WEIGHTS.copy()
        return init_population_weights(fallback, len(population_weights)), [fallback]

    # 다음 세대 초기화: 엘리트는 그대로 유지
    next_population = [elite.copy() for elite in elites]
    # 나머지 개체들은 엘리트를 부모로 하여 변이시켜 생성
    while len(next_population) < len(population_weights):
        # 엘리트 중 하나를 무작위로 선택
        parent = random.choice(elites)
        # 부모의 가중치를 변이시켜 새 개체 생성
        next_population.append(mutate_weights(parent))
    return next_population, elites


def weights_file_path(path: Optional[Path] = None) -> Path:
    # 가중치 파일 경로를 결정하는 함수
    # path가 None이면 스크립트와 같은 폴더에 WEIGHTS_FILENAME 사용
    if path is None:
        return Path(__file__).resolve().parent / WEIGHTS_FILENAME
    return Path(path)


def load_weights(path: Optional[Path] = None) -> Dict[str, float]:
    # 가중치 파일을 읽고, 문제가 있으면 기본값을 사용하는 함수
    # path: 가중치 파일 경로 (None이면 기본 경로)
    file_path = weights_file_path(path)
    try:
        # 파일을 읽어 JSON 파싱
        data = json.loads(file_path.read_text())
    except (OSError, json.JSONDecodeError, ValueError):
        # 파일 읽기 실패 또는 JSON 파싱 실패 시 기본값 반환
        return DEFAULT_WEIGHTS.copy()
    if not isinstance(data, dict):
        # 데이터가 딕셔너리가 아니면 기본값 반환
        return DEFAULT_WEIGHTS.copy()
    # 기본값을 복사하고, 파일에서 읽은 값으로 업데이트
    weights = DEFAULT_WEIGHTS.copy()
    for key in weights:
        value = data.get(key)
        if isinstance(value, (int, float)):
            weights[key] = float(value)
    return weights


def save_weights(weights: Dict[str, float], path: Optional[Path] = None) -> None:
    # 가중치 파일을 저장하는 함수 (실패 시 무시)
    # weights: 저장할 가중치 딕셔너리
    # path: 저장할 파일 경로 (None이면 기본 경로)
    file_path = weights_file_path(path)
    try:
        # JSON 형식으로 저장 (들여쓰기 2칸, 키 정렬)
        file_path.write_text(json.dumps(weights, indent=2, sort_keys=True))
    except OSError:
        # 파일 쓰기 실패 시 조용히 무시
        pass


def init_pygame():
    # pygame 라이브러리를 초기화하는 함수
    import pygame

    pygame.init()
    return pygame


def draw_board(
    screen, board: List[List[int]], origin: Tuple[int, int] = (0, 0)
) -> None:
    # 보드 배경과 고정된 블록을 렌더링하는 함수
    # screen: pygame 화면 객체
    # board: 보드 상태 (2차원 리스트)
    # origin: 보드를 그릴 좌상단 좌표 (x, y)
    import pygame

    ox, oy = origin  # 원점 좌표 추출
    # 보드의 모든 칸을 순회하며 그리기
    for r in range(BOARD_HEIGHT):
        for c in range(BOARD_WIDTH):
            cell = board[r][c]  # 현재 칸의 값
            color = COLORS.get(cell, COLORS[0])  # 색상 결정 (없으면 빈칸 색)
            # 사각형 영역 계산
            rect = pygame.Rect(
                ox + c * CELL_SIZE,  # x 좌표
                oy + r * CELL_SIZE,  # y 좌표
                CELL_SIZE,  # 너비
                CELL_SIZE,  # 높이
            )
            # 사각형 내부 채우기
            pygame.draw.rect(screen, color, rect)
            # 사각형 테두리 그리기
            pygame.draw.rect(screen, (30, 30, 50), rect, 1)


def draw_piece(
    screen, piece: dict, pos: Dict[str, int], origin: Tuple[int, int] = (0, 0)
) -> None:
    # 현재 낙하 중인 블록을 렌더링하는 함수
    # screen: pygame 화면 객체
    # piece: 블록 정보 (shape, color 등)
    # pos: 블록의 현재 위치 (x, y)
    # origin: 보드의 좌상단 좌표
    # y<0인 부분은 화면 밖이라 생략
    import pygame

    ox, oy = origin  # 원점 좌표 추출
    color = piece["color"]  # 블록 색상
    # 블록의 각 칸을 순회하며 그리기
    for r, row in enumerate(piece["shape"]):
        for c, cell in enumerate(row):
            if not cell:
                continue  # 빈 칸은 스킵
            y = pos["y"] + r  # 실제 y 좌표
            if y < 0:
                continue  # 화면 위쪽은 스킵
            # 사각형 영역 계산
            rect = pygame.Rect(
                ox + (pos["x"] + c) * CELL_SIZE,  # x 좌표
                oy + y * CELL_SIZE,  # y 좌표
                CELL_SIZE,  # 너비
                CELL_SIZE,  # 높이
            )
            # 사각형 내부 채우기
            pygame.draw.rect(screen, color, rect)
            # 사각형 테두리 그리기
            pygame.draw.rect(screen, (30, 30, 50), rect, 1)


def draw_next_piece(screen, piece: dict, origin: Tuple[int, int]) -> None:
    # 다음 블록 미리보기를 렌더링하는 함수
    # screen: pygame 화면 객체
    # piece: 다음 블록 정보
    # origin: 그릴 좌상단 좌표
    import pygame

    ox, oy = origin  # 원점 좌표 추출
    size = 16  # 미리보기용 큰 셀 크기
    # 블록의 각 칸을 순회하며 그리기
    for r, row in enumerate(piece["shape"]):
        for c, cell in enumerate(row):
            if not cell:
                continue  # 빈 칸은 스킵
            # 사각형 영역 계산
            rect = pygame.Rect(ox + c * size, oy + r * size, size, size)
            # 사각형 내부 채우기
            pygame.draw.rect(screen, piece["color"], rect)
            # 사각형 테두리 그리기
            pygame.draw.rect(screen, (30, 30, 50), rect, 1)


def run():
    # 메인 루프: pygame 초기화 → 입력 처리 → 시뮬레이션 → 렌더링
    pygame = init_pygame()

    # 보드 한 개의 픽셀 크기 계산
    board_width_px = BOARD_WIDTH * CELL_SIZE
    board_height_px = BOARD_HEIGHT * CELL_SIZE

    # 전체 창 크기 계산
    window_width = (GRID_COLUMNS * board_width_px) + ((GRID_COLUMNS + 1) * GRID_PADDING)
    window_height = (
        HUD_HEIGHT + (GRID_ROWS * board_height_px) + ((GRID_ROWS + 1) * GRID_PADDING)
    )

    # pygame 화면 설정
    screen = pygame.display.set_mode((window_width, window_height))
    pygame.display.set_caption("Tetris RL (Pygame)")
    clock = pygame.time.Clock()  # 프레임 레이트 제어용
    font = pygame.font.SysFont("monospace", 14)  # 일반 폰트
    small_font = pygame.font.SysFont("monospace", 12)  # 작은 폰트

    # 게임 초기화
    base_weights = load_weights()  # 저장된 가중치 로드
    population_weights = init_population_weights(base_weights, BOARD_COUNT)
    states = init_generation(BOARD_COUNT)  # 보드 개수만큼 게임 상태 초기화
    is_running = False  # 초기에는 일시정지 상태
    speed_ms = 100  # 기본 게임 속도 (100ms)
    min_speed_ms = MIN_SPEED_MS  # 최소 속도
    max_speed_ms = 1000  # 최대 속도
    generation = 1  # 현재 세대 번호
    accumulator = 0.0  # dt를 누적해 speed_ms 간격으로 고정 업데이트를 수행한다.
    high_record = 0  # 역대 최고 점수

    # 각 보드의 화면 위치 계산
    origins = get_board_origins(
        GRID_COLUMNS,
        GRID_ROWS,
        board_width_px,
        board_height_px,
        GRID_PADDING,
        HUD_HEIGHT,
    )

    def draw_hud() -> None:
        # 상단 HUD(세대/속도/평균/최고/누적 최고)를 출력하는 내부 함수
        nonlocal high_record
        # 현재 세대 통계 계산
        stats = compute_generation_stats(states)
        # 역대 최고 점수 갱신
        high_record = max(high_record, stats["max_score"])
        # HUD 첫 번째 줄: 세대, 속도, 실행 상태
        line1 = f"Gen: {generation}  Speed: {speed_ms}ms  Run: {'Yes' if is_running else 'No'}"
        # HUD 두 번째 줄: 평균 점수, 최고 점수, 역대 최고
        line2 = (
            f"Avg: {stats['avg_score']}  Max: {stats['max_score']}  High: {high_record}"
        )
        # 텍스트 렌더링하여 화면에 표시
        screen.blit(font.render(line1, True, (220, 220, 230)), (GRID_PADDING, 8))
        screen.blit(small_font.render(line2, True, (200, 200, 210)), (GRID_PADDING, 24))

    def draw_grid() -> None:
        # 여러 보드(에이전트)를 격자 형태로 렌더링하는 내부 함수
        for idx, (ox, oy) in enumerate(origins):
            state = states[idx]
            # 보드 배경과 고정된 블록 그리기
            draw_board(screen, state.board, (ox, oy))
            # 현재 낙하 중인 블록 그리기
            if state.current_piece:
                draw_piece(
                    screen, state.current_piece, state.current_position, (ox, oy)
                )
            # 보드 번호와 점수 표시
            label = small_font.render(
                f"#{idx + 1} {state.score}", True, (180, 180, 200)
            )
            screen.blit(label, (ox + 4, oy + 4))

    # 메인 게임 루프
    running = True
    while running:
        dt = clock.tick(60)  # 60 FPS로 제한, 경과 시간(ms) 반환

        # 이벤트 처리
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                # 창 닫기 버튼
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    # ESC 키: 게임 종료
                    running = False
                elif event.key == pygame.K_SPACE:
                    # 스페이스: 실행/정지 토글
                    is_running = not is_running
                elif event.key == pygame.K_r:
                    # R: 현재 세대 초기화
                    states = init_generation(BOARD_COUNT)
                    accumulator = 0.0
                elif event.key in (
                    pygame.K_MINUS,
                    pygame.K_UNDERSCORE,
                    pygame.K_LEFTBRACKET,
                ):
                    # - 또는 [: 속도 느리게(딜레이 증가)
                    speed_ms = clamp_speed(speed_ms, 20, min_speed_ms, max_speed_ms)
                elif event.key in (
                    pygame.K_EQUALS,
                    pygame.K_PLUS,
                    pygame.K_RIGHTBRACKET,
                ):
                    # + 또는 ]: 속도 빠르게(딜레이 감소)
                    speed_ms = clamp_speed(speed_ms, -20, min_speed_ms, max_speed_ms)

        # 게임 실행 중일 때 로직 업데이트
        if is_running:
            accumulator += dt  # 경과 시간 누적
            while accumulator >= speed_ms:
                if all_game_over(states):
                    # 모든 보드가 끝나면 다음 세대로 넘어감
                    generation += 1
                    # 엘리트를 보존하고 나머지는 변이시켜 새로운 가중치 집합을 만든다.
                    population_weights, elites = evolve_population(
                        states, population_weights
                    )
                    # 최고 엘리트 가중치를 파일로 저장해 다음 실행에 재사용한다.
                    save_weights(elites[0])
                    states = init_generation(BOARD_COUNT)
                else:
                    # 각 보드의 게임 진행
                    for idx, state in enumerate(states):
                        if state.game_over:
                            continue  # 이미 종료된 보드는 스킵
                        weights = population_weights[idx]
                        if state.current_piece is None:
                            # 새로운 블록을 스폰하고 자동 이동 계획 계산
                            spawn_piece(state, weights)
                        else:
                            # 현재 블록을 한 칸씩 진행
                            step_game(state, weights)
                accumulator -= speed_ms  # 처리한 시간만큼 차감

        # 화면 그리기
        screen.fill((10, 10, 20))  # 배경색 (어두운 남색)
        draw_grid()  # 모든 보드 그리기
        draw_hud()  # HUD 그리기
        pygame.display.flip()  # 화면 업데이트

    pygame.quit()


if __name__ == "__main__":
    run()
