"""
붓꽃(iris) 데이터를 퍼셉트론으로 학습하는 예제.

교수님 제공 iris_perceptron.py의 구조와 학습 규칙을 유지하고,
기존 10개 샘플(품종별 5개)에 작은 난수를 더해 총 50개
(Setosa 25개, Versicolor 25개)로 확장한다.

※ 확장된 50개는 원본 10개를 바탕으로 만든 데이터 증강 샘플이다.
   원본 붓꽃 측정값 50개를 새로 수집한 것은 아니다.

표준 라이브러리만 사용하므로 별도 패키지 설치 없이 실행할 수 있다.

실행:
    python iris_perceptron.py
"""

from __future__ import annotations

import random

# ---------------------------------------------------------------------------
# 1. 데이터
#    (품종, 꽃받침길이 SL, 꽃받침너비 SW, 꽃잎길이 PL, 꽃잎너비 PW)
#    정답 t 는 setosa = -1, versicolor = +1
# ---------------------------------------------------------------------------

FEATURE_NAMES = [
    "꽃받침 길이 SL",
    "꽃받침 너비 SW",
    "꽃잎 길이 PL",
    "꽃잎 너비 PW",
]

# 교수님 제공 원본 코드의 10개 샘플: 품종별 5개
RAW_DATA = [
    ("setosa",     5.1, 3.5, 1.4, 0.2),
    ("setosa",     4.9, 3.0, 1.4, 0.2),
    ("setosa",     4.7, 3.2, 1.3, 0.2),
    ("setosa",     5.0, 3.6, 1.4, 0.2),
    ("setosa",     5.4, 3.9, 1.7, 0.4),
    ("versicolor", 7.0, 3.2, 4.7, 1.4),
    ("versicolor", 6.4, 3.2, 4.5, 1.5),
    ("versicolor", 6.9, 3.1, 4.9, 1.5),
    ("versicolor", 5.5, 2.3, 4.0, 1.3),
    ("versicolor", 6.5, 2.8, 4.6, 1.5),
]

LABEL_OF = {"setosa": -1, "versicolor": +1}


def expand_data(seed: int = 10, jitter: float = 0.02):
    """
    원본 각 샘플에서 5개씩 생성한다.
    원본 10개 + 변형 샘플 40개 = 총 50개.
    작은 난수를 더하는 데이터 증강이며, 결과는 seed로 재현 가능하다.
    """
    rng = random.Random(seed)
    expanded = []

    for species, *values in RAW_DATA:
        # 원본 샘플 1개
        expanded.append((species, *values))

        # 원본 샘플을 바탕으로 작은 변형 샘플 4개 생성
        for _ in range(4):
            augmented_values = [
                round(value + rng.uniform(-jitter, jitter), 3)
                for value in values
            ]
            expanded.append((species, *augmented_values))

    return expanded


def load_data(feature_idx=(0, 1, 2, 3)):
    """(X, t, 품종이름)을 돌려준다. feature_idx로 사용할 특징을 선택한다."""
    X, t, names = [], [], []

    for row in expand_data():
        species, values = row[0], row[1:]
        X.append([values[i] for i in feature_idx])
        t.append(LABEL_OF[species])
        names.append(species)

    return X, t, names


# ---------------------------------------------------------------------------
# 2. 퍼셉트론
# ---------------------------------------------------------------------------

class Perceptron:
    """s = w·x + b를 계산하고 계단 함수로 -1 / +1을 출력하는 퍼셉트론."""

    def __init__(self, n_features: int, lr: float = 0.01, seed: int | None = 0):
        rng = random.Random(seed)
        self.w = [rng.uniform(-0.5, 0.5) for _ in range(n_features)]
        self.b = 0.0
        self.lr = lr
        self.history: list[int] = []

    # --- 앞 절반: 가중합 ----------------------------------------------------
    def net_input(self, x) -> float:
        """가중합 s = ω₁x₁ + ... + ωₙxₙ + b"""
        return sum(wi * xi for wi, xi in zip(self.w, x)) + self.b

    # --- 뒤 절반: 활성화 함수 -----------------------------------------------
    @staticmethod
    def step(s: float) -> int:
        """계단 함수. s >= 0이면 +1, 아니면 -1"""
        return 1 if s >= 0 else -1

    def predict(self, x) -> int:
        return self.step(self.net_input(x))

    # --- 학습 ---------------------------------------------------------------
    def fit(self, X, t, epochs: int = 50, verbose: bool = True):
        """
        퍼셉트론 학습 규칙으로 w, b를 수정한다.

        틀렸을 때:
            w ← w + η(t - y)x
            b ← b + η(t - y)
        맞혔으면 t - y = 0이므로 수정하지 않는다.
        """
        for epoch in range(1, epochs + 1):
            errors = 0

            for xi, ti in zip(X, t):
                yi = self.predict(xi)
                delta = self.lr * (ti - yi)

                if delta != 0.0:
                    self.w = [
                        w + delta * x_value
                        for w, x_value in zip(self.w, xi)
                    ]
                    self.b += delta
                    errors += 1

            self.history.append(errors)

            if verbose:
                weights = ", ".join(f"{value:+.3f}" for value in self.w)
                print(
                    f"  에폭 {epoch:3d} | 틀린 개수 {errors:2d} | "
                    f"w = [{weights}] | b = {self.b:+.3f}"
                )

            if errors == 0:
                if verbose:
                    print(f"  → {epoch} 에폭 만에 수렴")
                return self

        if verbose:
            print("  → 최대 에폭까지 수렴하지 못했습니다.")
        return self

    def accuracy(self, X, t) -> float:
        hit = sum(
            1 for xi, ti in zip(X, t)
            if self.predict(xi) == ti
        )
        return hit / len(t)


# ---------------------------------------------------------------------------
# 3. 출력 도우미
# ---------------------------------------------------------------------------

def print_data_summary(names):
    """전체 데이터 수와 품종별 데이터 수를 출력한다."""
    setosa_count = names.count("setosa")
    versicolor_count = names.count("versicolor")

    print("[데이터 구성]")
    print(f"  전체 데이터: {len(names)}개")
    print(f"  Setosa:      {setosa_count}개")
    print(f"  Versicolor:  {versicolor_count}개")
    print("  ※ 원본 10개에서 작은 난수를 더해 50개로 확장한 데이터")
    print()


def print_table(model: Perceptron, X, t, names, feature_idx):
    head = ["품종"] + [
        FEATURE_NAMES[i].split()[-1] for i in feature_idx
    ]
    head += ["s", "y(예측)", "정답", "일치"]
    widths = [12] + [9] * len(feature_idx) + [10, 9, 7, 6]

    print("  " + "".join(h.ljust(w) for h, w in zip(head, widths)))
    print("  " + "-" * sum(widths))

    for xi, ti, name in zip(X, t, names):
        s = model.net_input(xi)
        y = model.step(s)
        cells = [name] + [f"{value:.3f}" for value in xi]
        cells += [
            f"{s:+.3f}",
            f"{y:+d}",
            f"{ti:+d}",
            "O" if y == ti else "X",
        ]
        print("  " + "".join(c.ljust(w) for c, w in zip(cells, widths)))


def print_equation(model: Perceptron, feature_idx):
    terms = " + ".join(
        f"({model.w[k]:+.3f})·{FEATURE_NAMES[i].split()[-1]}"
        for k, i in enumerate(feature_idx)
    )
    print(f"  s(x) = {terms} + ({model.b:+.3f})")
    print("  s(x) >= 0 이면 Versicolor, s(x) < 0 이면 Setosa")


# ---------------------------------------------------------------------------
# 4. 실행
# ---------------------------------------------------------------------------

def run(feature_idx, title, lr=0.01, epochs=50, seed=0):
    print("=" * 90)
    print(title)
    print("=" * 90)

    X, t, names = load_data(feature_idx)
    model = Perceptron(
        n_features=len(feature_idx),
        lr=lr,
        seed=seed,
    )

    print(f"\n[학습] 학습률 η = {lr}, 최대 에폭 = {epochs}")
    model.fit(X, t, epochs=epochs)

    print("\n[학습된 결정식]")
    print_equation(model, feature_idx)

    print("\n[각 샘플의 결과]")
    print_table(model, X, t, names, feature_idx)

    correct = sum(
        1 for xi, ti in zip(X, t)
        if model.predict(xi) == ti
    )
    print(
        f"\n[정확도] {model.accuracy(X, t) * 100:.1f}% "
        f"({correct} / {len(t)})"
    )
    print(f"[최종 오분류 개수] {model.history[-1]}개")
    print()
    return model


def main():
    # 데이터 50개 구성 확인
    _, _, all_names = load_data()
    print_data_summary(all_names)

    # (1) 특징 4개를 모두 사용
    model = run(
        feature_idx=(0, 1, 2, 3),
        title="붓꽃 퍼셉트론 — 특징 4개 (SL, SW, PL, PW)",
        lr=0.01,
        epochs=50,
        seed=0,
    )

    # (2) 꽃잎 정보 2개만 사용
    run(
        feature_idx=(2, 3),
        title="붓꽃 퍼셉트론 — 꽃잎 정보 2개만 (PL, PW)",
        lr=0.01,
        epochs=50,
        seed=0,
    )

    # (3) 꽃받침 정보 2개만 사용
    run(
        feature_idx=(0, 1),
        title="붓꽃 퍼셉트론 — 꽃받침 정보 2개만 (SL, SW)",
        lr=0.01,
        epochs=50,
        seed=0,
    )

    # (4) 학습이 끝난 모델로 새로운 꽃 판정
    print("=" * 90)
    print("새로운 꽃 판정하기 (특징 4개 모델)")
    print("=" * 90)

    new_flowers = [
        ("A", [5.2, 3.4, 1.5, 0.2]),
        ("B", [6.3, 2.9, 4.4, 1.4]),
        ("C", [5.8, 3.0, 3.0, 0.9]),
    ]

    for label, x in new_flowers:
        s = model.net_input(x)
        y = model.step(s)
        species = "Versicolor" if y > 0 else "Setosa"
        print(
            f"  꽃 {label} {x} → s = {s:+.3f} → {species}"
        )
    print()


if __name__ == "__main__":
    main()
