import numpy as np
from scipy import stats

np.random.seed(42)

def run_b2_v3():
    print("===== БЛОК 2 - Варіант 3 =====")
    n, x0, s0 = 40, 3.45, 0.62
    x = np.random.normal(x0, s0, n)

    xm = np.mean(x)
    s2 = np.var(x, ddof=1)
    s = np.std(x, ddof=1)
    print(f"Вибіркові оцінки: x̄ = {xm:.4f} с, S² = {s2:.4f} с², S = {s:.4f} с")

    for g in [0.95, 0.99]:
        a = 1 - g
        ci_m = stats.t.interval(g, n - 1, loc=xm, scale=s / np.sqrt(n))
        c1 = stats.chi2.ppf(1 - a / 2, n - 1)
        c2 = stats.chi2.ppf(a / 2, n - 1)
        ci_v = ((n - 1) * s2 / c1, (n - 1) * s2 / c2)
        ci_s = (np.sqrt(ci_v[0]), np.sqrt(ci_v[1]))

        print(f"\nНадійна ймовірність γ = {g}:")
        print(f"  ДІ для μ:  ({ci_m[0]:.4f}; {ci_m[1]:.4f}), ширина = {ci_m[1]-ci_m[0]:.4f}")
        print(f"  ДІ для σ²: ({ci_v[0]:.4f}; {ci_v[1]:.4f}), ширина = {ci_v[1]-ci_v[0]:.4f}")
        print(f"  ДІ для σ:  ({ci_s[0]:.4f}; {ci_s[1]:.4f})")

    print("\nВисновок: при збільшенні γ з 0.95 до 0.99 ширина всіх ДІ зростає.")

def run_b4_v3():
    print("\n===== БЛОК 4 - Варіант 3 =====")
    n, xm = 25, 120.0
    g = 0.95
    a = 1 - g

    l_mle = 1 / xm
    c1 = stats.chi2.ppf(1 - a / 2, 2 * n)
    c2 = stats.chi2.ppf(a / 2, 2 * n)
    ci_mtbf = (2 * n * xm / c1, 2 * n * xm / c2)

    hits = 0
    for _ in range(10000):
        samp = np.random.exponential(xm, n)
        m_s = np.mean(samp)
        if (2 * n * m_s / c1) <= xm <= (2 * n * m_s / c2):
            hits += 1

    print(f"Оцінка інтенсивності відмов λ̂_MLE = {l_mle:.5f} 1/год")
    print(f"95% ДІ для MTBF: ({ci_mtbf[0]:.2f}; {ci_mtbf[1]:.2f}) год")
    print(f"Перевірка надійності (симуляція 10000 вибірок): {hits / 10000:.4f}\n")


if __name__ == "__main__":
    run_b2_v3()
    run_b4_v3()