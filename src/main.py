import os
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.stats.proportion import proportion_confint

np.random.seed(42)
os.makedirs("graphics", exist_ok=True)

def run_b1():
    print("===== БЛОК 1 =====")
    l0 = 0.04
    m = 1000
    ns = [5, 10, 20, 50, 100, 500, 1000, 5000, 10000]
    bias, mse = [], []

    for n in ns:
        x = np.random.exponential(1 / l0, (m, n))
        lh = 1 / np.mean(x, axis=1)
        b = np.mean(lh) - l0
        e = np.mean((lh - l0) ** 2)
        bias.append(b)
        mse.append(e)
        print(f"n={n:5d} | M[λ̂]={np.mean(lh):.5f} | Bias={b:.5f} | MSE={e:.6f}")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(ns, bias, marker="o", color="b")
    ax[0].axhline(0, color="r", linestyle="--")
    ax[0].set_xscale("log")
    ax[0].set_title("Зміщення Bias(λ̂) від n")
    ax[0].set_xlabel("n (лог. шкала)")
    ax[0].set_ylabel("Bias")
    ax[0].grid(True)

    ax[1].plot(ns, mse, marker="s", color="g")
    ax[1].set_xscale("log")
    ax[1].set_title("Похибка MSE(λ̂) від n (MSE → 0)")
    ax[1].set_xlabel("n (лог. шкала)")
    ax[1].set_ylabel("MSE")
    ax[1].grid(True)

    plt.tight_layout()
    plt.savefig("graphics/block1_convergence.png")
    plt.close()

def run_b3():
    print("\n===== БЛОК 3 =====")
    n, m = 500, 35
    p = m / n
    g = 0.95
    z = stats.norm.ppf(1 - (1 - g) / 2)

    hw = z * np.sqrt(p * (1 - p) / n)
    w_ci = (p - hw, p + hw)
    wil_ci = proportion_confint(m, n, alpha=1 - g, method="wilson")

    print(f"Точкова оцінка p̂ = {p:.4f}")
    print(f"Інтервал Волда (95%):   ({w_ci[0]:.5f}; {w_ci[1]:.5f})")
    print(f"Інтервал Вілсона (95%): ({wil_ci[0]:.5f}; {wil_ci[1]:.5f})")

    ns = np.arange(50, 5001)
    dw = [2 * z * np.sqrt(p * (1 - p) / k) for k in ns]
    n_min = int(np.ceil((z**2 * p * (1 - p)) / (0.01**2)))
    print(f"Мінімальний n для похибки ε <= 0.01: {n_min}")

    plt.figure(figsize=(8, 4))
    plt.plot(ns, dw, color="purple", label="Ширина Δ(n)")
    plt.axvline(n_min, color="r", linestyle="--", label=f"n_min = {n_min} (ε=0.01)")
    plt.title("Блок 3: Залежність ширини ДІ Δ від обсягу вибірки n")
    plt.xlabel("Обсяг вибірки n")
    plt.ylabel("Ширина інтервалу Δ")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("graphics/simulation_results.png")
    plt.close()
    print("\n[УСПІХ]: Блоки 1 та 3 виконано, графіки збережено в 'graphics/'!")

if __name__ == "__main__":
    run_b1()
    run_b3()