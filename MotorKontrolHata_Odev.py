 # ---------------------------
 # Bu uygulamayı Göster
 # ---------------------------

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# ---------------------------
# 1) DC Motor parametreleri
# ---------------------------
R = 1.0
L = 0.5
Kt = 0.01
Kb = 0.01
J = 0.01
B = 0.001
Vmax = 24.0

# ---------------------------
# 2) Üyelik fonksiyonları
# ---------------------------
def triangular(x, a, b, c):
    x = np.asarray(x)
    mu = np.zeros_like(x, dtype=float)
    left = (a < x) & (x <= b)
    mu[left] = (x[left] - a) / (b - a + 1e-12)
    right = (b < x) & (x < c)
    mu[right] = (c - x[right]) / (c - b + 1e-12)
    mu[x == b] = 1.0
    return mu

# --- Hata (e) için 5 üyelik fonksiyonu ---
e_NB = (-400, -300, -200)
e_NS = (-300, -150, 0)
e_Z  = (-50, 0, 50)
e_PS = (0, 150, 300)
e_PB = (200, 300, 400)

# --- Hata değişimi (de) için 3 üyelik fonksiyonu ---
de_N, de_Z, de_P = (-300, -200, 0), (-50, 0, 50), (0, 200, 300)

# --- Çıkış (u) üyelikleri ---
u_N, u_Z, u_P = (-Vmax*1.5, -Vmax, 0), (-7, 0, 7), (0, Vmax, Vmax*1.5)

# --- 5x3 kural tablosu (e x de) ---
# e: [NB, NS, Z, PS, PB]
# de: [N, Z, P]
rule_table = [
    ['N', 'N', 'N'],   # NB
    ['N', 'N', 'Z'],   # NS
    ['N', 'Z', 'P'],   # Z
    ['Z', 'P', 'P'],   # PS
    ['P', 'P', 'P']    # PB
]

output_mfs = {'N': u_N, 'Z': u_Z, 'P': u_P}

# --- Fuzzification ---
def fuzzify_e_de(e, de):
    mu_e = {
        'NB': triangular([e], *e_NB)[0],
        'NS': triangular([e], *e_NS)[0],
        'Z':  triangular([e], *e_Z)[0],
        'PS': triangular([e], *e_PS)[0],
        'PB': triangular([e], *e_PB)[0],
    }
    mu_de = {'N': triangular([de], *de_N)[0], 'Z': triangular([de], *de_Z)[0], 'P': triangular([de], *de_P)[0]}
    return mu_e, mu_de

# --- Mamdani Defuzzification ---
def mamdani_defuzz(e, de, u_disc=np.linspace(-Vmax, Vmax, 1001)):
    mu_e, mu_de = fuzzify_e_de(e, de)
    aggregated = np.zeros_like(u_disc)
    e_labels = ['NB', 'NS', 'Z', 'PS', 'PB']
    de_labels = ['N', 'Z', 'P']

    for i_e, e_lab in enumerate(e_labels):
        for j_de, de_lab in enumerate(de_labels):
            fire = min(mu_e[e_lab], mu_de[de_lab])
            if fire <= 0: continue
            a, b, c = output_mfs[rule_table[i_e][j_de]]
            mu_out = triangular(u_disc, a, b, c)
            aggregated = np.maximum(aggregated, np.minimum(mu_out, fire))

    num, den = np.sum(u_disc * aggregated), np.sum(aggregated)
    return 0.0 if den == 0 else np.clip(num/den, -Vmax, Vmax)

# ---------------------------
# 3) DC Motor dinamiği
# ---------------------------
def motor_derivatives(x, u, TL=0.0):
    i, w = x
    di = (-R*i - Kb*w + u)/L
    dw = (-B*w + Kt*i - TL)/J
    return np.array([di, dw])

def rk4_step(x, u, dt, TL=0.0):
    k1 = motor_derivatives(x, u, TL)
    k2 = motor_derivatives(x + 0.5*dt*k1, u, TL)
    k3 = motor_derivatives(x + 0.5*dt*k2, u, TL)
    k4 = motor_derivatives(x + dt*k3, u, TL)
    return x + (dt/6)*(k1 + 2*k2 + 2*k3 + k4)

# ---------------------------
# 4) Kapalı çevrim simülasyonu
# ---------------------------
def simulate(ref_func, T=5.0, dt=0.001, x0=None):
    if x0 is None: x = np.array([0.0, 0.0])
    else: x = np.array(x0, dtype=float)
    t = np.arange(0, T+dt, dt)
    N = len(t)
    i_hist, w_hist, u_hist, e_hist, ref_hist = np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N)
    prev_e = 0.0

    for k in range(N):
        ref = ref_func(t[k])
        e = ref - x[1]
        de = e - prev_e
        u = mamdani_defuzz(e, de)
        x = rk4_step(x, u, dt)
        i_hist[k], w_hist[k], u_hist[k], e_hist[k], ref_hist[k] = x[0], x[1], u, e, ref
        prev_e = e
    return t, w_hist, u_hist, e_hist, ref_hist

# ============================================================
# Kontrol yüzeyi (u = f(e, de)) için 3B görselleştirme
# ============================================================
def plot_control_surface(e_range=(-400, 400), de_range=(-300, 300), n_points=40):
    e_vals = np.linspace(e_range[0], e_range[1], n_points)
    de_vals = np.linspace(de_range[0], de_range[1], n_points)
    E, DE = np.meshgrid(e_vals, de_vals)

    U = np.zeros_like(E)
    for i in range(E.shape[0]):
        for j in range(E.shape[1]):
            U[i, j] = mamdani_defuzz(E[i, j], DE[i, j])

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot_surface(E, DE, U, linewidth=0, antialiased=True, alpha=0.9)
    ax.set_xlabel('Hata e (rad/s)')
    ax.set_ylabel('Hata değişimi de (rad/s)')
    ax.set_zlabel('Kontrol sinyali u (V)')
    ax.set_title('Bulanık Kontrol Yüzeyi: u = f(e, de)')
    plt.tight_layout()
    plt.show()


# ---------------------------
# 5) Örnek simülasyon
# ---------------------------
if __name__ == "__main__":
    ref_val = 100.0  # rad/s

    def ref(t):
        # İlk 0.2 s rampalı referans, sonra sabit
        return ref_val * (t/0.2) if t < 0.2 else ref_val

    # Simülasyon
    t, w, u, e, ref_sig = simulate(ref, T=5.0, dt=0.001)

    # Hata yaklaşık sıfıra indiği zamanı bul (ör: |e| < 1 rad/s)
    steady_threshold = 1.0
    idx_steady = np.where(np.abs(e) < steady_threshold)[0]
    t_steady = t[idx_steady[0]] if len(idx_steady) > 0 else None

    plt.figure(figsize=(10,7))

    # 1) Referans ve hız
    plt.subplot(3,1,1)
    plt.plot(t, ref_sig, 'r--', label='Referans hız')
    plt.plot(t, w, 'b', label='Motor hızı')
    if t_steady is not None:
        plt.axvline(t_steady, color='g', linestyle=':', label='Hata ≈ 0')
    plt.ylabel('Hız (rad/s)')
    plt.title('Bulanık Mantık ile DC Motor Hız Kontrolü')
    plt.legend(); plt.grid(True)

    # 2) Kontrol sinyali
    plt.subplot(3,1,2)
    plt.plot(t, u)
    if t_steady is not None:
        plt.axvline(t_steady, color='g', linestyle=':')
    plt.ylabel('Gerilim u(t) [V]')
    plt.grid(True)

    # 3) Hata
    plt.subplot(3,1,3)
    plt.plot(t, e, label='Hız hatası e(t)')
    plt.axhline(0, color='k', linewidth=1)
    if t_steady is not None:
        plt.axvline(t_steady, color='g', linestyle=':', label='Hata ≈ 0')
    plt.xlabel('Zaman (s)')
    plt.ylabel('Hata e(t)')
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.show()

    # 3B kontrol yüzeyi
    plot_control_surface()



    # ============================================================
    # 6) TÜM ÜYELİK FONKSİYONLARININ GRAFİKLERİ
    # ============================================================

    # ---------------------------
    # a) Hata (e) üyelik fonksiyonları
    # ---------------------------
    e_vals = np.linspace(-400, 400, 800)
    mu_NB = triangular(e_vals, *e_NB)
    mu_NS = triangular(e_vals, *e_NS)
    mu_Z  = triangular(e_vals, *e_Z)
    mu_PS = triangular(e_vals, *e_PS)
    mu_PB = triangular(e_vals, *e_PB)

    plt.figure(figsize=(8,4))
    plt.plot(e_vals, mu_NB, label='NB (Negatif Büyük)')
    plt.plot(e_vals, mu_NS, label='NS (Negatif Küçük)')
    plt.plot(e_vals, mu_Z,  label='Z (Sıfır)')
    plt.plot(e_vals, mu_PS, label='PS (Pozitif Küçük)')
    plt.plot(e_vals, mu_PB, label='PB (Pozitif Büyük)')
    plt.title('Hata (e) Üyelik Fonksiyonları')
    plt.xlabel('Hata (e)')
    plt.ylabel('Üyelik Derecesi')
    plt.legend(); plt.grid(True)
    plt.tight_layout()
    plt.show()

    # ---------------------------
    # b) Hata değişimi (de) üyelik fonksiyonları
    # ---------------------------
    de_vals = np.linspace(-300, 300, 600)
    mu_de_N = triangular(de_vals, *de_N)
    mu_de_Z = triangular(de_vals, *de_Z)
    mu_de_P = triangular(de_vals, *de_P)

    plt.figure(figsize=(8,4))
    plt.plot(de_vals, mu_de_N, label='N (Negatif)')
    plt.plot(de_vals, mu_de_Z, label='Z (Sıfır)')
    plt.plot(de_vals, mu_de_P, label='P (Pozitif)')
    plt.title('Hata Değişimi (de) Üyelik Fonksiyonları')
    plt.xlabel('Hata Değişimi (de)')
    plt.ylabel('Üyelik Derecesi')
    plt.legend(); plt.grid(True)
    plt.tight_layout()
    plt.show()

    # ---------------------------
    # c) Çıkış (u) üyelik fonksiyonları
    # ---------------------------
    u_vals = np.linspace(-1.5*Vmax, 1.5*Vmax, 600)
    mu_u_N = triangular(u_vals, *u_N)
    mu_u_Z = triangular(u_vals, *u_Z)
    mu_u_P = triangular(u_vals, *u_P)

    plt.figure(figsize=(8,4))
    plt.plot(u_vals, mu_u_N, label='N (Negatif)')
    plt.plot(u_vals, mu_u_Z, label='Z (Sıfır)')
    plt.plot(u_vals, mu_u_P, label='P (Pozitif)')
    plt.title('Çıkış (u) Üyelik Fonksiyonları')
    plt.xlabel('Çıkış Gerilimi (u)')
    plt.ylabel('Üyelik Derecesi')
    plt.legend(); plt.grid(True)
    plt.tight_layout()
    plt.show()
