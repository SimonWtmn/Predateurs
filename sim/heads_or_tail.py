from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

N_range = np.array([100, 1_000, 10_000, 100_000])
M = 1_000
dtype = np.uint8
octets_par_element = np.dtype(dtype).itemsize

rng = np.random.default_rng(seed=42)
std_empirique = []

for N in N_range:
  taille_mo = (M * int(N) * octets_par_element) / (1024**2)
  print(f"N = {N:>7} | Mémoire estimée : {taille_mo:6.2f} Mio")
  simu = rng.integers(0, 1, size=(M, int(N)), endpoint=True, dtype=dtype)
  f = simu.mean(axis=1)
  std_empirique.append(np.std(f))

std_empirique = np.array(std_empirique)
std_theorique = 1.0 / (2.0 * np.sqrt(N_range))

# 5. Tracé en échelle log-log
fig, ax = plt.subplots(figsize=(7, 5), dpi=500)
ax.plot(N_range, std_empirique, "o", label="Écart-type empirique (M = 1 000)")
ax.plot(N_range, std_theorique, "--", label=r"Théorique $\sigma_f = \frac{1}{2\sqrt{N}}$ (pente $-1/2$)")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Nombre de lancers par expérience (N)")
ax.set_ylabel("Écart-type de la fréquence f")
ax.set_title("Vérification numérique de la loi en $1/\\sqrt{N}$")
ax.grid(True, which="both", linestyle=":", alpha=0.6)
ax.legend()

dossier_sortie = Path("analysis/figures")
dossier_sortie.mkdir(parents=True, exist_ok=True)
chemin_figure = dossier_sortie / "loi_ecart_type_loglog.png"
fig.savefig(chemin_figure, dpi=150, bbox_inches="tight")
plt.close(fig)

print(f"Figure enregistrée dans : {chemin_figure}")