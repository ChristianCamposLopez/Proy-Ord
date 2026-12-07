"""Generación de figuras individuales por cultivo (guardadas localmente en disco).

Este módulo genera 66 figuras individuales (3 tipos × 22 cultivos) en 
`figures/por_cultivo/<cultivo>/` para auditoría granular. NO se renderizan en notebooks.

Tipos de figuras:
1. desempeno_y_perfil_<cultivo>.png - Aciertos/fallas, reglas activas, distribución física
2. reglas_y_umbrales_<cultivo>.png - Heatmap antecedentes, MFs optimizadas, intervalos μ≥0.5, reglas legibles
3. confusion_y_falsas_alarmas_<cultivo>.png - FN/FP detallados, métricas por modelo

Todas a 300 DPI, estilo Gruvbox, fondo blanco.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional

from src.final_audit import (
    CROP_FIGURES_DIR,
    FEATURE_COLS,
    FEATURE_ES,
    GRUVBOX,
    GRUVBOX_CYCLE,
    SYSTEM_LABELS_B,
    UNIVERSES,
    FoldModels,
    compute_thresholds_physical,
    save_crop_performance_figure,
    save_crop_rules_thresholds_figure,
    save_crop_confusion_figure,
)


def generate_all_crop_figures(
    models: FoldModels,
    crops: Optional[List[str]] = None,
    output_base: Path = CROP_FIGURES_DIR,
) -> Dict[str, List[Path]]:
    """Genera todas las figuras individuales para los cultivos especificados.
    
    Args:
        models: FoldModels con modelos reconstruidos y validados
        crops: Lista de nombres de cultivos (None = todos los 22)
        output_base: Directorio base para guardar figuras
    
    Returns:
        Diccionario {crop: [paths de figuras generadas]}
    """
    if crops is None:
        crops = list(models.le.classes_)
    
    generated = {}
    
    for crop_name in crops:
        crop_dir = output_base / crop_name
        crop_dir.mkdir(parents=True, exist_ok=True)
        
        fig_paths = []
        
        # 1. Desempeño y perfil físico
        perf_path = crop_dir / f"desempeno_y_perfil_{crop_name}.png"
        save_crop_performance_figure(crop_name, models, crop_dir)
        if perf_path.exists():
            fig_paths.append(perf_path)
        
        # 2. Reglas y umbrales
        rules_path = crop_dir / f"reglas_y_umbrales_{crop_name}.png"
        save_crop_rules_thresholds_figure(crop_name, models, crop_dir)
        if rules_path.exists():
            fig_paths.append(rules_path)
        
        # 3. Confusión y falsas alarmas
        conf_path = crop_dir / f"confusion_y_falsas_alarmas_{crop_name}.png"
        save_crop_confusion_figure(crop_name, models, crop_dir)
        if conf_path.exists():
            fig_paths.append(conf_path)
        
        generated[crop_name] = fig_paths
        print(f"  {crop_name}: {len(fig_paths)} figuras generadas en {crop_dir}")
    
    return generated


def generate_thresholds_comparison_per_crop(
    fis_centers: np.ndarray,
    fis_sigmas: np.ndarray,
    anfis_centers: np.ndarray,
    anfis_sigmas: np.ndarray,
    ga_centers: np.ndarray,
    ga_sigmas: np.ndarray,
    crops: List[str],
    output_base: Path = CROP_FIGURES_DIR,
) -> Dict[str, Path]:
    """Genera figura comparativa de umbrales por cultivo (3 etapas).
    
    Args:
        fis_centers/sigmas: Parámetros FIS Puro B (7, 5)
        anfis_centers/sigmas: Parámetros ANFIS sin GA B (7, 5) - se ordenan post-hoc
        ga_centers/sigmas: Parámetros GA+ANFIS B (7, 5)
        crops: Lista de cultivos
        output_base: Directorio base
    
    Returns:
        Diccionario {crop: path figura}
    """
    generated = {}
    
    for crop_name in crops:
        crop_dir = output_base / crop_name
        crop_dir.mkdir(parents=True, exist_ok=True)
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(f"Umbrales Físicos Comparativos — {crop_name}", fontsize=14, fontweight="bold")
        
        # Top 4 variables
        top_vars = ["P", "N", "humidity", "rainfall"]
        model_data = {
            "FIS Puro B": (fis_centers, fis_sigmas, GRUVBOX["yellow"], "--"),
            "ANFIS sin GA B": (anfis_centers, anfis_sigmas, GRUVBOX["orange"], "-"),
            "GA+ANFIS B": (ga_centers, ga_sigmas, GRUVBOX["purple"], "-"),
        }
        
        for idx, var in enumerate(top_vars):
            ax = axes.flatten()[idx]
            feat_idx = FEATURE_COLS.index(var)
            u_min, u_max = UNIVERSES[var]
            xs = np.linspace(u_min, u_max, 300)
            
            for model_name, (centers, sigmas, color, style) in model_data.items():
                # Para ANFIS sin GA: ordenar por centro post-hoc
                if model_name == "ANFIS sin GA B":
                    order = np.argsort(centers[feat_idx])
                    c_sorted = centers[feat_idx, order]
                    s_sorted = sigmas[feat_idx, order]
                    labels_sorted = [SYSTEM_LABELS_B[i] for i in order]
                else:
                    c_sorted = centers[feat_idx]
                    s_sorted = sigmas[feat_idx]
                    labels_sorted = SYSTEM_LABELS_B
                
                for k, (c_k, s_k, label) in enumerate(zip(c_sorted, s_sorted, labels_sorted)):
                    mu = np.exp(-0.5 * ((xs - c_k) / s_k) ** 2)
                    ax.plot(xs, mu, style, color=color, linewidth=1.5, alpha=0.7,
                           label=f"{model_name}: {label}" if var == top_vars[0] and k == 0 else "")
                    
                    # Punto de corte
                    if k < 4:
                        c_next = c_sorted[k + 1]
                        s_next = s_sorted[k + 1]
                        # Intersección analítica
                        a = 1.0 / (s_k ** 2) - 1.0 / (s_next ** 2)
                        b = -2.0 * c_k / (s_k ** 2) + 2.0 * c_next / (s_next ** 2)
                        c = c_k ** 2 / (s_k ** 2) - c_next ** 2 / (s_next ** 2)
                        if abs(a) < 1e-10:
                            x_star = (c_k + c_next) / 2.0
                        else:
                            disc = b ** 2 - 4 * a * c
                            if disc >= 0:
                                x1 = (-b + np.sqrt(disc)) / (2 * a)
                                x2 = (-b - np.sqrt(disc)) / (2 * a)
                                candidates = [x for x in [x1, x2] if c_k <= x <= c_next]
                                x_star = candidates[0] if candidates else (c_k + c_next) / 2.0
                            else:
                                x_star = (c_k + c_next) / 2.0
                        ax.axvline(x_star, color=color, linestyle=":", linewidth=1, alpha=0.6)
            
            ax.set_xlabel(f"{FEATURE_ES[var]} [{u_min:g}, {u_max:g}]")
            ax.set_ylabel("Membresía μ(x)")
            ax.set_title(f"{FEATURE_ES[var]}")
            ax.grid(True, alpha=0.3)
            ax.set_ylim(-0.05, 1.05)
        
        # Leyenda
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=8,
                  bbox_to_anchor=(0.5, -0.02))
        
        fig.tight_layout()
        out_path = crop_dir / f"umbrales_comparativos_{crop_name}.png"
        fig.savefig(out_path, dpi=300, facecolor="white", bbox_inches="tight")
        plt.close(fig)
        
        generated[crop_name] = out_path
        print(f"  {crop_name}: umbrales comparativos → {out_path}")
    
    return generated


def generate_rule_heatmap_per_crop(
    models: FoldModels,
    crops: List[str],
    output_base: Path = CROP_FIGURES_DIR,
) -> Dict[str, Path]:
    """Genera heatmap de reglas activas por cultivo (22×K matriz unificada).
    
    Similar a final_rule_pruning_heatmap_22xK.png pero individual por cultivo.
    """
    generated = {}
    
    if models.ga_anfis_b is None or models.ga_mask is None:
        return generated
    
    ant_terms = models.ga_anfis_b.antecedent_terms.cpu().numpy()
    rule_cls = models.ga_anfis_b.rule_classes.cpu().numpy()
    mask = models.ga_mask > 0.5
    
    for crop_name in crops:
        crop_dir = output_base / crop_name
        crop_dir.mkdir(parents=True, exist_ok=True)
        
        crop_idx = list(models.le.classes_).index(crop_name)
        crop_rules = np.where((rule_cls == crop_idx) & mask)[0]
        
        if len(crop_rules) == 0:
            continue
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        antecedent_matrix = ant_terms[crop_rules]
        im = ax.imshow(antecedent_matrix, aspect="auto", cmap="viridis", vmin=0, vmax=4)
        
        ax.set_xticks(range(7))
        ax.set_xticklabels([FEATURE_ES[f] for f in FEATURE_COLS], rotation=45, ha="right", fontsize=9)
        ax.set_yticks(range(len(crop_rules)))
        ax.set_yticklabels([f"Regla {r}" for r in crop_rules], fontsize=8)
        ax.set_title(f"Heatmap de antecedentes — {crop_name} ({len(crop_rules)} reglas activas)")
        
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Término lingüístico (0=Muy Bajo ... 4=Muy Alto)")
        
        fig.tight_layout()
        out_path = crop_dir / f"heatmap_reglas_{crop_name}.png"
        fig.savefig(out_path, dpi=300, facecolor="white")
        plt.close(fig)
        
        generated[crop_name] = out_path
    
    return generated


def generate_distribution_per_crop(
    models: FoldModels,
    crops: List[str],
    output_base: Path = CROP_FIGURES_DIR,
) -> Dict[str, Path]:
    """Genera figura de distribución física de variables por cultivo (aciertos vs fallas)."""
    generated = {}
    
    for crop_name in crops:
        crop_dir = output_base / crop_name
        crop_dir.mkdir(parents=True, exist_ok=True)
        
        X_te = models.X_test
        y_te = models.y_test
        le = models.le
        crop_idx = list(le.classes_).index(crop_name)
        mask_crop = y_te == crop_idx
        
        if not mask_crop.any():
            continue
        
        X_crop = X_te[mask_crop]
        
        # Predicciones GA+ANFIS
        if models.ga_anfis_b is None:
            continue
        ga_preds = models.ga_anfis_b(torch.from_numpy(X_crop.astype(np.float32))).argmax(dim=1).numpy()
        correct_mask = ga_preds == y_te[mask_crop]
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle(f"Distribución Física: Aciertos vs Fallas — {crop_name}", fontsize=14, fontweight="bold")
        
        # 4 variables más importantes
        important_vars = ["P", "N", "humidity", "rainfall", "K", "temperature", "ph"][:4]
        
        for idx, var in enumerate(important_vars):
            ax = axes.flatten()[idx]
            feat_idx = FEATURE_COLS.index(var)
            u_min, u_max = UNIVERSES[var]
            
            vals_correct = X_crop[correct_mask, feat_idx]
            vals_wrong = X_crop[~correct_mask, feat_idx]
            
            bins = np.linspace(u_min, u_max, 15)
            
            if len(vals_correct) > 0:
                ax.hist(vals_correct, bins=bins, alpha=0.5, density=True,
                       color=GRUVBOX["green"], label=f"Aciertos ({len(vals_correct)})")
            if len(vals_wrong) > 0:
                ax.hist(vals_wrong, bins=bins, alpha=0.5, density=True,
                       color=GRUVBOX["red"], label=f"Fallas ({len(vals_wrong)})",
                       histtype="step", linewidth=2)
            
            ax.set_xlabel(f"{FEATURE_ES[var]} [{u_min:g}, {u_max:g}]")
            ax.set_ylabel("Densidad")
            ax.set_title(var)
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)
        
        fig.tight_layout()
        out_path = crop_dir / f"distribucion_fisica_{crop_name}.png"
        fig.savefig(out_path, dpi=300, facecolor="white")
        plt.close(fig)
        
        generated[crop_name] = out_path
    
    return generated


if __name__ == "__main__":
    print("final_crop_figures.py - Módulo de figuras individuales por cultivo")
    print(f"Directorio de salida: {CROP_FIGURES_DIR}")