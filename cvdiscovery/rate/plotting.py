import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
from cvdiscovery.plotting import plot_fontsize, plot_linewidth, publication_subplots, save_figure, set_plot_style
from cvdiscovery.rate.utils import sci_latex

# Metadata mapping
meta = {
        "C_B": {"lbl": r"$I_B$", "txt": "I_B", "var": "var_B"},
        "C_q": {"lbl": r"$q$", "txt": "q", "var": "var_q"},
        "C_xi": {"lbl": r"$\xi$", "txt": "xi", "var": "var_xi"}
    }

def sci_latex_with_error(value, error, precision=2):
    """Format a value and uncertainty with one shared scientific exponent."""
    if not np.isfinite(value) or not np.isfinite(error):
        return sci_latex(value, precision)

    reference = value if value != 0 else error
    if reference == 0:
        return rf"({value:.{precision}f}\pm{error:.{precision}f})"

    exponent = int(np.floor(np.log10(abs(reference))))
    scale = 10.0 ** exponent
    mantissa = value / scale
    error_mantissa = error / scale
    return rf"({mantissa:.{precision}f}\pm{error_mantissa:.{precision}f}) \times 10^{{{exponent}}}"

# --- Main Plotting Function ---

def plot_time_corr(conv, finish, time_corrs, out_path='default', sec_derivs=None, method="committor", print_rate=False, fit_results=None, layout_config=None):
    """Plot TCFs with weighted fits and bootstrap error analysis."""
    set_plot_style(layout_config)
    side = 3
    figsize = (side, side / 1.2)
    fig, ax = publication_subplots(layout_config, figsize=figsize, axes_aspect=figsize[0] / figsize[1])
    
    method_cols = [c for c in ["C_B", "C_q", "C_xi"] if c in time_corrs.columns]
    rate_annotation_fontsize = plot_fontsize(layout_config, "rate_annotation_fontsize", 9)
    linewidth = plot_linewidth(layout_config)

    for i, col in enumerate(method_cols):

        # 2. Main Trajectory & Error Band
        full_x = time_corrs["tau(ps)"]
        stds = np.sqrt(time_corrs[meta[col]["var"]])
        
        ax.plot(full_x, time_corrs[col], lw=linewidth, label=f"Computed ({meta[col]['lbl']})")

        if fit_results is not None:
            fit_row = fit_results[fit_results["method_col"] == col]
            if not fit_row.empty:
                fit_row = fit_row.iloc[0]
                intercept = fit_row["intercept"]
                slope = fit_row["slope_ps_inv"]
                fit_start_ps = fit_row["fit_start_ps"]
                fit_end_ps = fit_row["fit_end_ps"]

                if np.isfinite(intercept) and np.isfinite(slope):
                    x_plot = np.linspace(fit_start_ps, fit_end_ps, 100)
                    ax.plot(
                        x_plot,
                        intercept + slope * x_plot,
                        ls="--",
                        lw=linewidth,
                        label=f"Fit window ({meta[col]['lbl']})",
                    )

                    if print_rate:
                        rate_label = meta[col]["lbl"].strip("$")
                        sci = sci_latex(slope, 2)
                        slope_text = rf"$k_{{AB}}({rate_label})={sci}$ ps$^{{-1}}$"
                        if "bootstrap_std_slope_ps_inv" in fit_row.index and np.isfinite(fit_row["bootstrap_std_slope_ps_inv"]):
                            sci = sci_latex_with_error(slope, fit_row["bootstrap_std_slope_ps_inv"], 2)
                            slope_text = rf"$k_{{AB}}({rate_label})={sci}$ ps$^{{-1}}$"
                        y_pos = 0.05 + (len(method_cols)-i-1)*0.1
                        ax.text(
                            1.05,
                            y_pos,
                            slope_text,
                            transform=ax.transAxes,
                            ha='left',
                            va='bottom',
                            fontsize=rate_annotation_fontsize,
                        )

        # 3. Fitting
        # 3. Slice the array from conv_point onwards and find where it exceeds 'conv'
        # We add conv_point back to the result because np.where on a slice starts at index 0
        elif sec_derivs is not None:
            # Find the first convergence point.
            # If the signal starts already below the threshold, treat conv_point as 0
            # (no burn-in to skip) rather than searching for a crossing.
            mask_converged = np.abs(sec_derivs[col]) < conv
            first_conv = np.where(mask_converged)[0]
            conv_point = 0 if (not np.any(mask_converged) or first_conv[0] == 0) else first_conv[0]

            post_conv_data = np.abs(sec_derivs[col][conv_point:])
            mask_diverged = post_conv_data > conv

            if np.any(mask_diverged):
                diverge_point = np.where(mask_diverged)[0][0] + conv_point
            else:
                diverge_point = len(sec_derivs[col]) - 1  # or len(sec_derivs[col]) depending on your logic
            fit_slice = slice(conv_point, diverge_point)
            x = time_corrs["tau(ps)"].iloc[fit_slice].values
            y = time_corrs[col].iloc[fit_slice].values
            yerr = np.sqrt(time_corrs[meta[col]["var"]].iloc[fit_slice].values)
            yerr = np.clip(yerr, a_min=np.finfo(float).eps, a_max=None)  # avoid 1/0
            weights = 1.0 / (yerr**2)
            X = sm.add_constant(x)
            results = sm.WLS(y, X,
                              #weights=weights
                              ).fit()
            params = results.params
            if len(params) == 2:
                intercept, slope = params
            else:
                intercept = params[0]
                slope = np.nan  # or handle appropriately
            #intercept, slope = results.params

            # 4. Fit Line Plotting
            x_plot = np.linspace(0, float(full_x.iloc[finish]), 200)
            ax.plot(x_plot, intercept + slope * x_plot,
                    ls="--", lw=linewidth, label=f"Linear fit ({meta[col]['lbl']})")

            # 5. Rate Annotation
            if print_rate:
                sci = sci_latex(slope, 2)
                y_pos = 0.05 + (len(method_cols)-i-1)*0.1
                ax.text(1.05, y_pos, f"$k_{{AB}}(${meta[col]['lbl']}$)={sci}$ ps$^{{-1}}$",
                        transform=ax.transAxes, ha='left', va='bottom', fontsize=rate_annotation_fontsize)

    # Final Formatting
    ylabel = r"$C(\tau)/p_A$"
    ax.set_ylabel(ylabel)
    ax.set_xlabel(r"$\tau$ (ps)")
    ax.legend(framealpha=1.0, fancybox=False, edgecolor="w", loc='upper left', bbox_to_anchor=(1, 1))
    save_figure(fig, f"{out_path}_rate.pdf", layout_config)
    plt.close()


def plot_slopes(conv, t, slopes, out_path='default', ylabel=r"$|\dot{C}(\tau)/p_A|$", fig_suffix="sec_derivs", conv_line=False, log_scale=False, extra_curve=None, layout_config=None):
    """Plot local sec_derivs of the TCFs."""
    set_plot_style(layout_config)
    side = 3
    figsize = (side, side / 1.2)
    fig, ax = publication_subplots(layout_config, figsize=figsize, axes_aspect=figsize[0] / figsize[1])
    convergence_annotation_fontsize = plot_fontsize(layout_config, "convergence_annotation_fontsize", 9)
    linewidth = plot_linewidth(layout_config)

    conv = conv
    for i,col in enumerate(slopes):
        plt.plot(t, np.abs(slopes[col]), lw=linewidth, label=f"{meta[col]['lbl']}")

        if extra_curve:
            plt.plot(t, np.abs(extra_curve[col]), linestyle="--", lw=linewidth, label=f"{meta[col]['lbl']}")
        if conv_line:
            plt.hlines(conv, xmin=np.min(t), xmax=np.max(t), colors="gray", linestyles="dashed")
            mask_converged = np.abs(slopes[col]) < conv
            conv_point = np.where(mask_converged)[0][0] if np.any(mask_converged) else 0
            y_pos = 0.05 + (len(slopes)-i-1)*0.1
            ax.text(0.4, y_pos, rf"$\tau_{{conv}}(${meta[col]['lbl']}$)={t[conv_point]:.1f}$ ps",
                    transform=ax.transAxes, ha='right', va='bottom', fontsize=convergence_annotation_fontsize)
    ax.set_xlabel(r"$\tau$ (ps)")
    ax.set_ylabel(ylabel)
    ax.set_yscale("log" if log_scale else "linear")
    ax.legend(framealpha=1.0, fancybox=False, edgecolor="w")
    save_figure(fig, f"{out_path}_slope_{fig_suffix}.pdf", layout_config)
    plt.close() 

def plot_bootstrap_errors(bootstrap_summary, out_path='default', layout_config=None):
    set_plot_style(layout_config)
    side = 3
    figsize = (side, side / 1.2)
    fig, ax = publication_subplots(layout_config, figsize=figsize, axes_aspect=figsize[0] / figsize[1])
    linewidth = plot_linewidth(layout_config)

    for col, group in bootstrap_summary.groupby("method_col"):
        group = group.sort_values("block_size")
        ax.plot(
            group["block_size"],
            group["bootstrap_std_slope_ps_inv"],
            marker="o",
            lw=linewidth,
            label=meta.get(col, {"lbl": col})["lbl"],
        )

    ax.set_xlabel("Block size (frames)")
    ax.set_ylabel(r"$\sigma_R$ (ps$^{-1}$)")
    ax.legend(framealpha=1.0, fancybox=False, edgecolor="w")
    save_figure(fig, f"{out_path}_bootstrap_block_sweep.pdf", layout_config)
    plt.close()
