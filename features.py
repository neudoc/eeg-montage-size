"""Stage B: features of the full 19-channel montage (targets) and of any reduced montage (inputs).

Targets (full montage, average-of-19 reference), six families:
  spectral       per channel: log10 power in 5 bands, relative power in 5 bands, alpha centre
                 frequency (centre of gravity, 7-13 Hz), log10 total power, Hjorth mobility
                 and complexity (from the spectral moments of the 1-45 Hz signal)
  functional     magnitude-squared coherence, weighted phase-lag index and phase-locking value:
                 node strength of every channel in every band, and the global mean
  directed       phase-slope index (Nolte et al. 2008): net outflow of every channel in every
                 band, and the anterior-to-posterior flow
  microstate     4 group-level maps: mean duration, coverage, occurrence of each class, the
                 transition probabilities between classes and the global explained variance
  graph          weighted clustering coefficient, global efficiency and strength heterogeneity
                 of the coherence and wPLI networks in every band
  topography     anterior-posterior power gradient, hemispheric asymmetry of 8 homologous
                 pairs, and the mean log power, in every band; alpha centre of gravity on the scalp

Inputs of a reduced montage: the same electrodes re-referenced to their own average
(nothing outside the reduced montage is used), then per electrode the spectral features
above and per electrode pair the coherence, the imaginary coherency and a phase-slope
term (which electrode leads) in every band.

Both are computed from the stored cross-spectral density, because the cross-spectrum of
any re-referenced montage is T C T^H for the re-referencing matrix T.
"""
from __future__ import annotations

import argparse
import csv
from itertools import combinations, permutations
from pathlib import Path

import numpy as np

from extract import BANDS, FREQS, band_mask
from recording_io import STANDARD_19

BAND_NAMES = list(BANDS)
DF = 0.5
N_AGG = 15  # 5 bands, total, 2nd moment, 4th moment, alpha f-weighted, alpha sum, 5 band sums weighted by (f - band centre)
BAND_CENTRE = {name: float(FREQS[band_mask(name)].mean()) for name in BANDS}
BAND_HALF_WIDTH = {name: (high - low) / 2.0 for name, (low, high) in BANDS.items()}
XY = {"Fp1": (-0.31, 0.95), "Fp2": (0.31, 0.95), "F7": (-0.81, 0.59), "F3": (-0.39, 0.52), "Fz": (0.0, 0.5), "F4": (0.39, 0.52),
      "F8": (0.81, 0.59), "T3": (-1.0, 0.0), "C3": (-0.5, 0.0), "Cz": (0.0, 0.0), "C4": (0.5, 0.0), "T4": (1.0, 0.0),
      "T5": (-0.81, -0.59), "P3": (-0.39, -0.52), "Pz": (0.0, -0.5), "P4": (0.39, -0.52), "T6": (0.81, -0.59),
      "O1": (-0.31, -0.95), "O2": (0.31, -0.95)}
POSITIONS = np.array([XY[name] for name in STANDARD_19])
ANTERIOR = [STANDARD_19.index(n) for n in ("Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8")]
POSTERIOR = [STANDARD_19.index(n) for n in ("T5", "P3", "Pz", "P4", "T6", "O1", "O2")]
HOMOLOGOUS = [("Fp1", "Fp2"), ("F7", "F8"), ("F3", "F4"), ("T3", "T4"), ("C3", "C4"), ("T5", "T6"), ("P3", "P4"), ("O1", "O2")]
CHANNEL_FEATURES = [f"logpow_{b}" for b in BAND_NAMES] + [f"relpow_{b}" for b in BAND_NAMES] + ["alpha_cog", "logpow_total", "mobility", "complexity"]
PAIR_FEATURES = [f"coh_{b}" for b in BAND_NAMES] + [f"icoh_{b}" for b in BAND_NAMES] + [f"slope_{b}" for b in BAND_NAMES]
N_STATES = 4
TINY = 1e-20


# ---------------------------------------------------------------- cross-spectra

def aggregate_csd(csd: np.ndarray) -> np.ndarray:
    """(89, 19, 19) cross-spectral density -> (15, 19, 19) weighted sums over frequency.

    Every entry is linear in the cross-spectrum, so each can be re-referenced exactly (rereference).
    """
    out = np.empty((N_AGG, 19, 19), dtype=np.complex64)
    for number, name in enumerate(BAND_NAMES):
        out[number] = csd[band_mask(name)].sum(axis=0) * DF
    out[5] = csd.sum(axis=0) * DF
    omega = 2 * np.pi * FREQS
    out[6] = (csd * (omega ** 2)[:, None, None]).sum(axis=0) * DF
    out[7] = (csd * (omega ** 4)[:, None, None] * 1e-6).sum(axis=0) * DF  # scaled to stay within float32
    alpha = (FREQS >= 7.0) & (FREQS <= 13.0)
    out[8] = (csd[alpha] * FREQS[alpha][:, None, None]).sum(axis=0) * DF
    out[9] = csd[alpha].sum(axis=0) * DF
    for number, name in enumerate(BAND_NAMES):
        mask = band_mask(name)
        out[10 + number] = (csd[mask] * (FREQS[mask] - BAND_CENTRE[name])[:, None, None]).sum(axis=0) * DF
    return out


def rereference(agg: np.ndarray, subset: list[int], mode: str = "average") -> np.ndarray:
    """Cross-spectra of the electrodes in `subset` after re-referencing within the subset.

    agg: (..., 19, 19). mode 'average': each electrode minus the mean of the subset.
    mode 'first': every other electrode against the first one (k-1 derivations).
    """
    sub = agg[..., subset, :][..., :, subset]
    if mode == "average":
        row = sub.mean(axis=-1, keepdims=True)
        col = sub.mean(axis=-2, keepdims=True)
        return sub - row - col + sub.mean(axis=(-1, -2), keepdims=True)
    if mode == "first":
        return sub[..., 1:, 1:] - sub[..., 1:, :1] - sub[..., :1, 1:] + sub[..., :1, :1]
    raise ValueError(mode)


def channel_features(agg: np.ndarray) -> np.ndarray:
    """(N, 10, k, k) -> (N, k, 14) spectral features of each channel."""
    diag = np.real(np.diagonal(agg, axis1=-2, axis2=-1)).astype(np.float64)  # (N, 10, k)
    diag = np.maximum(diag, TINY)
    band, total, m2, m4 = diag[:, :5], diag[:, 5], diag[:, 6], diag[:, 7] * 1e6
    mobility = np.sqrt(m2 / total)
    parts = [np.log10(band), band / total[:, None], (diag[:, 8] / diag[:, 9])[:, None], np.log10(total)[:, None],
             mobility[:, None], (np.sqrt(m4 / m2) / mobility)[:, None]]
    return np.concatenate(parts, axis=1).transpose(0, 2, 1)


def band_coherence(agg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(N, 10, k, k) -> coherence and |imaginary coherency|, each (N, 5, k, k)."""
    cross = agg[:, :5]
    power = np.maximum(np.real(np.diagonal(cross, axis1=-2, axis2=-1)), TINY)
    norm = power[..., :, None] * power[..., None, :]
    return (np.abs(cross) ** 2 / norm).astype(np.float32), (np.abs(cross.imag) / np.sqrt(norm)).astype(np.float32)


def band_phase_slope(agg: np.ndarray) -> np.ndarray:
    """(N, 15, k, k) -> (N, 5, k, k), antisymmetric; positive [i, j] means that i leads j.

    With A = sum of the cross-spectrum over a band and B = the same sum weighted by (f - band centre),
    Im(conj(A) B) grows with the slope of the cross-spectral phase across the band, which is what the
    phase-slope index measures; unlike that index it is built from quantities that are linear in the
    cross-spectrum and can therefore be formed for any re-referenced montage. It is scaled by the
    band powers of the two signals and by the half-width of the band, so it is dimensionless.
    """
    cross, weighted = agg[:, :5], agg[:, 10:15]
    power = np.maximum(np.real(np.diagonal(cross, axis1=-2, axis2=-1)), TINY)
    norm = power[..., :, None] * power[..., None, :]
    width = np.array([BAND_HALF_WIDTH[name] for name in BAND_NAMES])[None, :, None, None]
    return (np.imag(np.conj(cross) * weighted) / (norm * width)).astype(np.float32)


def montage_inputs(agg: np.ndarray, subset: list[int], mode: str = "average") -> np.ndarray:
    """Input features of a reduced montage: (N, n_features)."""
    sub = rereference(agg, subset, mode)
    k = sub.shape[-1]
    features = [channel_features(sub).reshape(len(agg), -1)]
    if k > 1:
        coherence, imaginary = band_coherence(sub)
        upper = np.triu_indices(k, 1)
        slope = band_phase_slope(sub)
        features += [matrix[:, :, upper[0], upper[1]].reshape(len(agg), -1) for matrix in (coherence, imaginary, slope)]
    return np.concatenate(features, axis=1).astype(np.float32)


# ---------------------------------------------------------------- connectivity and graphs

def node_strength(matrix: np.ndarray) -> np.ndarray:
    """(..., n, n) symmetric -> mean over the other nodes (..., n)."""
    n = matrix.shape[-1]
    return (matrix.sum(axis=-1) - np.diagonal(matrix, axis1=-2, axis2=-1)) / (n - 1)


def phase_slope_index(csd: np.ndarray) -> np.ndarray:
    """(89, 19, 19) -> (5, 19, 19); positive [i, j] means i leads j."""
    power = np.maximum(np.real(np.diagonal(csd, axis1=-2, axis2=-1)), TINY)
    coherency = csd / np.sqrt(power[:, :, None] * power[:, None, :])
    out = np.zeros((len(BAND_NAMES), 19, 19), dtype=np.float32)
    for number, name in enumerate(BAND_NAMES):
        index = np.flatnonzero(band_mask(name))
        out[number] = np.imag(np.conj(coherency[index[:-1]]) * coherency[index[1:]]).sum(axis=0) / (len(index) - 1)
    return out


def graph_metrics(weights: np.ndarray) -> np.ndarray:
    """(B, n, n) non-negative symmetric -> (B, 3): clustering, global efficiency, strength heterogeneity."""
    weights = weights.astype(np.float64).copy()
    n = weights.shape[-1]
    weights[:, np.arange(n), np.arange(n)] = 0.0
    weights /= np.maximum(weights.max(axis=(1, 2), keepdims=True), TINY)
    root = np.cbrt(weights)
    clustering = np.einsum("bij,bjk,bki->bi", root, root, root).mean(axis=1) / ((n - 1) * (n - 2))
    distance = np.where(weights > 0, 1.0 / np.maximum(weights, TINY), np.inf)
    distance[:, np.arange(n), np.arange(n)] = 0.0
    for via in range(n):
        distance = np.minimum(distance, distance[:, :, via, None] + distance[:, None, via, :])
    off = ~np.eye(n, dtype=bool)
    efficiency = (1.0 / np.maximum(distance[:, off], TINY)).mean(axis=1)
    strength = weights.sum(axis=2)
    heterogeneity = strength.std(axis=1) / np.maximum(strength.mean(axis=1), TINY)
    return np.stack([clustering, efficiency, heterogeneity], axis=1)


# ---------------------------------------------------------------- microstates

def unit_maps(maps: np.ndarray) -> np.ndarray:
    maps = maps - maps.mean(axis=1, keepdims=True)
    return maps / np.maximum(np.linalg.norm(maps, axis=1, keepdims=True), TINY)


def fit_templates(maps: np.ndarray, n_states: int = N_STATES, n_init: int = 20, seed: int = 0) -> tuple[np.ndarray, float]:
    """Polarity-invariant (modified) k-means on GFP-peak maps. Returns unit-norm templates and GEV."""
    rng = np.random.default_rng(seed)
    weight = maps.var(axis=1)
    normed = unit_maps(maps)
    best: tuple[float, np.ndarray] | None = None
    for _ in range(n_init):
        templates = normed[rng.choice(len(normed), n_states, replace=False)]
        previous = -1.0
        for _ in range(200):
            similarity = normed @ templates.T
            labels = np.abs(similarity).argmax(axis=1)
            for state in range(n_states):
                members = normed[labels == state]
                if len(members):
                    _, vectors = np.linalg.eigh(members.T @ members)
                    templates[state] = vectors[:, -1]
            gev = float((weight * (normed @ templates.T)[np.arange(len(normed)), labels] ** 2).sum() / weight.sum())
            if gev - previous < 1e-7:
                break
            previous = gev
        if best is None or gev > best[0]:
            best = (gev, templates.copy())
    assert best is not None
    return (order_templates(best[1]) if n_states == N_STATES else best[1]), best[0]


def order_templates(templates: np.ndarray) -> np.ndarray:
    """Order as the canonical classes A-D and fix the sign.

    A: left-posterior to right-anterior diagonal, B: right-posterior to left-anterior diagonal,
    C: anterior-posterior, D: fronto-central maximum.
    """
    x, y = POSITIONS[:, 0], POSITIONS[:, 1]
    prototypes = unit_maps(np.stack([x + y, -x + y, y, -(x ** 2 + (y - 0.25) ** 2)]))
    similarity = unit_maps(templates) @ prototypes.T
    best = max(permutations(range(len(templates))), key=lambda order: sum(abs(similarity[t, p]) for p, t in enumerate(order)))
    ordered = templates[list(best)].copy()
    for state in range(len(ordered)):
        if similarity[best[state], state] < 0:
            ordered[state] *= -1
    return ordered


def microstate_stats(maps: np.ndarray, map_epoch: np.ndarray, map_offset: np.ndarray, templates: np.ndarray,
                     epoch_samples: int = 400, sample_rate: float = 200.0) -> np.ndarray:
    """Duration (ms), coverage, occurrence (/s) per class, transition probabilities, GEV.

    Every sample takes the class of the nearest GFP peak within its epoch.
    """
    n_states = len(templates)
    similarity = unit_maps(maps) @ templates.T
    labels = np.abs(similarity).argmax(axis=1)
    weight = maps.var(axis=1)
    gev = float((weight * similarity[np.arange(len(maps)), labels] ** 2).sum() / max(weight.sum(), TINY))

    offset = map_offset.astype(np.float64)
    epoch = map_epoch.astype(np.int64)
    first_in_epoch = np.r_[True, epoch[1:] != epoch[:-1]]
    last_in_epoch = np.r_[epoch[1:] != epoch[:-1], True]
    start = np.where(first_in_epoch, 0.0, (offset + np.r_[0.0, offset[:-1]]) / 2)
    stop = np.where(last_in_epoch, float(epoch_samples), (offset + np.r_[offset[1:], 0.0]) / 2)
    new_run = first_in_epoch | np.r_[True, labels[1:] != labels[:-1]]
    run_start = np.flatnonzero(new_run)
    run_end = np.r_[run_start[1:], len(labels)] - 1
    run_label = labels[run_start]
    run_length = (stop[run_end] - start[run_start]) / sample_rate
    interior = ~first_in_epoch[run_start] & ~last_in_epoch[run_end]
    total = len(np.unique(epoch)) * epoch_samples / sample_rate

    duration = np.zeros(n_states)
    coverage = np.zeros(n_states)
    occurrence = np.zeros(n_states)
    for state in range(n_states):
        mine = run_label == state
        coverage[state] = run_length[mine].sum() / total
        occurrence[state] = mine.sum() / total
        if (mine & interior).any():
            duration[state] = 1000.0 * run_length[mine & interior].mean()
    same_epoch = epoch[run_start][1:] == epoch[run_start][:-1]
    counts = np.zeros((n_states, n_states))
    np.add.at(counts, (run_label[:-1][same_epoch], run_label[1:][same_epoch]), 1.0)
    probability = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1.0)
    off = ~np.eye(n_states, dtype=bool)
    return np.concatenate([duration, coverage, occurrence, probability[off], [gev]])


# ---------------------------------------------------------------- targets

def target_columns() -> list[tuple[str, str]]:
    """(family, name) of every target, in the order produced by recording_targets."""
    columns = [("spectral", f"{ch}.{feature}") for ch in STANDARD_19 for feature in CHANNEL_FEATURES]
    for metric in ("coh", "wpli", "plv"):
        columns += [("functional", f"{metric}_{band}.{ch}") for band in BAND_NAMES for ch in STANDARD_19]
        columns += [("functional", f"{metric}_{band}.global") for band in BAND_NAMES]
    columns += [("directed", f"psi_{band}.{ch}") for band in BAND_NAMES for ch in STANDARD_19]
    columns += [("directed", f"psi_{band}.anterior_to_posterior") for band in BAND_NAMES]
    letters = "ABCD"
    columns += [("microstate", f"ms_{kind}.{letters[s]}") for kind in ("duration", "coverage", "occurrence") for s in range(N_STATES)]
    columns += [("microstate", f"ms_transition.{letters[a]}{letters[b]}") for a in range(N_STATES) for b in range(N_STATES) if a != b]
    columns += [("microstate", "ms_gev")]
    for metric in ("coh", "wpli"):
        columns += [("graph", f"{metric}_{band}.{name}") for band in BAND_NAMES for name in ("clustering", "efficiency", "heterogeneity")]
    columns += [("topography", f"gradient_{band}") for band in BAND_NAMES]
    columns += [("topography", f"asymmetry_{band}.{a}_{b}") for band in BAND_NAMES for a, b in HOMOLOGOUS]
    columns += [("topography", f"meanlog_{band}") for band in BAND_NAMES]
    columns += [("topography", "alpha_cog_x"), ("topography", "alpha_cog_y")]
    return columns


def recording_targets(csd: np.ndarray, wpli: np.ndarray, plv: np.ndarray, microstate: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns (targets, aggregated cross-spectra) of one recording."""
    agg = aggregate_csd(csd)
    spectral = channel_features(agg[None])[0]                      # (19, 14)
    coherence = band_coherence(agg[None])[0][0]                    # (5, 19, 19)
    parts = [spectral.reshape(-1)]
    for matrix in (coherence, wpli, plv):
        strength = node_strength(matrix)                           # (5, 19)
        parts += [strength.reshape(-1), strength.mean(axis=1)]
    psi = phase_slope_index(csd)
    parts += [(psi.sum(axis=2) / 18.0).reshape(-1), psi[:, ANTERIOR][:, :, POSTERIOR].mean(axis=(1, 2))]
    parts.append(microstate)
    parts += [graph_metrics(coherence).reshape(-1), graph_metrics(wpli).reshape(-1)]
    logpow = spectral[:, :5].T                                      # (5, 19)
    parts.append(logpow[:, ANTERIOR].mean(axis=1) - logpow[:, POSTERIOR].mean(axis=1))
    left = [STANDARD_19.index(a) for a, _ in HOMOLOGOUS]
    right = [STANDARD_19.index(b) for _, b in HOMOLOGOUS]
    parts += [(logpow[:, right] - logpow[:, left]).reshape(-1), logpow.mean(axis=1)]
    alpha_power = 10.0 ** logpow[BAND_NAMES.index("alpha")]
    parts.append(alpha_power @ POSITIONS / alpha_power.sum())
    return np.concatenate([np.asarray(p, dtype=np.float64).reshape(-1) for p in parts]).astype(np.float32), agg


def input_columns(subset: list[int], mode: str = "average") -> list[str]:
    names = [STANDARD_19[i] for i in subset] if mode == "average" else [f"{STANDARD_19[i]}-{STANDARD_19[subset[0]]}" for i in subset[1:]]
    columns = [f"{name}.{feature}" for name in names for feature in CHANNEL_FEATURES]
    pairs = list(combinations(names, 2))
    for kind in ("coh", "icoh", "slope"):
        columns += [f"{kind}_{band}.{a}~{b}" for band in BAND_NAMES for a, b in pairs]
    return columns


# ---------------------------------------------------------------- batch

def _load(npz_path: Path) -> dict[str, np.ndarray]:
    with np.load(npz_path) as data:
        return {key: data[key] for key in data.files}


def _one(npz_path: str, templates: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = _load(Path(npz_path))
    micro = microstate_stats(data["maps"], data["map_epoch"], data["map_offset"], templates)
    targets, agg = recording_targets(data["csd"], data["wpli"], data["plv"], micro)
    return targets, agg, data["probe"]


def main() -> None:
    from joblib import Parallel, delayed

    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=here / "manifest")
    parser.add_argument("--work", type=Path, default=here / "work")
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--template-recordings", type=int, default=2000)
    parser.add_argument("--maps-per-recording", type=int, default=300)
    args = parser.parse_args()

    with (args.work / "extract_log.csv").open(newline="", encoding="utf-8") as handle:
        ok = [row["rec_id"] for row in csv.DictReader(handle) if row["status"] == "ok"]
    with (args.manifest / "recordings.csv").open(newline="", encoding="utf-8") as handle:
        manifest = {row["rec_id"]: row for row in csv.DictReader(handle)}
    rec_ids = sorted(rec for rec in ok if rec in manifest)
    out = args.work / "features"
    out.mkdir(parents=True, exist_ok=True)

    # Microstate maps are learned from training recordings only.
    template_path = out / "microstate_templates.npy"
    if not template_path.exists():
        rng = np.random.default_rng(0)
        train = [rec for rec in rec_ids if manifest[rec]["split"] == "train"]
        chosen = rng.choice(train, size=min(args.template_recordings, len(train)), replace=False)
        sample = []
        for rec in chosen:
            maps = _load(args.work / "npz" / f"{rec}.npz")["maps"]
            sample.append(maps[rng.choice(len(maps), size=min(args.maps_per_recording, len(maps)), replace=False)])
        sample = np.concatenate(sample)
        lines = []
        for n_states in (3, 4, 5, 6, 7):
            _, gev = fit_templates(sample, n_states=n_states, n_init=10, seed=n_states)
            lines.append(f"{n_states},{gev:.4f}")
        templates, gev = fit_templates(sample, n_states=N_STATES, n_init=30, seed=0)
        np.save(template_path, templates)
        (out / "microstate_gev_by_k.csv").write_text("n_states,gev\n" + "\n".join(lines) + "\n", encoding="utf-8")
        print("templates fitted on", len(sample), "maps from", len(chosen), "training recordings; GEV", round(gev, 4), flush=True)
    templates = np.load(template_path)

    results = Parallel(n_jobs=args.jobs, batch_size=64, verbose=1)(
        delayed(_one)(str(args.work / "npz" / f"{rec}.npz"), templates) for rec in rec_ids)
    np.save(out / "targets.npy", np.stack([r[0] for r in results]))
    np.save(out / "agg.npy", np.stack([r[1] for r in results]))
    np.save(out / "probes.npy", np.stack([r[2] for r in results]))
    with (out / "index.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["row", "rec_id"])
        writer.writerows(enumerate(rec_ids))
    with (out / "target_columns.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["column", "family", "name"])
        writer.writerows((i, family, name) for i, (family, name) in enumerate(target_columns()))
    print("recordings", len(rec_ids), "targets", len(target_columns()), flush=True)


if __name__ == "__main__":
    main()
