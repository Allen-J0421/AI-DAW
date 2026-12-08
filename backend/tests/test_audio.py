"""Layer 1 checks on synthetic signals (build plan §10, M1)."""
import numpy as np

from conftest import SR, pink, stereo, tone
from daw.audio import analysis, dsp, render
from daw.mix import solver


def test_sine_lands_in_its_band():
    s, _ = analysis.analyze(stereo(tone(700, SR * 3)), SR)
    assert int(np.argmax(s["band_db"])) == analysis.band_index(700)


def test_ebu_reference_tone_loudness():
    # EBU Tech 3341: stereo 1 kHz sine at -23 dBFS reads -23.0 LUFS
    x = tone(1000, SR * 10, amp=10 ** (-23 / 20))
    assert abs(dsp.integrated_lufs(stereo(x), SR) - (-23.0)) < 0.1


def test_true_peak_at_least_sample_peak():
    x = stereo(tone(11025, SR, amp=0.9))
    assert dsp.true_peak_dbtp(x) >= 20 * np.log10(np.max(np.abs(x))) - 0.01


def test_limiter_respects_ceiling():
    x = stereo(pink(SR * 2) * 4.0)
    y = dsp.limiter(x, SR, ceiling_db=-1.0)
    assert np.max(np.abs(y)) <= 10 ** (-1 / 20) + 1e-6


def test_finalize_hits_loudness_and_true_peak():
    x = stereo(pink(SR * 8))
    y, rep = render.finalize(x, SR, -14.0, -1.0)
    assert abs(rep["lufs"] - (-14.0)) <= 0.5
    assert rep["true_peak_dbtp"] <= -1.0


def test_deesser_is_transparent_below_threshold():
    x = stereo(tone(300, SR, 0.1))
    y = dsp.deesser(x, SR, 6000, threshold_db=0.0, ratio=4)
    assert np.max(np.abs(y - x)) < 1e-5


def test_solver_band_target_within_half_db():
    """Build plan verification 3: '-3 dB at 5-9 kHz' measures within ±0.5 dB after rendering."""
    x = stereo(pink(SR * 4))
    _, arrays = analysis.analyze(x, SR)
    res = solver.eq_for_band(arrays["psd_freqs"].astype(float), arrays["psd"], 5000, 9000, -3.0, SR)
    chain = {"hpf": {"enabled": False, "freq": 30}, "eq": [{"enabled": True, "type": "peak", "freq": res["freq"],
             "gain_db": res["gain_db"], "q": res["q"]}], "compressor": {"enabled": False}, "deesser": {"enabled": False}}
    y = render.render_chain(x, chain, SR)
    _, after = analysis.analyze(y, SR)
    f, p0, p1 = arrays["psd_freqs"], arrays["psd"], after["psd"]
    m = (f >= 5000) & (f < 9000)
    measured = 10 * np.log10(p1[m].sum() / p0[m].sum())
    assert abs(measured - (-3.0)) <= 0.5, (res, measured)


def test_balance_gains_recover_feasible_balance():
    """Ranges built around a known balance; the solver must find gains that land inside them
    from a perturbed start."""
    truth = {"v": 0.0, "d": -3.0, "b": -5.0, "o": -2.0}
    rel_truth = solver.rel_levels(truth)
    start_gain = {"v": -4.0, "d": 3.0, "b": 2.0, "o": -3.0}
    items = [{"id": k, "level0": truth[k] - start_gain[k], "gain": 0.0,
              "lo": rel_truth[k] - 1.5, "hi": rel_truth[k] + 1.5, "target": rel_truth[k], "weight": 1.0,
              "fixed": False} for k in truth]
    gains = solver.balance_gains(items, anchor_lufs=-18.0)
    rel = solver.rel_levels({it["id"]: it["level0"] + gains[it["id"]] for it in items})
    for it in items:
        assert it["lo"] - 0.2 <= rel[it["id"]] <= it["hi"] + 0.2, (it["id"], rel[it["id"]], it)
