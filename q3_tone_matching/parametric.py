"""Approximate the 10-band correction with five peaking EQ filters."""
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import sosfreqz, sosfilt

from equalizer import eq_curve


def peaking_filter(frequency, gain_db, q, sample_rate):
    # Standard peaking biquad formula. SOS format is b0,b1,b2,a0,a1,a2.
    a = 10 ** (gain_db / 40)
    omega = 2 * np.pi * frequency / sample_rate
    alpha = np.sin(omega) / (2 * q)
    cosine = np.cos(omega)
    b = [1 + alpha * a, -2 * cosine, 1 - alpha * a]
    denominator = [1 + alpha / a, -2 * cosine, 1 - alpha / a]
    return np.asarray(b + denominator) / denominator[0]


def filters_to_sos(filters, sample_rate):
    return np.asarray([peaking_filter(f, g, q, sample_rate) for f, g, q in filters])


def response_db(filters, frequencies, sample_rate):
    _, response = sosfreqz(filters_to_sos(filters, sample_rate),
                           worN=frequencies, fs=sample_rate)
    return 20 * np.log10(np.maximum(np.abs(response), 1e-12))


def fit_parametric(correction_db, sample_rate=44100):
    frequencies = np.geomspace(20, min(20000, sample_rate * .49), 256)
    target = eq_curve(frequencies, correction_db)
    centers = np.array([62.5, 250, 1000, 4000, 12000])
    maximum = min(18000, sample_rate * .45)
    centers = np.minimum(centers, maximum)
    initial = np.column_stack((np.log(centers), eq_curve(centers, correction_db),
                               np.ones(5))).ravel()
    lower = np.tile([np.log(25), -15, .3], 5)
    upper = np.tile([np.log(maximum), 15, 4.], 5)

    def unpack(parameters):
        filters = parameters.reshape(5, 3).copy()
        filters[:, 0] = np.exp(filters[:, 0])
        return filters

    def residual(parameters):
        return response_db(unpack(parameters), frequencies, sample_rate) - target

    fit = least_squares(residual, initial, bounds=(lower, upper), max_nfev=100)
    filters = unpack(fit.x)
    errors = residual(fit.x)
    return filters, float(np.mean(np.abs(errors))), float(np.sqrt(np.mean(errors ** 2)))


def apply_parametric(audio, sample_rate, filters):
    return sosfilt(filters_to_sos(filters, sample_rate), audio, axis=0)
