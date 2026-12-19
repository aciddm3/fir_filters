use num_traits::Float;

use crate::utilities::to_t;
use crate::windows::Window;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DesignError {
    /// Некорректное число отсчётов
    InvalidTapCount,
    /// Некорректное значение частоты дискретизации
    InvalidSampleRate,
    /// Некорректное значение частоты среза
    CutoffOutOfRange,
    /// Некорректная полоса пропускания (например, нижняя граница >= верхней)
    InvalidBand,
    /// Некорректный параметр окна или функции окна
    InvalidParameter,
    /// Ошибка конвертации чисел в предоставленный тип
    ConversionFailed,
}

/// Вычисляет коэффициенты FIR Low Pass фильтра с числом отсчётов `num_taps`
///
/// Для частоты среза `cutoff_hz` при частоте дискретизации `sample_rate_hz` (в Гц)
/// и выбранной оконной функции `window`.
pub fn lowpass<T>(
    num_taps: usize,
    cutoff_hz: T,
    sample_rate_hz: T,
    window: &Window,
) -> Result<Vec<T>, DesignError>
where
    T: Float,
{
    if num_taps == 0 {
        return Err(DesignError::InvalidTapCount);
    }

    let zero = T::zero();
    let one = T::one();
    let half = to_t::<T>(0.5)?;
    let pi = to_t::<T>(std::f64::consts::PI)?;
    let tau = to_t::<T>(std::f64::consts::TAU)?;

    let epsilon = T::epsilon().to_f64().ok_or(DesignError::ConversionFailed)?;

    if !sample_rate_hz.is_finite() || sample_rate_hz <= zero {
        return Err(DesignError::InvalidSampleRate);
    }

    let nyquist = half * sample_rate_hz; // частота Найквиста
    if !cutoff_hz.is_finite() || cutoff_hz <= zero || cutoff_hz >= nyquist {
        return Err(DesignError::CutoffOutOfRange);
    }

    let zero_edges_condition = num_taps >= 2 && window.zeros_edges(num_taps, epsilon)?;

    let omega_c = tau * cutoff_hz / sample_rate_hz;
    let n_taps_t = to_t::<T>(num_taps as f64)?;
    let center = (n_taps_t - one) * half;

    // Разумный допуск для сравнения с нулём при делении на diff
    let eps = to_t::<T>(1e-6)?;

    let mut coeffs = Vec::with_capacity(num_taps);
    let mut sum = zero;

    for n in 0..num_taps {
        let n_t = to_t::<T>(n as f64)?;
        let diff = n_t - center;

        let ideal = if diff.abs() < eps {
            omega_c / pi
        } else {
            (omega_c * diff).sin() / (pi * diff)
        };

        let w: T = if zero_edges_condition {
            window.sample(n + 1, num_taps + 2)?
        } else {
            window.sample(n, num_taps)?
        };
        let h = ideal * w;
        coeffs.push(h);
        sum = sum + h;
    }

    if sum.abs() > zero {
        for h in &mut coeffs {
            *h = *h / sum;
        }
    }

    Ok(coeffs)
}

/// Вычисляет коэффициенты FIR High-Pass фильтра с числом отсчётов `num_taps`
///
/// Для частоты среза `cutoff_hz` при частоте дискретизации `sample_rate_hz` (в Гц)
/// и оконной функции `window`.
///
/// Примечание: для строгой линейной фазы и симметрии рекомендуется использовать
/// нечётное `num_taps`.
pub fn highpass<T>(
    num_taps: usize,
    cutoff_hz: T,
    sample_rate_hz: T,
    window: &Window,
) -> Result<Vec<T>, DesignError>
where
    T: Float,
{
    let mut h = lowpass(num_taps, cutoff_hz, sample_rate_hz, window)?;
    let center = num_taps / 2;
    let one = T::one();

    for (n, coeff) in h.iter_mut().enumerate() {
        *coeff = if n == center { one - *coeff } else { -*coeff };
    }

    Ok(h)
}

/// Вычисляет коэффициенты FIR Band-Pass фильтра с числом отсчётов `num_taps`
///
/// Пропускает частоты в диапазоне `[low_hz, high_hz]` (в Гц) при частоте
/// дискретизации `sample_rate_hz` (в Гц) с оконной функцией `window`.
pub fn bandpass<T>(
    num_taps: usize,
    low_hz: T,
    high_hz: T,
    sample_rate_hz: T,
    window: &Window,
) -> Result<Vec<T>, DesignError>
where
    T: Float,
{
    let zero = T::zero();
    if !low_hz.is_finite() || !high_hz.is_finite() || low_hz <= zero || low_hz >= high_hz {
        return Err(DesignError::InvalidBand);
    }

    let lp_high = lowpass(num_taps, high_hz, sample_rate_hz, window)?;
    let lp_low = lowpass(num_taps, low_hz, sample_rate_hz, window)?;

    Ok(lp_high
        .into_iter()
        .zip(lp_low)
        .map(|(h_hi, h_lo)| h_hi - h_lo)
        .collect())
}

/// Вычисляет коэффициенты FIR-фильтра по заданной функции АЧХ `response(u)`,
/// где `u` в `[0.0, 1.0]` — нормированная частота (`0.0` — DC, `1.0` — Nyquist),
/// а возвращаемое значение — неотрицательное усиление (`>= 0.0`).
///
/// `grid_points` задаёт число узлов сетки при численном расчёте интеграла
/// (чем больше точек, тем точнее воспроизводится форма АЧХ, но дольше расчёт).
pub fn arbitrary_from_fn<T, F>(
    num_taps: usize,
    grid_points: usize,
    response: F,
    window: &Window,
) -> Result<Vec<T>, DesignError>
where
    T: Float,
    F: Fn(f64) -> f64,
{
    if num_taps == 0 {
        return Err(DesignError::InvalidTapCount);
    }
    if grid_points == 0 {
        return Err(DesignError::InvalidParameter);
    }

    // Валидация окна и проверка нулевых краёв до основного цикла
    let _: T = window.sample(0, num_taps)?;
    let edge_eps = 1e-12_f64;
    let zero_edges_condition = num_taps >= 2 && window.zeros_edges(num_taps, edge_eps)?;

    let mut samples = Vec::with_capacity(grid_points);
    for k in 0..grid_points {
        let u = (k as f64 + 0.5) / (grid_points as f64);
        let gain = response(u);
        if !gain.is_finite() || gain < 0.0 {
            return Err(DesignError::InvalidParameter);
        }
        samples.push((u, gain));
    }

    let center = (num_taps - 1) as f64 * 0.5;
    let pi = std::f64::consts::PI;
    let inv_grid = 1.0 / (grid_points as f64);
    let mut coeffs = Vec::with_capacity(num_taps);

    for n in 0..num_taps {
        let dt = n as f64 - center;
        let mut acc = 0.0;
        for &(u, gain) in &samples {
            acc += gain * (pi * u * dt).cos();
        }
        let ideal = acc * inv_grid;

        let w: f64 = if zero_edges_condition {
            window.sample(n + 1, num_taps + 2)?
        } else {
            window.sample(n, num_taps)?
        };

        coeffs.push(to_t::<T>(ideal * w)?);
    }

    Ok(coeffs)
}

/// Вычисляет коэффициенты FIR-фильтра по заданному срезу желаемых усилений АЧХ
/// на равномерной сетке от `u = 0.0` (DC) до `u = 1.0` (Nyquist).
pub fn arbitrary_from_slice<T>(
    num_taps: usize,
    grid_points: usize,
    response: &[f64],
    window: &Window,
) -> Result<Vec<T>, DesignError>
where
    T: Float,
{
    if response.is_empty() {
        return Err(DesignError::InvalidParameter);
    }
    for &g in response {
        if !g.is_finite() || g < 0.0 {
            return Err(DesignError::InvalidParameter);
        }
    }

    let n_pts = response.len();
    arbitrary_from_fn(
        num_taps,
        grid_points,
        |u| {
            if n_pts == 1 {
                response[0]
            } else {
                let scaled = u.clamp(0.0, 1.0) * (n_pts - 1) as f64;
                let idx = (scaled.floor() as usize).min(n_pts - 2);
                let frac = scaled - idx as f64;
                response[idx] * (1.0 - frac) + response[idx + 1] * frac
            }
        },
        window,
    )
}

#[cfg(test)]
mod test {
    use super::super::FIR;
    use super::*;
    use fastrand::{f64, f64_inclusive};
    use std::{f64::consts::TAU, mem::swap};

    #[test]
    fn lowpass_hann() {
        for _ in 0..100 {
            let sample_rate = f64_inclusive() * 800.0 + 200.0;
            let freq = sample_rate / 4.0;
            let cutoff_freq = sample_rate / 8.0;
            let mut filter = FIR::new(
                &lowpass(32, cutoff_freq, sample_rate, &Window::Hann)
                    .expect("Filter didn\'t Initialize"),
            )
            .expect("Filter didn\'t Initialize");

            let mut buffer: Vec<f64> = (0..sample_rate as usize + 1)
                .map(|t| (freq * TAU * t as f64 / sample_rate).sin())
                .collect();
            for val in buffer.iter_mut() {
                *val = filter.process(*val)
            }

            buffer.iter().for_each(|&a| assert!(a.abs() < 0.14));
        }
    }

    #[test]
    fn highpass_hann() {
        for _ in 0..100 {
            let sample_rate = f64_inclusive() * 800.0 + 200.0;
            let freq = sample_rate / 8.0;
            let cutoff_freq = sample_rate / 4.0;
            let mut filter = FIR::new(
                &highpass(32, cutoff_freq, sample_rate, &Window::Hann)
                    .expect("Filter didn\'t Initialize"),
            )
            .expect("Filter didn\'t Initialize");

            let mut buffer: Vec<f64> = (0..sample_rate as usize + 1)
                .map(|t| (freq * TAU * t as f64 / sample_rate).sin())
                .collect();
            for val in buffer.iter_mut() {
                *val = filter.process(*val)
            }

            buffer.iter().for_each(|&a| assert!(a.abs() < 0.4));
        }
    }

    #[test]
    fn lowpass_one_sum() {
        for _ in 0..100 {
            let sample_rate = f64_inclusive() * 800.0 + 200.0;

            let cutoff_freq = f64() * sample_rate / 2.0;
            let filter_coeff = lowpass(32, cutoff_freq, sample_rate, &Window::Hann)
                .expect("Couldn\'t create the filter");

            assert!((filter_coeff.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn highpass_zero_sum() {
        for _ in 0..100 {
            let sample_rate = f64_inclusive() * 800.0 + 200.0;

            let cutoff_freq = f64() * sample_rate / 2.0;
            let filter_coeff = highpass(32, cutoff_freq, sample_rate, &Window::Hann)
                .expect("Couldn\'t create the filter");

            assert!(filter_coeff.iter().sum::<f64>().abs() < 1e-12);
        }
    }

    #[test]
    fn bandpass_zero_sum() {
        for _ in 0..100 {
            let sample_rate = f64_inclusive() * 800.0 + 200.0;

            let mut high_freq = f64() * sample_rate / 2.0;
            let mut low_freq = f64() * sample_rate / 2.0;
            if low_freq > high_freq {
                swap(&mut high_freq, &mut low_freq);
            }
            let filter_coeff = bandpass(32, low_freq, high_freq, sample_rate, &Window::Hann)
                .expect("Couldn\'t create the filter");

            assert!(filter_coeff.iter().sum::<f64>().abs() < 1e-12);
        }
    }

    #[test]
    fn arbitrary_gain_at_test_tones() {
        let sample_rate = 1000.0_f64;
        let num_taps = 65;
        let grid_points = 1024;

        // Профиль: 1.0 в нижней половине спектра, 0.1 в верхней (с плавным переходом)
        let profile = |u: f64| {
            if u < 0.4 {
                1.0
            } else if u > 0.6 {
                0.1
            } else {
                // Линейный спуск с 1.0 до 0.1 на [0.4, 0.6]
                1.0 - 0.9 * ((u - 0.4) / 0.2)
            }
        };

        let coeffs = arbitrary_from_fn::<f64, _>(num_taps, grid_points, profile, &Window::Hann)
            .expect("arbitrary filter should build");

        // Тон в полосе ~1.0 (u = 0.2 -> f = 100 Hz при fs = 1000 Hz)
        let mut lp_filter = FIR::new(&coeffs).unwrap();
        let f_low = 100.0;
        let out_low: Vec<f64> = (0..1000)
            .map(|t| {
                let x = (f_low * std::f64::consts::TAU * t as f64 / sample_rate).sin();
                lp_filter.process(x)
            })
            .collect();
        let peak_low = out_low[500..]
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        assert!((peak_low - 1.0).abs() < 0.05, "peak_low = {peak_low}");

        // Тон в полосе ~0.1 (u = 0.8 -> f = 400 Hz при fs = 1000 Hz)
        let mut hp_filter = FIR::new(&coeffs).unwrap();
        let f_high = 400.0;
        let out_high: Vec<f64> = (0..1000)
            .map(|t| {
                let x = (f_high * std::f64::consts::TAU * t as f64 / sample_rate).sin();
                hp_filter.process(x)
            })
            .collect();
        let peak_high = out_high[500..]
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        assert!((peak_high - 0.1).abs() < 0.05, "peak_high = {peak_high}");
    }

    #[test]
    fn print_responses_arb_hann() {
        for taps in 2..=10 {
            let a: Vec<f64> = arbitrary_from_fn(taps, 10000, |s| s, &Window::Hann)
                .expect("Couldn\'t calculate coefficients");
            println!("{:?}", a)
        }
    }

    #[test]
    fn print_responses_arb_blackman() {
        for taps in 2..=10 {
            let a: Vec<f64> = arbitrary_from_fn(taps, 10000, |s| s, &Window::Blackman)
                .expect("Couldn\'t calculate coefficients");
            println!("{:?}", a)
        }
    }

    #[test]
    fn print_responses_lp_hann() {
        for taps in 2..=10 {
            let a: Vec<f64> =
                lowpass(taps, 0.5, 2.0, &Window::Hann).expect("Couldn\'t calculate coefficients");
            println!("{:?}", a)
        }
    }

    #[test]
    fn print_responses_lp_blackman() {
        for taps in 2..=10 {
            let a: Vec<f64> = lowpass(taps, 0.5, 2.0, &Window::Blackman)
                .expect("Couldn\'t calculate coefficients");
            println!("{:?}", a)
        }
    }
}
