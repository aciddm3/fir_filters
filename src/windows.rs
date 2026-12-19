use std::fmt::Debug;

use num_traits::Float;

use crate::fir_designer::DesignError;
use crate::utilities::to_t;
/// Оконная функция для взвешивания импульсной характеристики или сегментов сигнала.
///
/// Позволяет управлять компромиссом между шириной переходной полосы / разрешением
/// и подавлением боковых лепестков / артефактов усечения в произвольных задачах
/// обработки сигналов (аудио, телеметрия, научные ряды, спектральный анализ).
pub enum Window {
    /// Прямоугольное окно: `w[n] = 1`.
    ///
    /// * Характер / звучание: максимальная чёткость и минимальное размытие перехода,
    ///   но сильное «звонкое» поведение (эффект Гиббса) и высокие боковые лепестки
    ///   (около -13 дБ); в аудио даёт резкую атаку/срез и слышимые артефакты усечения.
    /// * Когда использовать: быстрые тесты, короткие сегменты, случаи, где критична
    ///   максимальная крутизна/разрешение и допустимы пульсации вне полосы.
    /// * Когда не использовать: когда нужно хорошее подавление вне полосы пропускания,
    ///   чистый спектральный анализ без утечек или мягкий переход без «звона».
    Rectangular,

    /// Окно Ханна: `w[n] = 0.5 - 0.5 * cos(2 * pi * n / (N - 1))` (при `N > 1`).
    ///
    /// * Характер / звучание: ровный, сбалансированный сглаженный профиль с быстрым
    ///   спадом боковых лепестков; в аудио звучит мягко и естественно без резкого «звона».
    /// * Когда использовать: универсальный базовый выбор для фильтрации, сглаживания
    ///   и спектрального анализа, когда важен хороший компромисс без экстрима.
    /// * Когда не использовать: если требуется сверхглубокое подавление в полосе
    ///   заграждения или максимально узкий переход при малом числе отсчётов.
    Hann,

    /// Окно Хэмминга: `w[n] = 0.54 - 0.46 * cos(2 * pi * n / (N - 1))` (при `N > 1`).
    ///
    /// * Характер / звучание: чуть более узкий главный лепесток, чем у Ханна, при
    ///   более медленном спаде дальних боковых лепестков; в аудио слегка «собраннее»
    ///   по границе, но может оставлять больше дальних призвуков.
    /// * Когда использовать: когда хочется чуть более крутого перехода/разрешения
    ///   вблизи границы при умеренном подавлении вне полосы.
    /// * Когда не использовать: когда критично сильное подавление далёких частот
    ///   (дальние лепестки падают хуже, чем у окна Ханна).
    Hamming,

    /// Окно Блэкмана: `w[n] = 0.42 - 0.5 * cos(2*pi*n/(N-1)) + 0.08 * cos(4*pi*n/(N-1))`.
    ///
    /// * Характер / звучание: глубокое подавление боковых лепестков за счёт более
    ///   широкого главного лепестка; в аудио звучит очень плавно и «тёмно», но заметно
    ///   сглаживает быстрые детали и расширяет переходную зону.
    /// * Когда использовать: задачи с жёсткими требованиями к подавлению вне полосы
    ///   и подавлению паразитных составляющих/утечек.
    /// * Когда не использовать: при малом числе отсчётов `N`, жёстких лимитах по
    ///   задержке/длине фильтра или когда нужна узкая переходная полоса.
    Blackman,

    /// Гауссово окно: `w(pos) = exp(-0.5 * (pos / sigma)^2)` при `pos` в `[-1, 1]`.
    ///
    /// * Характер / звучание: плавная колоколообразная форма без резких изломов;
    ///   в аудио даёт мягкое, «округлое» сглаживание без звонких выбросов.
    /// * Когда использовать: когда нужна плавная локализация во времени/пространстве
    ///   и управляемая ширина через `sigma`.
    /// * Когда не использовать: если требуется строгий ноль на краях интервала
    ///   (на границах `pos = +-1` значение остаётся ненулевым при большом `sigma`).
    Gaussian { sigma: f64 },

    /// Симметричное окно на базе произведения логистических кривых.
    ///
    /// * Характер / звучание: плавный «колокол» с регулируемой крутизной склонов
    ///   через `steepness`; при малых значениях мягко скругляет, при больших
    ///   приближается к более резкому профилю.
    /// * Когда использовать: кастомные плавные огибающие и сглаживание, когда
    ///   нужна настраиваемая крутизна перехода между центром и краями.
    /// * Когда не использовать: когда нужны строгие классические характеристики
    ///   подавления боковых лепестков с предсказуемыми табличными допусками.
    Sigmoid { steepness: f64 },

    /// Пользовательская оконная функция
    Custom(Box<dyn Fn(f64) -> f64>),
}

impl Window {
    pub fn sample<T: Float>(&self, n: usize, num_taps: usize) -> Result<T, DesignError> {
        if num_taps == 0 || n >= num_taps {
            return Err(DesignError::InvalidTapCount);
        }

        if num_taps == 1 {
            return Ok(T::one());
        }

        let pos = (2.0 * n as f64) / ((num_taps - 1) as f64) - 1.0;
        let phase = std::f64::consts::TAU * (n as f64) / ((num_taps - 1) as f64);

        let w = match *self {
            Window::Rectangular => 1.0,
            Window::Hann => 0.5 - 0.5 * phase.cos(),
            Window::Hamming => 0.54 - 0.46 * phase.cos(),
            Window::Blackman => 0.42 - 0.5 * phase.cos() + 0.08 * (2.0 * phase).cos(),
            Window::Gaussian { sigma } => {
                if !sigma.is_finite() || sigma <= 0.0 {
                    return Err(DesignError::InvalidParameter);
                }
                let u = pos / sigma;
                (-0.5 * u * u).exp()
            }
            Window::Sigmoid { steepness } => {
                if !steepness.is_finite() || steepness <= 0.0 {
                    return Err(DesignError::InvalidParameter);
                }
                let raw =
                    sigmoid_f64(steepness * (pos + 0.5)) * sigmoid_f64(steepness * (0.5 - pos));
                let center_val = sigmoid_f64(steepness * 0.5).powi(2);
                raw / center_val
            }
            Window::Custom(ref func) => {
                let val = func(pos);
                if !val.is_finite() {
                    return Err(DesignError::InvalidParameter);
                }
                val
            }
        };

        to_t::<T>(w)
    }

    /// Возвращает `true`, если окно обращает оба края (`n = 0` и `n = num_taps - 1`)
    /// в ноль (с учётом допуска `eps`) при `num_taps >= 2`.
    pub fn zeros_edges(&self, num_taps: usize, eps: f64) -> Result<bool, DesignError> {
        if num_taps < 2 {
            return Ok(false);
        }

        let left: f64 = self.sample(0, num_taps)?;
        let right: f64 = self.sample(num_taps - 1, num_taps)?;

        Ok(left.abs() <= eps && right.abs() <= eps)
    }
}

impl Debug for Window {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Rectangular => write!(f, "Rectangular"),
            Self::Hann => write!(f, "Hann"),
            Self::Hamming => write!(f, "Hamming"),
            Self::Blackman => write!(f, "Blackman"),
            Self::Gaussian { sigma } => f.debug_struct("Gaussian").field("sigma", sigma).finish(),
            Self::Sigmoid { steepness } => f
                .debug_struct("Sigmoid")
                .field("steepness", steepness)
                .finish(),
            Self::Custom(_) => f.debug_tuple("Custom").finish(),
        }
    }
}

impl PartialEq for Window {
    /// Замечание: Custom(_) == Custom(_) вне зависимости от функции.
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Gaussian { sigma: l_sigma }, Self::Gaussian { sigma: r_sigma }) => {
                l_sigma == r_sigma
            }
            (
                Self::Sigmoid {
                    steepness: l_steepness,
                },
                Self::Sigmoid {
                    steepness: r_steepness,
                },
            ) => l_steepness == r_steepness,
            (Self::Custom(_), Self::Custom(_)) => true,
            _ => core::mem::discriminant(self) == core::mem::discriminant(other),
        }
    }
}

#[inline]
fn sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let ex = x.exp();
        ex / (1.0 + ex)
    }
}
