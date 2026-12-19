use crate::fir_designer::DesignError;
use num_traits::Float;
#[inline]
/// Вспомогательная функция для приведения из f64 в T : Float
pub fn to_t<T: Float>(val: f64) -> Result<T, DesignError> {
    T::from(val).ok_or(DesignError::ConversionFailed)
}
