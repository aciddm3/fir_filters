use num_traits::Float;

/// Циклический буфер
#[derive(Debug, Clone)]
pub struct RingBuffer<T> {
    data: Vec<T>,
    /// Индекс САМОГО НОВОГО элемента (нынешний отсчёт)
    first_pos: usize,
}

impl<T: Clone> RingBuffer<T> {
    /// Создаёт новый кольцевой буфер размера `len`, заполненный `val`
    #[inline]
    pub fn new(len: usize, val: T) -> Option<Self> {
        if len == 0 {
            None
        } else {
            Some(Self {
                data: vec![val; len],
                // ВАЖНО: чтобы первый вызов push записал в индекс 0,
                // начальный указатель должен быть на последнем элементе
                first_pos: len - 1,
            })
        }
    }

    /// Создаёт новый кольцевой буфер из данного среза
    #[inline]
    pub fn from_slice(data: &[T]) -> Option<Self> {
        if data.is_empty() {
            None
        } else {
            Some(Self {
                data: data.to_vec(),
                // Последний элемент слайса логически является "новейшим"
                first_pos: data.len() - 1,
            })
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Вставляет `el` в буфер.
    #[inline]
    pub fn push(&mut self, el: T) {
        self.first_pos += 1;
        if self.first_pos == self.data.len() {
            self.first_pos = 0;
        }
        self.data[self.first_pos] = el;
    }
}

impl<T: Float> RingBuffer<T> {
    /// Вычисляет свёртку: `other[0] * x[n] + other[1] * x[n-1] + ...`
    /// где `self.data[first_pos]` — самый свежий отсчёт `x[n]`.
    #[inline]
    pub fn dot_product(&self, other: &[T]) -> T {
        let len = self.data.len();
        if len != other.len() || len == 0 {
            return T::zero();
        }

        let mut sum = T::zero();
        let start = self.first_pos;
        let mut tap = 0;

        // От `start` вниз до `0` (включительно): x[n], x[n-1], ...
        for idx in (0..=start).rev() {
            sum = sum + self.data[idx] * other[tap];
            tap += 1;
        }

        // От `len - 1` вниз до `start + 1` (включительно): более старые отсчёты
        for idx in (start + 1..len).rev() {
            sum = sum + self.data[idx] * other[tap];
            tap += 1;
        }

        sum
    }
}
