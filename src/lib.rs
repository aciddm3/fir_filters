mod ring_buffer;
mod utilities;

pub mod fir_designer;
pub mod windows;

use crate::ring_buffer::RingBuffer;

#[derive(Debug, Clone)]
pub struct FIR<T> {
    weights: Vec<T>,
    workout: RingBuffer<T>,
}

impl<T: num_traits::Float> FIR<T> {
    #[inline]
    pub fn new(weights: &[T]) -> Option<Self> {
        if weights.is_empty() {
            None
        } else {
            Some(Self {
                weights: weights.to_vec(),
                workout: RingBuffer::new(weights.len(), T::zero()).unwrap(),
            })
        }
    }

    #[inline]
    pub fn process(&mut self, val: T) -> T {
        self.workout.push(val);
        self.workout.dot_product(&self.weights)
    }
}

#[cfg(test)]
mod test {
    use fastrand::{f64, usize};

    use super::FIR;

    #[test]
    fn impulse() {
        for _ in 0..100 {
            let slice = &Vec::from_fn(usize(1..100), |_| f64());
            let mut filter = FIR::new(slice).expect("Filter didn\'t Initialize");
            let mut buffer = vec![0.0; slice.len()];
            let mut iter = buffer.iter_mut();
            *iter.next().unwrap() = filter.process(1f64);
            for val in iter {
                *val = filter.process(0f64)
            }

            slice
                .iter()
                .zip(buffer.into_iter())
                .for_each(|(&a, b)| assert_eq!(a, b));
        }
    }
}
