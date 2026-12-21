//! `std` mutex with explicit poison recovery.
//!
//! A panic while holding the lock poisons the mutex.
//! Instead of propagating the poison or ignoring it, each protected type
//! defines how to restore a conservative, valid state.
//! Recovery runs on the first access after the panic, then clears the poison.

use std::sync::{MutexGuard, PoisonError};

/// Restore a state that is valid whatever a panicking lock holder left behind.
///
/// `recover` runs with exclusive access.
pub(crate) trait Recover {
    fn recover(&mut self);
}

#[derive(Debug, Default)]
pub(crate) struct Mutex<T: Recover>(std::sync::Mutex<T>);

impl<T: Recover> Mutex<T> {
    pub(crate) const fn new(value: T) -> Self {
        Self(std::sync::Mutex::new(value))
    }

    #[inline]
    pub(crate) fn lock(&self) -> MutexGuard<'_, T> {
        match self.0.lock() {
            Ok(guard) => guard,
            Err(poisoned) => self.recovered(poisoned),
        }
    }

    #[inline]
    pub(crate) fn get_mut(&mut self) -> &mut T {
        if self.0.is_poisoned() {
            self.recover_exclusive();
        }

        self.0.get_mut().unwrap_or_else(PoisonError::into_inner)
    }

    #[cfg(test)]
    pub(crate) fn is_poisoned(&self) -> bool {
        self.0.is_poisoned()
    }

    #[cold]
    #[inline(never)]
    fn recovered<'a>(&'a self, poisoned: PoisonError<MutexGuard<'a, T>>) -> MutexGuard<'a, T> {
        let mut guard = poisoned.into_inner();
        guard.recover();
        self.0.clear_poison();

        guard
    }

    #[cold]
    #[inline(never)]
    fn recover_exclusive(&mut self) {
        self.0.get_mut().unwrap_or_else(PoisonError::into_inner).recover();
        self.0.clear_poison();
    }
}

#[cfg(test)]
mod tests {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    use super::*;

    #[derive(Debug, Default)]
    struct Counter {
        value: u32,
        recoveries: u32,
    }

    impl Recover for Counter {
        fn recover(&mut self) {
            self.value = 0;
            self.recoveries += 1;
        }
    }

    fn poisoned() -> Mutex<Counter> {
        let mutex = Mutex::new(Counter::default());
        let result = catch_unwind(AssertUnwindSafe(|| {
            mutex.lock().value = 7;
            let mut guard = mutex.lock();
            guard.value = 8;
            panic!("interrupted update");
        }));

        assert!(result.is_err());
        assert!(mutex.is_poisoned());

        mutex
    }

    #[test]
    fn lock_recovers_once_and_clears_the_poison() {
        let mutex = poisoned();
        for _ in 0..2 {
            let guard = mutex.lock();
            assert_eq!((guard.value, guard.recoveries), (0, 1));
            drop(guard);
            assert!(!mutex.is_poisoned());
        }
    }

    #[test]
    fn get_mut_recovers_once_and_clears_the_poison() {
        let mut mutex = poisoned();
        for _ in 0..2 {
            let value = mutex.get_mut();
            assert_eq!((value.value, value.recoveries), (0, 1));
            assert!(!mutex.is_poisoned());
        }
    }

    #[test]
    fn concurrent_accesses_recover_once() {
        let mutex = poisoned();
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| mutex.lock().value += 1);
            }
        });
        let guard = mutex.lock();
        assert_eq!((guard.value, guard.recoveries), (4, 1));
    }
}
