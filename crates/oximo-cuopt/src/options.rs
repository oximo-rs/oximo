use oximo_solver::{HasUniversal, UniversalOptions};

/// Options of the cuOpt backend.
#[derive(Clone, Debug, Default)]
pub struct CuoptOptions {
    pub universal: UniversalOptions,
}

impl HasUniversal for CuoptOptions {
    fn universal(&self) -> &UniversalOptions {
        &self.universal
    }

    fn universal_mut(&mut self) -> &mut UniversalOptions {
        &mut self.universal
    }
}
