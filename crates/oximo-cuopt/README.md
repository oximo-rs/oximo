# oximo-cuopt

[NVIDIA cuOpt](https://github.com/NVIDIA/cuopt) backend for [oximo](https://github.com/oximo-rs/oximo),
through the [`cuopt-rs`](https://crates.io/crates/cuopt-rs) crate.

> **Work in progress.** This backend examines if it can accept a model, but it cannot solve the
> model yet.

The backend accepts LP and MILP models: linear constraints, a linear objective, and continuous,
integer or binary variables.

## Usage

Enable the `cuopt` feature on the umbrella `oximo` crate:

```toml
[dependencies]
oximo = { version = "0.9.0", features = ["cuopt"] }
```

To solve models, you need Linux or WSL2, cuOpt 26.10 and an NVIDIA GPU. The
[`cuopt-rs` README](https://github.com/oximo-rs/cuopt-rs#install) tells how to install cuOpt and how
to tell Cargo where the library is.

## License

MIT OR Apache-2.0
