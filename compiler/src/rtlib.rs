//! libnunn_rt: the runtime library native Nunn programs link with. It is the same
//! runtime the IR machine uses (runtime.rs), behind a C interface (capi.rs).
#![allow(dead_code)]

mod ast;
mod capi;
mod error;
mod habits;
mod lexer;
mod runtime;
mod similar;
mod store;
mod media;
mod simd;
mod tensor;
mod weights;
mod json;
mod wordchars;
mod ziggurat;
mod types;
mod units;
mod sha512;
mod aead;
