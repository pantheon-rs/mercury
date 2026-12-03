# Mercury architecture

Mercury lets model code be written once and used two ways: as native `f64`
arithmetic for simulation, and as a CasADi graph for derivatives, code
generation and optimization. The decision and its rationale are in
[0004](decisions/0004-mercury-mirrors-metis-on-casadi.md).

## The write-once contract

Models are generic functions over [`Scalar`](../src/scalar.rs):

```rust
fn drag<T: Scalar>(v: T, rho: T, cd_a: T) -> T {
    v * v.abs() * rho * cd_a * 0.5
}
```

- **`f64`** runs the code natively and never touches CasADi.
- **`Sym`** records each operation as a CasADi SX node.

`Scalar` requires `Copy`, arithmetic with `Self` and `f64`, and the math
functions. Ordinary Rust controls **structure**: loop counts, sizes and
configuration all run while tracing and are unrolled into the graph.
**Values** cannot drive an `if`. Branch on values with `if_else` and the
comparison functions in `logic.rs`. They return `1`/`0` in the scalar type,
as CasADi does, and evaluate both arms.

Each primitive has a single generic implementation. The tests in
`tests/scalar.rs` check that every operation gives the same answer natively
and traced, including NaN, ±0 and ±∞.

## Tracing (`sym.rs`)

`Function::trace` opens a per-thread **frame** that owns the SX nodes created
during the trace. A `Sym` is a `Copy` handle of the form (frame id, index).
The rules:

- A `Sym` is valid only inside the frame that created it. Using it elsewhere,
  or outside any trace, panics. A silently wrong graph is the alternative.
- Frames nest. A trace inside a trace gets its own frame, and the outer
  frame's symbols are rejected inside it, just as CasADi rejects free
  variables.
- A guard pops the frame even if the model panics, so the thread stays usable.
- `Sym` is neither `Send` nor `Sync`.

## Functions (`function.rs`)

A `Function` owns its CasADi function together with its input symbols and
output expressions. Derivatives are built symbolically from those
expressions (`jacobian`, `gradient`, `hessian`) and return new `Function`s
with the same inputs, so they compose: a Jacobian of a Hessian is fine.

`Function::call::<T>` evaluates a function inside generic model code. With
`T = f64` it evaluates numerically. With `T = Sym` it inserts a call into the
current trace. Models can therefore be assembled from functions without
writing the code twice.

Names are validated as C identifiers at the boundary, because they become
symbols in generated code.

## Evaluation paths

| Path | Use | Cost |
| --- | --- | --- |
| native `f64` | simulation | none beyond the arithmetic |
| `Function::eval` (CasADi VM) | one-off and setup evaluation | a few µs of conversion per call |
| `CompiledFunction::eval_into` | repeated evaluation, derivatives in loops | about native speed, no allocation |

`Function::compile` generates C for the function with dense outputs,
compiles it with `$CC` (default `cc`) at `-O3`, and loads it. `compiled.rs`
is the only module with `unsafe` code. It calls CasADi's generated-code ABI
using argument, result and work buffers that the `CompiledFunction` owns,
after checking every length against the function's signature. A
`CompiledFunction` is `Send` but not `Sync`: compile one per thread.
`Function::c_source` returns the same C for ahead-of-time builds.

## Errors

Boundary failures are values (`Error`): `Shape` for wrong counts or lengths,
`Invalid` for meaningless requests, `Casadi` with CasADi's own message,
`Compile` for code generation, compilation or loading. Mercury never returns
partial outputs as success. Panics are reserved for programming errors:
misusing a `Sym`, or indexing out of range.

## Dependencies

- `casadi` and `casadi-sys`: CasADi's official Rust crates. They are pinned
  by git revision until published, and the native libraries come from
  `nix/casadi.nix` through `CASADI_DIR`. Mercury re-exports `casadi` as an
  escape hatch.
- `libloading`: loads compiled functions.
