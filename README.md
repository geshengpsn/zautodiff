# zautodiff

`zautodiff` is a small Zig automatic differentiation library built around compile-time expression trees. It lets you describe scalar math expressions, evaluate them directly, symbolically differentiate them, simplify generated expressions, and compile expression trees into inline Zig functions.

The project is intentionally compact: the core API is a handful of expression constructors plus `eval`, `diff`, `grad`, `simplify`, and `compile`.

## Features

- Scalar expression trees with constants, parameters, unary operations, and binary operations.
- Symbolic differentiation for `sin`, `cos`, `exp`, `log`, `sqrt`, negation, addition, subtraction, multiplication, division, and powers.
- Full gradients over all referenced parameters.
- Compile-time simplification with conservative algebraic rewrites and constant folding.
- Inline compiled functions generated from comptime expression trees.
- Small expression-vector and matrix helpers for linear algebra expressions.
- Benchmarks comparing compiled generated functions with handwritten Zig functions.

## Requirements

- Zig `0.16.0` or newer.

The package currently has no external dependencies.

## Quick Start

Run the example executable:

```sh
zig build run
```

It prints values of the sigmoid function and its derivative:

```text
x       sigmoid(x)      d/dx
-5.000  0.006692850924  0.006648056671
...
```

Run all tests:

```sh
zig build test
```

Run benchmarks:

```sh
zig build bench
```

For expressions known at compile time, generated functions are designed to compile down to code very close to handwritten Zig. In small examples, LLVM may even merge the generated function and the handwritten function into the same machine code. With `simplify` applied before compilation, generated derivative functions can also be faster than a direct handwritten translation of the unsimplified symbolic derivative.

## Example

```zig
const std = @import("std");
const ad = @import("zautodiff");
const f = ad.f;

const expr = f.add(
    &f.pow(&f.x(0), &f.c(2.0)),
    &f.mul(&f.x(0), &f.x(1)),
);

const dx_expr = ad.diff(&expr, 0);
const dy_expr = ad.diff(&expr, 1);

const value = ad.compile(&expr);
const dx = ad.compile(ad.simplify(dx_expr));
const dy = ad.compile(ad.simplify(dy_expr));

pub fn main() void {
    const params = [_]f64{ 2.0, 3.0 };

    std.debug.print("f(x, y) = {d}\n", .{value(&params)}); // 10
    std.debug.print("df/dx = {d}\n", .{dx(&params)});      // 7
    std.debug.print("df/dy = {d}\n", .{dy(&params)});      // 2
}
```

The expression is:

```text
f(x0, x1) = x0^2 + x0*x1
```

Its gradient is:

```text
[2*x0 + x1, x0]
```

## API Overview

### Expression Construction

Import `ad.f` to construct expression trees:

```zig
const ad = @import("zautodiff");
const f = ad.f;
```

Available constructors:

- `f.x(index)` creates a parameter reference, where `params[index]` supplies the runtime value.
- `f.c(value)` creates a constant.
- `f.add(lhs, rhs)` creates `lhs + rhs`.
- `f.sub(lhs, rhs)` creates `lhs - rhs`.
- `f.mul(lhs, rhs)` creates `lhs * rhs`.
- `f.div(lhs, rhs)` creates `lhs / rhs`.
- `f.pow(lhs, rhs)` creates `lhs ^ rhs`.
- `f.neg(val)` creates `-val`.
- `f.sin(val)`, `f.cos(val)`, `f.exp(val)`, `f.log(val)`, and `f.sqrt(val)` create unary math expressions.

Most higher-level operations take comptime expression pointers. Expression literals are therefore commonly passed by address:

```zig
const expr = f.sqrt(&f.add(&f.x(0), &f.c(2.0)));
```

### Evaluation

Use `ad.eval` to interpret an expression tree directly:

```zig
const expr = f.mul(&f.x(0), &f.x(1));
const y = ad.eval(&expr, &[_]f64{ 2.0, 3.0 }); // 6
```

Use `ad.compile` to generate an inline function from a comptime expression:

```zig
const expr = f.exp(&f.neg(&f.x(0)));
const compiled = ad.compile(&expr);
const y = compiled(&[_]f64{2.0});
```

Use `ad.compile(ad.simplify(expr))` to simplify before compilation:

```zig
const optimized = ad.compile(ad.simplify(&f.add(&f.x(0), &f.c(0.0))));
```

### Differentiation

Use `ad.diff(expr, param_index)` for a single partial derivative:

```zig
const expr = f.sin(&f.x(0));
const derivative = ad.diff(&expr, 0);
const d = ad.eval(derivative, &[_]f64{0.5});
```

Use `ad.grad(expr)` for all parameters referenced by an expression:

```zig
const expr = f.mul(&f.x(0), &f.x(1));
const derivatives = ad.grad(&expr);
```

`grad` returns an array of expression pointers. Its length is inferred from the highest parameter index used in the expression.

### Simplification

`ad.simplify` repeatedly applies local rewrites until a fixed point is reached or the internal iteration cap is hit. Current rewrites include:

- Identity rules such as `x + 0 -> x`, `x * 1 -> x`, `x / 1 -> x`, and `pow(x, 1) -> x`.
- Zero rules such as `x * 0 -> 0` and `0 - x -> -x`.
- Power expansion for `pow(x, 2)` and `pow(x, 3)`.
- Constant folding for supported unary and binary operations.
- Simple constant merging in nested additions and multiplications.

### Linear Algebra Helpers

The `ad.linalg` module provides fixed-size vectors and row-major matrices of expressions:

- `Vec(len)` and `Mat(rows, cols)` types.
- `vec(.{ ... })` and `mat(rows, cols, .{ ... })` constructors.
- `zeros(len)`, `matZeros(rows, cols)`, and `matIdentity(size)`.
- `vecAdd`, `vecSub`, `vecNeg`, and `vecTranspose`.
- `dot(len, a, b)`.
- `matVec(rows, cols, matrix, vector)`.
- `matMul(rows, inner, cols, a, b)`.

Example:

```zig
const linalg = ad.linalg;

const y = linalg.matVec(
    2,
    3,
    &linalg.mat(2, 3, .{
        f.x(0), f.c(2.0), f.x(1),
        f.c(3.0), f.x(2), f.c(4.0),
    }),
    &linalg.vec(.{ f.c(5.0), f.x(1), f.x(0) }),
);
```

## Project Layout

```text
src/root.zig        public package exports
src/tree.zig        expression tree representation and constructors
src/eval.zig        interpreter for expression trees
src/compile.zig     inline compiled evaluators
src/grad.zig        symbolic differentiation and gradients
src/simplify.zig    compile-time expression simplification
src/linalg.zig      expression vector and matrix helpers
src/main.zig        sigmoid demonstration executable
src/bench.zig       performance benchmarks
src/asm_compare.zig exported functions for assembly comparison
```

## Design Notes

- Expressions are immutable trees whose children are referenced by `*const ExprTree`.
- Differentiation and compiled evaluation are intended to run from comptime-known expression trees.
- `compile` returns an inline function that recursively specializes on the expression shape.
- Constant exponents `1`, `2`, and `3` are special-cased during compiled evaluation to avoid general-purpose `pow` when possible.
- The simplifier is conservative and explicit; it is not automatically applied by `compile` unless you call `simplify` first.

## Current Status

This is an early-stage experimental library. The public surface is small and useful for exploring symbolic automatic differentiation in Zig, but APIs may still change as the expression representation, simplifier, and linear algebra layer evolve.
