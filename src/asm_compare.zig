const compile_mod = @import("compile.zig");
const grad = @import("grad.zig");
const simplify = @import("simplify.zig").simplify;
const std = @import("std");
const tree = @import("tree.zig");

const sigmoid_expr = tree.div(
    &tree.c(1.0),
    &tree.add(&tree.c(1.0), &tree.exp(&tree.neg(&tree.x(0)))),
);
const sigmoid_diff_expr = grad.diff(&sigmoid_expr, 0);
const sigmoid_diff_simplified_expr = simplify(sigmoid_diff_expr);
const sigmoid = compile_mod.compile(&sigmoid_expr);
const sigmoid_diff = compile_mod.compile(sigmoid_diff_expr);
const sigmoid_diff_simplified = compile_mod.compile(sigmoid_diff_simplified_expr);

const polynomial_expr = tree.add(
    &tree.pow(&tree.x(0), &tree.c(2.0)),
    &tree.mul(&tree.x(0), &tree.x(1)),
);
const polynomial_dx_expr = grad.diff(&polynomial_expr, 0);
const polynomial_dy_expr = grad.diff(&polynomial_expr, 1);
const polynomial_dx_simplified_expr = simplify(polynomial_dx_expr);
const polynomial_dy_simplified_expr = simplify(polynomial_dy_expr);
const polynomial = compile_mod.compile(&polynomial_expr);
const polynomial_dx = compile_mod.compile(polynomial_dx_expr);
const polynomial_dy = compile_mod.compile(polynomial_dy_expr);
const polynomial_dx_simplified = compile_mod.compile(polynomial_dx_simplified_expr);
const polynomial_dy_simplified = compile_mod.compile(polynomial_dy_simplified_expr);

export fn compiled_sigmoid(params: [*]const f64) f64 {
    return sigmoid(params[0..1]);
}

export fn handwritten_sigmoid(params: [*]const f64) f64 {
    return 1.0 / (1.0 + @exp(-params[0]));
}

export fn compiled_sigmoid_dx(params: [*]const f64) f64 {
    return sigmoid_diff(params[0..1]);
}

export fn simplified_sigmoid_dx(params: [*]const f64) f64 {
    return sigmoid_diff_simplified(params[0..1]);
}

export fn handwritten_sigmoid_dx(params: [*]const f64) f64 {
    const y = 1.0 / (1.0 + @exp(-params[0]));
    return y * (1.0 - y);
}

export fn compiled_polynomial(params: [*]const f64) f64 {
    return polynomial(params[0..2]);
}

export fn handwritten_polynomial(params: [*]const f64) f64 {
    return params[0] * params[0] + params[0] * params[1];
}

export fn handwritten_polynomial_pow(params: [*]const f64) f64 {
    return std.math.pow(f64, params[0], 2.0) + params[0] * params[1];
}

export fn compiled_polynomial_dx(params: [*]const f64) f64 {
    return polynomial_dx(params[0..2]);
}

export fn simplified_polynomial_dx(params: [*]const f64) f64 {
    return polynomial_dx_simplified(params[0..2]);
}

export fn handwritten_polynomial_dx(params: [*]const f64) f64 {
    return 2.0 * params[0] + params[1];
}

export fn compiled_polynomial_dy(params: [*]const f64) f64 {
    return polynomial_dy(params[0..2]);
}

export fn simplified_polynomial_dy(params: [*]const f64) f64 {
    return polynomial_dy_simplified(params[0..2]);
}

export fn handwritten_polynomial_dy(params: [*]const f64) f64 {
    return params[0];
}
