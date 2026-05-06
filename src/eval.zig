const std = @import("std");
const tree = @import("tree.zig");

pub fn eval(expr: *const tree.ExprTree, params: []const f64) f64 {
    switch (expr.*) {
        .constant => |v| return v,
        .parameter => |index| return params[index],
        .uniop => |uni| {
            const inner = eval(uni.val, params);
            return switch (uni.op) {
                .sin => @sin(inner),
                .cos => @cos(inner),
                .exp => @exp(inner),
                .log => @log(inner),
                .sqrt => @sqrt(inner),
                .neg => -inner,
            };
        },
        .binop => |bin| {
            const lhs = eval(bin.lhs, params);
            const rhs = eval(bin.rhs, params);
            return switch (bin.op) {
                .add => lhs + rhs,
                .sub => lhs - rhs,
                .mul => lhs * rhs,
                .div => lhs / rhs,
                .pow => std.math.pow(f64, lhs, rhs),
            };
        },
    }
}

test "constant" {
    const val = tree.c(1.0);
    try std.testing.expectApproxEqAbs(1.0, eval(&val, &[_]f64{}), std.math.floatEps(f64));
}

test "single_parameter" {
    const val = tree.x(0);
    try std.testing.expectApproxEqAbs(1.0, eval(&val, &[_]f64{1.0}), std.math.floatEps(f64));
}

test "sin" {
    const constant_val = tree.sin(&tree.c(std.math.pi));
    try std.testing.expectApproxEqAbs(0.0, eval(&constant_val, &[_]f64{}), std.math.floatEps(f64));

    const val = tree.sin(&tree.x(0));
    try std.testing.expectApproxEqAbs(0.0, eval(&val, &[_]f64{std.math.pi}), std.math.floatEps(f64));
}

test "cos" {
    const constant_val = tree.cos(&tree.c(std.math.pi));
    try std.testing.expectApproxEqAbs(-1.0, eval(&constant_val, &[_]f64{}), std.math.floatEps(f64));

    const val = tree.cos(&tree.x(0));
    try std.testing.expectApproxEqAbs(-1.0, eval(&val, &[_]f64{std.math.pi}), std.math.floatEps(f64));
}

test "exp" {
    const constant_val = tree.exp(&tree.c(2.0));
    try std.testing.expectApproxEqAbs(@exp(2.0), eval(&constant_val, &[_]f64{}), std.math.floatEps(f64));

    const val = tree.exp(&tree.x(0));
    try std.testing.expectApproxEqAbs(@exp(2.0), eval(&val, &[_]f64{2.0}), std.math.floatEps(f64));
}

test "log" {
    const constant_val = tree.log(&tree.c(std.math.e));
    try std.testing.expectApproxEqAbs(1, eval(&constant_val, &[_]f64{}), std.math.floatEps(f64));

    const val = tree.log(&tree.x(0));
    try std.testing.expectApproxEqAbs(1, eval(&val, &[_]f64{std.math.e}), std.math.floatEps(f64));
}

test "sqrt" {
    const constant_val = tree.sqrt(&tree.c(9.0));
    try std.testing.expectApproxEqAbs(3, eval(&constant_val, &[_]f64{}), std.math.floatEps(f64));

    const val = tree.sqrt(&tree.x(0));
    try std.testing.expectApproxEqAbs(3, eval(&val, &[_]f64{9.0}), std.math.floatEps(f64));
}

test "neg" {
    const constant_val = tree.neg(&tree.c(9.0));
    try std.testing.expectApproxEqAbs(-9.0, eval(&constant_val, &[_]f64{}), std.math.floatEps(f64));

    const val = tree.neg(&tree.x(0));
    try std.testing.expectApproxEqAbs(-9.0, eval(&val, &[_]f64{9.0}), std.math.floatEps(f64));
}

test "multiple_parameters" {
    const first = tree.x(0);
    try std.testing.expectApproxEqAbs(1.0, eval(&first, &[_]f64{ 1.0, 2.0 }), std.math.floatEps(f64));

    const second = tree.x(1);
    try std.testing.expectApproxEqAbs(2.0, eval(&second, &[_]f64{ 1.0, 2.0 }), std.math.floatEps(f64));
}

test "add" {
    const constant_val = tree.add(&tree.c(2.0), &tree.c(3.0));
    try std.testing.expectApproxEqAbs(5.0, eval(&constant_val, &[_]f64{}), std.math.floatEps(f64));

    const val = tree.add(&tree.x(0), &tree.x(1));
    try std.testing.expectApproxEqAbs(5.0, eval(&val, &[_]f64{ 2.0, 3.0 }), std.math.floatEps(f64));
}

test "sub" {
    const constant_val = tree.sub(&tree.c(2.0), &tree.c(3.0));
    try std.testing.expectApproxEqAbs(-1.0, eval(&constant_val, &[_]f64{}), std.math.floatEps(f64));

    const val = tree.sub(&tree.x(0), &tree.x(1));
    try std.testing.expectApproxEqAbs(-1.0, eval(&val, &[_]f64{ 2.0, 3.0 }), std.math.floatEps(f64));
}

test "mul" {
    const constant_val = tree.mul(&tree.c(2.0), &tree.c(3.0));
    try std.testing.expectApproxEqAbs(6.0, eval(&constant_val, &[_]f64{}), std.math.floatEps(f64));

    const val = tree.mul(&tree.x(0), &tree.x(1));
    try std.testing.expectApproxEqAbs(6.0, eval(&val, &[_]f64{ 2.0, 3.0 }), std.math.floatEps(f64));
}

test "div" {
    const constant_val = tree.div(&tree.c(6.0), &tree.c(3.0));
    try std.testing.expectApproxEqAbs(2.0, eval(&constant_val, &[_]f64{}), std.math.floatEps(f64));

    const val = tree.div(&tree.x(0), &tree.x(1));
    try std.testing.expectApproxEqAbs(2.0, eval(&val, &[_]f64{ 6.0, 3.0 }), std.math.floatEps(f64));
}

test "pow" {
    const constant_val = tree.pow(&tree.c(2.0), &tree.c(3.0));
    try std.testing.expectApproxEqAbs(8.0, eval(&constant_val, &[_]f64{}), std.math.floatEps(f64));

    const val = tree.pow(&tree.x(0), &tree.x(1));
    try std.testing.expectApproxEqAbs(8.0, eval(&val, &[_]f64{ 2.0, 3.0 }), std.math.floatEps(f64));
}

test "nested_expression" {
    // sqrt((x_0 + 2) * (x_1 - 1))
    const sum = tree.add(&tree.x(0), &tree.c(2.0));
    const diff = tree.sub(&tree.x(1), &tree.c(1.0));
    const product = tree.mul(&sum, &diff);
    const val = tree.sqrt(&product);

    try std.testing.expectApproxEqAbs(6.0, eval(&val, &[_]f64{ 7.0, 5.0 }), std.math.floatEps(f64));
}
