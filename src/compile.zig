const std = @import("std");
const simplify_mod = @import("simplify.zig");
const tree = @import("tree.zig");

pub const CompiledFunction = fn ([]const f64) callconv(.@"inline") f64;

pub fn compile(comptime expr: *const tree.ExprTree) CompiledFunction {
    return struct {
        inline fn f(params: []const f64) f64 {
            return evalCompiled(expr, params);
        }
    }.f;
}

pub fn compileOptimized(comptime expr: *const tree.ExprTree) CompiledFunction {
    return compile(simplify_mod.simplify(expr));
}

inline fn evalCompiled(comptime expr: *const tree.ExprTree, params: []const f64) f64 {
    return switch (expr.*) {
        .constant => |v| v,
        .parameter => |index| params[index],
        .uniop => |uni| evalUniop(uni.op, evalCompiled(uni.val, params)),
        .binop => |bin| evalBinopCompiled(bin, params),
    };
}

inline fn evalBinopCompiled(comptime bin: anytype, params: []const f64) f64 {
    const lhs = evalCompiled(bin.lhs, params);

    if (bin.op == .pow and bin.rhs.* == .constant) {
        const exponent = bin.rhs.constant;
        if (exponent == 1.0) return lhs;
        if (exponent == 2.0) return lhs * lhs;
        if (exponent == 3.0) return lhs * lhs * lhs;
        return std.math.pow(f64, lhs, exponent);
    }

    return evalBinop(bin.op, lhs, evalCompiled(bin.rhs, params));
}

inline fn evalUniop(comptime op: anytype, val: f64) f64 {
    return switch (op) {
        .sin => @sin(val),
        .cos => @cos(val),
        .exp => @exp(val),
        .log => @log(val),
        .sqrt => @sqrt(val),
        .neg => -val,
    };
}

inline fn evalBinop(comptime op: anytype, lhs: f64, rhs: f64) f64 {
    return switch (op) {
        .add => lhs + rhs,
        .sub => lhs - rhs,
        .mul => lhs * rhs,
        .div => lhs / rhs,
        .pow => std.math.pow(f64, lhs, rhs),
    };
}

fn expectCompiled(comptime expr: *const tree.ExprTree, expected: f64, params: []const f64) !void {
    const f = compile(expr);
    try std.testing.expectApproxEqAbs(expected, f(params), std.math.floatEps(f64));
}

test "constant" {
    try expectCompiled(&tree.c(1.0), 1.0, &[_]f64{});
}

test "parameter" {
    const f = compile(&tree.x(1));

    try std.testing.expectApproxEqAbs(2.0, f(&[_]f64{ 1.0, 2.0 }), std.math.floatEps(f64));
    try std.testing.expectApproxEqAbs(-4.0, f(&[_]f64{ 8.0, -4.0 }), std.math.floatEps(f64));
}

test "uniop" {
    try expectCompiled(&tree.sin(&tree.c(std.math.pi)), 0.0, &[_]f64{});
    try expectCompiled(&tree.cos(&tree.c(std.math.pi)), -1.0, &[_]f64{});
    try expectCompiled(&tree.exp(&tree.c(2.0)), @exp(2.0), &[_]f64{});
    try expectCompiled(&tree.log(&tree.c(std.math.e)), 1.0, &[_]f64{});
    try expectCompiled(&tree.sqrt(&tree.c(9.0)), 3.0, &[_]f64{});
    try expectCompiled(&tree.neg(&tree.c(9.0)), -9.0, &[_]f64{});
}

test "binop" {
    const add = compile(&tree.add(&tree.x(0), &tree.x(1)));
    try std.testing.expectApproxEqAbs(5.0, add(&[_]f64{ 2.0, 3.0 }), std.math.floatEps(f64));
    try std.testing.expectApproxEqAbs(7.0, add(&[_]f64{ -1.0, 8.0 }), std.math.floatEps(f64));

    const sub = compile(&tree.sub(&tree.x(0), &tree.x(1)));
    try std.testing.expectApproxEqAbs(-1.0, sub(&[_]f64{ 2.0, 3.0 }), std.math.floatEps(f64));
    try std.testing.expectApproxEqAbs(-9.0, sub(&[_]f64{ -1.0, 8.0 }), std.math.floatEps(f64));

    const mul = compile(&tree.mul(&tree.x(0), &tree.x(1)));
    try std.testing.expectApproxEqAbs(6.0, mul(&[_]f64{ 2.0, 3.0 }), std.math.floatEps(f64));
    try std.testing.expectApproxEqAbs(-8.0, mul(&[_]f64{ -1.0, 8.0 }), std.math.floatEps(f64));

    const div = compile(&tree.div(&tree.x(0), &tree.x(1)));
    try std.testing.expectApproxEqAbs(2.0, div(&[_]f64{ 6.0, 3.0 }), std.math.floatEps(f64));
    try std.testing.expectApproxEqAbs(-0.125, div(&[_]f64{ -1.0, 8.0 }), std.math.floatEps(f64));

    const pow = compile(&tree.pow(&tree.x(0), &tree.x(1)));
    try std.testing.expectApproxEqAbs(8.0, pow(&[_]f64{ 2.0, 3.0 }), std.math.floatEps(f64));
    try std.testing.expectApproxEqAbs(16.0, pow(&[_]f64{ 4.0, 2.0 }), std.math.floatEps(f64));
}

test "nested_expression" {
    const f = compile(
        &tree.sqrt(&tree.mul(
            &tree.add(&tree.x(0), &tree.c(2.0)),
            &tree.sub(&tree.x(1), &tree.c(1.0)),
        )),
    );

    try std.testing.expectApproxEqAbs(6.0, f(&[_]f64{ 7.0, 5.0 }), std.math.floatEps(f64));
    try std.testing.expectApproxEqAbs(4.0, f(&[_]f64{ 2.0, 5.0 }), std.math.floatEps(f64));
}

test "pow constant exponent specialization" {
    const square = compile(&tree.pow(&tree.x(0), &tree.c(2.0)));
    try std.testing.expectApproxEqAbs(9.0, square(&[_]f64{3.0}), std.math.floatEps(f64));

    const cube = compile(&tree.pow(&tree.x(0), &tree.c(3.0)));
    try std.testing.expectApproxEqAbs(27.0, cube(&[_]f64{3.0}), std.math.floatEps(f64));
}

test "compileOptimized" {
    const f = compileOptimized(&tree.add(&tree.mul(&tree.x(0), &tree.c(1.0)), &tree.c(0.0)));
    try std.testing.expectApproxEqAbs(3.0, f(&[_]f64{3.0}), std.math.floatEps(f64));
}
