const std = @import("std");
const tree = @import("tree.zig");
const eval = @import("eval.zig").eval;

const ExprTree = tree.ExprTree;

pub fn paramLen(comptime expr: *const ExprTree) usize {
    return switch (expr.*) {
        .constant => 0,
        .parameter => |index| index + 1,
        .uniop => |uni| paramLen(uni.val),
        .binop => |bin| @max(paramLen(bin.lhs), paramLen(bin.rhs)),
    };
}

fn staticNode(comptime expr: ExprTree) *const ExprTree {
    return &struct {
        const value = expr;
    }.value;
}

pub fn diff(comptime expr: *const ExprTree, comptime param_index: usize) *const ExprTree {
    return staticNode(diffValue(expr, param_index));
}

pub fn grad(comptime expr: *const ExprTree) [paramLen(expr)]*const ExprTree {
    const len = comptime paramLen(expr);
    var result: [len]*const ExprTree = undefined;

    inline for (0..len) |i| {
        result[i] = diff(expr, i);
    }

    return result;
}

fn diffValue(comptime expr: *const ExprTree, comptime param_index: usize) ExprTree {
    return switch (expr.*) {
        .constant => tree.c(0.0),
        .parameter => |index| tree.c(if (index == param_index) 1.0 else 0.0),
        .uniop => |uni| diffUnary(expr, uni, param_index),
        .binop => |bin| diffBinary(expr, bin, param_index),
    };
}

fn diffUnary(comptime expr: *const ExprTree, comptime uni: anytype, comptime param_index: usize) ExprTree {
    const du = diff(uni.val, param_index);

    return switch (uni.op) {
        .sin => tree.mul(staticNode(tree.cos(uni.val)), du),
        .cos => blk: {
            const sin_u = staticNode(tree.sin(uni.val));
            const neg_sin_u = staticNode(tree.neg(sin_u));
            break :blk tree.mul(neg_sin_u, du);
        },
        .exp => tree.mul(expr, du),
        .log => tree.div(du, uni.val),
        .sqrt => blk: {
            const half = staticNode(tree.c(0.5));
            const sqrt_u = staticNode(tree.sqrt(uni.val));
            const factor = staticNode(tree.div(half, sqrt_u));
            break :blk tree.mul(factor, du);
        },
        .neg => tree.neg(du),
    };
}

fn diffBinary(comptime expr: *const ExprTree, comptime bin: anytype, comptime param_index: usize) ExprTree {
    const df = diff(bin.lhs, param_index);

    return switch (bin.op) {
        .add => blk: {
            const dg = diff(bin.rhs, param_index);
            break :blk tree.add(df, dg);
        },
        .sub => blk: {
            const dg = diff(bin.rhs, param_index);
            break :blk tree.sub(df, dg);
        },
        .mul => blk: {
            const dg = diff(bin.rhs, param_index);
            const left = staticNode(tree.mul(df, bin.rhs));
            const right = staticNode(tree.mul(bin.lhs, dg));
            break :blk tree.add(left, right);
        },
        .div => blk: {
            const dg = diff(bin.rhs, param_index);
            const df_g = staticNode(tree.mul(df, bin.rhs));
            const f_dg = staticNode(tree.mul(bin.lhs, dg));
            const numerator = staticNode(tree.sub(df_g, f_dg));
            const two = staticNode(tree.c(2.0));
            const denominator = staticNode(tree.pow(bin.rhs, two));
            break :blk tree.div(numerator, denominator);
        },
        .pow => diffPow(expr, bin, df, param_index),
    };
}

fn diffPow(comptime expr: *const ExprTree, comptime bin: anytype, df: *const ExprTree, comptime param_index: usize) ExprTree {
    if (bin.rhs.* == .constant) {
        const n = bin.rhs.constant;
        const coefficient = staticNode(tree.c(n));
        const exponent = staticNode(tree.c(n - 1.0));
        const base_pow = staticNode(tree.pow(bin.lhs, exponent));
        const inner = staticNode(tree.mul(base_pow, df));
        return tree.mul(coefficient, inner);
    }

    const dg = diff(bin.rhs, param_index);
    const log_f = staticNode(tree.log(bin.lhs));
    const g_prime_log_f = staticNode(tree.mul(dg, log_f));
    const f_prime_over_f = staticNode(tree.div(df, bin.lhs));
    const g_f_prime_over_f = staticNode(tree.mul(bin.rhs, f_prime_over_f));
    const inner = staticNode(tree.add(g_prime_log_f, g_f_prime_over_f));
    return tree.mul(expr, inner);
}

fn expectDiff(comptime expr: *const ExprTree, comptime param_index: usize, expected: f64, params: []const f64) !void {
    const derivative = diff(expr, param_index);
    try std.testing.expectApproxEqAbs(expected, eval(derivative, params), 1e-12);
}

test "paramLen" {
    try std.testing.expectEqual(@as(usize, 0), paramLen(&tree.c(2.0)));
    try std.testing.expectEqual(
        @as(usize, 3),
        paramLen(&tree.mul(
            &tree.add(&tree.x(0), &tree.c(2.0)),
            &tree.x(2),
        )),
    );
}

test "diff constant and parameter" {
    try expectDiff(&tree.c(5.0), 0, 0.0, &[_]f64{3.0});
    try expectDiff(&tree.x(0), 0, 1.0, &[_]f64{3.0});
    try expectDiff(&tree.x(0), 1, 0.0, &[_]f64{3.0});
}

test "diff unary operations" {
    try expectDiff(&tree.sin(&tree.x(0)), 0, @cos(0.5), &[_]f64{0.5});
    try expectDiff(&tree.cos(&tree.x(0)), 0, -@sin(0.5), &[_]f64{0.5});
    try expectDiff(&tree.exp(&tree.x(0)), 0, @exp(0.5), &[_]f64{0.5});
    try expectDiff(&tree.log(&tree.x(0)), 0, 0.5, &[_]f64{2.0});
    try expectDiff(&tree.sqrt(&tree.x(0)), 0, 0.25, &[_]f64{4.0});
    try expectDiff(&tree.neg(&tree.x(0)), 0, -1.0, &[_]f64{0.5});
}

test "diff binary operations" {
    try expectDiff(&tree.add(&tree.x(0), &tree.x(1)), 0, 1.0, &[_]f64{ 2.0, 3.0 });
    try expectDiff(&tree.add(&tree.x(0), &tree.x(1)), 1, 1.0, &[_]f64{ 2.0, 3.0 });

    try expectDiff(&tree.sub(&tree.x(0), &tree.x(1)), 0, 1.0, &[_]f64{ 2.0, 3.0 });
    try expectDiff(&tree.sub(&tree.x(0), &tree.x(1)), 1, -1.0, &[_]f64{ 2.0, 3.0 });

    try expectDiff(&tree.mul(&tree.x(0), &tree.x(1)), 0, 3.0, &[_]f64{ 2.0, 3.0 });
    try expectDiff(&tree.mul(&tree.x(0), &tree.x(1)), 1, 2.0, &[_]f64{ 2.0, 3.0 });

    try expectDiff(&tree.div(&tree.x(0), &tree.x(1)), 0, 1.0 / 3.0, &[_]f64{ 2.0, 3.0 });
    try expectDiff(&tree.div(&tree.x(0), &tree.x(1)), 1, -2.0 / 9.0, &[_]f64{ 2.0, 3.0 });
}

test "diff pow" {
    try expectDiff(&tree.pow(&tree.x(0), &tree.c(3.0)), 0, 12.0, &[_]f64{2.0});
    try expectDiff(&tree.pow(&tree.x(0), &tree.x(1)), 0, 12.0, &[_]f64{ 2.0, 3.0 });
    try expectDiff(&tree.pow(&tree.x(0), &tree.x(1)), 1, 8.0 * @log(2.0), &[_]f64{ 2.0, 3.0 });
}

test "grad" {
    const derivatives = grad(&tree.add(
        &tree.pow(&tree.x(0), &tree.c(2.0)),
        &tree.mul(&tree.x(0), &tree.x(1)),
    ));

    try std.testing.expectEqual(@as(usize, 2), derivatives.len);
    try std.testing.expectApproxEqAbs(7.0, eval(derivatives[0], &[_]f64{ 2.0, 3.0 }), 1e-12);
    try std.testing.expectApproxEqAbs(2.0, eval(derivatives[1], &[_]f64{ 2.0, 3.0 }), 1e-12);
}
